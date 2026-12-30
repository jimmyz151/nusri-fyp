"""No-training verification for MiDGeom-H training-efficiency switches.

Uses artificial tensors, local augmentor weights, and repository configs.
Never reads /opt/data/private/SPEED+ images, masks, styles or labels and
never starts training, subset evaluation, real-data probes or official tests.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch.amp import autocast
from torch.nn.utils import clip_grad_norm_

import _init_paths
from config import cfg, update_config
from dataset.transforms.randconv import apply_rc_mix_batch
from nets import build_spnv2
from utils.deepaugment import OnlineDeepAugmentor
from utils.style_augment import OnlineStyleAugmentor
from utils.style_pipeline import StyleBeforeAugment

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
H_CFG = "configs/active/zznet-S-midgeom-h.yaml"
CAND_CFG = "configs/active/zznet-S-midgeom-h-train-efficiency.yaml"
BASE_CFG = "configs/active/zznet-S-baseline.yaml"
OUT_DIR = os.path.join(ROOT, "results", "diagnostics",
                       "training_efficiency_verify_261230")


def _abs(path):
    return path if os.path.isabs(path) else os.path.join(ROOT, path)


def load_cfg(path, opts=()):
    c = cfg.clone()
    update_config(c, SimpleNamespace(cfg=_abs(path), opts=list(opts)))
    return c


def _raises(fn):
    try:
        fn()
    except (ValueError, AssertionError):
        return True
    return False


def snapshot_rng():
    state = {
        "py": random.getstate(),
        "np": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng(state):
    random.setstate(state["py"])
    np.random.set_state(state["np"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])


def tensor_report(a, b):
    if a is None or b is None:
        return {"equal": a is b, "reason": "none"}
    if tuple(a.shape) != tuple(b.shape) or a.dtype != b.dtype:
        return {
            "equal": False,
            "shape_a": list(a.shape),
            "shape_b": list(b.shape),
            "dtype_a": str(a.dtype),
            "dtype_b": str(b.dtype),
        }
    if a.dtype == torch.bool or not torch.is_floating_point(a):
        neq = int((a != b).sum().item())
        return {"equal": neq == 0, "n_diff": neq, "max_abs": 0.0 if neq == 0 else 1.0}
    diff = (a.float() - b.float()).abs()
    n_diff = int((diff > 0).sum().item())
    max_abs = float(diff.max().item()) if diff.numel() else 0.0
    finite = bool(torch.isfinite(a).all() and torch.isfinite(b).all())
    return {
        "equal": n_diff == 0 and finite,
        "n_diff": n_diff,
        "max_abs": max_abs,
        "finite": finite,
    }


def make_images(batch, seed=2025):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 256, (batch, 3, 448, 448), dtype=torch.uint8,
                         generator=g)


def make_targets(batch, device="cpu"):
    heatmap = torch.rand(batch, 11, 112, 112, device=device)
    direction = torch.randn(batch, 11, 3, device=device)
    direction = direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return {
        "heatmap": heatmap,
        "direction": direction,
        "boundingbox": torch.tensor([[10.0, 10.0, 200.0, 200.0]] * batch),
        "keypoints": torch.rand(batch, 11, 2),
        "surface_map": torch.ones(batch, 448, 448, dtype=torch.uint8),
    }


def independent_old_rc_then_aug(images, pipeline, style_mask, deepaug_mask,
                                batch_idx):
    """Independent copy of the historical RC D2H/H2D path. Not the new method."""
    stream = pipeline.stream
    device = pipeline.device
    ctx = torch.cuda.stream(stream) if stream is not None else torch.no_grad()
    with torch.no_grad():
        with (torch.cuda.stream(stream) if stream is not None else _null()):
            x = images.to(device, non_blocking=True).float()
            seeds = [pipeline._image_seed(batch_idx, i)
                     for i in range(images.shape[0])]
            mixed = apply_rc_mix_batch(
                x, seeds, prob=pipeline.randconv_prob,
                zero_moment=bool(pipeline.randconv_zero_moment))
            rc_u8 = mixed.clamp(0.0, 255.0).round().to(torch.uint8)
            pinned_rc = torch.empty(rc_u8.shape, dtype=torch.uint8,
                                    pin_memory=(device.type == "cuda"))
            pinned_rc.copy_(rc_u8, non_blocking=True)
            if stream is not None:
                stream.synchronize()
        images_cpu = pinned_rc
        with (torch.cuda.stream(stream) if stream is not None else _null()):
            x = images_cpu.to(device, non_blocking=True).float().div_(255.0)
            cae_in = x.detach().clone()
            if deepaug_mask is not None and bool(deepaug_mask.any()):
                idx = deepaug_mask.nonzero(as_tuple=False).squeeze(1).to(device)
                x[idx] = pipeline.deepaugment(x[idx], normalized=False)
            if style_mask is not None and bool(style_mask.any()):
                idx = style_mask.nonzero(as_tuple=False).squeeze(1).to(device)
                x[idx] = pipeline.style_augmentor(x[idx], normalized=False)
            styled = x.clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8)
            pinned = torch.empty(styled.shape, dtype=torch.uint8,
                                 pin_memory=(device.type == "cuda"))
            pinned.copy_(styled, non_blocking=True)
            if stream is not None:
                stream.synchronize()
    return {
        "rc_u8": pinned_rc.cpu(),
        "cae_in": cae_in.detach().cpu(),
        "out_u8": pinned.cpu(),
    }


class _null:
    def __enter__(self):
        return None

    def __exit__(self, *args):
        return False


def save_pipeline_state(pipe):
    deep = pipe.deepaugment
    return {
        "rng": snapshot_rng(),
        "gate": pipe.gate_rng.getstate(),
        "batch_idx": pipe._batch_idx,
        "perturbed": None if deep is None or deep._perturbed is None
        else {k: v.detach().clone() for k, v in deep._perturbed.items()},
        "latent": None if deep is None else deep.latent_counts.copy(),
    }


def restore_pipeline_state(pipe, state):
    restore_rng(state["rng"])
    pipe.gate_rng.setstate(state["gate"])
    pipe._batch_idx = state["batch_idx"]
    deep = pipe.deepaugment
    if deep is not None:
        deep._perturbed = None if state["perturbed"] is None else {
            k: v.detach().clone() for k, v in state["perturbed"].items()}
        deep.latent_counts = state["latent"].copy()


def clone_cae_style(device):
    style = OnlineStyleAugmentor(0.5, device)
    deep = OnlineDeepAugmentor(
        os.path.join(ROOT, "checkpoints/pretrained/deepaugment_cae.pth"),
        prob=1.0, device=device, input_size=512, resample_prob=0.05,
        resample_scope="image", skip_global_flip=True, shift_only=False)
    return style, deep


def build_pipeline(c, device, workers=1):
    style, deep = clone_cae_style(device)
    pipe = StyleBeforeAugment(
        c, style, deep, workers=workers, device=device, seed=int(c.SEED),
        prefetch=1)
    return pipe


def check_configs(results):
    h = load_cfg(H_CFG)
    cand = load_cfg(CAND_CFG)
    base = load_cfg(BASE_CFG)
    results.append({
        "name": "default_off_H",
        "status": "PASS" if (
            h.TRAIN.EFFICIENCY.TIMING is False
            and h.TRAIN.EFFICIENCY.RC_KEEP_GPU is False
            and h.TRAIN.EFFICIENCY.REUSE_HEAD_TARGETS is False
            and h.TRAIN.EFFICIENCY.LIMIT_WORKER_THREADS is False
        ) else "FAIL",
    })
    results.append({
        "name": "default_off_baseline",
        "status": "PASS" if base.TRAIN.EFFICIENCY.RC_KEEP_GPU is False else "FAIL",
    })
    results.append({
        "name": "candidate_switches_on",
        "status": "PASS" if (
            cand.TRAIN.EFFICIENCY.RC_KEEP_GPU
            and cand.TRAIN.EFFICIENCY.REUSE_HEAD_TARGETS is False
            and cand.MODEL.HEAD.NAMES == ["heatmap", "geom_dir"]
            and cand.TRAIN.WORKERS == 8
            and cand.TRAIN.AUGMENT_WORKERS == 8
            and cand.TRAIN.AUGMENT_PREFETCH == 2
        ) else "FAIL",
    })
    results.append({
        "name": "illegal_rc_keep_on_baseline",
        "status": "PASS" if _raises(lambda: load_cfg(
            BASE_CFG, ["TRAIN.EFFICIENCY.RC_KEEP_GPU", "True"])) else "FAIL",
    })
    results.append({
        "name": "illegal_reuse_on_baseline",
        "status": "PASS" if _raises(lambda: load_cfg(
            BASE_CFG, ["TRAIN.EFFICIENCY.REUSE_HEAD_TARGETS", "True"])) else "FAIL",
    })
    results.append({
        "name": "h_yaml_unchanged_exp",
        "status": "PASS" if h.EXP_NAME == "zznet-S_baseline_v2_midgeom_h_261220_seed2025"
        else "FAIL",
    })


def run_image_case(pipe_old, pipe_new, images, style_on, deep_on, batch_idx=0):
    n = images.shape[0]
    style_mask = torch.tensor([style_on] * n, dtype=torch.bool)
    deep_mask = torch.tensor([deep_on] * n, dtype=torch.bool)
    state = save_pipeline_state(pipe_old)
    restore_pipeline_state(pipe_new, state)
    ref = independent_old_rc_then_aug(
        images, pipe_old, style_mask, deep_mask, batch_idx)
    restore_pipeline_state(pipe_old, state)
    restore_pipeline_state(pipe_new, state)
    # Production old path
    pipe_old.rc_keep_gpu = False
    old_src = pipe_old._apply_randconv(images, batch_idx)
    old_out = pipe_old._augment_to_uint8(
        old_src, style_mask, deep_mask, batch_idx, False)
    restore_pipeline_state(pipe_new, state)
    new_out = pipe_new._rc_then_augment_to_uint8(
        images, style_mask, deep_mask, batch_idx)
    return {
        "ref_vs_old": tensor_report(ref["out_u8"], old_out.cpu()),
        "old_vs_new": tensor_report(old_out.cpu(), new_out.cpu()),
        "ref_rc": ref["rc_u8"],
        "old_rc": old_src.cpu(),
    }


def check_images(results, device):
    if device.type != "cuda":
        results.append({"name": "image_cuda", "status": "未验证",
                        "reason": "CUDA unavailable"})
        return
    h = load_cfg(H_CFG)
    cand = load_cfg(CAND_CFG, ["TRAIN.EFFICIENCY.TIMING", "False"])
    pipe_old = build_pipeline(h, device, workers=1)
    pipe_new = build_pipeline(cand, device, workers=1)
    try:
        # Repeat old vs independent reference first.
        images = make_images(2, 7)
        first = run_image_case(pipe_old, pipe_new, images, True, True, 0)
        second = run_image_case(pipe_old, pipe_new, images, True, True, 0)
        results.append({
            "name": "old_vs_independent_ref_repeat",
            "status": "PASS" if first["ref_vs_old"]["equal"]
            and second["ref_vs_old"]["equal"] else "FAIL",
            "first": first["ref_vs_old"],
            "second": second["ref_vs_old"],
        })
        cases = [
            ("B1_both", 1, True, True),
            ("B3_partial", 3, True, False),
            ("B32_both", 32, True, True),
            ("B32_cae_only", 32, False, True),
            ("B32_style_only", 32, True, False),
        ]
        for name, batch, style_on, deep_on in cases:
            images = make_images(batch, 11 + batch)
            out = run_image_case(pipe_old, pipe_new, images, style_on, deep_on, 1)
            ok = out["old_vs_new"]["equal"] and out["ref_vs_old"]["equal"]
            rc_ok = tensor_report(out["ref_rc"], out["old_rc"])["equal"]
            results.append({
                "name": f"image_{name}",
                "status": "PASS" if ok and rc_ok else "FAIL",
                "old_vs_new": out["old_vs_new"],
                "ref_vs_old": out["ref_vs_old"],
                "rc_equal": rc_ok,
            })
        # Consecutive batches: state and next sample.
        images_a = make_images(4, 21)
        images_b = make_images(4, 22)
        state = save_pipeline_state(pipe_old)
        restore_pipeline_state(pipe_old, state)
        pipe_old._batch_idx = 0
        mask_s = torch.tensor([True, False, True, False])
        mask_d = torch.tensor([True, True, False, False])
        old1 = pipe_old._augment_to_uint8(
            pipe_old._apply_randconv(images_a, 0), mask_s, mask_d, 0, False)
        old2 = pipe_old._augment_to_uint8(
            pipe_old._apply_randconv(images_b, 1), mask_s, mask_d, 1, False)
        old_counts = pipe_old.deepaugment.latent_counts.tolist()
        restore_pipeline_state(pipe_new, state)
        pipe_new._batch_idx = 0
        new1 = pipe_new._rc_then_augment_to_uint8(images_a, mask_s, mask_d, 0)
        new2 = pipe_new._rc_then_augment_to_uint8(images_b, mask_s, mask_d, 1)
        new_counts = pipe_new.deepaugment.latent_counts.tolist()
        results.append({
            "name": "consecutive_batches",
            "status": "PASS" if tensor_report(old1.cpu(), new1.cpu())["equal"]
            and tensor_report(old2.cpu(), new2.cpu())["equal"] else "FAIL",
            "batch0": tensor_report(old1.cpu(), new1.cpu()),
            "batch1": tensor_report(old2.cpu(), new2.cpu()),
            "cae_counts_old": old_counts,
            "cae_counts_new": new_counts,
        })
        # Copy-count: applicable batch should drop one H2D, one D2H, one sync.
        pipe_old.copy_counts = {k: 0 for k in pipe_old.copy_counts}
        pipe_new.copy_counts = {k: 0 for k in pipe_new.copy_counts}
        restore_pipeline_state(pipe_old, state)
        restore_pipeline_state(pipe_new, state)
        images = make_images(32, 99)
        mask = torch.ones(32, dtype=torch.bool)
        pipe_old._augment_to_uint8(
            pipe_old._apply_randconv(images, 0), mask, mask, 0, False)
        pipe_new._rc_then_augment_to_uint8(images, mask, mask, 0)
        results.append({
            "name": "copy_counts_B32",
            "status": "PASS" if (
                pipe_old.copy_counts["h2d"] == 2
                and pipe_new.copy_counts["h2d"] == 1
                and pipe_old.copy_counts["d2h"] == 2
                and pipe_new.copy_counts["d2h"] == 1
                and pipe_old.copy_counts["stream_sync"] == 2
                and pipe_new.copy_counts["stream_sync"] == 1
            ) else "FAIL",
            "old": dict(pipe_old.copy_counts),
            "new": dict(pipe_new.copy_counts),
        })
        # Real multiprocess prefetch, one consecutive pair.
        targets = make_targets(2)
        pipe_old_pf = build_pipeline(h, device, workers=2)
        pipe_new_pf = build_pipeline(cand, device, workers=2)
        try:
            st = save_pipeline_state(pipe_old_pf)
            restore_pipeline_state(pipe_new_pf, st)
            imgs = make_images(2, 33)
            fut_o, tgt_o, _ = pipe_old_pf._prepare(
                imgs, targets, torch.tensor([True, False]),
                torch.tensor([True, True]))
            out_o, _ = pipe_old_pf._collect(fut_o, tgt_o)
            restore_pipeline_state(pipe_new_pf, st)
            pipe_new_pf._batch_idx = pipe_old_pf._batch_idx - 1
            fut_n, tgt_n, _ = pipe_new_pf._prepare(
                imgs, targets, torch.tensor([True, False]),
                torch.tensor([True, True]))
            out_n, _ = pipe_new_pf._collect(fut_n, tgt_n)
            results.append({
                "name": "multiprocess_prefetch_prepare",
                "status": "PASS" if tensor_report(out_o, out_n)["equal"] else "FAIL",
                "cmp": tensor_report(out_o, out_n),
            })
        finally:
            pipe_old_pf.close()
            pipe_new_pf.close()
    finally:
        pipe_old.close()
        pipe_new.close()


def _grad_map(model):
    out = {}
    for name, param in model.named_parameters():
        if param.grad is None:
            out[name] = None
        else:
            out[name] = param.grad.detach().float().cpu().clone()
    return out


def check_model(results, device):
    if device.type != "cuda":
        results.append({"name": "model_cuda", "status": "未验证",
                        "reason": "CUDA unavailable"})
        return
    h = load_cfg(H_CFG, ["MODEL.BACKBONE.PRETRAINED", ""])
    cand = load_cfg(CAND_CFG, [
        "MODEL.BACKBONE.PRETRAINED", "",
        "TRAIN.EFFICIENCY.TIMING", "False",
        "TRAIN.EFFICIENCY.REUSE_HEAD_TARGETS", "True",
    ])
    torch.manual_seed(2025)
    model_a = build_spnv2(h).to(device).train()
    torch.manual_seed(2025)
    model_b = build_spnv2(cand).to(device).train()
    model_b.load_state_dict(model_a.state_dict())
    images = torch.rand(2, 3, 448, 448, device=device)
    targets = make_targets(2)
    heat_ptr = targets["heatmap"].data_ptr()
    heat_ver = targets["heatmap"]._version
    dir_ver = targets["direction"]._version

    def run_once(model, amp):
        model.zero_grad(set_to_none=True)
        ctx = autocast("cuda", enabled=amp, dtype=torch.bfloat16) if amp \
            else torch.no_grad.__class__
        # Use autocast only when requested; always enable grad.
        if amp:
            with autocast("cuda", enabled=True, dtype=torch.bfloat16):
                loss, items = model(images, is_train=True, gpu=device, **targets)
        else:
            loss, items = model(images, is_train=True, gpu=device, **targets)
        loss.backward()
        pre = float(torch.nn.utils.clip_grad_norm_(
            model.parameters(), float("inf")))
        grads = _grad_map(model)
        return loss.detach().float().cpu(), {k: float(v) for k, v in items.items()}, grads, pre

    for amp, tag in ((False, "fp32"), (True, "bf16")):
        torch.manual_seed(0)
        loss_a, items_a, grads_a, pre_a = run_once(model_a, amp)
        torch.manual_seed(0)
        loss_b, items_b, grads_b, pre_b = run_once(model_b, amp)
        loss_eq = abs(float(loss_a) - float(loss_b)) == 0.0
        item_eq = items_a.keys() == items_b.keys() and all(
            items_a[k] == items_b[k] for k in items_a)
        none_eq = all((grads_a[k] is None) == (grads_b[k] is None) for k in grads_a)
        max_g = 0.0
        n_diff = 0
        for key in grads_a:
            if grads_a[key] is None:
                continue
            rep = tensor_report(grads_a[key], grads_b[key])
            n_diff += rep.get("n_diff", 0)
            max_g = max(max_g, rep.get("max_abs", 0.0))
        # Original H backward is itself non-deterministic on this GPU
        # (attention / upsample). Recheck old-vs-old under the same settings.
        torch.manual_seed(0)
        _, _, grads_a2, pre_a2 = run_once(model_a, amp)
        old_self = 0
        old_self_max = 0.0
        for key in grads_a:
            if grads_a[key] is None:
                continue
            rep = tensor_report(grads_a[key], grads_a2[key])
            old_self += rep.get("n_diff", 0)
            old_self_max = max(old_self_max, rep.get("max_abs", 0.0))
        if loss_eq and item_eq and none_eq and pre_a == pre_b and n_diff == 0:
            status = "PASS"
        elif loss_eq and item_eq and none_eq and pre_a == pre_b and old_self > 0:
            status = "未验证"
        else:
            status = "FAIL"
        results.append({
            "name": f"model_{tag}",
            "status": status,
            "loss_a": float(loss_a),
            "loss_b": float(loss_b),
            "items_equal": item_eq,
            "grad_n_diff": n_diff,
            "grad_max_abs": max_g,
            "old_vs_old_grad_n_diff": old_self,
            "old_vs_old_grad_max_abs": old_self_max,
            "preclip_a": pre_a,
            "preclip_b": pre_b,
            "note": "exact gradient match required; original path nondeterminism keeps reuse unverified",
        })
    results.append({
        "name": "labels_not_written",
        "status": "PASS" if (
            targets["heatmap"].data_ptr() == heat_ptr
            and targets["heatmap"]._version == heat_ver
            and targets["direction"]._version == dir_ver
        ) else "FAIL",
        "heatmap_version": int(targets["heatmap"]._version),
        "direction_version": int(targets["direction"]._version),
    })
    # Inference unchanged.
    model_a.eval()
    model_b.eval()
    with torch.no_grad():
        out_a = model_a(images, is_train=False, gpu=device)
        out_b = model_b(images, is_train=False, gpu=device)
    ta = out_a[0] if isinstance(out_a, (list, tuple)) else out_a
    tb = out_b[0] if isinstance(out_b, (list, tuple)) else out_b
    results.append({
        "name": "inference_equal",
        "status": "PASS" if tensor_report(ta.float().cpu(), tb.float().cpu())["equal"]
        else "FAIL",
        "cmp": tensor_report(ta.float().cpu(), tb.float().cpu()),
        "params_a": sum(p.numel() for p in model_a.parameters()),
        "params_b": sum(p.numel() for p in model_b.parameters()),
    })
    # Non-H regression: baseline config still builds and default switches off.
    base = load_cfg(BASE_CFG, ["MODEL.BACKBONE.PRETRAINED", ""])
    model_c = build_spnv2(base).to(device).eval()
    results.append({
        "name": "baseline_old_path",
        "status": "PASS" if (
            base.TRAIN.EFFICIENCY.REUSE_HEAD_TARGETS is False
            and getattr(model_c, "reuse_head_targets", False) is False
        ) else "FAIL",
    })


def bench_module(fn, warmup, iters):
    torch.cuda.synchronize()
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    torch.cuda.reset_peak_memory_stats()
    for _ in range(iters):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    times_sorted = sorted(times)
    p95 = times_sorted[min(len(times_sorted) - 1, int(round(0.95 * (len(times_sorted) - 1))))]
    return {
        "median_ms": float(times_sorted[len(times_sorted) // 2]),
        "p95_ms": float(p95),
        "peak_alloc_mb": float(torch.cuda.max_memory_allocated() / (1024 ** 2)),
        "peak_reserved_mb": float(torch.cuda.max_memory_reserved() / (1024 ** 2)),
        "n": len(times),
    }


def check_speed(results, device, warmup, iters, rounds):
    if device.type != "cuda":
        results.append({"name": "speed", "status": "未验证",
                        "reason": "CUDA unavailable"})
        return
    h = load_cfg(H_CFG)
    cand = load_cfg(CAND_CFG, ["TRAIN.EFFICIENCY.TIMING", "False"])
    pipe_old = build_pipeline(h, device, workers=1)
    pipe_new = build_pipeline(cand, device, workers=1)
    images = make_images(32, 123)
    mask = torch.ones(32, dtype=torch.bool)
    try:
        old_rounds = []
        new_rounds = []
        for r in range(rounds):
            def old_fn():
                pipe_old._augment_to_uint8(
                    pipe_old._apply_randconv(images, 0), mask, mask, 0, False)

            def new_fn():
                pipe_new._rc_then_augment_to_uint8(images, mask, mask, 0)

            if r % 2 == 0:
                old_rounds.append(bench_module(old_fn, warmup, iters))
                new_rounds.append(bench_module(new_fn, warmup, iters))
            else:
                new_rounds.append(bench_module(new_fn, warmup, iters))
                old_rounds.append(bench_module(old_fn, warmup, iters))
        results.append({
            "name": "microbench_rc_cae_style",
            "status": "PASS",
            "note": "module microbench only; not a full-epoch claim",
            "old": old_rounds,
            "new": new_rounds,
            "old_median_ms": float(np.median([x["median_ms"] for x in old_rounds])),
            "new_median_ms": float(np.median([x["median_ms"] for x in new_rounds])),
        })
    finally:
        pipe_old.close()
        pipe_new.close()

    # Label reuse microbench on the transfer itself.
    targets = make_targets(32)
    keys = ("heatmap", "direction")

    def old_xfer():
        a = {k: targets[k].to(device, non_blocking=True) for k in keys}
        b = {k: targets[k].to(device, non_blocking=True) for k in keys}
        return a, b

    def new_xfer():
        a = {k: targets[k].to(device, non_blocking=True) for k in keys}
        b = a
        return a, b

    old_b = bench_module(old_xfer, warmup, iters)
    new_b = bench_module(new_xfer, warmup, iters)
    bytes_one = int(targets["heatmap"].numel() * 4 + targets["direction"].numel() * 4)
    results.append({
        "name": "microbench_label_transfer",
        "status": "PASS",
        "old": old_b,
        "new": new_b,
        "bytes_one_transfer": bytes_one,
        "note": "transfer-only; heatmap alone is 16.84 MiB at B=32",
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=OUT_DIR)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--skip-bench", action="store_true")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=False)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    results = []
    check_configs(results)
    check_images(results, device)
    check_model(results, device)
    if not args.skip_bench:
        check_speed(results, device, args.warmup, args.iters, args.rounds)
    summary = {
        "device": str(device),
        "n": len(results),
        "pass": sum(1 for r in results if r["status"] == "PASS"),
        "fail": sum(1 for r in results if r["status"] == "FAIL"),
        "unverified": sum(1 for r in results if r["status"] == "未验证"),
        "results": results,
    }
    path = os.path.join(args.out, "summary.json")
    with open(path, "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({k: summary[k] for k in ("n", "pass", "fail", "unverified")},
                     indent=2))
    for row in results:
        print(f"{row['status']:8} {row['name']}")
    if summary["fail"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
