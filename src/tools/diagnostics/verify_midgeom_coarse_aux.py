"""No-training verification for MiDGeom-CoarseAux.

Uses constructed keypoints, tensors and repository configs only.  Never reads
/opt/data/private/SPEED+ images, masks, styles or labels and never starts
training, subset evaluation, HIL inference or official tests.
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

import _init_paths
from config import cfg, update_config
from dataset.ROISPEEDPLUSDataset import energy_matched_coarse_aux
from dataset.target_generators import HeatmapGenerator
from nets import build_spnv2
from nets.build import _RESEARCH_TARGETS
from nets.loss.middle_geometry_loss import LossGeomDirectionMSE
from utils.experiment_paths import category_of, record_dir

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
H_CFG = "configs/active/zznet-S-midgeom-h.yaml"
ARM_CFG = "configs/active/zznet-S-midgeom-coarse-aux.yaml"
BASE_CFG = "configs/active/zznet-S-baseline.yaml"
B_CFG = "configs/active/zznet-S-midgeom-camera.yaml"
D2B_CFG = "configs/active/zznet-S-d2b-surface-exposure.yaml"
BODY_CFG = "configs/active/zznet-S-midgeom-body-rotation.yaml"
EXP_NAME = "zznet-S_baseline_v2.2_midgeom_coarse_aux_261230_seed2025"
OUT_DIR = os.path.join(ROOT, "results", "diagnostics",
                       "midgeom_coarse_aux_verify_261230")
ATOL = 5e-6
RTOL = 1e-6
INPUT_SIZE = (448, 448)
HEATMAP_SIZE = (112, 112)
NUM_KEYPOINTS = 11


def _abs(path):
    return path if os.path.isabs(path) else os.path.join(ROOT, path)


def load_cfg(path, opts=()):
    c = cfg.clone()
    update_config(c, SimpleNamespace(cfg=_abs(path), opts=list(opts)))
    return c


def flatten_cfg(node, prefix=""):
    out = {}
    for key in node.keys():
        value = node[key]
        name = f"{prefix}.{key}" if prefix else key
        if hasattr(value, "keys") and not isinstance(value, dict):
            out.update(flatten_cfg(value, name))
        elif isinstance(value, dict):
            out.update(flatten_cfg(value, name))
        else:
            out[name] = value
    return out


def snapshot_rng():
    state = {
        "py": random.getstate(),
        "np": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def rng_equal(a, b):
    if a["py"] != b["py"]:
        return False
    if a["np"][0] != b["np"][0] or not np.array_equal(a["np"][1], b["np"][1]):
        return False
    if a["np"][2:] != b["np"][2:]:
        return False
    if not torch.equal(a["torch"], b["torch"]):
        return False
    if "cuda" in a:
        if len(a["cuda"]) != len(b.get("cuda", [])):
            return False
        for left, right in zip(a["cuda"], b["cuda"]):
            if not torch.equal(left, right):
                return False
    return True


def make_generators():
    common = dict(
        output_res=list(HEATMAP_SIZE),
        num_keypts=NUM_KEYPOINTS,
        udp=True,
        input_size=list(INPUT_SIZE),
        reflect_roi=False,
    )
    return HeatmapGenerator(sigma=2, **common), HeatmapGenerator(sigma=4, **common)


def heatmap_xy_to_norm(cx, cy):
    px = cx * (INPUT_SIZE[0] - 1) / (HEATMAP_SIZE[0] - 1)
    py = cy * (INPUT_SIZE[1] - 1) / (HEATMAP_SIZE[1] - 1)
    return px / (INPUT_SIZE[0] - 1), py / (INPUT_SIZE[1] - 1)


def pack_keypoints(points):
    arr = np.zeros((NUM_KEYPOINTS, 2), dtype=np.float32)
    for i, pt in enumerate(points):
        arr[i] = pt
    for i in range(len(points), NUM_KEYPOINTS):
        arr[i] = (0.50 + 0.03 * i, 0.40 + 0.02 * i)
    return arr


def energy(maps):
    return np.sum(maps * maps, axis=(-2, -1), dtype=np.float32)


def independent_geom_losses(pred, heatmap, direction):
    loss_fn = LossGeomDirectionMSE(num_keypoints=NUM_KEYPOINTS)
    loss = loss_fn(pred, heatmap, direction)
    return {
        "loss": float(loss.detach().cpu()),
        "geom_pos": float(loss_fn.last_components["geom_pos"].cpu()),
        "geom_ori": float(loss_fn.last_components["geom_ori"].cpu()),
    }


def max_abs(a, b):
    return float((a.float() - b.float()).abs().max().item()) if a.numel() else 0.0


def grads_of(module):
    out = []
    for param in module.parameters():
        if param.grad is None:
            out.append(None)
        else:
            out.append(param.grad.detach().float().cpu().clone())
    return out


def compare_grad_lists(left, right):
    max_diff = 0.0
    n_mismatch = 0
    finite = True
    nonzero = False
    if len(left) != len(right):
        return {"equal": False, "reason": "length", "max_abs": None}
    for a, b in zip(left, right):
        if a is None or b is None:
            n_mismatch += 1
            finite = False
            continue
        if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
            finite = False
        diff = float((a - b).abs().max().item()) if a.numel() else 0.0
        max_diff = max(max_diff, diff)
        if diff > 0:
            n_mismatch += 1
        if float(a.abs().max().item()) > 0:
            nonzero = True
    return {
        "equal": n_mismatch == 0 and finite,
        "n_mismatch": n_mismatch,
        "max_abs": max_diff,
        "finite": finite,
        "nonzero": nonzero,
    }


def projection_grad_report(model):
    reports = []
    head = model.heads[1]
    for i, proj in enumerate(head.depth_projections):
        finite = True
        nonzero = False
        max_abs_g = 0.0
        missing = 0
        for param in proj.parameters():
            if param.grad is None:
                missing += 1
                finite = False
                continue
            g = param.grad.detach().float()
            if not torch.isfinite(g).all():
                finite = False
            peak = float(g.abs().max().item()) if g.numel() else 0.0
            max_abs_g = max(max_abs_g, peak)
            if peak > 0:
                nonzero = True
        reports.append({
            "index": i,
            "finite": finite,
            "nonzero": nonzero,
            "missing": missing,
            "max_abs": max_abs_g,
        })
    return reports


def capture_decode(head, store, key):
    original = head.decode

    def wrapped(features):
        out = original(features)
        store[key] = out.detach().float().cpu().clone()
        return out

    head.decode = wrapped
    return original


def run_label_checks(record):
    gen2, gen4 = make_generators()
    cases = {
        "integer_pixel": pack_keypoints([heatmap_xy_to_norm(40, 50)]),
        "subpixel": pack_keypoints([heatmap_xy_to_norm(40.35, 50.70)]),
        "boundary_0": pack_keypoints([(0.0, 0.0)]),
        "boundary_1": pack_keypoints([(1.0, 1.0)]),
        "tail_outside": pack_keypoints([(-0.02, 0.50)]),
        "far_neg": pack_keypoints([(-0.09, 0.65)]),
        "far_pos": pack_keypoints([(1.09, 0.72)]),
    }
    details = {}
    ok = True
    rng_before = snapshot_rng()
    for name, keypoints in cases.items():
        g2 = gen2(keypoints)
        g4 = gen4(keypoints)
        aux = energy_matched_coarse_aux(g2, g4)
        e2 = energy(g2)
        e4 = energy(g4)
        ea = energy(aux)
        case = {
            "g2_energy": e2.tolist(),
            "g4_energy": e4.tolist(),
            "aux_energy": ea.tolist(),
            "g2_zero": bool(np.all(g2[0] == 0)),
            "g4_has_tail": bool(np.any(g4[0] != 0)),
            "aux_zero": bool(np.all(aux[0] == 0)),
            "aux_peak": float(aux[0].max()) if aux[0].size else 0.0,
            "g4_peak": float(g4[0].max()) if g4[0].size else 0.0,
        }
        energy_ok = True
        zero_ok = True
        for k in range(NUM_KEYPOINTS):
            if e2[k] > 0:
                if not np.allclose(ea[k], e2[k], atol=ATOL, rtol=RTOL):
                    energy_ok = False
            else:
                if not (np.all(aux[k] == 0) and ea[k] == 0):
                    zero_ok = False
        case["energy_ok"] = energy_ok
        case["zero_ok"] = zero_ok
        if name in ("far_neg", "far_pos"):
            case_ok = (case["g2_zero"] and case["g4_has_tail"]
                       and case["aux_zero"] and energy_ok and zero_ok)
        else:
            case_ok = energy_ok and zero_ok
        case["pass"] = bool(case_ok)
        details[name] = case
        ok = ok and case["pass"]
    rng_after = snapshot_rng()
    details["rng_unchanged"] = rng_equal(rng_before, rng_after)
    ok = ok and details["rng_unchanged"]

    # Same-shape prediction shifted on the heatmap grid: wide vs narrow SSE.
    center = pack_keypoints([heatmap_xy_to_norm(56, 56)])
    g2 = gen2(center)
    g4 = gen4(center)
    aux = energy_matched_coarse_aux(g2, g4)
    shift_ratios = {}
    for delta in (1, 4, 8):
        pred2 = np.zeros_like(g2)
        pred2[:, :, delta:] = g2[:, :, :-delta]
        pred4 = np.zeros_like(aux)
        pred4[:, :, delta:] = aux[:, :, :-delta]
        sse2 = float(np.sum((pred2 - g2) ** 2))
        sse4 = float(np.sum((pred4 - aux) ** 2))
        shift_ratios[str(delta)] = {
            "sse_narrow": sse2,
            "sse_wide": sse4,
            "ratio": (sse4 / sse2) if sse2 > 0 else None,
        }
    details["shift_sse_ratios"] = shift_ratios
    extra_bytes = 32 * NUM_KEYPOINTS * HEATMAP_SIZE[0] * HEATMAP_SIZE[1] * 4
    details["extra_label_bytes_batch32"] = extra_bytes
    details["extra_label_mib_batch32"] = extra_bytes / (1024.0 ** 2)
    t0 = time.perf_counter()
    for _ in range(32):
        g2 = gen2(center)
        g4 = gen4(center)
        energy_matched_coarse_aux(g2, g4)
    details["constructed_label_ms_batch32"] = (time.perf_counter() - t0) * 1000.0
    record("label_geometry_and_energy", ok, details)
    return gen2, gen4, cases


def run_config_checks(record):
    h = load_cfg(H_CFG)
    arm = load_cfg(ARM_CFG)
    base = load_cfg(BASE_CFG)
    b = load_cfg(B_CFG)
    d2b = load_cfg(D2B_CFG)
    fh, fa = flatten_cfg(h), flatten_cfg(arm)
    diff = sorted(k for k in set(fh) | set(fa) if fh.get(k) != fa.get(k))
    allowed = {"EXP_NAME", "MIDDLE_SUPERVISION.COARSE_AUX"}
    record(
        "merged_config_diff_only_exp_and_switch",
        set(diff) <= allowed and "MIDDLE_SUPERVISION.COARSE_AUX" in diff,
        {"diff_fields": diff, "allowed": sorted(allowed)},
    )
    record(
        "arm_recipe_matches_h_constraints",
        (arm.MODE == "research"
         and arm.MIDDLE_SUPERVISION.ENABLE
         and str(arm.MIDDLE_SUPERVISION.MODE) == "multi_layer_projection"
         and list(arm.MIDDLE_SUPERVISION.BLOCK_INDICES) == list(range(12))
         and str(arm.MIDDLE_SUPERVISION.DIRECTION_FRAME) == "camera"
         and str(arm.MIDDLE_SUPERVISION.DIRECTION_LOSS) == "gaussian_target"
         and list(arm.MODEL.HEAD.NAMES) == ["heatmap", "geom_dir"]
         and list(arm.MODEL.HEAD.LOSS_HEADS) == ["heatmap", "geom_dir"]
         and [float(v) for v in arm.MODEL.HEAD.LOSS_FACTORS] == [1.0, 0.1]
         and float(arm.DATASET.SIGMA) == 2.0
         and bool(arm.DATASET.UDP)
         and (not arm.DATASET.ROI.REFLECT_KEYPOINTS)
         and (not arm.MIDDLE_SUPERVISION.BODY_ROTATION)
         and bool(arm.MIDDLE_SUPERVISION.COARSE_AUX)
         and (not arm.TRAIN.EFFICIENCY.TIMING)
         and (not arm.TRAIN.EFFICIENCY.LIMIT_WORKER_THREADS)
         and (not arm.TRAIN.EFFICIENCY.RC_KEEP_GPU)
         and (not arm.TRAIN.EFFICIENCY.REUSE_HEAD_TARGETS)
         and arm.AUTO_RESUME is False
         and int(arm.TRAIN.WORKERS) == 8
         and int(arm.TRAIN.AUGMENT_WORKERS) == 8
         and int(arm.SEED) == 2025),
        {
            "EXP_NAME": arm.EXP_NAME,
            "COARSE_AUX": bool(arm.MIDDLE_SUPERVISION.COARSE_AUX),
            "BODY_ROTATION": bool(arm.MIDDLE_SUPERVISION.BODY_ROTATION),
        },
    )
    record(
        "h_default_coarse_aux_off",
        (not bool(h.MIDDLE_SUPERVISION.COARSE_AUX)
         and not bool(base.MIDDLE_SUPERVISION.COARSE_AUX)
         and not bool(b.MIDDLE_SUPERVISION.COARSE_AUX)
         and not bool(d2b.MIDDLE_SUPERVISION.COARSE_AUX)),
        None,
    )
    record(
        "research_targets_exclude_geom_heatmap",
        "geom_heatmap" not in _RESEARCH_TARGETS,
        {"research_targets": list(_RESEARCH_TARGETS)},
    )
    rejected = {}
    illegal = (
        ("baseline_coarse", BASE_CFG, ["MIDDLE_SUPERVISION.COARSE_AUX", "True"]),
        ("h_sigma4", H_CFG, ["MIDDLE_SUPERVISION.COARSE_AUX", "True",
                             "DATASET.SIGMA", "4"]),
        ("h_reuse", H_CFG, ["MIDDLE_SUPERVISION.COARSE_AUX", "True",
                            "TRAIN.EFFICIENCY.REUSE_HEAD_TARGETS", "True"]),
        ("dual_open", ARM_CFG, ["MIDDLE_SUPERVISION.BODY_ROTATION", "True"]),
        ("enable_off", ARM_CFG, ["MIDDLE_SUPERVISION.ENABLE", "False"]),
    )
    all_rejected = True
    for label, path, opts in illegal:
        try:
            load_cfg(path, opts)
            rejected[label] = False
            all_rejected = False
        except (ValueError, AssertionError, KeyError):
            rejected[label] = True
    if os.path.isfile(_abs(BODY_CFG)):
        try:
            body = load_cfg(BODY_CFG)
            rejected["body_yaml_loads"] = True
            rejected["body_coarse_default_off"] = (
                not bool(body.MIDDLE_SUPERVISION.COARSE_AUX))
        except Exception as exc:  # noqa: BLE001
            rejected["body_yaml_loads"] = False
            rejected["body_error"] = str(exc)
            all_rejected = False
    record("illegal_configs_rejected", all_rejected, rejected)

    cat = category_of(EXP_NAME)
    rec = record_dir(ROOT, EXP_NAME)
    ckpt = os.path.join(ROOT, "checkpoints", EXP_NAME)
    record(
        "exp_name_unoccupied",
        (cat == "baseline_s"
         and not os.path.exists(rec)
         and not os.path.exists(ckpt)
         and arm.EXP_NAME == EXP_NAME),
        {"category": cat, "record_dir": rec, "ckpt": ckpt,
         "record_exists": os.path.exists(rec),
         "ckpt_exists": os.path.exists(ckpt)},
    )
    return h, arm, base, b, d2b


def _device_name(use_cuda):
    return "cuda" if use_cuda else "cpu"


def run_model_checks(record, h_cfg, arm_cfg, base_cfg, b_cfg, d2b_cfg,
                     gen2, gen4, use_cuda):
    device = torch.device("cuda" if use_cuda else "cpu")
    tag = _device_name(use_cuda)
    torch.manual_seed(2025)
    np.random.seed(2025)
    random.seed(2025)

    h_model = build_spnv2(h_cfg)
    arm_model = build_spnv2(arm_cfg)
    arm_model.load_state_dict(h_model.state_dict(), strict=True)
    h_model.to(device)
    arm_model.to(device)

    keypoints = pack_keypoints([
        heatmap_xy_to_norm(30.2, 40.8),
        heatmap_xy_to_norm(70.0, 20.5),
        (0.0, 1.0),
        (-0.02, 0.55),
    ])
    g2 = gen2(keypoints)
    g4 = gen4(keypoints)
    aux = energy_matched_coarse_aux(g2, g4)
    direction = np.zeros((NUM_KEYPOINTS, 3), dtype=np.float32)
    direction[:, 2] = 1.0
    direction[0] = np.array([0.3, -0.4, 0.8660254], dtype=np.float32)
    direction[1] = np.array([-0.2, 0.5, 0.842614], dtype=np.float32)

    images = torch.randn(2, 3, 448, 448)
    heatmap = torch.from_numpy(np.stack([g2, g2], axis=0))
    geom = torch.from_numpy(np.stack([aux, aux], axis=0))
    direc = torch.from_numpy(np.stack([direction, direction], axis=0))
    targets_h = {"heatmap": heatmap, "direction": direc}
    targets_arm = {
        "heatmap": heatmap,
        "geom_heatmap": geom,
        "direction": direc,
    }

    def train_once(model, targets, amp):
        model.train()
        model.zero_grad(set_to_none=True)
        captured = {}
        hooks = []

        def make_hook(name):
            def _hook(module, args, kwargs):
                captured[name] = {
                    k: kwargs[k].detach().float().cpu().clone()
                    for k in ("heatmap", "direction") if k in kwargs
                }
            return _hook

        hooks.append(model.heads[0].register_forward_pre_hook(
            make_hook("heatmap"), with_kwargs=True))
        hooks.append(model.heads[1].register_forward_pre_hook(
            make_hook("geom_dir"), with_kwargs=True))
        store = {}
        orig0 = capture_decode(model.heads[0], store, "main_heatmap")
        orig1 = capture_decode(model.heads[1], store, "aux_pred")
        try:
            with autocast("cuda", enabled=amp, dtype=torch.bfloat16):
                loss, items = model(
                    images, is_train=True, gpu=device, **targets)
            loss.float().backward()
        finally:
            model.heads[0].decode = orig0
            model.heads[1].decode = orig1
            for hook in hooks:
                hook.remove()
        return loss.detach().float().cpu(), items, captured, store

    amp = bool(use_cuda)
    loss_h, items_h, cap_h, store_h = train_once(h_model, targets_h, amp)
    h_head_grads = grads_of(h_model.heads[0])
    jitter = None
    if use_cuda:
        _, items_h2, _, store_h2 = train_once(h_model, targets_h, amp)
        jitter = {
            "main_heatmap_max_abs": max_abs(
                store_h["main_heatmap"], store_h2["main_heatmap"]),
            "hmap_abs": abs(float(items_h["hmap"].cpu())
                            - float(items_h2["hmap"].cpu())),
            "geom_pos_abs": abs(float(items_h["geom_pos"].cpu())
                                - float(items_h2["geom_pos"].cpu())),
            "head_grad": compare_grad_lists(
                h_head_grads, grads_of(h_model.heads[0])),
        }
        # Recompute the H reference grads after the jitter probe.
        loss_h, items_h, cap_h, store_h = train_once(h_model, targets_h, amp)
        h_head_grads = grads_of(h_model.heads[0])
    loss_a, items_a, cap_a, store_a = train_once(arm_model, targets_arm, amp)

    main_equal = torch.equal(store_h["main_heatmap"], store_a["main_heatmap"])
    main_loss_h = float(items_h["hmap"].cpu())
    main_loss_a = float(items_a["hmap"].cpu())
    head_grads = compare_grad_lists(
        h_head_grads, grads_of(arm_model.heads[0]))
    backbone_diff = compare_grad_lists(
        grads_of(h_model.backbone), grads_of(arm_model.backbone))
    proj = projection_grad_report(arm_model)
    proj_ok = all(p["finite"] and p["nonzero"] for p in proj)

    hook_ok = (
        "heatmap" in cap_h and "heatmap" in cap_a
        and "geom_dir" in cap_h and "geom_dir" in cap_a
        and torch.allclose(cap_h["heatmap"]["heatmap"], heatmap, atol=0, rtol=0)
        and torch.allclose(cap_a["heatmap"]["heatmap"], heatmap, atol=0, rtol=0)
        and torch.allclose(cap_h["geom_dir"]["heatmap"], heatmap, atol=0, rtol=0)
        and torch.allclose(cap_a["geom_dir"]["heatmap"], geom, atol=0, rtol=0)
        and (not torch.allclose(cap_a["heatmap"]["heatmap"], geom))
    )

    pred = store_a["aux_pred"].float()
    recomputed = independent_geom_losses(pred, geom, direc)
    logged_pos = float(items_a["geom_pos"].cpu())
    logged_ori = float(items_a["geom_ori"].cpu())
    loss_match = (
        abs(recomputed["geom_pos"] - logged_pos) <= 1e-4
        and abs(recomputed["geom_ori"] - logged_ori) <= 1e-4
    )

    # Restore H by feeding G2 as the auxiliary map.
    targets_restore = {
        "heatmap": heatmap,
        "geom_heatmap": heatmap.clone(),
        "direction": direc,
    }
    _, items_restore, cap_restore, _ = train_once(
        arm_model, targets_restore, amp)
    restore_ok = (
        abs(float(items_restore["geom_pos"].cpu())
            - float(items_h["geom_pos"].cpu())) <= (5e-3 if amp else 1e-5)
        and abs(float(items_restore["geom_ori"].cpu())
                - float(items_h["geom_ori"].cpu())) <= (5e-3 if amp else 1e-5)
        and torch.allclose(cap_restore["geom_dir"]["heatmap"], heatmap)
    )
    wide_changed = (
        abs(float(items_a["geom_pos"].cpu())
            - float(items_h["geom_pos"].cpu())) > 0
        or abs(float(items_a["geom_ori"].cpu())
               - float(items_h["geom_ori"].cpu())) > 0
    )

    missing_raised = False
    try:
        arm_model.train()
        arm_model(images, is_train=True, gpu=device, **targets_h)
    except KeyError:
        missing_raised = True

    # H with the new key off still accepts the old target set.
    h_old_ok = True
    try:
        h_model.train()
        h_model(images, is_train=True, gpu=device, **targets_h)
    except Exception:
        h_old_ok = False

    record(
        f"{tag}_train_mapping_and_main_path",
        bool(main_equal and abs(main_loss_h - main_loss_a) <= (5e-3 if amp else 1e-6)
             and head_grads["finite"]
             and (head_grads["max_abs"] <= (5e-3 if amp else 1e-5))
             and proj_ok and hook_ok and loss_match
             and restore_ok and wide_changed and missing_raised and h_old_ok),
        {
            "main_heatmap_equal": bool(main_equal),
            "main_heatmap_max_abs": max_abs(
                store_h["main_heatmap"], store_a["main_heatmap"]),
            "main_loss_h": main_loss_h,
            "main_loss_arm": main_loss_a,
            "head_grad": head_grads,
            "projections": proj,
            "hook_ok": hook_ok,
            "recomputed": recomputed,
            "logged_pos": logged_pos,
            "logged_ori": logged_ori,
            "restore_ok": restore_ok,
            "wide_changed": wide_changed,
            "missing_geom_heatmap_raises": missing_raised,
            "h_old_path_ok": h_old_ok,
            "h_vs_h_jitter": jitter,
            "backbone_grad_diff": backbone_diff,
            "total_loss_h": float(loss_h),
            "total_loss_arm": float(loss_a),
        },
    )

    # Strict reload + eval: no new labels, aux head skipped, strip keeps maps.
    state = copy.deepcopy(arm_model.state_dict())
    reloaded = build_spnv2(arm_cfg)
    reloaded.load_state_dict(state, strict=True)
    reloaded.to(device)
    reloaded.eval()
    aux_called = {"n": 0}

    def _count_aux(module, args, kwargs):
        aux_called["n"] += 1

    handle = reloaded.heads[1].register_forward_pre_hook(
        _count_aux, with_kwargs=True)
    with torch.no_grad():
        out_full = reloaded(images[:1], is_train=False, gpu=device)
    handle.remove()
    heat_full = out_full[0].detach().float().cpu()
    reloaded.strip_training_only_heads()
    reloaded.eval()
    with torch.no_grad():
        out_strip = reloaded(images[:1], is_train=False, gpu=device)
    heat_strip = out_strip[0].detach().float().cpu()
    record(
        f"{tag}_eval_reload_strip",
        (aux_called["n"] == 0
         and heat_full.shape[1] == 11
         and torch.equal(heat_full, heat_strip)
         and len(out_full) == 1),
        {
            "aux_calls": aux_called["n"],
            "n_heatmaps": int(heat_full.shape[1]),
            "strip_equal": bool(torch.equal(heat_full, heat_strip)),
            "strip_max_abs": max_abs(heat_full, heat_strip),
        },
    )

    # Default-path smoke: frozen baseline, D2-B, B, H.
    defaults = {}
    default_ok = True
    for name, conf in (
            ("baseline", base_cfg),
            ("d2b", d2b_cfg),
            ("midgeom_b", b_cfg),
            ("midgeom_h", h_cfg)):
        model = build_spnv2(conf)
        model.to(device)
        model.eval()
        with torch.no_grad():
            out = model(images[:1], is_train=False, gpu=device)
        tensor = out[0] if isinstance(out, (list, tuple)) else out
        finite = bool(torch.isfinite(tensor).all())
        defaults[name] = {
            "shape": list(tensor.shape),
            "finite": finite,
            "coarse_aux": bool(getattr(model, "coarse_aux", False)),
        }
        default_ok = default_ok and finite and tensor.shape[1] == 11
        if name == "midgeom_h":
            model.train()
            loss, _ = model(images[:1], is_train=True, gpu=device,
                            heatmap=heatmap[:1], direction=direc[:1])
            defaults[name]["train_old_path"] = bool(torch.isfinite(loss))
            default_ok = default_ok and defaults[name]["train_old_path"]
        del model
    record(f"{tag}_default_paths", default_ok, defaults)

    del h_model, arm_model, reloaded
    if use_cuda:
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-cuda", action="store_true")
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    results = {"checks": {}, "ok": True}

    def record(name, passed, detail=None):
        results["checks"][name] = {"pass": bool(passed), "detail": detail}
        results["ok"] = results["ok"] and bool(passed)
        print(f"[{'PASS' if passed else 'FAIL'}] {name}")

    # Import check is implied by the imports above.
    record("imports", True, {"modules": ["config", "nets", "dataset"]})
    gen2, gen4, _ = run_label_checks(record)
    h_cfg, arm_cfg, base_cfg, b_cfg, d2b_cfg = run_config_checks(record)

    run_model_checks(record, h_cfg, arm_cfg, base_cfg, b_cfg, d2b_cfg,
                     gen2, gen4, use_cuda=False)
    cuda_ok = torch.cuda.is_available() and not args.skip_cuda
    results["cuda_available"] = bool(torch.cuda.is_available())
    if cuda_ok:
        run_model_checks(record, h_cfg, arm_cfg, base_cfg, b_cfg, d2b_cfg,
                         gen2, gen4, use_cuda=True)
    else:
        results["cuda_bf16"] = "skipped"
        print("[SKIP] cuda_bf16")

    out_path = os.path.join(OUT_DIR, "summary.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"wrote {out_path}")
    print("ALL_PASS" if results["ok"] else "SOME_FAILED")
    return 0 if results["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
