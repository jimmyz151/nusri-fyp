"""Inference cost: parameters, FLOPs and latency.

Reported separately from the accuracy table.  `docs/zznet-knowledge/08_Protocol/research-protocol.md` §6 fixes the
protocol: one 448x448 RGB frame, batch 1, same device / dtype / software stack,
warm-up, then at least 500 timed frames over 3 repeats; report median and P95
latency, peak memory, and the forward-pass counts.  A model that keeps an
internal auxiliary branch at inference must count its cost too, which is why
FLOPs and latency are measured through the real inference forward.

FLOPs use `torch.utils.flop_counter.FlopCounterMode`; the fused-attention ops
that timm dispatches are counted through the same registry, with the CPU and
math fallbacks registered here.  FLOPs are reported as 2 x MAC.  The count is
the forward pass of one frame; it is `None` when the counter cannot see the
model's ops, and the record must then say `missing` rather than guess.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import time

import numpy as np
import torch

_FLOP_REGISTERED = False


def _register_flop_formulas():
    """Teach FlopCounterMode the SDPA ops timm hits on CPU / math fallback."""
    global _FLOP_REGISTERED
    if _FLOP_REGISTERED:
        return
    from torch.utils.flop_counter import (
        flop_registry, register_flop_formula, sdpa_flop_count)
    aten = torch.ops.aten
    for name in ('_scaled_dot_product_flash_attention_for_cpu',
                 '_scaled_dot_product_efficient_attention',
                 '_scaled_dot_product_flash_attention',
                 '_scaled_dot_product_cudnn_attention',
                 '_scaled_dot_product_attention_math'):
        op = getattr(aten, name, None)
        if op is not None and op not in flop_registry:
            register_flop_formula([op])(
                lambda q, k, v, *args, **kwargs: sdpa_flop_count(q, k, v))
    _FLOP_REGISTERED = True


def parameter_counts(model):
    """Total, trainable, inference and per-block parameter counts.

    A head marked `training_only` (geometry middle-layer supervision) is
    training cost: it is counted in `params_training_total` / `params_total`
    but excluded from `params_inference_total` (the deployed backbone + inference
    heads).  For the frozen baseline every total equals 22,725,003.
    """
    base_model = getattr(model, 'module', model)
    parts = {}
    inference_parts = {}
    training_only = 0
    for name in ('backbone', 'neck', 'heads'):
        module = getattr(base_model, name, None)
        if not isinstance(module, torch.nn.Module):
            continue
        if name == 'heads' and isinstance(module, torch.nn.ModuleList):
            heads_total = 0
            heads_inference = 0
            for head in module:
                count = int(sum(p.numel() for p in head.parameters()))
                heads_total += count
                if getattr(head, 'training_only', False):
                    training_only += count
                else:
                    heads_inference += count
            parts[name] = heads_total
            inference_parts[name] = heads_inference
        else:
            count = int(sum(p.numel() for p in module.parameters()))
            parts[name] = count
            inference_parts[name] = count
    total = int(sum(p.numel() for p in base_model.parameters()))
    return {
        'params_total': total,
        'params_training_total': total,
        'params_inference_total': total - training_only,
        'params_training_only': training_only,
        'params_trainable': int(sum(p.numel() for p in base_model.parameters()
                                    if p.requires_grad)),
        'params': parts,
        'params_inference': inference_parts,
    }


def _input_tensor(cfg, device, input_size=None):
    width, height = (input_size or cfg.DATASET.INPUT_SIZE)[:2]
    return torch.randn(1, 3, int(height), int(width),
                       device=device, dtype=torch.float32)


def count_flops(model, cfg, device, input_size=None):
    """Forward FLOPs (2 x MAC) for one frame, or None if unmeasurable."""
    try:
        _register_flop_formulas()
        from torch.utils.flop_counter import FlopCounterMode
    except Exception:  # noqa: BLE001 - old torch without the counter: report missing
        return None

    was_training = model.training
    model.eval()
    x = _input_tensor(cfg, device, input_size)
    try:
        with torch.no_grad(), FlopCounterMode(display=False) as counter:
            model(x, is_train=False, gpu=device)
        flops = int(counter.get_total_flops())
    finally:
        model.train(was_training)
    return flops or None


def _sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def measure_latency(model, cfg, device, warmup=20, iters=500, repeats=3,
                    input_size=None):
    """Per-frame inference latency in ms (median / P95) at batch 1."""
    was_training = model.training
    model.eval()
    x = _input_tensor(cfg, device, input_size)
    samples = []
    peak_mb = None
    use_cuda = device.type == 'cuda'
    try:
        if use_cuda:
            torch.cuda.reset_peak_memory_stats(device)
        with torch.inference_mode():
            for _ in range(max(0, int(warmup))):
                model(x, is_train=False, gpu=device)
            _sync(device)
            for _ in range(max(1, int(repeats))):
                for _ in range(max(1, int(iters))):
                    if use_cuda:
                        start = torch.cuda.Event(enable_timing=True)
                        end = torch.cuda.Event(enable_timing=True)
                        start.record()
                        model(x, is_train=False, gpu=device)
                        end.record()
                        end.synchronize()
                        samples.append(start.elapsed_time(end))
                    else:
                        start = time.perf_counter()
                        model(x, is_train=False, gpu=device)
                        samples.append((time.perf_counter() - start) * 1000.0)
        if use_cuda:
            peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    finally:
        model.train(was_training)

    arr = np.asarray(samples, dtype=np.float64)
    return {
        'latency_ms_median': float(np.median(arr)),
        'latency_ms_p95': float(np.percentile(arr, 95)),
        'latency_ms_mean': float(arr.mean()),
        'latency_frames': int(arr.size),
        'peak_mem_mb': None if peak_mb is None else float(peak_mb),
    }


def measure_cost(model, cfg, device, with_latency=True, input_size=None):
    """Params + FLOPs (+ latency) for the current inference forward."""
    cost = parameter_counts(model)
    width, height = (input_size or cfg.DATASET.INPUT_SIZE)[:2]
    cost.update({
        'input_size': [int(width), int(height)],
        'batch': 1,
        'device': str(device),
    })
    cost['flops'] = count_flops(model, cfg, device,
                                input_size=(width, height))
    if with_latency:
        cost.update(measure_latency(
            model, cfg, device,
            warmup=cfg.TEST.COST_WARMUP,
            iters=cfg.TEST.COST_ITERS,
            repeats=cfg.TEST.COST_REPEATS,
            input_size=(width, height)))
    return cost


__all__ = [
    'parameter_counts',
    'count_flops',
    'measure_latency',
    'measure_cost',
]
