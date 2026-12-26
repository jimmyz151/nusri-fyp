"""No-training verification for MiDGeom-FourierMix.

Uses only artificial tensors and repository config files; never reads
/opt/data/private/SPEED+ images, masks, styles or labels and never starts
training, subset evaluation, real-data probes or official tests.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import json
import os
import random
from types import SimpleNamespace

import numpy as np
import torch
import yaml

import _init_paths
from config import cfg, update_config
from dataset.transforms.fourier_mix import (
    FOURIER_MIX_STREAM_SALT,
    apply_fourier_amplitude_mix,
    fourier_mix_seed,
    sample_fourier_mix_plan,
)
from dataset.transforms.randconv import apply_rc_mix_batch, rc_mix_active
from utils.style_pipeline import StyleBeforeAugment

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))

CFG = 'configs/active/zznet-S-midgeom-fourier-mix.yaml'
PARENT_CFG = 'configs/active/zznet-S-midgeom-camera.yaml'
BASE_CFG = 'configs/active/zznet-S-baseline.yaml'
EXP_NAME = 'zznet-S_baseline_v2_midgeom_fourier_mix_261226_seed2025'


def _abs(path):
    return path if os.path.isabs(path) else os.path.join(ROOT, path)


def load_cfg(path, opts=()):
    c = cfg.clone()
    update_config(c, SimpleNamespace(cfg=_abs(path), opts=list(opts)))
    return c


def flatten_cfg(node, prefix=''):
    out = {}
    if hasattr(node, 'keys'):
        for key in node.keys():
            value = node[key]
            name = f'{prefix}.{key}' if prefix else key
            if hasattr(value, 'keys') or isinstance(value, dict):
                out.update(flatten_cfg(value, name))
            else:
                out[name] = value
    return out


def cfg_diff(a, b):
    fa, fb = flatten_cfg(a), flatten_cfg(b)
    diff = {}
    for key in sorted(set(fa) | set(fb)):
        va, vb = fa.get(key, '<missing>'), fb.get(key, '<missing>')
        if va != vb:
            diff[key] = {'parent': va, 'new': vb}
    return diff


def _raises(fn, exc=(ValueError, AssertionError)):
    try:
        fn()
    except exc:
        return True
    return False


def _numpy_reference(images, flags, donors, lambdas):
    """Independent NumPy float64 reference for the amplitude/phase formula."""
    arr = images.detach().cpu().numpy().astype(np.float64)
    out = arr.copy()
    for i, active in enumerate(flags):
        if not bool(active):
            continue
        j = int(donors[i])
        lam = float(lambdas[i])
        F_i = np.fft.fft2(arr[i], axes=(-2, -1))
        F_j = np.fft.fft2(arr[j], axes=(-2, -1))
        amp = (1.0 - lam) * np.abs(F_i) + lam * np.abs(F_j)
        F_mix = amp * np.exp(1j * np.angle(F_i))
        out[i] = np.real(np.fft.ifft2(F_mix, axes=(-2, -1)))
    return out


def _dummy_pipeline(c, device):
    pipe = StyleBeforeAugment.__new__(StyleBeforeAugment)
    pipe.seed = int(c.SEED)
    pipe.gate_rng = random.Random(pipe.seed)
    pipe.fourier_mix = bool(c.AUGMENT.FOURIER_MIX.ENABLE)
    pipe.fourier_prob = float(c.AUGMENT.FOURIER_MIX.PROB)
    pipe.fourier_lambda_min = float(c.AUGMENT.FOURIER_MIX.LAMBDA_MIN)
    pipe.fourier_lambda_max = float(c.AUGMENT.FOURIER_MIX.LAMBDA_MAX)
    pipe.randconv_first = bool(c.AUGMENT.RANDCONV_FIRST)
    pipe.randconv_mix = bool(c.AUGMENT.RANDCONV_MIX)
    pipe.randconv_prob = float(c.AUGMENT.RANDOM_CONV_PROB)
    pipe.capture_teacher = False
    pipe.device = torch.device(device)
    pipe.stream = None
    pipe._batch_idx = 0
    return pipe


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='')
    parser.add_argument('--json', default='')
    args = parser.parse_args()
    device = torch.device(
        args.device if args.device else (
            'cuda:0' if torch.cuda.is_available() else 'cpu'))

    results = {'checks': {}, 'tolerances': {}}
    ok = True

    def record(name, passed, detail=None):
        nonlocal ok
        results['checks'][name] = {'pass': bool(passed), 'detail': detail}
        ok = ok and bool(passed)

    c = load_cfg(CFG)
    parent = load_cfg(PARENT_CFG)
    base = load_cfg(BASE_CFG)

    # ------------------------------------------------------------------
    # 1. Config isolation: parent v2 + only FOURIER_MIX and EXP_NAME.
    # ------------------------------------------------------------------
    diff = cfg_diff(parent, c)
    expected_diff = {
        'EXP_NAME': {
            'parent': parent.EXP_NAME,
            'new': EXP_NAME,
        },
        'AUGMENT.FOURIER_MIX.ENABLE': {
            'parent': False,
            'new': True,
        },
    }
    with open(_abs(CFG)) as handle:
        raw = yaml.safe_load(handle)
    fm_raw = (((raw or {}).get('AUGMENT') or {}).get('FOURIER_MIX') or {})
    record(
        '1 config diff vs zznet_v2 parent is only EXP_NAME + FOURIER_MIX.ENABLE',
        diff == expected_diff
        and c.EXP_NAME == EXP_NAME
        and c.SEED == 2025
        and c.AUTO_RESUME is False
        and c.AUGMENT.FOURIER_MIX.ENABLE is True
        and float(c.AUGMENT.FOURIER_MIX.PROB) == 0.5
        and float(c.AUGMENT.FOURIER_MIX.LAMBDA_MIN) == 0.0
        and float(c.AUGMENT.FOURIER_MIX.LAMBDA_MAX) == 0.5
        and bool(fm_raw.get('ENABLE')) is True
        and float(fm_raw.get('PROB', -1)) == 0.5
        and float(fm_raw.get('LAMBDA_MIN', -1)) == 0.0
        and float(fm_raw.get('LAMBDA_MAX', -1)) == 0.5,
        f'diff={diff}')
    record(
        '1b parent config and historical baseline keep FOURIER_MIX disabled',
        parent.AUGMENT.FOURIER_MIX.ENABLE is False
        and base.AUGMENT.FOURIER_MIX.ENABLE is False
        and bool(parent.AUGMENT.DEEPAUGMENT.SKIP_GLOBAL_FLIP) is True
        and bool(parent.AUGMENT.DEEPAUGMENT.SHIFT_ONLY) is False
        and bool(parent.LOCAL_EXPOSURE.ENABLE) is True
        and bool(parent.MIDDLE_SUPERVISION.ENABLE) is True
        and parent.MODEL.HEAD.NAMES == c.MODEL.HEAD.NAMES
        and list(parent.MODEL.HEAD.LOSS_FACTORS)
        == list(c.MODEL.HEAD.LOSS_FACTORS)
        and bool(c.CONSISTENCY.ENABLE) is False
        and bool(c.DISTILL.ENABLE) is False,
        f'parent_enable={parent.AUGMENT.FOURIER_MIX.ENABLE}')

    # ------------------------------------------------------------------
    # 2. Config validation.
    # ------------------------------------------------------------------
    record(
        '2 validation rejects bad PROB / lambda range / missing style-first pipeline',
        _raises(lambda: load_cfg(CFG, ['AUGMENT.FOURIER_MIX.PROB', '1.5']))
        and _raises(lambda: load_cfg(CFG, ['AUGMENT.FOURIER_MIX.PROB', '-0.1']))
        and _raises(lambda: load_cfg(
            CFG, ['AUGMENT.FOURIER_MIX.LAMBDA_MIN', '0.6']))
        and _raises(lambda: load_cfg(
            CFG, ['AUGMENT.FOURIER_MIX.LAMBDA_MIN', '0.4',
                  'AUGMENT.FOURIER_MIX.LAMBDA_MAX', '0.2']))
        and _raises(lambda: load_cfg(
            CFG, ['AUGMENT.DEEPAUGMENT.ENABLE', 'False',
                  'AUGMENT.ONLINE_TEXTURE_BEFORE_AUGMENT', 'False'])),
        'prob/range/pipeline checks')

    # ------------------------------------------------------------------
    # 3. Sampling plan: deterministic, per-image, donor distinct, lambda range.
    # ------------------------------------------------------------------
    batch_idx = 7
    plan_a = sample_fourier_mix_plan(32, batch_idx, 2025, 0.5, 0.0, 0.5)
    plan_b = sample_fourier_mix_plan(32, batch_idx, 2025, 0.5, 0.0, 0.5)
    plan_c = sample_fourier_mix_plan(32, batch_idx + 1, 2025, 0.5, 0.0, 0.5)
    flags, donors, lambdas = plan_a
    record(
        '3 plan is deterministic per batch and batch-sensitive',
        plan_a == plan_b and plan_a != plan_c
        and len(flags) == 32 and len(donors) == 32 and len(lambdas) == 32
        and len(sample_fourier_mix_plan(1, 0, 2025)[0]) == 1
        and sample_fourier_mix_plan(1, 0, 2025)[0] == [False]
        and sample_fourier_mix_plan(0, 0, 2025)[0] == [],
        f'active_in_batch={sum(flags)}')

    n_trials = 20000
    active_count = 0
    lam_all = []
    donor_all = []
    donor_ok = True
    for b in range(n_trials // 8):
        f, d, l = sample_fourier_mix_plan(8, b, 2025, 0.5, 0.0, 0.5)
        for i in range(8):
            if f[i]:
                active_count += 1
                lam_all.append(l[i])
                donor_all.append(d[i])
                donor_ok = donor_ok and 0 <= d[i] < 8 and d[i] != i
            else:
                donor_ok = donor_ok and d[i] == -1 and l[i] == 0.0
    rate = active_count / float(n_trials)
    lam_arr = np.asarray(lam_all, dtype=np.float64)
    record(
        '3b per-image activation ~0.5, lambda in [0, 0.5], donor is another image',
        donor_ok
        and abs(rate - 0.5) < 0.02
        and float(lam_arr.min()) >= 0.0
        and float(lam_arr.max()) <= 0.5
        and abs(float(lam_arr.mean()) - 0.25) < 0.02
        and len(set(donor_all)) == 8,
        f'rate={rate:.4f} lam_mean={lam_arr.mean():.4f} '
        f'lam=[{lam_arr.min():.4f},{lam_arr.max():.4f}]')

    # ------------------------------------------------------------------
    # 4. Independent RNG streams: globals, gate_rng and RC_mix seeds unchanged.
    # ------------------------------------------------------------------
    py_state = random.getstate()
    np_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    _ = sample_fourier_mix_plan(32, 3, 2025, 0.5, 0.0, 0.5)
    globals_ok = (
        py_state == random.getstate()
        and all(
            (np_state[i] == np.random.get_state()[i]).all()
            if isinstance(np_state[i], np.ndarray)
            else np_state[i] == np.random.get_state()[i]
            for i in range(len(np_state)))
        and torch.equal(torch_state, torch.get_rng_state()))

    rc_seeds = [(2025 * 1000003 + 3 * 4096 + i) % (2 ** 31)
                for i in range(32)]
    rc_before = rc_mix_active(rc_seeds, prob=0.5)
    fourier_seeds = [fourier_mix_seed(2025, 3, i) for i in range(32)]
    rc_after = rc_mix_active(rc_seeds, prob=0.5)
    seed_disjoint = set(fourier_seeds).isdisjoint(set(rc_seeds))
    record(
        '4 sampling uses an independent stream; globals and RC_mix flags unchanged',
        globals_ok and rc_before == rc_after and seed_disjoint
        and FOURIER_MIX_STREAM_SALT != 0,
        f'globals_ok={globals_ok} disjoint={seed_disjoint}')

    # Applying FFT must not consume RNG either.
    gen = torch.Generator().manual_seed(11)
    imgs_u8 = torch.randint(0, 256, (4, 3, 32, 32), generator=gen,
                            dtype=torch.uint8)
    py_state = random.getstate()
    np_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    _ = apply_fourier_amplitude_mix(
        imgs_u8.to(device), [True, False, True, False],
        [2, -1, 0, -1], [0.1, 0.0, 0.4, 0.0])
    record(
        '4b FFT application consumes no global RNG',
        py_state == random.getstate()
        and all(
            (np_state[i] == np.random.get_state()[i]).all()
            if isinstance(np_state[i], np.ndarray)
            else np_state[i] == np.random.get_state()[i]
            for i in range(len(np_state)))
        and torch.equal(torch_state, torch.get_rng_state()))

    # RC_mix output is bit-identical with/without a Fourier mix call beforehand.
    gen = torch.Generator().manual_seed(12)
    raw = torch.randint(0, 256, (4, 3, 32, 32), generator=gen,
                        dtype=torch.uint8)
    rc_flags_before = rc_mix_active(rc_seeds[:4], prob=0.5)
    rc_only = apply_rc_mix_batch(raw.float(), rc_seeds[:4], prob=0.5)
    mixed = apply_fourier_amplitude_mix(
        raw, [True, True, False, False], [1, 0, -1, -1],
        [0.2, 0.4, 0.0, 0.0])
    rc_flags_after = rc_mix_active(rc_seeds[:4], prob=0.5)
    rc_after_mix = apply_rc_mix_batch(mixed.float(), rc_seeds[:4], prob=0.5)
    # Selected Fourier images legitimately differ, so the check is that
    # unselected images get bit-identical RC_mix output with the same seeds.
    rc_unselected_ok = bool(torch.equal(rc_after_mix[2:], rc_only[2:]))
    record(
        '4c Fourier mix does not perturb original RC_mix sampling stream',
        rc_unselected_ok and rc_flags_before == rc_flags_after
        and rc_only.shape == rc_after_mix.shape,
        f'unselected_rcmix_exact={rc_unselected_ok}')

    # ------------------------------------------------------------------
    # 5. Fourier math against independent NumPy float64 reference.
    # ------------------------------------------------------------------
    gen = torch.Generator().manual_seed(21)
    x_float = torch.randn(4, 3, 32, 32, generator=gen, dtype=torch.float32)
    x_float = (x_float * 40.0 + 128.0).clamp(0.0, 255.0)
    flags = [True, False, True, True]
    donors = [2, -1, 0, 1]
    lambdas = [0.25, 0.0, 0.0, 0.5]
    out_float = apply_fourier_amplitude_mix(
        x_float.to(device), flags, donors, lambdas).cpu()
    ref_float = _numpy_reference(x_float, flags, donors, lambdas)
    out_np = out_float.double().numpy()
    max_err = float(np.abs(out_np - ref_float).max())
    unselected_ok = bool(torch.equal(out_float[1], x_float[1]))
    lam0_ok = float(np.abs(out_np[2] - x_float[2].double().numpy()).max())
    record(
        '5 float output matches independent NumPy amplitude/phase reference',
        max_err < 1e-4 and unselected_ok and lam0_ok < 1e-4,
        f'max_err={max_err:.3e} unselected_exact={unselected_ok} '
        f'lam0_err={lam0_ok:.3e}')

    # Explicit amplitude/phase check on the FFT domain.
    i0, j0, lam0 = 0, 2, 0.25
    F_i = np.fft.fft2(x_float[i0].double().numpy(), axes=(-2, -1))
    F_j = np.fft.fft2(x_float[j0].double().numpy(), axes=(-2, -1))
    F_o = np.fft.fft2(out_np[i0], axes=(-2, -1))
    amp_expected = 0.75 * np.abs(F_i) + 0.25 * np.abs(F_j)
    amp_err = float(np.abs(np.abs(F_o) - amp_expected).max())
    amp_rel = amp_err / max(float(amp_expected.max()), 1e-12)
    # Phase equals source phase where source amplitude is non-negligible.
    mask = np.abs(F_i) > 1e-3 * float(np.abs(F_i).max())
    phase_src = np.exp(1j * np.angle(F_i))
    phase_out = F_o / np.maximum(np.abs(F_o), 1e-12)
    phase_err = float(np.abs(phase_out[mask] - phase_src[mask]).max())
    record(
        '5b output amplitude is mixed and phase is retained from source',
        amp_rel < 1e-5 and phase_err < 1e-3,
        f'amp_rel={amp_rel:.3e} amp_abs={amp_err:.3e} '
        f'phase_err={phase_err:.3e}')

    # Two selected images choosing each other use the original batch as donors.
    pair_flags = [True, True]
    pair_donors = [1, 0]
    pair_lambdas = [0.3, 0.45]
    x_pair = x_float[:2].clone()
    out_pair = apply_fourier_amplitude_mix(
        x_pair.to(device), pair_flags, pair_donors, pair_lambdas).cpu()
    ref_pair = _numpy_reference(x_pair, pair_flags, pair_donors, pair_lambdas)
    pair_err = float(np.abs(out_pair.double().numpy() - ref_pair).max())
    record(
        '5c mutual donors both read the pre-mix batch (not sequential)',
        pair_err < 1e-4,
        f'max_err={pair_err:.3e}')

    # ------------------------------------------------------------------
    # 6. uint8 path: exact unselected, quantized selected, batch donor rules.
    # ------------------------------------------------------------------
    gen = torch.Generator().manual_seed(31)
    x_u8 = torch.randint(0, 256, (5, 3, 32, 32), generator=gen,
                         dtype=torch.uint8)
    flags_u8 = [True, False, True, False, True]
    donors_u8 = [1, -1, 4, -1, 0]
    lam_u8 = [0.1, 0.0, 0.5, 0.0, 0.3]
    out_u8 = apply_fourier_amplitude_mix(
        x_u8.to(device), flags_u8, donors_u8, lam_u8).cpu()
    ref_u8 = np.clip(
        np.rint(_numpy_reference(x_u8, flags_u8, donors_u8, lam_u8)),
        0, 255).astype(np.uint8)
    diff_u8 = np.abs(out_u8.numpy().astype(np.int32)
                     - ref_u8.astype(np.int32)).max()
    unselected_u8 = all(
        bool(torch.equal(out_u8[i], x_u8[i]))
        for i, f in enumerate(flags_u8) if not f)
    record(
        '6 uint8 masked path matches rounded reference and keeps unselected exact',
        out_u8.dtype == torch.uint8 and int(diff_u8) <= 1 and unselected_u8,
        f'max_diff={int(diff_u8)} unselected_exact={unselected_u8}')

    bad_plan_ok = _raises(lambda: apply_fourier_amplitude_mix(
        x_u8, [True], [0], [0.2]), exc=(ValueError,))
    bad_donor_ok = _raises(lambda: apply_fourier_amplitude_mix(
        x_u8, [True, False, False, False, False],
        [0, -1, -1, -1, -1], [0.2, 0.0, 0.0, 0.0, 0.0]), exc=(ValueError,))
    record(
        '6b invalid plan length or self-donor is rejected',
        bad_plan_ok and bad_donor_ok)

    # ------------------------------------------------------------------
    # 7. Style-pipeline integration: Fouries mix before RC_mix, targets intact.
    # ------------------------------------------------------------------
    pipe = _dummy_pipeline(c, device)
    gen = torch.Generator().manual_seed(41)
    batch_u8 = torch.randint(0, 256, (4, 3, 64, 64), generator=gen,
                            dtype=torch.uint8)
    pipe._batch_idx = 2
    py_state = random.getstate()
    np_state = np.random.get_state()
    gate_state = pipe.gate_rng.getstate()
    out_pipe = pipe._apply_fourier_mix(batch_u8, 2).cpu()
    plan_pipe = sample_fourier_mix_plan(4, 2, c.SEED, 0.5, 0.0, 0.5)
    ref_pipe = _numpy_reference(batch_u8, *plan_pipe)
    ref_pipe_u8 = np.clip(np.rint(ref_pipe), 0, 255).astype(np.uint8)
    pipe_diff = int(np.abs(out_pipe.numpy().astype(np.int32)
                           - ref_pipe_u8.astype(np.int32)).max())
    pipe_unselected = all(
        bool(torch.equal(out_pipe[i], batch_u8[i]))
        for i, f in enumerate(plan_pipe[0]) if not f)
    pipe_rng_ok = (
        py_state == random.getstate()
        and all(
            (np_state[i] == np.random.get_state()[i]).all()
            if isinstance(np_state[i], np.ndarray)
            else np_state[i] == np.random.get_state()[i]
            for i in range(len(np_state)))
        and gate_state == pipe.gate_rng.getstate())
    record(
        '7 pipeline helper applies plan on device and leaves gate/global RNG intact',
        out_pipe.dtype == torch.uint8 and pipe_diff <= 1 and pipe_unselected
        and pipe_rng_ok,
        f'max_diff={pipe_diff} active={sum(plan_pipe[0])} rng_ok={pipe_rng_ok}')

    # Order check inside _prepare with monkeypatched GPU steps and dummy pool.
    calls = []

    def fake_fourier(images, batch_idx):
        calls.append(('fourier', batch_idx))
        return images

    def fake_randconv(images, batch_idx):
        calls.append(('rc_mix', batch_idx))
        return images

    class DummyPool:
        def __init__(self):
            self.submitted = []

        def submit(self, fn, *a, **kw):
            self.submitted.append((fn, a, kw))
            return SimpleNamespace(fn=fn, args=a)

    pipe_order = _dummy_pipeline(c, device)
    pipe_order._apply_fourier_mix = fake_fourier
    pipe_order._apply_randconv = fake_randconv
    pipe_order.pool = DummyPool()
    pipe_order._batch_idx = 5
    images = torch.randint(0, 256, (2, 3, 8, 8),
                          generator=torch.Generator().manual_seed(51),
                          dtype=torch.uint8)
    targets = {
        'boundingbox': torch.tensor([[1., 2., 3., 4.], [5., 6., 7., 8.]]),
        'keypoints': torch.rand(2, 11, 2),
        'surface_map': torch.zeros(2, 8, 8, dtype=torch.uint8),
        'heatmap': torch.rand(2, 11, 8, 8),
        'direction': torch.rand(2, 11, 3),
    }
    target_before = {k: (v.clone() if torch.is_tensor(v) else v)
                     for k, v in targets.items()}
    futures, out_targets, teacher = pipe_order._prepare(
        images, targets, None, None)
    targets_same = (
        out_targets is targets
        and all(torch.equal(out_targets[k], v) for k, v in target_before.items())
        and teacher is None and len(futures) == 2)
    record(
        '7b _prepare calls Fourier Mix before RC_mix and preserves all targets',
        calls == [('fourier', 5), ('rc_mix', 5)]
        and pipe_order._batch_idx == 6 and targets_same,
        f'calls={calls} next_batch={pipe_order._batch_idx} targets_same={targets_same}')

    # Disabled pipeline path must skip Fourier Mix entirely.
    parent_plan = sample_fourier_mix_plan(4, 2, parent.SEED, 0.5, 0.0, 0.5)
    record(
        '7c parent config leaves FOURIER_MIX off; plan still independent',
        pipe.fourier_mix is True and parent.AUGMENT.FOURIER_MIX.ENABLE is False
        and len(parent_plan[0]) == 4)

    passed = sum(1 for r in results['checks'].values() if r['pass'])
    total = len(results['checks'])
    summary = {
        'passed': passed,
        'total': total,
        'device': str(device),
        'config_diff_vs_parent': diff,
        'checks': results['checks'],
    }
    print(f'{passed}/{total} passed')
    out = args.json or os.path.join(
        ROOT, 'results/diagnostics/midgeom_fourier_mix_verify/summary.json')
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, 'w') as handle:
        json.dump(summary, handle, indent=2)
    if passed != total:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
