"""Apply online style before the existing CPU pixel augmentations.

之前风格化必须发生在像素增强之前，因此在主进程用 GPU 完成风格化；像素增强仍交给
独立 worker 进程并行执行，并预取多个 batch，使其与 GPU 前向/反向重叠。

调度上只做重叠，不改增强顺序与算子：
- 风格化在独立 CUDA stream 的后台线程中执行，与当前 batch 的训练计算重叠；
- 风格化输入从 dataset 的 pinned uint8 直接异步 H2D（等价换算），结果异步写回
  pinned 缓冲后再交给像素增强 worker，主线程不再等待 GPU 同步点；
- 像素增强 worker 直接接收 CHW，转置在 worker 内并行完成；
- 汇总结果写入 pinned 输出，模型原有的 `to(gpu, non_blocking=True)` 才能真异步。
"""

import multiprocessing as mp
import random
import time
from collections import deque
from contextlib import nullcontext
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import cv2
import numpy as np
import torch

from dataset.transforms import build_transforms

_WORKER_TRANSFORMS = None
_WORKER_D2 = None


def _init_worker(cfg):
    global _WORKER_TRANSFORMS, _WORKER_D2
    # 每个增强子进程只用一个线程：否则 OpenCV/torch 会在每个进程内开满线程，
    # 与 DataLoader worker、其他 rank 严重超订，反而拖慢整体吞吐。
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    _WORKER_TRANSFORMS = build_transforms(cfg, is_train=True, defer_online=False)
    _WORKER_D2 = getattr(_WORKER_TRANSFORMS, '_local_exposure_transform', None)


def _augment_one(image, box, scale, seed, surface_map=None, keypoints_px=None,
                 stack_context=None):
    # 逐图设种：像素增强流只由 (cfg.SEED, batch, 图内序号) 决定，与进程池
    # 的调度顺序无关；同一 seed 可复现，不同 seed 的增强流相互独立。
    random.seed(seed)
    np.random.seed(seed)
    cv2.setRNGSeed(seed)
    # image 为 CHW uint8；转置放在 worker 内，避免主线程为整批再拷一份 HWC。
    image = np.ascontiguousarray(image.transpose(1, 2, 0))
    kwargs = dict(
        image=image,
        bboxes=[box / scale],
        class_labels=['tango'],
    )
    if _WORKER_D2 is not None:
        kwargs.update(
            surface_map=surface_map,
            keypoints_px=keypoints_px,
            sample_seed=int(seed),
        )
    transformed = _WORKER_TRANSFORMS(**kwargs)
    stats = None
    if _WORKER_D2 is not None and _WORKER_D2.last_stats is not None:
        stats = dict(_WORKER_D2.last_stats)
    payload = {'d2': stats, 'stack': stack_context}
    return (transformed['image'],
            np.asarray(transformed['bboxes'][0], dtype=np.float32) * scale,
            payload)


def _noop(_token):
    return None


class StyleBeforeAugment:
    """ GPU 增强（DeepAugment / 风格化）-> 像素增强 -> 归一化，像素增强在子进程中并行完成 """

    def __init__(self, cfg, style_augmentor=None, deepaugment=None,
                 workers=4, device=None, seed=None, prefetch=1):
        if style_augmentor is None and deepaugment is None:
            raise ValueError('StyleBeforeAugment requires at least one augmentor')

        self.style_augmentor = style_augmentor
        self.deepaugment = deepaugment
        # 预取 batch 数：>1 时下一个 batch 的 GPU 增强可与当前 batch 的 CPU 像素
        # 增强并行，否则两者在单个 batch 内串行，训练只能等“GPU 增强 + 像素增强”。
        self.prefetch = max(1, int(prefetch))
        # 门控 RNG 独立于全局 random：后台线程里的 DeepAugment 也会消费全局
        # random，两者交错会让同一 seed 的门控结果不可复现。
        self.seed = int(seed) if seed is not None else random.randrange(2 ** 31)
        self.gate_rng = random.Random(self.seed)
        self._batch_idx = 0
        self.randconv_first = bool(cfg.AUGMENT.RANDCONV_FIRST)
        self.randconv_mix = bool(cfg.AUGMENT.RANDCONV_MIX)
        self.randconv_prob = float(cfg.AUGMENT.RANDOM_CONV_PROB)
        self.randconv_zero_moment = bool(
            getattr(cfg.AUGMENT, 'RANDCONV_ZERO_MOMENT', False))
        fourier_cfg = getattr(cfg.AUGMENT, 'FOURIER_MIX', None)
        self.fourier_mix = bool(
            fourier_cfg is not None and getattr(fourier_cfg, 'ENABLE', False))
        self.fourier_prob = float(
            getattr(fourier_cfg, 'PROB', 0.5) if fourier_cfg is not None else 0.5)
        self.fourier_lambda_min = float(
            getattr(fourier_cfg, 'LAMBDA_MIN', 0.0)
            if fourier_cfg is not None else 0.0)
        self.fourier_lambda_max = float(
            getattr(fourier_cfg, 'LAMBDA_MAX', 0.5)
            if fourier_cfg is not None else 0.5)
        self.d2_enabled = bool(
            getattr(cfg, 'LOCAL_EXPOSURE', None) is not None
            and cfg.LOCAL_EXPOSURE.ENABLE)
        self._reset_d2_stats()
        self.randconv = None
        # 旧核仍走 albumentations。RC_mix 在本流水线里做，不进像素 worker。
        if self.randconv_first and not self.randconv_mix:
            from dataset.transforms.randconv import RandomConv
            self.randconv = RandomConv(p=self.randconv_prob)
        self.style_prob = cfg.AUGMENT.RANDOM_TEXTURE.PROB \
            if style_augmentor is not None else 0.0
        self.deepaug_prob = cfg.AUGMENT.DEEPAUGMENT.PROB \
            if deepaugment is not None else 0.0
        # K1: keep a clone of the raw crop (only geometry, before any student
        # augmentation) so the frozen teacher sees the clean teacher view.
        self.capture_teacher = bool(
            getattr(cfg, 'DISTILL', None) is not None
            and cfg.DISTILL.ENABLE and float(cfg.DISTILL.LAMBDA) > 0.0)
        eff = getattr(cfg.TRAIN, 'EFFICIENCY', None)
        self.timing_enabled = bool(
            eff is not None and getattr(eff, 'TIMING', False))
        self.rc_keep_gpu = bool(
            eff is not None and getattr(eff, 'RC_KEEP_GPU', False))
        self._timing_events = None
        self._aug_timing_ms = {}
        self._aug_timing_ran = set()
        self._iter_timing_ms = {}
        self.copy_counts = {
            'h2d': 0, 'd2h': 0, 'h2d_bytes': 0, 'd2h_bytes': 0,
            'stream_sync': 0,
        }

        if device is None:
            device = style_augmentor.device if style_augmentor is not None \
                else deepaugment.device
        self.device = torch.device(device)

        # 风格化/DeepAugment 独占一条 stream，使 GPU 增强能与训练重叠。
        self.stream = torch.cuda.Stream(device=self.device) \
            if self.device.type == 'cuda' else None
        # 父进程已初始化 CUDA，只能使用 spawn 创建子进程
        self.pool = ProcessPoolExecutor(
            max_workers=workers,
            mp_context=mp.get_context('spawn'),
            initializer=_init_worker,
            initargs=(cfg,),
        )
        if self.timing_enabled and self.device.type == 'cuda':
            self._timing_events = {
                name: torch.cuda.Event(enable_timing=True)
                for name in (
                    'rc_start', 'rc_end', 'cae_start', 'cae_end',
                    'style_start', 'style_end', 'copy_start', 'copy_end')
            }
        # 单线程负责一次（至多一个）batch 的 GPU 增强 + 提交像素增强，形成预取流水线。
        self.prepare_pool = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix='style-prefetch')
        # 预热：spawn 子进程要重新导入 torch（每个约 10s），若留到第一批提交时
        # 才创建，第一个 iteration 会被拖到几十秒。这里在训练开始前一次性付掉。
        list(self.pool.map(_noop, range(workers)))

    def _image_seed(self, batch_idx, index):
        return (self.seed * 1000003 + batch_idx * 4096 + index) % (2 ** 31)

    def _reset_d2_stats(self):
        self._d2_stats = {
            'images': 0, 'triggered': 0, 'sums': {},
            'stack': {'style': 0, 'deepaug': 0, 'rcmix': 0, 'any': 0,
                      'hist': [0, 0, 0, 0]},
        }

    def _accumulate_stats(self, results):
        d2_stats = self._d2_stats if hasattr(self, '_d2_stats') else None
        if d2_stats is None:
            return
        numeric_keys = (
            'region_count', 'region_area_frac', 'support_area_frac',
            'weighted_area_px',
            'brightness_change_mean_image', 'brightness_change_abs_mean_image',
            'brightness_change_mean_support', 'brightness_change_abs_mean_support',
            'outside_foreground_weight_px', 'outside_foreground_weight_share',
            'saturation_rate', 'underexposure_rate',
            'saturation_rate_support', 'underexposure_rate_support',
            'gradient_energy_retention',
            'keypoint_touched_count', 'keypoint_damage_count',
            'keypoint_original_damage_count', 'keypoint_new_damage_count',
            'keypoint_original_sat_damage_count',
            'keypoint_original_under_damage_count',
            'keypoint_new_sat_damage_count', 'keypoint_new_under_damage_count',
            'keypoint_new_gradient_damage_count',
            'region_compactness_mean', 'region_components_mean',
            'outside_support_changed_px', 'area_shortfall_px',
            'direction_violation',
        )
        for _, _, payload in results:
            d2_stats['images'] += 1
            payload = payload or {}
            stats = payload.get('d2')
            if not stats or not stats.get('triggered'):
                continue
            d2_stats['triggered'] += 1
            sums = d2_stats['sums']
            for key in numeric_keys:
                value = stats.get(key, 0.0)
                if key == 'direction_violation':
                    value = 0.0 if stats.get('direction_constraint_ok', True) else 1.0
                sums[key] = float(sums.get(key, 0.0)) + float(value)
            stack = payload.get('stack') or {}
            style = bool(stack.get('style', False))
            deepaug = bool(stack.get('deepaug', False))
            rcmix = bool(stack.get('rcmix', False))
            d2_stats['stack']['style'] += int(style)
            d2_stats['stack']['deepaug'] += int(deepaug)
            d2_stats['stack']['rcmix'] += int(rcmix)
            active = int(style) + int(deepaug) + int(rcmix)
            d2_stats['stack']['any'] += int(active > 0)
            d2_stats['stack']['hist'][min(3, active)] += 1

    def stats_since_reset(self):
        """Return aggregated D2 statistics for the finished epoch."""
        if not self.d2_enabled or not hasattr(self, '_d2_stats'):
            return {}
        d2_stats = self._d2_stats
        images = int(d2_stats['images'])
        triggered = int(d2_stats['triggered'])
        sums = d2_stats['sums']
        mean = lambda key: (sums.get(key, 0.0) / triggered
                            if triggered else 0.0)
        stack = d2_stats['stack']
        out = {
            'images': images,
            'triggered': triggered,
            'trigger_rate': float(triggered / images) if images else 0.0,
            'saturation_rate': mean('saturation_rate'),
            'underexposure_rate': mean('underexposure_rate'),
            'gradient_energy_retention': mean('gradient_energy_retention'),
            'keypoint_damage_count': mean('keypoint_damage_count'),
            'keypoint_original_damage_count': mean('keypoint_original_damage_count'),
            'keypoint_new_damage_count': mean('keypoint_new_damage_count'),
            'keypoint_touched_count': mean('keypoint_touched_count'),
            'weighted_area_px': mean('weighted_area_px'),
            'brightness_change_abs_mean_support': mean(
                'brightness_change_abs_mean_support'),
            'outside_foreground_weight_share': mean(
                'outside_foreground_weight_share'),
            'region_compactness': mean('region_compactness_mean'),
            'region_components': mean('region_components_mean'),
            'region_area_frac': mean('region_area_frac'),
            'support_area_frac': mean('support_area_frac'),
            'outside_support_changed_px': mean('outside_support_changed_px'),
            'direction_violation_rate': mean('direction_violation'),
            'area_shortfall_px': mean('area_shortfall_px'),
            'stack_style_rate': (float(stack['style'] / triggered)
                                 if triggered else 0.0),
            'stack_deepaug_rate': (float(stack['deepaug'] / triggered)
                                   if triggered else 0.0),
            'stack_rcmix_rate': (float(stack['rcmix'] / triggered)
                                 if triggered else 0.0),
            'stack_any_rate': (float(stack['any'] / triggered)
                               if triggered else 0.0),
            'stack_hist': list(stack['hist']),
        }
        self._reset_d2_stats()
        return out

    def _rc_mix(self, images, batch_idx):
        from dataset.transforms.randconv import apply_rc_mix_batch
        seeds = [self._image_seed(batch_idx, i) for i in range(images.shape[0])]
        return apply_rc_mix_batch(
            images, seeds, prob=self.randconv_prob,
            zero_moment=bool(getattr(self, 'randconv_zero_moment', False)))

    def _count_copy(self, tensor, direction):
        nbytes = int(tensor.numel() * tensor.element_size())
        if direction == 'h2d':
            self.copy_counts['h2d'] += 1
            self.copy_counts['h2d_bytes'] += nbytes
        else:
            self.copy_counts['d2h'] += 1
            self.copy_counts['d2h_bytes'] += nbytes

    def _record_aug(self, name):
        if self._timing_events is not None:
            self._timing_events[name].record(self.stream)
            self._aug_timing_ran.add(name)

    def _collect_aug_timing(self):
        if self._timing_events is None:
            return
        ev = self._timing_events
        out = {}
        pairs = (
            ('rc_ms', 'rc_start', 'rc_end'),
            ('cae_ms', 'cae_start', 'cae_end'),
            ('style_ms', 'style_start', 'style_end'),
            ('copy_ms', 'copy_start', 'copy_end'),
        )
        for key, start, end in pairs:
            if start not in self._aug_timing_ran or end not in self._aug_timing_ran:
                continue
            try:
                if ev[end].query():
                    out[key] = float(ev[start].elapsed_time(ev[end]))
            except Exception:
                continue
        self._aug_timing_ms = out
        self._aug_timing_ran = set()

    def _use_rc_keep_gpu(self, use_style, use_deepaug):
        return bool(
            self.rc_keep_gpu
            and self.device.type == 'cuda'
            and self.randconv_first
            and self.randconv_mix
            and not self.fourier_mix
            and not self.capture_teacher
            and (self.deepaugment is not None or self.style_augmentor is not None)
            and (use_style or use_deepaug))

    @torch.no_grad()
    def _augment_to_uint8(self, images, style_mask, deepaug_mask,
                          batch_idx=0, rc_mix_after=False):
        # dataset 送来的 batch 是 pinned uint8；H2D 不阻塞主线程，uint8 -> float
        # 与 /255 放到 GPU 上完成（数值与 CPU float32 换算一致）。
        ctx = torch.cuda.stream(self.stream) if self.stream is not None \
            else nullcontext()
        with ctx:
            x = images.to(self.device, non_blocking=True).float().div_(255.0)
            self._count_copy(images, 'h2d')
            # 逐样本门控：只对 mask 选中的样本做 GPU 增强，其余保留原图
            if deepaug_mask is not None and bool(deepaug_mask.any()):
                self._record_aug('cae_start')
                idx = deepaug_mask.nonzero(as_tuple=False).squeeze(1).to(self.device)
                x[idx] = self.deepaugment(x[idx], normalized=False)
                self._record_aug('cae_end')
            if style_mask is not None and bool(style_mask.any()):
                self._record_aug('style_start')
                idx = style_mask.nonzero(as_tuple=False).squeeze(1).to(self.device)
                x[idx] = self.style_augmentor(x[idx], normalized=False)
                self._record_aug('style_end')
            # 风格化之后、量化之前：当前这段就是 [0, 1]，不做白化。
            if rc_mix_after:
                x = self._rc_mix(x, batch_idx)
            styled = x.clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8)
            # D2H 到 pinned 缓冲；只在后台线程里同步，不阻塞训练主线程。
            pinned = torch.empty(
                styled.shape, dtype=torch.uint8,
                pin_memory=(self.device.type == 'cuda'))
            self._record_aug('copy_start')
            pinned.copy_(styled, non_blocking=True)
            self._count_copy(styled, 'd2h')
            self._record_aug('copy_end')
            if self.stream is not None:
                self.stream.synchronize()
                self.copy_counts['stream_sync'] += 1
            self._collect_aug_timing()
        return pinned

    def _apply_fourier_mix(self, images, batch_idx):
        # RoI 裁剪后、RC_mix 前的频率幅度混合；逐图独立随机流不触碰全局 RNG。
        from dataset.transforms.fourier_mix import (
            apply_fourier_amplitude_mix, sample_fourier_mix_plan,
        )
        flags, donors, lambdas = sample_fourier_mix_plan(
            images.shape[0], batch_idx, self.seed,
            prob=self.fourier_prob,
            lambda_min=self.fourier_lambda_min,
            lambda_max=self.fourier_lambda_max)
        if not any(flags):
            return images
        ctx = torch.cuda.stream(self.stream) if self.stream is not None \
            else nullcontext()
        with ctx:
            x = images.to(self.device, non_blocking=True)
            mixed = apply_fourier_amplitude_mix(x, flags, donors, lambdas)
            pinned = torch.empty(
                mixed.shape, dtype=mixed.dtype,
                pin_memory=(self.device.type == 'cuda'))
            pinned.copy_(mixed, non_blocking=True)
            if self.stream is not None:
                self.stream.synchronize()
        return pinned

    def _apply_randconv(self, images, batch_idx):
        # 风格化之前。R1 的 RC_mix 直接作用在原始 uint8 数值上，再夹回 0–255。
        if self.randconv_mix:
            ctx = torch.cuda.stream(self.stream) if self.stream is not None \
                else nullcontext()
            with ctx:
                x = images.to(self.device, non_blocking=True).float()
                self._count_copy(images, 'h2d')
                self._record_aug('rc_start')
                mixed = self._rc_mix(x, batch_idx)
                out = mixed.clamp(0.0, 255.0).round().to(torch.uint8)
                self._record_aug('rc_end')
                pinned = torch.empty(
                    out.shape, dtype=torch.uint8,
                    pin_memory=(self.device.type == 'cuda'))
                pinned.copy_(out, non_blocking=True)
                self._count_copy(out, 'd2h')
                if self.stream is not None:
                    self.stream.synchronize()
                    self.copy_counts['stream_sync'] += 1
            return pinned
        # Same RandomConv op, seeded per image, on the original uint8 frame.
        array = images.detach().cpu().numpy()
        out = np.empty_like(array)
        for i in range(array.shape[0]):
            seed = self._image_seed(batch_idx, i)
            random.seed(seed)
            np.random.seed(seed)
            hwc = np.ascontiguousarray(array[i].transpose(1, 2, 0))
            hwc = self.randconv(image=hwc)['image']
            out[i] = np.ascontiguousarray(hwc.transpose(2, 0, 1))
        return torch.from_numpy(out)

    @torch.no_grad()
    def _rc_then_augment_to_uint8(self, images, style_mask, deepaug_mask,
                                  batch_idx=0):
        # RC_mix 后留在同一增强 stream 上，量化边界与旧路径相同，再进入 CAE/Style。
        ctx = torch.cuda.stream(self.stream) if self.stream is not None \
            else nullcontext()
        with ctx:
            x = images.to(self.device, non_blocking=True).float()
            self._count_copy(images, 'h2d')
            self._record_aug('rc_start')
            mixed = self._rc_mix(x, batch_idx)
            rc_u8 = mixed.clamp(0.0, 255.0).round().to(torch.uint8)
            self._record_aug('rc_end')
            x = rc_u8.float().div_(255.0)
            if deepaug_mask is not None and bool(deepaug_mask.any()):
                self._record_aug('cae_start')
                idx = deepaug_mask.nonzero(as_tuple=False).squeeze(1).to(self.device)
                x[idx] = self.deepaugment(x[idx], normalized=False)
                self._record_aug('cae_end')
            if style_mask is not None and bool(style_mask.any()):
                self._record_aug('style_start')
                idx = style_mask.nonzero(as_tuple=False).squeeze(1).to(self.device)
                x[idx] = self.style_augmentor(x[idx], normalized=False)
                self._record_aug('style_end')
            styled = x.clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8)
            pinned = torch.empty(
                styled.shape, dtype=torch.uint8,
                pin_memory=(self.device.type == 'cuda'))
            self._record_aug('copy_start')
            pinned.copy_(styled, non_blocking=True)
            self._count_copy(styled, 'd2h')
            self._record_aug('copy_end')
            if self.stream is not None:
                self.stream.synchronize()
                self.copy_counts['stream_sync'] += 1
            self._collect_aug_timing()
        return pinned

    def _prepare(self, images, targets, style_mask, deepaug_mask):
        if images.dtype != torch.uint8 or images.ndim != 4:
            raise ValueError('Style-first training requires uint8 BCHW images from the loader')

        batch_idx = self._batch_idx
        self._batch_idx += 1
        # Clone before any in-place/GPU augmentation.  The teacher view is the
        # exact dataset crop (same affine/keypoints/heatmap) with no pixel ops;
        # the student view below is built from a separate stream/tensor.
        teacher_image = images.clone().contiguous() if self.capture_teacher else None
        if self.fourier_mix:
            images = self._apply_fourier_mix(images, batch_idx)

        use_style = style_mask is not None and bool(style_mask.any())
        use_deepaug = deepaug_mask is not None and bool(deepaug_mask.any())
        # R0：整批都进 [0, 1]，包括这一批没抽中风格化的图。
        rc_mix_after = self.randconv_mix and not self.randconv_first
        if self._use_rc_keep_gpu(use_style, use_deepaug):
            source = self._rc_then_augment_to_uint8(
                images, style_mask, deepaug_mask, batch_idx)
        else:
            if self.randconv_first:
                images = self._apply_randconv(images, batch_idx)
            source = self._augment_to_uint8(
                images, style_mask, deepaug_mask, batch_idx, rc_mix_after) \
                if (use_style or use_deepaug or rc_mix_after) else images

        array = source.numpy()  # CHW uint8；worker 内再转 HWC
        height, width = array.shape[2:4]
        scale = np.array([width, height, width, height], dtype=np.float32)
        boxes = targets['boundingbox'].detach().cpu().numpy()

        surface_batch = targets.get('surface_map')
        if surface_batch is not None:
            surfaces = surface_batch.detach().cpu().numpy()
        else:
            surfaces = [None] * len(array)
        keypoint_batch = targets.get('keypoints')
        if keypoint_batch is not None:
            kp_array = keypoint_batch.detach().cpu().numpy()
            kp_array = kp_array * np.array([width, height],
                                           dtype=np.float32)[None, None, :]
            keypoints = [kp_array[i] for i in range(len(array))]
        else:
            keypoints = [None] * len(array)

        style_flags = ([bool(v) for v in style_mask.tolist()]
                       if style_mask is not None else [False] * len(array))
        deepaug_flags = ([bool(v) for v in deepaug_mask.tolist()]
                         if deepaug_mask is not None else [False] * len(array))
        if self.randconv_mix:
            from dataset.transforms.randconv import rc_mix_active
            rc_seeds = [self._image_seed(batch_idx, i)
                        for i in range(len(array))]
            rc_flags = rc_mix_active(rc_seeds, prob=self.randconv_prob)
        else:
            rc_flags = [False] * len(array)
        stack_contexts = [
            {'style': style_flags[i], 'deepaug': deepaug_flags[i],
             'rcmix': bool(rc_flags[i])}
            for i in range(len(array))
        ]

        # _prepare 只由单个预取线程按 batch 顺序调用，计数器天然无竞争。
        # batch_idx 在函数开头已经取走，这里不再递增。
        base_seed = self.seed * 1000003

        futures = [
            self.pool.submit(
                _augment_one, image, box, scale,
                (base_seed + batch_idx * 4096 + i) % (2 ** 31),
                surfaces[i], keypoints[i], stack_contexts[i])
            for i, (image, box) in enumerate(zip(array, boxes))
        ]
        return futures, targets, teacher_image

    def _submit(self, images, targets):
        # 逐样本抽概率：同一 batch 内每张图独立决定是否做 DeepAugment / 风格化
        n = images.size(0)
        style_mask = None
        if self.style_augmentor is not None:
            style_mask = torch.tensor(
                [self.gate_rng.random() < self.style_prob for _ in range(n)],
                dtype=torch.bool)
        deepaug_mask = None
        if self.deepaugment is not None:
            deepaug_mask = torch.tensor(
                [self.gate_rng.random() < self.deepaug_prob for _ in range(n)],
                dtype=torch.bool)
        return self.prepare_pool.submit(
            self._prepare, images, targets, style_mask, deepaug_mask)

    def _collect(self, futures, targets, teacher_image=None):
        t_wait0 = time.perf_counter() if self.timing_enabled else None
        results = [future.result() for future in futures]
        t_wait1 = time.perf_counter() if self.timing_enabled else None
        self._accumulate_stats(results)
        targets = dict(targets)
        targets.pop('surface_map', None)
        targets['boundingbox'] = torch.from_numpy(
            np.stack([box for _, box, _ in results]))
        if teacher_image is not None:
            targets['teacher_image'] = teacher_image

        # 汇总到 pinned 输出，供模型 forward 中现有的 non_blocking H2D 真正异步。
        images = torch.empty((len(results),) + results[0][0].shape,
                             dtype=results[0][0].dtype,
                             pin_memory=torch.cuda.is_available())
        for i, (image, _, _) in enumerate(results):
            images[i].copy_(image)
        if self.timing_enabled:
            t_copy1 = time.perf_counter()
            self._iter_timing_ms['pixel_wait_ms'] = (t_wait1 - t_wait0) * 1000.0
            self._iter_timing_ms['collect_copy_ms'] = (t_copy1 - t_wait1) * 1000.0
        return images, targets

    def wrap(self, loader):
        """ 预取 `prefetch` 个 batch：当前 batch 的 GPU 增强/像素增强与训练重叠 """
        return _PrefetchedLoader(self, loader)

    def _iterate(self, loader):
        iterator = iter(loader)
        pending = deque()

        # 先填满预取队列。_prepare 由单线程按提交顺序执行，因此 batch 顺序、
        # 门控 RNG 与逐图种子的消费顺序都与 prefetch=1 时完全一致。
        def _next_raw():
            t0 = time.perf_counter() if self.timing_enabled else None
            item = next(iterator)
            if self.timing_enabled:
                self._iter_timing_ms['next_ms'] = (
                    time.perf_counter() - t0) * 1000.0
            return item

        for _ in range(self.prefetch):
            try:
                images, targets = _next_raw()
            except StopIteration:
                break
            pending.append(self._submit(images, targets))

        while pending:
            t_prep0 = time.perf_counter() if self.timing_enabled else None
            futures, job_targets, teacher_image = pending.popleft().result()
            if self.timing_enabled:
                self._iter_timing_ms['prepare_wait_ms'] = (
                    time.perf_counter() - t_prep0) * 1000.0
            try:
                images, targets = _next_raw()
            except StopIteration:
                pass
            else:
                pending.append(self._submit(images, targets))
            yield self._collect(futures, job_targets, teacher_image)

    def close(self):
        self.prepare_pool.shutdown(wait=False)
        self.pool.shutdown(wait=False)


class _PrefetchedLoader:
    """ 保留 len()，训练循环仍按 batch 数计算进度 """

    def __init__(self, pipeline, loader):
        self.pipeline = pipeline
        self.loader = loader

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        return self.pipeline._iterate(self.loader)
