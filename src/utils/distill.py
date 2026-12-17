"""Training-only helpers for K1 weak-teacher / strong-student distillation.

The teacher ensemble is a separate, frozen module tree.  It is never attached
to the student model, never passed to the optimizer, and never written into
the student state dict.  Teacher models use the original ViTPose heatmap
output in eval mode with gradients disabled.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import random
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from utils.utils import num_total_parameters

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@contextmanager
def preserve_rng_state():
    """Restore Python/NumPy/Torch/CUDA RNG state around non-student work."""
    py_state = random.getstate()
    np_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    cuda_state = None
    if torch.cuda.is_available():
        try:
            cuda_state = torch.cuda.get_rng_state_all()
        except Exception:  # noqa: BLE001 - CUDA may be unavailable in CPU runs
            cuda_state = None
    try:
        yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.set_rng_state(torch_state)
        if cuda_state is not None and torch.cuda.is_available():
            try:
                torch.cuda.set_rng_state_all(cuda_state)
            except Exception:
                pass


def resolve_teacher_path(cfg, path):
    path = Path(str(path))
    if not path.is_absolute():
        path = Path(cfg.ROOT) / path
    if not path.is_file():
        raise FileNotFoundError(f'Distillation teacher weight not found: {path}')
    return path


class TeacherEnsemble(nn.Module):
    """Frozen mean-heatmap ensemble of existing heatmap models.

    All members receive the exact same normalized tensor.  The output is the
    arithmetic mean of their 11x112x112 heatmaps, detached and in float32.
    """

    def __init__(self, cfg, teacher_paths, device='cuda:0'):
        super().__init__()
        if not teacher_paths:
            raise ValueError('TeacherEnsemble requires at least one teacher')
        resolved = [str(resolve_teacher_path(cfg, path)) for path in teacher_paths]
        if len(set(resolved)) != len(resolved):
            raise ValueError('TeacherEnsemble received duplicate teacher weights')
        from nets import build_spnv2
        self.device = torch.device(device)
        self.teachers = nn.ModuleList()
        self.teacher_paths = []
        init_cfg = cfg.clone()
        init_cfg.defrost()
        init_cfg.MODEL.PRETRAIN_FILE = None
        init_cfg.MODEL.BACKBONE.PRETRAINED = None
        init_cfg.TEST.ENSEMBLE_MODELS = []
        init_cfg.freeze()
        with preserve_rng_state():
            for path in teacher_paths:
                weight = resolve_teacher_path(cfg, path)
                model = build_spnv2(init_cfg)
                state = torch.load(str(weight), map_location='cpu',
                                   weights_only=False)
                if isinstance(state, dict) and 'state_dict' in state:
                    state = state['state_dict']
                model.load_state_dict(state, strict=True)
                model.eval()
                for param in model.parameters():
                    param.requires_grad_(False)
                model.to(self.device)
                self.teachers.append(model)
                self.teacher_paths.append(str(weight))
        self.register_buffer(
            'norm_mean', torch.tensor(IMAGENET_MEAN, dtype=torch.float32)
            .view(1, 3, 1, 1).to(self.device))
        self.register_buffer(
            'norm_std', torch.tensor(IMAGENET_STD, dtype=torch.float32)
            .view(1, 3, 1, 1).to(self.device))

    @property
    def num_teachers(self):
        return len(self.teachers)

    @property
    def teacher_params(self):
        return sum(num_total_parameters(t) for t in self.teachers)

    @staticmethod
    def normalize_uint8(images, device, mean, std):
        # Keep the same normalization as the frozen diagnostic path:
        # float32 [0, 255] -> /255 -> ImageNet stats.
        x = images.to(device=device, non_blocking=False).float().div_(255.0)
        return (x - mean) / std

    @torch.no_grad()
    def forward_with_members(self, images, device=None):
        """Return (list of member heatmaps, mean heatmap), all detached."""
        self.eval()
        target_device = self.device if device is None else torch.device(device)
        if images.is_floating_point():
            # Accept already-normalized [B,3,H,W] only for diagnostics; the
            # training path always passes raw uint8 crops.
            x = images.to(target_device).float()
        else:
            x = self.normalize_uint8(
                images, target_device, self.norm_mean.to(target_device),
                self.norm_std.to(target_device))
        heatmaps = []
        total = None
        for model in self.teachers:
            out = model(x, is_train=False, gpu=target_device)
            hm = out[0] if isinstance(out, (list, tuple)) else out
            hm = hm.detach().float()
            heatmaps.append(hm)
            total = hm if total is None else total + hm
        return heatmaps, (total / float(len(heatmaps))).detach()

    @torch.no_grad()
    def forward(self, images, device=None, **kwargs):
        _, mean = self.forward_with_members(images, device=device)
        return mean


def build_teacher_ensemble(cfg, device='cuda:0'):
    if not cfg.DISTILL.TEACHER_MODELS:
        raise ValueError('DISTILL.TEACHER_MODELS is empty')
    return TeacherEnsemble(cfg, list(cfg.DISTILL.TEACHER_MODELS), device=device)
