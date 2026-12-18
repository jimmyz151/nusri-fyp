"""CPU-only SPNv3 regression checks. No training job, downloads or SPEED+ files."""
import csv
import json
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import torch
from scipy.io import loadmat, savemat
from scipy.spatial.transform import Rotation

import _init_paths
from config import cfg, update_config
from dataset import get_dataloader
from dataset.transforms.build import _randaugment_ops
from engine.inference import do_valid
from engine.trainer import do_train
from nets import build_spnv2, HeadEnsemble
from solver import adjust_learning_rate, get_optimizer
from tools.test import resolve_weights, csv_domain
from tools import preprocess
from tools.diagnostics.audit_spnv3 import check_split, pose_breakdown, summary
from tools.plan_spnv3 import make_jobs
from tools import zznet_s
from utils.deepaugment import _channel_mix_matrix, _distort_latent, CAE, OnlineDeepAugmentor
from utils.metrics import speed_score
from utils.postprocess import project_keypoints
from utils.style_augment import OnlineStyleAugmentor
from utils.style_pipeline import StyleBeforeAugment
from utils.utils import load_camera_intrinsics, load_tango_3d_keypoints


def recipe(*opts):
    c = cfg.clone()
    update_config(c, SimpleNamespace(cfg='configs/active/zznet-S-baseline.yaml',
                  opts=['CUDA', 'False', 'PIN_MEMORY', 'False', 'TRAIN.WORKERS', '0',
                        'MODEL.BACKBONE.PRETRAINED', 'None', 'VERBOSE', 'False', *opts]))
    return c


class Fixed(torch.nn.Module):
    def __init__(self, hm):
        super().__init__()
        self.hm = hm

    def forward(self, x, **kw):
        return [self.hm.expand(len(x), -1, -1, -1)]


class Checks(unittest.TestCase):
    def setUp(self):
        random.seed(41)
        torch.manual_seed(41)
        np.random.seed(41)

    def test_small(self):
        c, _ = zznet_s.recipe('base', 2025)
        c.defrost()
        c.MODEL.BACKBONE.PRETRAINED = None  # 仅离线结构检查
        c.freeze()
        model = build_spnv2(c)
        self.assertEqual(sum(p.numel() for p in model.backbone.parameters()), 21674496)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 22725003)
        self.assertFalse(any(isinstance(m, (torch.nn.modules.batchnorm._BatchNorm,
                                            torch.nn.GroupNorm)) for m in model.modules()))
        head, = model.heads
        for layer, width in ((head.deconv1, 384), (head.deconv2, 128)):
            self.assertEqual(tuple(layer.weight.shape), (width, 128, 4, 4))
            self.assertIsNone(layer.bias)
            self.assertAlmostEqual(layer.weight.std().item(), .001, delta=.00002)
        self.assertIsInstance(head.act1, torch.nn.GELU)
        self.assertIsInstance(head.norm1.norm, torch.nn.LayerNorm)
        shapes = []
        def capture(module, inputs, output):
            shapes.append(tuple(output.shape))
        hooks = [m.register_forward_hook(capture) for m in
                 (model.backbone.model.norm, head.deconv1, head.deconv2)]
        with torch.no_grad():
            hm, = model(torch.rand(1, 3, 448, 448))
        for hook in hooks:
            hook.remove()
        self.assertEqual(shapes, [(1, 785, 384), (1, 128, 56, 56), (1, 128, 112, 112)])
        self.assertEqual(tuple(hm.shape), (1, 11, 112, 112))
        x, y = torch.rand(2, 3, 64, 64), torch.rand(2, 11, 16, 16)
        with torch.no_grad():
            expected = (model(x)[0] - y).square().sum() / 22
        loss, _ = model(x, is_train=True, heatmap=y)
        torch.testing.assert_close(loss, expected)
        loss.backward()
        for name, p in model.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all(), name)
        for p in (model.backbone.model.patch_embed.proj.weight, head.head.weight):
            self.assertGreater(p.grad.abs().max().item(), 0.)
        opt = get_optimizer(c, model)
        params = {id(p) for group in opt.param_groups for p in group['params']}
        for key, p in model.named_parameters():
            self.assertIn(id(p), params, key)
        self.assertEqual(opt.param_groups[0]['eps'], 1e-4)
        adjust_learning_rate(opt, 29, c)
        self.assertAlmostEqual(opt.param_groups[0]['lr'], 0.0005 * (1 + np.cos(np.pi*28/29)))

        # Cost reporting: params unchanged, FLOPs measured on a small grid.
        from utils.cost import parameter_counts, count_flops
        counts = parameter_counts(model)
        self.assertEqual(counts['params_total'], 22725003)
        self.assertEqual(counts['params']['neck'], 0)
        self.assertGreater(count_flops(model, c, torch.device('cpu'),
                                       input_size=(64, 64)), 0)

    def test_research_mode(self):
        # MODE=baseline keeps the frozen single-head recipe.
        for key, value in (
            ('MODE', 'other'),
            ('MODEL.HEAD.NAMES', "['heatmap','heatmap_ds']"),
            ('MODEL.NECK.NAME', 'conv'),
            ('MODEL.BACKBONE.NAME', 'vitpose_vit'),
            ('MODEL.HEAD.HEATMAP_LOSS', 'ce'),
            ('MODEL.HEAD.AUX_CHANNELS', '64'),
        ):
            with self.assertRaises(ValueError):
                recipe(key, value)

        # MODE=research opens neck + extra heads + loss weights.
        research = recipe(
            'MODE', 'research', 'MODEL.BACKBONE.PRETRAINED', 'None',
            'MODEL.NECK.NAME', 'conv', 'MODEL.NECK.CHANNELS', '64',
            'MODEL.HEAD.NAMES', "['heatmap','heatmap_ds']",
            'MODEL.HEAD.LOSS_HEADS', "['heatmap','heatmap_ds']",
            'MODEL.HEAD.LOSS_FACTORS', '[1.0,0.5]',
            'MODEL.HEAD.LOSS_NUMS', '[2,2]')
        self.assertEqual(research.MODE, 'research')
        model = build_spnv2(research)
        self.assertGreater(sum(p.numel() for p in model.parameters()), 0)
        loss, items = model(torch.rand(2, 3, 64, 64), is_train=True,
                            heatmap=torch.rand(2, 11, 16, 16))
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(set(items), {'hmap', 'hmap_ds'})
        model.eval()
        out = model(torch.rand(1, 3, 64, 64))
        self.assertEqual(len(out), 1)
        self.assertEqual(tuple(out[0].shape), (1, 11, 16, 16))

        # Research opens the generic ViT entry without a pinned arch.
        generic = recipe('MODE', 'research', 'MODEL.BACKBONE.NAME', 'vitpose_vit',
                         'MODEL.BACKBONE.VIT_MODEL_NAME', 'deit3_small_patch16_224',
                         'MODEL.BACKBONE.PRETRAINED', 'None')
        self.assertEqual(generic.MODEL.BACKBONE.NAME, 'vitpose_vit')

        # The strict evaluation protocol is not relaxed by research mode.
        for key, value in (
            ('TEST.POSE_PROTOCOL', 'spnv2'),
            ('DATASET.UDP', 'False'),
            ('DATASET.ROI.VAL_K', '1.0'),
            ('DATASET.NUM_KEYPOINTS', '10'),
            ('DATASET.INPUT_SIZE', '[384,384]'),
            ('TEST.HEAD', "['heatmap','heatmap_ds']"),
            ('TEST.PROBE_ENABLE', 'True'),
            ('TEST.ENSEMBLE_MODELS', "['a','b']"),
        ):
            with self.assertRaises(ValueError):
                recipe('MODE', 'research', key, value)

        with self.assertRaises(ValueError):
            recipe('MODE', 'research', 'MODEL.HEAD.NAMES', "['heatmap','heatmap']")
        with self.assertRaises(ValueError):
            recipe('MODE', 'research', 'MODEL.HEAD.NAMES',
                   "['heatmap','heatmap_ds']", 'MODEL.HEAD.LOSS_HEADS',
                   "['heatmap_ds']")
        with self.assertRaises(ValueError):
            recipe('MODE', 'research', 'TRAIN.TRAIN_CSV',
                   'lightbox/labels/lightbox.csv')

    def test_fuse_heads(self):
        from nets.heads import (
            ViTPoseMDFuseHead, ViTPoseMSFuseHead, ViTPoseMSFuse2Head)

        def load(path):
            c = cfg.clone()
            update_config(c, SimpleNamespace(
                cfg=path,
                opts=['CUDA', 'False', 'PIN_MEMORY', 'False',
                      'MODEL.BACKBONE.PRETRAINED', 'None']))
            return c

        for path, fuse, indices, n_params in (
                ('configs/active/zznet-S-n2a-mdfuse.yaml', 'mdfuse', [3, 7], 22823309),
                ('configs/active/zznet-S-n3a-msfuse.yaml', 'msfuse2', [2, 5, 8], 21971467)):
            c = load(path)
            self.assertEqual(str(c.MODEL.HEAD.HEATMAP_FUSE), fuse)
            self.assertEqual(c.MODEL.BACKBONE.OUT_INDICES, indices)
            model = build_spnv2(c)
            self.assertEqual(sum(p.numel() for p in model.parameters()), n_params)
            head, = model.heads
            cls = {'mdfuse': ViTPoseMDFuseHead,
                   'msfuse': ViTPoseMSFuseHead,
                   'msfuse2': ViTPoseMSFuse2Head}[fuse]
            self.assertIsInstance(head, cls)
            if fuse == 'msfuse2':
                # Internal convs use Xavier/Kaiming, final head keeps ViTPose.
                self.assertAlmostEqual(head.head.weight.std().item(), .001, delta=.00005)
                self.assertEqual(head.head.bias.abs().max().item(), 0.)
                for name, conv in head.named_modules():
                    if not isinstance(conv, torch.nn.Conv2d) or conv is head.head:
                        continue
                    self.assertIsNone(conv.bias, name)
                    self.assertGreater(conv.weight.std().item(), .01, name)
            model.eval()
            with torch.no_grad():
                out, = model(torch.rand(1, 3, 448, 448))
            self.assertEqual(tuple(out.shape), (1, 11, 112, 112))
            model.train()
            loss, items = model(torch.rand(2, 3, 64, 64), is_train=True,
                                heatmap=torch.rand(2, 11, 16, 16))
            self.assertTrue(torch.isfinite(loss))
            self.assertEqual(set(items), {'hmap'})
            loss.backward()
            self.assertGreater(head.head.weight.grad.abs().max().item(), 0.)
            if fuse == 'msfuse2':
                # Every projection, fusion, upsampling and head parameter must
                # receive a finite non-zero gradient, and so must the deep ViT.
                for name, param in head.named_parameters():
                    self.assertIsNotNone(param.grad, name)
                    self.assertTrue(torch.isfinite(param.grad).all(), name)
                    self.assertGreater(param.grad.abs().max().item(), 0., name)
                backbone = dict(model.named_parameters())
                for key in ('backbone.model.blocks.2.attn.qkv.weight',
                            'backbone.model.blocks.5.attn.qkv.weight',
                            'backbone.model.blocks.8.attn.qkv.weight',
                            'backbone.model.blocks.11.attn.qkv.weight',
                            'backbone.model.norm.weight'):
                    grad = backbone[key].grad
                    self.assertIsNotNone(grad, key)
                    self.assertTrue(torch.isfinite(grad).all(), key)
                    self.assertGreater(grad.abs().max().item(), 0., key)
                # Feature amplitude and fusion-branch contribution monitoring.
                model.eval()
                with torch.no_grad():
                    feats = model.backbone(torch.rand(1, 3, 64, 64))
                    stats = head.monitor(feats)
                    hm = head.decode(feats)
                self.assertEqual(tuple(hm.shape), (1, 11, 16, 16))
                self.assertTrue(all(np.isfinite(v) for v in stats.values()), stats)
                for key in ('feat_norm_b3_rms', 'feat_norm_b6_rms',
                            'feat_norm_b9_rms'):
                    self.assertGreater(stats[key], 0.9, key)
                    self.assertLess(stats[key], 1.1, key)
                for name in ('28', '56', '112'):
                    self.assertGreater(stats[f'fuse{name}_residual_rms'], 0.)
                    self.assertGreater(stats[f'fuse{name}_correction_rms'], 0.)
                    self.assertGreater(stats[f'fuse{name}_branch_ratio'], 1e-3)
                    self.assertLess(stats[f'fuse{name}_branch_ratio'], 5.)

        # N2-A starts bit-identical to the frozen head at alpha=0.
        base_cfg = recipe()
        base = build_spnv2(base_cfg)
        n2 = build_spnv2(load('configs/active/zznet-S-n2a-mdfuse.yaml'))
        missing = n2.load_state_dict(base.state_dict(), strict=False)
        self.assertEqual(sorted(missing.missing_keys),
                         ['heads.0.alpha_112', 'heads.0.alpha_56',
                          'heads.0.proj_112.weight', 'heads.0.proj_56.weight'])
        self.assertEqual(missing.unexpected_keys, [])
        base.eval(); n2.eval()
        x = torch.rand(1, 3, 64, 64)
        with torch.no_grad():
            self.assertTrue(torch.equal(base(x)[0], n2(x)[0]))

        # Guidance keys reject mismatched indices and baseline-mode fusion.
        with self.assertRaises(ValueError):
            recipe('MODEL.HEAD.HEATMAP_FUSE', 'mdfuse')
        with self.assertRaises(ValueError):
            recipe('MODE', 'research', 'MODEL.HEAD.HEATMAP_FUSE', 'mdfuse',
                   'MODEL.BACKBONE.OUT_INDICES', '[3, 8]')
        with self.assertRaises(ValueError):
            recipe('MODE', 'research', 'MODEL.HEAD.HEATMAP_FUSE', 'msfuse',
                   'MODEL.BACKBONE.OUT_INDICES', '[2, 5, 8, 11]',
                   'MODEL.NECK.NAME', 'conv')
        with self.assertRaises(ValueError):
            recipe('MODE', 'research', 'MODEL.HEAD.HEATMAP_FUSE', 'msfuse2',
                   'MODEL.BACKBONE.OUT_INDICES', '[2, 5, 8, 11]')
        with self.assertRaises(ValueError):
            recipe('MODE', 'research', 'MODEL.HEAD.HEATMAP_FUSE', 'msfuse2',
                   'MODEL.BACKBONE.OUT_INDICES', '[2, 5, 8]',
                   'MODEL.NECK.NAME', 'conv')
        with self.assertRaises(ValueError):
            recipe('MODE', 'research', 'MODEL.BACKBONE.OUT_INDICES', '[3, 7]')

    def test_config_identity(self):
        self.assertEqual(zznet_s._config_fields('A: 1\nB:\n  C: 2\n'),
                         {'A': 'A: 1', 'B': 'B:', 'B.C': 'C: 2'})
        saved = {'A': 'A: 1'}
        current = {'A': 'A: 1', 'MODE': 'MODE: baseline'}
        defaults = {'MODE': 'MODE: baseline'}
        self.assertEqual(zznet_s._config_drift(saved, current, defaults), [])
        current['MODE'] = 'MODE: research'
        self.assertEqual(zznet_s._config_drift(saved, current, defaults), ['MODE'])
        self.assertEqual(zznet_s._config_drift(
            {'A': 'A: 2'}, {'A': 'A: 1'}, {'A': 'A: 1'}), ['A'])

        # A record written before MODE / NECK existed must still validate.
        log = next(iter(Path('logs/zznet-S_baseline_v1_261213_seed2025').glob(
            'train_*/config.txt')), None)
        if log is not None:
            c, _ = zznet_s.recipe('base', 2025)
            self.assertEqual(zznet_s._config_drift(
                zznet_s._training_config(log.read_text(encoding='utf-8')),
                zznet_s._training_config(str(c)),
                zznet_s._training_config(zznet_s._DEFAULT_CONFIG_TEXT)), [])

    def test_k1_distillation(self):
        from utils.distill import preserve_rng_state, TeacherEnsemble
        from nets.loss import LossHeatmapMSE, LossHeatmapMSEKD

        # K1 config is research-only and fixed to ordinary MSE distillation.
        k1 = recipe('MODE', 'research', 'MODEL.HEAD.HEATMAP_LOSS', 'mse_kd',
                    'DISTILL.ENABLE', 'True', 'DISTILL.LAMBDA', '0.1',
                    'DISTILL.TEACHER_MODELS', "['teacher_seed2025/model_final.pth.tar','teacher_seed2026/model_final.pth.tar','teacher_seed2027/model_final.pth.tar']")
        self.assertEqual(float(k1.DISTILL.LAMBDA), 0.1)
        self.assertEqual(k1.MODEL.HEAD.HEATMAP_LOSS, 'mse_kd')
        teachers3 = "['teacher_seed2025/model_final.pth.tar','teacher_seed2026/model_final.pth.tar','teacher_seed2027/model_final.pth.tar']"
        with self.assertRaises(ValueError):
            recipe('MODE', 'research', 'MODEL.HEAD.HEATMAP_LOSS', 'mse_kd')
        for opts in (
            ('DISTILL.ENABLE', 'True', 'DISTILL.TEACHER_MODELS', '[]'),
            ('DISTILL.ENABLE', 'True', 'DISTILL.LAMBDA', '2.0'),
            ('DISTILL.ENABLE', 'True', 'MODEL.HEAD.HEATMAP_LOSS', 'mse'),
            ('DISTILL.ENABLE', 'True', 'AUGMENT.DEEPAUGMENT.ENABLE', 'False'),
            ('DISTILL.ENABLE', 'True', 'DISTILL.TEACHER_MODELS',
             "['teacher_seed2025/model_final.pth.tar']"),
            ('DISTILL.ENABLE', 'True', 'DISTILL.TEACHER_MODELS',
             "['teacher_seed2026/model_final.pth.tar','teacher_seed2025/model_final.pth.tar','teacher_seed2027/model_final.pth.tar']"),
            ('DISTILL.ENABLE', 'True', 'DISTILL.TEACHER_MODELS',
             "['teacher_seed2025/model_final.pth.tar','teacher_seed2025/model_final.pth.tar','teacher_seed2027/model_final.pth.tar']"),
            ('MODE', 'baseline', 'MODEL.HEAD.HEATMAP_LOSS', 'mse_kd',
             'DISTILL.LAMBDA', '0.1'),
        ):
            with self.assertRaises(ValueError):
                recipe('MODE', 'research', 'MODEL.HEAD.HEATMAP_LOSS', 'mse_kd',
                       'DISTILL.ENABLE', 'True',
                       'DISTILL.TEACHER_MODELS', teachers3, *opts)

        # Loss: teacher is stop-gradient, lambda=0 is bit-identical to MSE.
        x = torch.randn(2, 11, 8, 8, requires_grad=True)
        y = torch.rand(2, 11, 8, 8)
        teacher = torch.rand(2, 11, 8, 8, requires_grad=True)
        kd_loss = LossHeatmapMSEKD(lambda_kd=0.1)
        total = kd_loss(x, y, teacher)
        gt_loss = LossHeatmapMSE()(x, y)
        kd_plain = LossHeatmapMSE()(x, teacher)
        torch.testing.assert_close(total, (gt_loss + 0.1 * kd_plain) / 1.1)
        total.backward()
        self.assertIsNone(teacher.grad)
        self.assertIsNotNone(x.grad)
        x0 = torch.randn(2, 11, 8, 8, requires_grad=True)
        x1 = x0.detach().clone().requires_grad_()
        l0 = LossHeatmapMSEKD(lambda_kd=0.0)(
            x0, y, torch.randn(2, 11, 8, 8, requires_grad=True))
        l1 = LossHeatmapMSE()(x1, y)
        self.assertTrue(torch.equal(l0, l1))
        l0.backward(); l1.backward()
        self.assertTrue(torch.equal(x0.grad, x1.grad))

        # Model path: lambda=0 matches pure MSE loss/gradient; lambda>0 merges
        # the detached teacher branch and keeps the student state dict clean.
        c_kd = recipe('MODE', 'research', 'MODEL.HEAD.HEATMAP_LOSS', 'mse_kd',
                      'DISTILL.ENABLE', 'True', 'DISTILL.LAMBDA', '0.1',
                      'DISTILL.TEACHER_MODELS', "['teacher_seed2025/model_final.pth.tar','teacher_seed2026/model_final.pth.tar','teacher_seed2027/model_final.pth.tar']")
        c_mse = recipe('MODE', 'research')
        c_l0 = recipe('MODE', 'research', 'MODEL.HEAD.HEATMAP_LOSS', 'mse_kd',
                      'DISTILL.ENABLE', 'True', 'DISTILL.LAMBDA', '0.0',
                      'DISTILL.TEACHER_MODELS', "['teacher_seed2025/model_final.pth.tar','teacher_seed2026/model_final.pth.tar','teacher_seed2027/model_final.pth.tar']")
        m_kd = build_spnv2(c_kd)
        m_mse = build_spnv2(c_mse)
        m_mse.load_state_dict(m_kd.state_dict(), strict=True)
        m_l0 = build_spnv2(c_l0)
        m_l0.load_state_dict(m_kd.state_dict(), strict=True)
        self.assertFalse(any('teacher' in key for key in m_kd.state_dict()))
        img = torch.rand(2, 3, 64, 64)
        gt_hm = torch.rand(2, 11, 16, 16)
        teacher_hm = torch.rand(2, 11, 16, 16)
        loss_kd, items_kd = m_kd(img, is_train=True, heatmap=gt_hm,
                                 teacher_heatmap=teacher_hm)
        self.assertEqual(set(items_kd), {'hmap', 'hmap_gt', 'hmap_kd'})
        loss_mse, items_mse = m_mse(img, is_train=True, heatmap=gt_hm)
        loss_l0, items_l0 = m_l0(img, is_train=True, heatmap=gt_hm)
        self.assertEqual(set(items_mse), {'hmap'})
        self.assertEqual(set(items_l0), {'hmap'})
        self.assertTrue(torch.equal(loss_l0, loss_mse))
        loss_l0.backward(); loss_mse.backward()
        for (name, p0), (_, p1) in zip(m_l0.named_parameters(),
                                       m_mse.named_parameters()):
            if p0.grad is None:
                self.assertIsNone(p1.grad, name)
            else:
                self.assertTrue(torch.equal(p0.grad, p1.grad), name)
        loss_kd.backward()
        self.assertGreater(m_kd.heads[0].head.weight.grad.abs().max().item(), 0.)

        # Teacher ensemble: frozen, eval, same input to all members, mean
        # output; separate module tree so student state dict stays clean.
        with tempfile.TemporaryDirectory() as tmp:
            teacher_file = Path(tmp) / 'teacher.pth.tar'
            torch.save(m_kd.state_dict(), teacher_file)
            teachers = TeacherEnsemble(c_kd, [str(teacher_file)], device='cpu')
            self.assertEqual(teachers.num_teachers, 1)
            self.assertTrue(all(not t.training for t in teachers.teachers))
            self.assertTrue(all(not p.requires_grad for t in teachers.teachers
                                for p in t.parameters()))
            raw = torch.randint(256, (2, 3, 64, 64), dtype=torch.uint8)
            with torch.no_grad():
                mean_hm = teachers(raw, device='cpu')
                members, mean_again = teachers.forward_with_members(
                    raw, device='cpu')
                normalized = teachers.normalize_uint8(
                    raw, torch.device('cpu'), teachers.norm_mean,
                    teachers.norm_std)
                expected = m_kd.eval()(normalized, is_train=False,
                                       gpu=torch.device('cpu'))[0]
            self.assertTrue(torch.allclose(mean_hm, mean_again))
            self.assertTrue(torch.allclose(mean_hm, expected))
            self.assertEqual(len(members), 1)

        # RNG preservation around teacher construction/loading.
        random.seed(7); np.random.seed(7); torch.manual_seed(7)
        before = (random.getstate(), np.random.get_state()[1].copy(),
                  torch.get_rng_state().clone())
        with preserve_rng_state():
            random.random(); np.random.rand(); torch.rand(4)
        self.assertEqual(random.getstate(), before[0])
        np.testing.assert_array_equal(np.random.get_state()[1], before[1])
        self.assertTrue(torch.equal(torch.get_rng_state(), before[2]))

        # Teacher view is the exact clean dataset crop and is not polluted by
        # student RC_mix/DeepAugment/style/pixel augmentation.
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / 'cae.pt'
            torch.save(CAE().state_dict(), file)
            da = OnlineDeepAugmentor(file, 1., 'cpu', 64,
                                     resample_scope='batch',
                                     skip_global_flip=True, shift_only=False)
            sa = OnlineStyleAugmentor(device='cpu')
            c_cap = recipe(
                'MODE', 'research', 'MODEL.HEAD.HEATMAP_LOSS', 'mse_kd',
                'DISTILL.ENABLE', 'True', 'DISTILL.LAMBDA', '0.1',
                'DISTILL.TEACHER_MODELS', "['teacher_seed2025/model_final.pth.tar','teacher_seed2026/model_final.pth.tar','teacher_seed2027/model_final.pth.tar']",
                'AUGMENT.RANDOM_TEXTURE.PROB', '1.0',
                'AUGMENT.DEEPAUGMENT.PROB', '1.0')
            pipeline = StyleBeforeAugment(c_cap, sa, da, workers=1,
                                          device='cpu', seed=10)
            try:
                batch = torch.randint(256, (2, 3, 64, 64), dtype=torch.uint8)
                original = batch.clone()
                boxes = torch.tensor([[4., 8., 50., 49.]]).repeat(2, 1)
                out, targets = next(iter(pipeline.wrap(
                    [(batch, {'boundingbox': boxes})])))
                self.assertIn('teacher_image', targets)
                self.assertEqual(targets['teacher_image'].dtype, torch.uint8)
                self.assertTrue(torch.equal(targets['teacher_image'], original))
                self.assertEqual(out.dtype, torch.float32)
            finally:
                pipeline.close()

    def test_mechanism_metrics(self):
        from utils.eval_metrics import mechanism_metrics, mechanism_lines
        peak = np.array([[0.] * 11, [5, 5, 5, 5, 5, 5, 15, 15, 15, 15, 15]])
        dark = np.array([[20.] * 11, [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 11]])
        row = mechanism_metrics(peak, dark, np.array([100., 200.]),
                                np.array([0., 40.]))
        self.assertAlmostEqual(row['peak_pck_5px'], 17 / 22)
        self.assertAlmostEqual(row['dark_pck_5px'], 10 / 22)
        self.assertAlmostEqual(row['dark_j6_rate'], 0.5)
        self.assertEqual((row['j6_f30_none'], row['j6_f30_j6_only'],
                          row['j6_f30_f30_only'], row['j6_f30_both']),
                         (0, 1, 1, 0))
        self.assertAlmostEqual(row['dark_body_mean_px'], 10.5)
        self.assertAlmostEqual(row['dark_attachment_mean_px'], 73 / 6)
        self.assertAlmostEqual(row['dark_body_pck_10px'], 0.5)
        self.assertAlmostEqual(row['dark_attachment_pck_10px'], 1 / 3)
        self.assertAlmostEqual(row['peak_body_pck_5px'], 0.875)
        self.assertAlmostEqual(row['peak_attachment_pck_5px'], 0.5)
        text = '\n'.join(mechanism_lines(row))
        self.assertIn('PCK@0.05', text)
        self.assertIn('Group DARK mean', text)

    def test_small_recipe(self):
        base, _ = zznet_s.recipe('base', 2025)
        for name, change in zznet_s.ARMS.items():
            if name == 'base':
                continue
            variant, _ = zznet_s.recipe(name, 2025)
            expected = base.clone()
            expected.defrost()
            expected.merge_from_list(['EXP_NAME', variant.EXP_NAME, *change])
            self.assertEqual(expected, variant)
            expected.EXP_NAME = base.EXP_NAME
            self.assertNotEqual(expected, base)
        for key, value in [('MODEL.BACKBONE.VIT_MODEL_NAME', 'deit3_base_patch16_224'),
                           ('TEST.ENSEMBLE_MODELS', "['a','b']"), ('TEST.PROBE_ENABLE','True'),
                           ('MODEL.HEAD.VITPOSE_INIT', 'unknown')]:
            with self.assertRaises(ValueError):
                update_config(cfg.clone(), SimpleNamespace(cfg=zznet_s.CONFIG, opts=[key,value]))
        with patch('numpy.random.randint', return_value=np.array([0,2])):
            shift = _channel_mix_matrix(32, 8, 'cpu', shift_only=True)
            old = _channel_mix_matrix(32, 8, 'cpu')
        torch.testing.assert_close(shift.sum((1,2,3)), torch.ones(32))
        torch.testing.assert_close(old.sum((1,2,3)), torch.full((32,), 2.))
        with tempfile.TemporaryDirectory() as temp:
            base.defrost()
            base.OUTPUT_DIR = temp
            final = Path(temp)/base.EXP_NAME/'model_final.pth.tar'
            final.parent.mkdir()
            final.touch()
            self.assertEqual(resolve_weights(base), [str(final)])

    def test_consistency(self):
        from nets.consistency import ConsistencyLoss, _allocate_quotas
        self.assertEqual(_allocate_quotas([10, 2, 0, 0, 0, 0], 64),
                         [10, 2, 0, 0, 0, 0])
        self.assertEqual(_allocate_quotas([5, 2, 1, 0, 0, 0], 4),
                         [2, 1, 1, 0, 0, 0])

        def load(path):
            c = cfg.clone()
            update_config(c, SimpleNamespace(
                cfg=path,
                opts=['CUDA', 'False', 'PIN_MEMORY', 'False']))
            return c

        c2 = load('configs/active/zznet-S-consist-surface.yaml')
        c1 = load('configs/active/zznet-S-consist-uniform.yaml')
        self.assertTrue(c2.CONSISTENCY.ENABLE)
        self.assertEqual((c2.CONSISTENCY.SAMPLE, c2.CONSISTENCY.SURFACE_BALANCED),
                         ('surface', True))
        self.assertEqual((c1.CONSISTENCY.SAMPLE, c1.CONSISTENCY.SURFACE_BALANCED),
                         ('uniform', False))
        self.assertEqual(c2.CONSISTENCY.FEATURE, 'backbone_final')
        self.assertEqual(c2.CONSISTENCY.NUM_POINTS, 64)
        self.assertEqual(c2.CONSISTENCY.WEIGHT, 0.1)
        self.assertEqual(c2.CONSISTENCY.PATCH_PURITY, 0.75)
        self.assertFalse(recipe().CONSISTENCY.ENABLE)
        for key, value in (('CONSISTENCY.SAMPLE', 'bad'),
                           ('CONSISTENCY.FEATURE', 'other'),
                           ('CONSISTENCY.NUM_POINTS', '0'),
                           ('CONSISTENCY.PATCH_PURITY', '0'),
                           ('CONSISTENCY.EPS', '0')):
            with self.assertRaises(ValueError):
                recipe('MODE', 'research', key, value)

        for c in (c1, c2):
            cl = ConsistencyLoss(c)
            fa = torch.randn(2, 8, 4, 4, requires_grad=True)
            fb = torch.randn(2, 8, 4, 4, requires_grad=True)
            tok = torch.zeros(2, 4, 4, dtype=torch.long)
            tok[0, :2, :] = 1
            tok[0, 2:, :] = 2
            loss, stats = cl(fa, fb, tok)
            self.assertTrue(torch.isfinite(loss))
            self.assertIn('cons_feat_cos', stats)
            loss.backward()
            self.assertIsNotNone(fa.grad)
            # An entirely invalid batch returns a connected zero loss.
            tok0 = torch.zeros(2, 4, 4, dtype=torch.long)
            fa0 = torch.randn(2, 8, 4, 4, requires_grad=True)
            fb0 = torch.randn(2, 8, 4, 4, requires_grad=True)
            l0, _ = cl(fa0, fb0, tok0)
            self.assertEqual(float(l0), 0.0)
            l0.backward()
            self.assertIsNotNone(fa0.grad)

    def test_augment(self):
        z = -torch.ones(1, 32, 8, 8)
        z[:, :, 1, 2] = 1
        expected = (z + 1) / 2
        self.assertFalse(torch.equal(_distort_latent(z, 5), expected))
        torch.testing.assert_close(_distort_latent(z, 5, True), expected)
        flare = _randaugment_ops(True)[-1]
        data = dict(image=np.zeros((448,448,3), np.uint8), bboxes=[[.2,.3,.4,.6]])
        f = flare.get_params_dependent_on_targets(data)
        self.assertTrue(89 <= f['flare_center_x'] <= 179 and 134 <= f['flare_center_y'] <= 268)
        self.assertGreater(flare(**data)['image'].max(), 0)
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp)/'cae.pt'
            torch.save(CAE().state_dict(), file)
            da = OnlineDeepAugmentor(file, 1., 'cpu', 64, resample_scope='batch',
                                     skip_global_flip=True)
            sa = OnlineStyleAugmentor(device='cpu')
            c = recipe('AUGMENT.DEFAULT_FLARE','True','AUGMENT.RANDOM_TEXTURE.PROB','1.0',
                       'AUGMENT.DEEPAUGMENT.PROB','1.0')
            pipeline = StyleBeforeAugment(c, sa, da, workers=1, device='cpu', seed=10)
            calls = []
            for name, mod in [('cae', da.cae), ('style', sa.ghiasi)]:
                mod.register_forward_hook(lambda m, x, y, n=name: calls.append(n))
            try:
                batch = torch.randint(256, (2,3,64,64), dtype=torch.uint8)
                boxes = torch.tensor([[4.,8.,50.,49.]]).repeat(2,1)
                out, targets = next(iter(pipeline.wrap([(batch, {'boundingbox': boxes})])))
                self.assertEqual(calls, ['cae','cae','style'])
                self.assertEqual(da.latent_counts.sum(), 2)
                self.assertEqual(out.dtype, torch.float32)
                self.assertTrue(torch.isfinite(out).all() and out.std() > 0)
                torch.testing.assert_close(targets['boundingbox'], boxes)
            finally:
                pipeline.close()

    def test_local_exposure(self):
        from dataset.transforms.local_exposure import apply_local_exposure_once
        from dataset.transforms.build import build_transforms
        from utils.deepaugment import CAE, OnlineDeepAugmentor
        from utils.style_augment import OnlineStyleAugmentor
        from utils.style_pipeline import StyleBeforeAugment

        def load(path, *opts):
            c = cfg.clone()
            update_config(c, SimpleNamespace(
                cfg=path, opts=['CUDA', 'False', 'PIN_MEMORY', 'False', *opts]))
            return c

        cfg_a = load('configs/active/zznet-S-d2a-random-exposure.yaml')
        cfg_b = load('configs/active/zznet-S-d2b-surface-exposure.yaml')
        self.assertTrue(cfg_a.LOCAL_EXPOSURE.ENABLE)
        self.assertTrue(cfg_b.LOCAL_EXPOSURE.ENABLE)
        self.assertEqual(cfg_a.LOCAL_EXPOSURE.REGION, 'random')
        self.assertEqual(cfg_b.LOCAL_EXPOSURE.REGION, 'surface')
        self.assertFalse(recipe().LOCAL_EXPOSURE.ENABLE)
        for key, value in (
                ('LOCAL_EXPOSURE.REGION', 'bad'),
                ('LOCAL_EXPOSURE.PROB', '1.5'),
                ('LOCAL_EXPOSURE.MIN_REGIONS', '0'),
                ('LOCAL_EXPOSURE.MAX_REGIONS', '3'),
                ('LOCAL_EXPOSURE.MIN_AREA', '0'),
                ('LOCAL_EXPOSURE.SHADOW_GAIN_MIN', '0.8'),
                ('LOCAL_EXPOSURE.SHADOW_GAIN_MAX', '1.2'),
                ('LOCAL_EXPOSURE.HIGHLIGHT_GAIN_MIN', '0.9'),
                ('LOCAL_EXPOSURE.HIGHLIGHT_BIAS_MAX', '1.2'),
                ('LOCAL_EXPOSURE.GAMMA_MIN', '1.3'),
                ('LOCAL_EXPOSURE.DIRECTION_RAMP', '1.0'),
                ('LOCAL_EXPOSURE.KEYPOINT_RADIUS', '0'),
                ('LOCAL_EXPOSURE.GRADIENT_DAMAGE_RATIO', '0'),
                ('DATASET.SURFACE_MASK_DIR', '')):
            with self.assertRaises(ValueError):
                recipe('LOCAL_EXPOSURE.ENABLE', 'True', key, value)
        with self.assertRaises(ValueError):
            load('configs/active/zznet-S-d2b-surface-exposure.yaml',
                 'LOCAL_EXPOSURE.UNDEREXPOSURE_THRESHOLD', '0.99',
                 'LOCAL_EXPOSURE.SATURATION_THRESHOLD', '0.98')

        disabled = load('configs/active/zznet-S-d2b-surface-exposure.yaml',
                        'LOCAL_EXPOSURE.ENABLE', 'False')
        self.assertIsNone(getattr(build_transforms(disabled, is_train=True,
                                                   defer_online=False),
                                  '_local_exposure_transform', None))
        enabled = build_transforms(cfg_b, is_train=True, defer_online=False)
        self.assertIsNotNone(getattr(enabled, '_local_exposure_transform', None))

        rng = np.random.default_rng(123)
        image = rng.integers(0, 256, (448, 448, 3), dtype=np.uint8)
        surface = np.zeros((448, 448), dtype=np.uint8)
        surface[60:210, 50:200] = 1
        surface[210:390, 250:400] = 2
        surface[70:160, 230:330] = 3
        keypoints = np.array([[100, 90], [320, 300], [280, 120],
                              [30, 430], [420, 20]], dtype=np.float32)
        seed = 9917
        out_a, stats_a, details_a = apply_local_exposure_once(
            image, surface, keypoints, cfg_a.LOCAL_EXPOSURE, seed,
            force_trigger=True, return_details=True)
        out_b, stats_b, details_b = apply_local_exposure_once(
            image, surface, keypoints, cfg_b.LOCAL_EXPOSURE, seed,
            force_trigger=True, return_details=True)
        self.assertTrue(stats_a['triggered'] and stats_b['triggered'])
        self.assertEqual(stats_a['region_count'], stats_b['region_count'])
        self.assertEqual(stats_a['faces'], stats_b['faces'])
        self.assertEqual(stats_a['roles'], stats_b['roles'])
        self.assertEqual(stats_a['params'], stats_b['params'])
        self.assertEqual(stats_a['region_area_px'], stats_b['region_area_px'])
        expected_area = int(sum((surface == f).sum() for f in stats_b['faces']))
        self.assertEqual(stats_a['region_area_px'], expected_area)
        self.assertEqual(stats_a['area_shortfall_px'], 0)
        self.assertEqual(stats_b['area_shortfall_px'], 0)
        self.assertEqual(stats_a['outside_support_changed_px'], 0)
        self.assertEqual(stats_b['outside_support_changed_px'], 0)
        self.assertTrue(stats_a['direction_constraint_ok'])
        self.assertTrue(stats_b['direction_constraint_ok'])
        for key in ('saturation_rate', 'underexposure_rate',
                    'gradient_energy_retention', 'keypoint_damage_count',
                    'keypoint_original_damage_count',
                    'keypoint_new_damage_count', 'keypoint_touched_count',
                    'weighted_area_px', 'brightness_change_mean_image',
                    'brightness_change_abs_mean_image',
                    'brightness_change_mean_support',
                    'brightness_change_abs_mean_support',
                    'outside_foreground_weight_px',
                    'outside_foreground_weight_share',
                    'region_compactness_mean', 'region_components_mean'):
            self.assertIn(key, stats_a)
            self.assertIn(key, stats_b)
        self.assertGreater(stats_a['weighted_area_px'], 0.0)
        self.assertGreater(stats_b['weighted_area_px'], 0.0)
        self.assertGreaterEqual(stats_a['outside_foreground_weight_share'], 0.0)
        self.assertLessEqual(stats_a['outside_foreground_weight_share'], 1.0)
        union_a = np.logical_or.reduce(details_a['region_masks'])
        union_b = np.logical_or.reduce(details_b['region_masks'])
        self.assertFalse(np.logical_and(union_a, ~(surface > 0)).any())
        self.assertFalse(np.logical_and(union_b, ~(surface > 0)).any())
        self.assertEqual(union_b.tobytes(), np.logical_or.reduce(
            [surface == f for f in stats_b['faces']]).tobytes())
        self.assertFalse(np.array_equal(out_a, out_b))

        out_a2, stats_a2, _ = apply_local_exposure_once(
            image, surface, keypoints, cfg_a.LOCAL_EXPOSURE, seed,
            force_trigger=True)
        out_b2, stats_b2, _ = apply_local_exposure_once(
            image, surface, keypoints, cfg_b.LOCAL_EXPOSURE, seed,
            force_trigger=True)
        self.assertEqual(out_a.tobytes(), out_a2.tobytes())
        self.assertEqual(out_b.tobytes(), out_b2.tobytes())
        self.assertEqual(stats_a['params'], stats_a2['params'])
        self.assertEqual(stats_b['params'], stats_b2['params'])

        # Forced role and zero-probability path.
        out_h, stats_h, _ = apply_local_exposure_once(
            image, surface, keypoints, cfg_b.LOCAL_EXPOSURE, seed,
            force_trigger=True, force_single_role='highlight')
        self.assertEqual(stats_h['roles'], ['highlight'])
        self.assertEqual(stats_h['region_count'], 1)
        # Pixel-level direction constraints: highlight is an upper envelope,
        # shadow is a lower envelope relative to the input crop.
        self.assertTrue(np.all(out_h.astype(np.int16) >= image.astype(np.int16)))
        out_s, stats_s, _ = apply_local_exposure_once(
            image, surface, keypoints, cfg_b.LOCAL_EXPOSURE, seed,
            force_trigger=True, force_single_role='shadow')
        self.assertEqual(stats_s['roles'], ['shadow'])
        self.assertTrue(np.all(out_s.astype(np.int16) <= image.astype(np.int16)))
        c0 = cfg_b.clone()
        c0.defrost(); c0.LOCAL_EXPOSURE.PROB = 0.0; c0.freeze()
        out0, stats0, _ = apply_local_exposure_once(
            image, surface, keypoints, c0.LOCAL_EXPOSURE, seed)
        self.assertFalse(stats0['triggered'])
        self.assertEqual(out0.tobytes(), image.tobytes())

        # Dataset path isolation: train reads masks when D2 is on; val never.
        from dataset.ROISPEEDPLUSDataset import ROISPEEDPLUSDataset
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / 'speedplusv2' / 'synthetic' / 'labels'
            base.mkdir(parents=True)
            row = ['dummy.jpg'] + ['0'] * 45
            line = ','.join(row) + '\n'
            (base / 'train.csv').write_text(line, encoding='utf-8')
            (base / 'validation.csv').write_text(line, encoding='utf-8')
            c = cfg_b.clone()
            c.defrost()
            c.DATASET.ROOT = tmp
            c.TEST.TEST_CSV = 'synthetic/labels/validation.csv'
            c.freeze()
            train_set = ROISPEEDPLUSDataset(c, split='train')
            val_set = ROISPEEDPLUSDataset(c, split='val')
            test_set = ROISPEEDPLUSDataset(c, split='test')
            self.assertTrue(train_set.local_exposure)
            self.assertIsNotNone(train_set.surface_mask_dir)
            self.assertFalse(val_set.local_exposure)
            self.assertIsNone(val_set.surface_mask_dir)
            self.assertFalse(test_set.local_exposure)
            self.assertIsNone(test_set.surface_mask_dir)

        # Worker pipeline passes the mask, strips it before the model, and logs stats.
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / 'cae.pt'
            torch.save(CAE().state_dict(), file)
            c = load(
                'configs/active/zznet-S-d2b-surface-exposure.yaml',
                'AUGMENT.DEEPAUGMENT.WEIGHTS', str(file),
                'AUGMENT.DEEPAUGMENT.INPUT_SIZE', '64',
                'AUGMENT.DEEPAUGMENT.RESAMPLE_SCOPE', 'batch',
                'AUGMENT.DEEPAUGMENT.RESAMPLE_PROB', '1.0',
                'AUGMENT.RANDOM_TEXTURE.PROB', '0.0',
                'AUGMENT.DEEPAUGMENT.PROB', '0.0')
            da = OnlineDeepAugmentor(
                str(file), 0.0, 'cpu', 64, resample_scope='batch',
                skip_global_flip=True, shift_only=False)
            sa = OnlineStyleAugmentor(device='cpu')
            pipeline = StyleBeforeAugment(c, sa, da, workers=1,
                                          device='cpu', seed=10)
            try:
                batch = torch.randint(256, (2, 3, 64, 64), dtype=torch.uint8)
                boxes = torch.tensor([[4., 8., 50., 49.]]).repeat(2, 1)
                surfaces = torch.zeros((2, 64, 64), dtype=torch.uint8)
                surfaces[:, 8:30, 8:30] = 1
                surfaces[:, 32:58, 32:58] = 2
                keypoints = torch.tensor(
                    [[[0.4, 0.4], [0.7, 0.7], [0.2, 0.2], [0.5, 0.5],
                      [0.3, 0.3], [0.6, 0.6], [0.45, 0.55], [0.55, 0.45],
                      [0.35, 0.65], [0.65, 0.35], [0.5, 0.1]]],
                    dtype=torch.float32).repeat(2, 1, 1)
                out, targets = next(iter(pipeline.wrap([
                    (batch, {'boundingbox': boxes,
                             'surface_map': surfaces,
                             'keypoints': keypoints})])))
                self.assertEqual(out.dtype, torch.float32)
                self.assertTrue(torch.isfinite(out).all())
                self.assertNotIn('surface_map', targets)
                stats = pipeline.stats_since_reset()
                self.assertEqual(stats['images'], 2)
                self.assertIn(stats['triggered'], (0, 1, 2))
                self.assertIn('stack_any_rate', stats)
                self.assertIn('saturation_rate', stats)
            finally:
                pipeline.close()

    def test_viz_state_isolation(self):
        from utils import tb_figures
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / 'cae.pt'
            torch.save(CAE().state_dict(), file)
            c = recipe('AUGMENT.DEFAULT_FLARE', 'True',
                       'AUGMENT.RANDOM_TEXTURE.PROB', '1.0',
                       'AUGMENT.DEEPAUGMENT.PROB', '1.0',
                       'AUGMENT.DEEPAUGMENT.INPUT_SIZE', '64',
                       'AUGMENT.DEEPAUGMENT.RESAMPLE_SCOPE', 'image',
                       'AUGMENT.DEEPAUGMENT.RESAMPLE_PROB', '1.0')
            da = OnlineDeepAugmentor(file, 1., 'cpu', 64, resample_prob=1.0,
                                     resample_scope='image',
                                     skip_global_flip=True)
            sa = OnlineStyleAugmentor(device='cpu')
            da.latent_counts[:] = np.arange(9)
            da._redraw()
            prev_perturbed = da._perturbed
            clean = torch.randn(3, 64, 64)

            random.seed(7)
            np.random.seed(7)
            torch.manual_seed(7)
            py_state = random.getstate()
            np_state = np.random.get_state()
            torch_state = torch.get_rng_state().clone()
            stages = tb_figures.augment_stage_images(
                c, clean, style_aug=sa, deepaug=da, device='cpu')
            self.assertEqual(stages[0][0], 'clean crop')
            self.assertEqual(random.getstate(), py_state)
            after = np.random.get_state()
            self.assertEqual(after[0], np_state[0])
            np.testing.assert_array_equal(after[1], np_state[1])
            self.assertEqual(tuple(after[2:]), tuple(np_state[2:]))
            self.assertTrue(torch.equal(torch.get_rng_state(), torch_state))
            self.assertIs(da._perturbed, prev_perturbed)
            np.testing.assert_array_equal(da.latent_counts, np.arange(9))

    def test_pose_breakdown(self):
        r = np.array([151., 21., 30., 31.])
        t = np.array([2., 15., 1., .1])
        p = np.deg2rad(r) + t
        row = pose_breakdown(p, r, t)
        self.assertEqual((row['fail30'], row['fail150'], row['t_only_count']), (2, 1, 1))
        self.assertEqual(row['t_max_index0'], 1)
        self.assertAlmostEqual(row['tail_contribution'], (p[0] + p[3])/4)
        self.assertAlmostEqual(row['t_only_contribution'], p[1]/4)
        self.assertAlmostEqual(row['other_contribution'], p[2]/4)

    def test_geometry_and_scoring(self):
        xyz = load_tango_3d_keypoints('src/utils/models/tangoPoints.mat')
        K = np.array([[2750.,0,960],[0,2750.,600],[0,0,1.]])
        dist = np.array([-.12,.06,.002,-.001,0.01])
        camera = dict(cameraMatrix=K, distCoeffs=dist)
        rot = Rotation.from_rotvec([.32,-.21,.51])
        q = rot.as_quat()[[3,0,1,2]]
        t = np.array([.38,-.3,6.4])
        px = cv2.projectPoints(xyz, rot.as_rotvec(), t, K, dist)[0].reshape(-1,2)
        np.testing.assert_allclose(px, project_keypoints(q,t,K,dist,xyz).T, atol=.001)
        with tempfile.TemporaryDirectory() as tmp:
            c = recipe('DATASET.ROOT', tmp, 'DATASET.ROI.KEEP_KEYPOINTS','True',
                       'TEST.PNP_RANSAC','True','TEST.HEATMAP_THRESHOLD','100.0',
                       'TRAIN.IMAGES_PER_GPU','1')
            uv = px / [1920,1200]
            for path in (c.TRAIN.TRAIN_CSV, c.TEST.TEST_CSV):
                root = Path(tmp)/c.DATASET.DATANAME
                target = root/path
                target.parent.mkdir(parents=True)
                images = target.parent.parent/'images'
                images.mkdir()
                with target.open('w',newline='') as fh:
                    for name in ('toy.png','toy2.png'):
                        cv2.imwrite(str(images/name), np.zeros((1200,1920), np.uint8))
                        csv.writer(fh).writerow([name, *uv.min(0), *uv.max(0), *q, *t, 0, 0, *uv.ravel()])
            train = get_dataloader(c, 'train').dataset
            with patch('random.uniform', side_effect=lambda lo, hi: lo):
                _, raw = train[0]
            self.assertTrue((raw['keypoints'] >= -1e-6).all())
            self.assertTrue((raw['keypoints'] <= 447/448 + 1e-6).all())
            # 同一极限平移，r 只改变出框点的监督，保留原图像仿射。
            crops = []
            for reflect in ('True', 'False'):
                variant = recipe('DATASET.ROOT', tmp, 'DATASET.ROI.REFLECT_KEYPOINTS', reflect)
                ds = get_dataloader(variant, 'train').dataset
                with patch('random.uniform', side_effect=lambda lo, hi: lo):
                    crops.append(ds[0][1])
            base, no_fold = crops
            for key in ('roi_affine', 'keypoints'):
                torch.testing.assert_close(base[key], no_fold[key])
            outside = (base['keypoints'] > 1).any(dim=1)
            self.assertTrue(outside.any())
            torch.testing.assert_close(base['heatmap'][~outside], no_fold['heatmap'][~outside])
            self.assertGreater(base['heatmap'][outside].max(), no_fold['heatmap'][outside].max())
            loader = get_dataloader(c, 'test')
            images, labels = next(iter(loader))
            gt = labels['keypoints'][0].numpy()
            hm = torch.from_numpy(train.target_generators[0](gt))
            model = HeadEnsemble([Fixed(hm*0.5), Fixed(hm*1.5)])
            torch.testing.assert_close(model(images)[0][0], hm)
            with patch('cv2.solvePnPRansac', side_effect=AssertionError('RANSAC')):
                score = do_valid(0,c,model,loader,camera,xyz,log_dir=tmp,show_progress=False)
            self.assertLess(score, .001)
            mat = loadmat(Path(tmp)/'lightbox'/'per_sample_performance.mat')
            summary(Path(tmp)/'lightbox', 2)
            self.assertLess(mat['dark_error_px'].max(), .05)
            self.assertIn('gt_roi_side_px', mat)
            text = (Path(tmp)/'lightbox'/'mean_performance.txt').read_text()
            self.assertIn('Final Pose [rad]:', text)   # unchanged primary lines
            self.assertIn('E_q* [deg]:', text)
            self.assertIn('F30 [share]:', text)        # severe-failure endpoint
            self.assertIn('PCK@10px', text)            # additive mechanism block
            self.assertIn('J6xF30', text)
            np.testing.assert_allclose(mat['points_original_px'][0], px, atol=.1)
            with patch('cv2.solvePnP',return_value=(False,None,None)), self.assertRaises(RuntimeError):
                do_valid(0,c,model,loader,camera,xyz,show_progress=False)
            self.assertEqual(speed_score(t,-q,t,q,theta_q=.169,theta_t=.002173)[2], 0.)
            t2 = t + [0,0,.005]
            self.assertEqual(speed_score(t2,q,t,q,theta_q=.169,theta_t=.002173)[2],0.)
            self.assertGreater(speed_score(t2,q,t,q,applyThreshold=False)[2],0.)

    def test_shirt_preprocessing(self):
        from tools.diagnostics.audit_spnv3 import check_shirt
        with tempfile.TemporaryDirectory() as tmp:
            xyz_file = Path('src/utils/models/tangoPoints.mat').resolve()
            root = Path(tmp)/'shirtv1'
            K = np.array([[2700.,0,960],[0,2700.,600],[0,0,1.]])
            dist = np.array([-.12,.06,.002,-.001,.01])
            camera = dict(cameraMatrix=K.tolist(), distCoeffs=dist.tolist(),
                          Nu=1920, Nv=1200, ppx=.00001, fx=.027)
            (root/'roe1').mkdir(parents=True)
            (root/'camera.json').write_text(json.dumps(camera))
            label = dict(filename='toy.png', q_vbs2tango_true=[1.,0,0,0],
                         r_Vo2To_vbs_true=[.1,.2,7.])
            (root/'roe1'/'roe1.json').write_text(json.dumps([label]))
            for dom in ('lightbox', 'synthetic'):
                images = root/'roe1'/dom/'images'
                images.mkdir(parents=True)
                cv2.imwrite(str(images/'toy.png'), np.zeros((1200,1920), np.uint8))
            args = ['preprocess.py','--cfg','configs/active/zznet-S-shirt-eval.yaml',
                    '--jsonfile','roe1/roe1.json','--labels-only',
                    'DATASET.ROOT',tmp,'DATASET.DATANAME','shirtv1',
                    'DATASET.KEYPOINTS',str(xyz_file)]
            with patch('sys.argv',args), patch.object(preprocess,'cfg',cfg.clone()):
                preprocess.main()
                with self.assertRaises(FileExistsError):
                    preprocess.main()
            for dom in ('lightbox', 'synthetic'):
                self.assertTrue((root/'roe1'/dom/'labels'/(dom+'.csv')).is_file())
                check_shirt(root,'roe1',dom,1,K,dist,load_tango_3d_keypoints(xyz_file),
                            np.array([1920,1200]))
            c = recipe('DATASET.ROOT',tmp,'DATASET.DATANAME','shirtv1',
                       'TEST.TEST_CSV','roe1/lightbox/labels/lightbox.csv')
            loader = get_dataloader(c, 'test')
            dataset = loader.dataset
            _, raw = dataset[0]
            self.assertEqual(raw['domain'], 'roe1/lightbox')
            self.assertEqual(tuple(dataset[0][0].shape), (3,448,448))
            # End-to-end decode path on a one-frame SHIRT sample.
            from dataset.target_generators import HeatmapGenerator
            hm = torch.from_numpy(HeatmapGenerator(
                [112,112], 11, 2, udp=True, input_size=[448,448],
                reflect_roi=False)(raw['keypoints'].numpy()))
            model = HeadEnsemble([Fixed(hm)])
            cam = load_camera_intrinsics(c.DATASET.CAMERA)
            score = do_valid(0, c, model, loader, cam,
                             load_tango_3d_keypoints(c.DATASET.KEYPOINTS),
                             log_dir=tmp, show_progress=False)
            self.assertLess(score, .001)
            self.assertTrue((Path(tmp)/'roe1'/'lightbox'/'mean_performance.txt').is_file())

    def test_shirt_domain(self):
        self.assertEqual(csv_domain('lightbox/labels/lightbox.csv'), 'lightbox')
        self.assertEqual(csv_domain('roe2/lightbox/labels/lightbox.csv'), 'roe2/lightbox')
        self.assertEqual(csv_domain('lightbox.csv'), 'lightbox.csv')

    def test_shirt_summary_raw(self):
        # SHIRT 的叶目录也叫 lightbox；hil=False 时必须报原始值，不套星号阈值。
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'roe1'/'lightbox'
            path.mkdir(parents=True)
            r = np.array([.1, 2.])
            t = np.array([.01, .5])
            u = np.deg2rad(r)
            pose = u + t
            savemat(path/'per_sample_performance.mat', dict(
                heat_eR=r, heat_eT=t*6., heat_eR_HIL=u, heat_eT_norm_HIL=t,
                heat_pose=pose, final_pose=pose, h_reject=np.zeros(2, bool)))
            savemat(path/'predictions_pose.mat', dict(
                heat_q=np.tile([1.,0,0,0], (2,1)), heat_t=np.zeros((2,3)),
                reject=np.zeros(2, bool)))
            savemat(path/'mean_performance.mat', dict(final_pose=float(pose.mean())))
            rows = summary(path, 2, hil=False)
            self.assertAlmostEqual(rows[1], r.mean())
            with self.assertRaises(AssertionError):
                summary(path, 2, hil=True)

    def test_preprocessing(self):
        with tempfile.TemporaryDirectory() as tmp:
            xyz_file = Path('src/utils/models/tangoPoints.mat').resolve()
            root = Path(tmp)/'speedplusv2'
            (root/'sunlamp').mkdir(parents=True)
            K = np.array([[2700.,0,960],[0,2700.,600],[0,0,1.]])
            dist = np.zeros(5)
            camera = dict(cameraMatrix=K.tolist(), distCoeffs=dist.tolist(),
                          Nu=1920, Nv=1200, ppx=.00001, fx=.027)
            (root/'camera.json').write_text(json.dumps(camera))
            label = dict(filename='toy.png', q_vbs2tango_true=[1.,0,0,0],
                         r_Vo2To_vbs_true=[.1,.2,7.])
            (root/'sunlamp/test.json').write_text(json.dumps([label]))
            args = ['preprocess.py','--cfg','configs/active/zznet-S-baseline.yaml',
                    '--jsonfile','sunlamp/test.json','--labels-only',
                    'DATASET.ROOT',tmp,'DATASET.KEYPOINTS',str(xyz_file)]
            with patch('sys.argv',args), patch.object(preprocess,'cfg',cfg.clone()):
                preprocess.main()
                with self.assertRaises(FileExistsError):
                    preprocess.main()
            self.assertFalse((root/'sunlamp/images_448x448_RGB').exists())
            check_split(root,'sunlamp','test',1,K,dist,load_tango_3d_keypoints(xyz_file),
                        np.array([1920,1200]))

    def test_warmup_and_clip(self):
        class Scalar(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w = torch.nn.Parameter(torch.ones(()))

            def forward(self, x, **kwargs):
                y = self.w * 5
                return y, {'hmap': y.detach()}

        for cap in (0.,1.):
            model = Scalar()
            c = recipe('TRAIN.CLIP_GRAD_NORM',str(cap))
            opt = get_optimizer(c, model)
            lrs = []
            opt.register_step_pre_hook(lambda obj, a, k: lrs.append(obj.param_groups[0]['lr']))
            stats, _ = do_train(0,c,model,[(torch.ones(1),{})]*2,opt)
            self.assertEqual(lrs,[.0005,.001])
            self.assertEqual(stats['clip_fraction'],cap)
            self.assertAlmostEqual(float(model.w.grad), cap or 5., places=5)

    def test_guards(self):
        with self.assertRaises(ValueError):
            list(make_jobs('jr', 'train', [2025]))
        for key, value in [('DATASET.UDP','False'), ('TEST.POSE_PROTOCOL','typo'),
                           ('TRAIN.CLIP_GRAD_NORM','-1.0')]:
            with self.assertRaises(ValueError):
                recipe(key, value)
        with tempfile.TemporaryDirectory() as tmp:
            c = recipe('OUTPUT_DIR',tmp,'TEST.MODEL_FILE','missing.pth')
            best = Path(tmp)/c.EXP_NAME/'model_best.pth.tar'
            best.parent.mkdir()
            best.touch()
            with self.assertRaises(FileNotFoundError):
                resolve_weights(c)


if __name__ == '__main__':
    torch.set_num_threads(4)
    unittest.main(verbosity=2)
