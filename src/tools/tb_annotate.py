"""向已结束的 run 追加 TensorBoard 标注与图像面板（只读推理，不改训练产物）。

用途：冻结基线（`zznet-S_baseline_v1_261213_seed{2025,2026,2027}`）训练时只写了
标量，没有 pipeline 示意、增强阶段和样本预测帧。本工具用 `model_final.pth.tar`
做一次只读前向，把同一套面板补进已有 event 目录。

边界
- 只追加 `results/tensorboard/<category>/<EXP>/` 的事件；不写 tables、不改权重、
  不改 metrics.csv，也不启动训练。
- 图像只来自合成验证集（`TRAIN.VAL_CSV`），不读取任何 HIL 图像。
- 目录里有 `LIVE` 标记时必须显式 `--force`，避免与仍在写入的训练冲突。

用法
    $PY src/tools/tb_annotate.py --exp zznet-S_baseline_v1_261213_seed2025 --force
    $PY src/tools/tb_annotate.py --exp <EXP> --samples 6 --force
    $PY src/tools/tb_annotate.py --exp <EXP> --cfg configs/active/zznet-S-baseline.yaml
"""
from __future__ import annotations

import argparse
import logging
import os
import os.path as osp
import sys

import torch

ROOT = osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__))))
sys.path.insert(0, osp.join(ROOT, 'src'))
_style_path = osp.join(ROOT, 'src', 'style-augmentation-master',
                       'style-augmentation-master')
if osp.isdir(_style_path):
    sys.path.insert(0, _style_path)

from config import cfg, update_config                       # noqa: E402
from dataset import get_dataloader                          # noqa: E402
from nets import build_spnv2                                 # noqa: E402
from utils import tb_figures                                 # noqa: E402
from utils.experiment_paths import record_dir, tensorboard_dir  # noqa: E402
from utils.utils import load_camera_intrinsics, load_tango_3d_keypoints  # noqa: E402

logger = logging.getLogger('tb_annotate')


def parse_args():
    parser = argparse.ArgumentParser(
        description='Backfill TensorBoard annotations and figures for a finished run')
    parser.add_argument('--exp', required=True, help='EXP_NAME of the finished run')
    parser.add_argument('--cfg', default=None,
                        help='fallback config when the run record has no config.yaml')
    parser.add_argument('--samples', type=int, default=6,
                        help='fixed validation samples in the image panel (default 6)')
    parser.add_argument('--weights', default='model_final.pth.tar',
                        help='checkpoint under checkpoints/<EXP>/ (default model_final)')
    parser.add_argument('--force', action='store_true',
                        help='append even when a LIVE marker exists')
    return parser.parse_args()


def _record_paths(exp: str, filename: str):
    """逐 seed run 可能只在类别下有一份汇总记录（`..._v1_261213`），一并尝试。"""
    names = [exp]
    stem = exp.rsplit('_seed', 1)[0]
    if stem and stem != exp:
        names.append(stem)
    return [osp.join(record_dir(ROOT, name), filename) for name in names]


def _merge_cfg(config_path):
    """在 clone 上合并并校验；成功后才替换全局 cfg 的内容。

    没跑过的旧 config.yaml 可能带 `MODEL.BACKBONE.EXTRA:` 这类空节点，
    与当前默认值类型不同，直接 merge 会抛错并留下半合并的全局状态。
    这里失败时全局 cfg 保持原样，可以安全地换下一个候选。
    """
    trial = cfg.clone()
    update_config(trial, type('Args', (), {'cfg': config_path, 'opts': []})())
    # 逐项写回同一个 cfg 对象（其他模块持有它的引用），绕过 yacs 的类型/新键检查：
    # 试用 cfg 已经通过 update_config 的完整校验，这里只需替换内容。
    cfg.defrost()
    cfg.clear()
    for key in list(trial.keys()):
        cfg[key] = trial[key]
    cfg.freeze()


def load_run_cfg(args):
    """优先用 run 自己的 config.yaml；它才是这次训练的真实快照。"""
    candidates = [
        *_record_paths(args.exp, 'config.yaml'),
        args.cfg,
        osp.join(ROOT, 'configs', 'active', 'zznet-S-baseline.yaml'),
    ]
    last_error = None
    for config_path in candidates:
        if not config_path or not osp.isfile(config_path):
            continue
        try:
            _merge_cfg(config_path)
        except Exception as exc:  # noqa: BLE001 - 换下一个候选
            last_error = exc
            logger.warning('skip config %s: %s', config_path, exc)
            continue
        cfg.defrost()
        cfg.EXP_NAME = args.exp
        cfg.freeze()
        logger.info('config: %s', config_path)
        return config_path
    raise SystemExit(f'No usable config for {args.exp}: {last_error}')


def build_model(weight_path, device):
    init_cfg = cfg.clone()
    init_cfg.defrost()
    init_cfg.MODEL.BACKBONE.PRETRAINED = None
    init_cfg.MODEL.PRETRAIN_FILE = None
    init_cfg.freeze()
    model = build_spnv2(init_cfg)
    state = torch.load(weight_path, map_location='cpu')
    if isinstance(state, dict) and 'state_dict' in state:
        state = state['state_dict']
    model.load_state_dict(state, strict=True)
    model = model.to(device).eval()
    logger.info('weights: %s', weight_path)
    return model


def build_augmentors(device):
    """与 train.py 相同的在线增强器，只用来复现增强阶段图。"""
    style_aug = None
    deepaug = None
    if cfg.AUGMENT.ONLINE_TEXTURE:
        from utils.style_augment import OnlineStyleAugmentor
        style_aug = OnlineStyleAugmentor(cfg.AUGMENT.RANDOM_TEXTURE.ALPHA, device)
        logger.info('style augmentor ready (alpha %.2f)',
                    cfg.AUGMENT.RANDOM_TEXTURE.ALPHA)
    if cfg.AUGMENT.DEEPAUGMENT.ENABLE:
        from utils.deepaugment import OnlineDeepAugmentor
        weights = cfg.AUGMENT.DEEPAUGMENT.WEIGHTS
        if not osp.isabs(weights):
            weights = osp.join(ROOT, weights)
        deepaug = OnlineDeepAugmentor(
            weights,
            prob=1.0,
            device=device,
            input_size=cfg.AUGMENT.DEEPAUGMENT.INPUT_SIZE,
            resample_prob=cfg.AUGMENT.DEEPAUGMENT.RESAMPLE_PROB,
            resample_scope=cfg.AUGMENT.DEEPAUGMENT.RESAMPLE_SCOPE,
            skip_global_flip=cfg.AUGMENT.DEEPAUGMENT.SKIP_GLOBAL_FLIP,
            shift_only=cfg.AUGMENT.DEEPAUGMENT.SHIFT_ONLY,
        )
        logger.info('DeepAugment (CAE) ready')
    return style_aug, deepaug


def validation_batch(n, device):
    """前 n 张合成验证样本（无增强）；只读。"""
    loader_cfg = cfg.clone()
    loader_cfg.defrost()
    loader_cfg.TEST.IMAGES_PER_GPU = max(1, int(n))
    loader_cfg.freeze()
    loader = get_dataloader(loader_cfg, split='val', load_labels=True)
    images, targets = next(iter(loader))
    count = min(int(n), images.shape[0])
    return images[:count], {
        'imgpath': list(targets['imgpath'][:count]),
        'keypoints': targets['keypoints'][:count].clone(),
        'quaternion': targets['quaternion'][:count].clone(),
        'translation': targets['translation'][:count].clone(),
        'roi_affine': targets['roi_affine'][:count].clone(),
        'frame': tb_figures.read_frame(
            tb_figures.frame_path(loader.dataset, targets['imgpath'][0])),
    }


def main():
    logging.basicConfig(level=logging.INFO,
                        format='%(levelname)s %(name)s: %(message)s')
    args = parse_args()

    load_run_cfg(args)
    tb_dir = tensorboard_dir(cfg.ROOT, args.exp)
    if not osp.isdir(tb_dir):
        raise SystemExit(f'No TensorBoard directory for {args.exp}: {tb_dir}')
    if osp.exists(osp.join(tb_dir, 'LIVE')) and not args.force:
        raise SystemExit(f'{tb_dir} has a LIVE marker; pass --force to append anyway')

    weight_path = osp.join(cfg.OUTPUT_DIR, args.exp, args.weights)
    if not osp.isabs(weight_path):
        weight_path = osp.join(ROOT, weight_path)
    if not osp.isfile(weight_path):
        raise SystemExit(f'Weight not found: {weight_path}')

    if not (cfg.CUDA and torch.cuda.is_available()):
        raise SystemExit('CUDA is required for the augmentation stages')
    device = torch.device('cuda:0')

    model = build_model(weight_path, device)
    images, targets = validation_batch(args.samples, device)
    logger.info('validation samples: %d', images.shape[0])
    style_aug, deepaug = build_augmentors(device)

    camera = load_camera_intrinsics(cfg.DATASET.CAMERA)
    keypts_true_3D = load_tango_3d_keypoints(cfg.DATASET.KEYPOINTS)

    from torch.utils.tensorboard import SummaryWriter
    writer = SummaryWriter(tb_dir)
    written = []

    def write(label, fn, *a, **kw):
        if tb_figures.safe_write(logger, label, fn, *a, **kw):
            written.append(label)

    try:
        write('custom_scalars', writer.add_custom_scalars,
              tb_figures.custom_scalars_layout())
        write('panel/metrics_guide', writer.add_text,
              'panel/metrics_guide', tb_figures.metrics_guide_text())
        metrics_csv = next((p for p in _record_paths(args.exp, 'metrics.csv')
                            if osp.isfile(p)), None)
        write('panel/run_summary', writer.add_text, 'panel/run_summary',
              tb_figures.run_summary_text(metrics_csv))
        tb_figures.write_hparams(writer, cfg, logger=logger)
        written.append('hparams')
        tb_figures.write_reference_lines(writer, (1, int(cfg.TRAIN.END_EPOCH)), logger)
        written.append('ref/*')

        # 增强阶段图（与训练启动时同一套）
        tb_figures.write_augment_stages(writer, cfg, images, targets,
                                        style_aug=style_aug, deepaug=deepaug,
                                        device=device, logger=logger)
        written.append('viz/augment_stages')

        # 一次前向，同时给 pipeline 图与最终预测帧
        pred = tb_figures.predict_batch(
            model, images, cfg, device=device, camera=camera, xyz=keypts_true_3D,
            quats=targets['quaternion'], trans=targets['translation'],
            rois=targets['roi_affine'])
        frame = targets.get('frame')
        label = 'pipeline/stages'
        if tb_figures.write_pipeline(writer, cfg, logger, frame, images, targets,
                                     pred=pred, step=0):
            written.append(label)
        if tb_figures.write_inference(writer, cfg, logger, images, targets,
                                      pred=pred, step=0):
            written.extend([
                'pipeline/inference/points',
                'pipeline/inference/heatmaps',
                'pipeline/inference/errors',
            ])

        figures = tb_figures.prediction_figures(
            pred, images, targets['keypoints'], targets['imgpath'], cfg, step=0)
        for index, (_tag, fig) in enumerate(figures):
            tag = f'viz/final/sample{index:02d}'
            write(tag, writer.add_figure, tag, fig, 0)
    finally:
        writer.flush()
        writer.close()

    logger.info('appended %d panels to %s', len(written), tb_dir)
    for item in written:
        logger.info('  + %s', item)


if __name__ == '__main__':
    main()
