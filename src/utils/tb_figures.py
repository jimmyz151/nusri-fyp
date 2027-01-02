"""TensorBoard 图与面板：真实图像上的 pipeline、指标说明、增强阶段、预测帧。

设计约束
- 无副作用：每个函数只返回 figure / array / dict，不写 TensorBoard。
  ``train.py`` 与 ``tools/tb_annotate.py`` 决定何时写、写到哪一步，
  因此同一套图既能在线记录，也能回填已结束的 run。
- pipeline 不是抽象框图：取第 1 张真实样本，按 原图 → GT RoI 裁剪 → 448 输入
  → 11 张热图 → 峰值与 EPnP 位姿 逐级标注在同一张图上。
- 图内文字用英文：图在训练进程内由 matplotlib 渲染，服务器不保证有中文字体。
  中文的指标口径写在 ``metrics_guide_text()``，TensorBoard 在浏览器里按 markdown 显示。
- 函数本身可以抛异常（例如 matplotlib 缺字体、缺原图），调用方统一用
  ``safe_write`` / try 包一层，只告警，不影响训练。
"""
from __future__ import annotations

import os
import random
from contextlib import contextmanager
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from matplotlib import patheffects
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

_INK = '#1b2b40'
_INK_SOFT = '#475569'
_GT = '#00d4ff'          # GT 空心圆：青色，避开误差色里的绿
_PRED = '#dc2626'
_REFINED = '#ea580c'
_REPROJ = '#0284c7'
_HM_MARK = '#fff200'     # 热图叉号：饱和黄，比浅青更醒目
_MARK_EDGE = '#111111'

# 关键点误差分级着色：绿=准、橙=偏、红=错。GT 不再用绿色，避免和准点叉号混在一起。
_ERR_OK = '#22c55e'
_ERR_MID = '#f59e0b'
_ERR_BAD = '#dc2626'
_ERR_KNOTS = (4.0, 12.0)   # crop 像素

# 白色描边文字：点在暗背景上也读得清（detectron2 / mmpose 同款做法）。
_HALO = [patheffects.withStroke(linewidth=2.2, foreground='white')]

# README / docs/zznet-knowledge/08_Protocol/research-protocol.md 记录的冻结基线（三种子单模型均值）与第一阶段目标，
# 只用来在曲线上画水平参考线；参考线不参与任何判定。
BASELINE = {
    'lightbox': {'Eq': 3.088, 'Epose': 0.07147, 'fail30': 0.00964},
    'sunlamp': {'Eq': 4.062, 'Epose': 0.09158, 'fail30': 0.01433},
}
TARGET = {
    'lightbox': {'Eq': 2.80, 'fail30': 0.007712},
    'sunlamp': {'Eq': 3.70, 'fail30': 0.011464},
}

PARAMS_TOTAL = 22_725_003
PARAMS_BACKBONE = 21_674_496
PARAMS_HEAD = 1_050_507


# ---------------------------------------------------------------------------
# 图像换算
# ---------------------------------------------------------------------------
def hwc01(image) -> np.ndarray:
    """CHW tensor/array in [0, 1] -> HWC float32 in [0, 1]."""
    if isinstance(image, torch.Tensor):
        image = image.detach().float().cpu().numpy()
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[0] == 3:
        arr = np.moveaxis(arr, 0, -1)
    return np.clip(arr, 0.0, 1.0)


def denormalize(image) -> np.ndarray:
    """ImageNet-normalized CHW -> HWC float32 in [0, 1]."""
    if isinstance(image, torch.Tensor):
        image = image.detach().float().cpu().numpy()
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[0] == 3:
        arr = np.moveaxis(arr, 0, -1)
    return np.clip(arr * _STD + _MEAN, 0.0, 1.0)


def _seed_all(seed: int) -> None:
    seed = int(seed) % (2 ** 31)
    random.seed(seed)
    np.random.seed(seed)


@contextmanager
def preserve_rng(device=None, seed: Optional[int] = None):
    """在退出时恢复 Python/NumPy/Torch/CUDA 的 RNG 状态。

    出图不能推进训练随机流，否则打开图像面板就会改变 epoch 的 shuffle
    顺序、增强抽样或模型随机性。``seed`` 只作用于区间内部。
    """
    dev = torch.device(device) if device is not None else None
    py_state = random.getstate()
    np_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    cuda_states = []
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        if dev is not None and dev.type == 'cuda':
            cuda_states = [(dev, torch.cuda.get_rng_state(dev))]
        else:
            cuda_states = [(torch.device('cuda', i), s)
                           for i, s in enumerate(torch.cuda.get_rng_state_all())]
    if seed is not None:
        _seed_all(seed)
    try:
        yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.set_rng_state(torch_state)
        for cdev, state in cuda_states:
            torch.cuda.set_rng_state(state, cdev)


def short_name(imgpath: str) -> str:
    """Panel title for a sample: file name only, kept short."""
    return os.path.basename(str(imgpath))


def keypoints_to_pixels(keypoints, input_size: Sequence[int]) -> np.ndarray:
    """数据集里的关键点是 crop 内归一化坐标；画图需要 448 像素坐标。"""
    kp = np.asarray(keypoints, dtype=np.float64).reshape(-1, 2)
    size = np.asarray(input_size, dtype=np.float64).reshape(2)
    return kp * size


def heatmap_peaks(heatmaps, input_size: Sequence[int], udp: bool = True) -> np.ndarray:
    """UDP 峰值坐标（输入 crop 像素），与 inference 的诊断口径一致。"""
    from utils.postprocess import heatmap_to_input_pixel

    hm = heatmaps.detach().float().cpu().numpy() if isinstance(heatmaps, torch.Tensor) \
        else np.asarray(heatmaps, dtype=np.float32)
    if hm.ndim == 4:  # 一整批 heatmap：逐样本取峰
        return np.stack([heatmap_peaks(sample, input_size, udp) for sample in hm])
    n, h, w = hm.shape
    idx = hm.reshape(n, -1).argmax(1)
    return heatmap_to_input_pixel(np.stack((idx % w, idx // w), 1),
                                  tuple(input_size), (w, h), udp)


def crop_box_of(affine, input_size: Sequence[int]) -> np.ndarray:
    """crop 反算回原图的框 [x1, y1, x2, y2]（crop_resize 的 sx, sy, ox, oy）。"""
    sx, sy, ox, oy = [float(v) for v in affine]
    w, h = float(input_size[0]), float(input_size[1])
    return np.array([ox, oy, ox + w / sx, oy + h / sy], dtype=np.float64)


def crop_to_frame(points_px, affine) -> np.ndarray:
    """crop 像素 → 原图像素；与 points_to_crop 严格互逆。"""
    sx, sy, ox, oy = [float(v) for v in affine]
    pts = np.asarray(points_px, dtype=np.float64).reshape(-1, 2)
    return np.stack([pts[:, 0] / sx + ox, pts[:, 1] / sy + oy], axis=-1)


def frame_path(dataset, imgpath: str) -> str:
    """数据集里的 ``imgpath`` 只是文件名；拼回原图目录的完整路径。"""
    return os.path.join(getattr(dataset, 'root', ''), getattr(dataset, 'domain', ''),
                        getattr(dataset, 'imagefolder', ''), str(imgpath))


def read_frame(imgpath) -> Optional[np.ndarray]:
    """读取原图（仅训练/回填进程调用），返回 uint8 RGB。

    不缩放：``roi_affine`` 是原图坐标，缩放会让框和点错位。一张 1920x1200
    的 uint8 图约 7 MB，只保留一张，开销可接受。失败返回 None，不打断训练。
    """
    import cv2

    frame = cv2.imread(str(imgpath), cv2.IMREAD_COLOR)
    if frame is None:
        return None
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


# ---------------------------------------------------------------------------
# pipeline：在真实图像上逐级标注
# ---------------------------------------------------------------------------
def error_color(err: float) -> str:
    """按误差分级着色（crop 像素）。"""
    if not np.isfinite(err):
        return _INK_SOFT
    if err <= _ERR_KNOTS[0]:
        return _ERR_OK
    if err <= _ERR_KNOTS[1]:
        return _ERR_MID
    return _ERR_BAD


def _point_labels(ax, points, color, size=6.4, offset=(3.5, 3.0)):
    """给每个关键点标索引：和 mmpose 的 show_kpt_idx 一样，定位到具体点。"""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    for i, (x, y) in enumerate(pts):
        ax.annotate(str(i), xy=(x, y), xytext=offset, textcoords='offset points',
                    fontsize=size, color=color, zorder=9, path_effects=_HALO)


def _stage_axes(fig, gs, index):
    ax = fig.add_subplot(gs[0, index])
    ax.set_axis_off()
    return ax


def _gap_label(ax, text: str):
    """阶段之间的操作标签：列很窄，竖排显示，不画箭头以免和文字重叠。"""
    ax.set_axis_off()
    ax.text(0.5, 0.5, text, rotation=90, ha='center', va='center',
            fontsize=6.6, color='#64748b', linespacing=1.3)


def pipeline_figure(cfg, frame: Optional[np.ndarray], crop_img, gt_px: np.ndarray,
                    affine, pred_px: Optional[np.ndarray] = None,
                    heatmap=None, pose: Optional[Dict[str, Any]] = None,
                    title: Optional[str] = None,
                    params: Optional[Dict[str, Any]] = None,
                    dpi: int = 120) -> Figure:
    """同一张样本的四级流水线：原图 → 448 输入 → 热图 → 峰值与 EPnP。

    ``gt_px`` / ``pred_px`` 都是 448 crop 像素；``affine`` 是
    ``crop_resize`` 返回的 ``(sx, sy, ox, oy)``，用于把框和点画回原图。
    """
    in_w = int(cfg.DATASET.INPUT_SIZE[0])
    in_h = int(cfg.DATASET.INPUT_SIZE[1])
    total = int((params or {}).get('total', PARAMS_TOTAL))

    fig = Figure(figsize=(17.4, 5.0), dpi=dpi)
    gs = fig.add_gridspec(1, 7,
                          width_ratios=[1.6, 0.26, 1.0, 0.26, 1.0, 0.26, 1.0],
                          left=0.012, right=0.988, top=0.845, bottom=0.105,
                          wspace=0.0)

    frame_ax = _stage_axes(fig, gs, 0)
    ax_in = _stage_axes(fig, gs, 2)
    ax_hm = _stage_axes(fig, gs, 4)
    ax_out = _stage_axes(fig, gs, 6)

    # ---------- 1 · 原图 + GT 点 + 两个框 ----------
    box = crop_box_of(affine, (in_w, in_h))
    if frame is not None:
        fh, fw = frame.shape[:2]
        frame_ax.imshow(frame, interpolation='nearest')
        frame_ax.set_box_aspect(fh / fw)
        raw = crop_to_frame(gt_px, affine)
        frame_ax.add_patch(Rectangle(
            (raw[:, 0].min(), raw[:, 1].min()),
            max(raw[:, 0].max() - raw[:, 0].min(), 1.0),
            max(raw[:, 1].max() - raw[:, 1].min(), 1.0),
            fill=False, edgecolor=_GT, linewidth=0.9,
            linestyle=(0, (4, 2)), zorder=5))
        frame_ax.add_patch(Rectangle(
            (box[0], box[1]), box[2] - box[0], box[3] - box[1],
            fill=False, edgecolor=_PRED, linewidth=1.7, zorder=6))
        frame_ax.scatter(raw[:, 0], raw[:, 1], s=15, c=_GT, marker='o',
                         linewidths=0.8, zorder=7)
        frame_ax.annotate('GT 11-pt box', xy=(raw[:, 0].min(), raw[:, 1].min()),
                          xytext=(4, -10), textcoords='offset points',
                          fontsize=6.6, color=_GT, zorder=8, path_effects=_HALO)
        frame_ax.annotate('crop x1.2', xy=(box[2], box[3]),
                          xytext=(-40, 4), textcoords='offset points',
                          fontsize=6.6, color=_PRED, zorder=8, path_effects=_HALO)

        # 目标只占整幅的一小块：右上角放一个等比的裁剪放大，避免只看小点
        zoom = frame_ax.inset_axes([0.635, 0.635, 0.35, 0.35])
        x0, y0 = int(max(box[0], 0)), int(max(box[1], 0))
        x1, y1 = int(min(np.ceil(box[2]), fw)), int(min(np.ceil(box[3]), fh))
        if x1 > x0 and y1 > y0:
            zoom.imshow(frame[y0:y1, x0:x1], interpolation='nearest')
            zoom.scatter(raw[:, 0] - x0, raw[:, 1] - y0, s=9, c=_GT,
                         linewidths=0.6, zorder=4)
            zoom.set_xticks([])
            zoom.set_yticks([])
            for side in zoom.spines.values():
                side.set_edgecolor(_PRED)
                side.set_linewidth(0.9)
            zoom.set_facecolor('white')
            frame_ax.indicate_inset_zoom(zoom, edgecolor=_PRED, alpha=0.85,
                                         linewidth=0.9)

        frame_ax.set_title('1 · frame: GT points, GT box, 1.2x crop box (zoom)',
                           fontsize=8.6, color=_INK, pad=5)
    else:
        frame_ax.text(0.5, 0.5, 'original frame unavailable', ha='center',
                      va='center', fontsize=8, color=_INK_SOFT)
        frame_ax.set_title('1 · frame', fontsize=8.6, color=_INK, pad=5)

    # ---------- 2 · 448 网络输入 ----------
    ax_in.imshow(hwc01(crop_img), interpolation='nearest')
    ax_in.scatter(gt_px[:, 0], gt_px[:, 1], s=26, facecolors='none',
                  edgecolors=_GT, linewidths=1.2, zorder=4)
    _point_labels(ax_in, gt_px, 'white')
    ax_in.set_box_aspect(1.0)
    ax_in.set_title(f'2 · {in_w} x {in_h} input + GT index',
                    fontsize=8.6, color=_INK, pad=5)

    # ---------- 3 · 热图 ----------
    ax_hm.imshow(hwc01(crop_img), interpolation='nearest')
    if heatmap is not None:
        hm = heatmap.detach().float().cpu().numpy() if isinstance(heatmap, torch.Tensor) \
            else np.asarray(heatmap, dtype=np.float32)
        if hm.ndim == 3:
            hm = hm.max(0)
        im = ax_hm.imshow(hm, cmap='inferno', alpha=0.6, interpolation='bilinear',
                          extent=(0, in_w, in_h, 0), zorder=2)
        # 色标放进面板内部：用独立 inset 轴，避免把第 3 格挤小
        cax = ax_hm.inset_axes([0.86, 0.04, 0.10, 0.34])
        cbar = fig.colorbar(im, cax=cax)
        cbar.ax.tick_params(labelsize=5.5, length=1.5, pad=1)
        cbar.outline.set_linewidth(0.4)
        ax_hm.text(0.02, 0.98, 'max over 11 channels', transform=ax_hm.transAxes,
                   va='top', fontsize=6.4, color='white', zorder=5,
                   path_effects=_HALO)
    if pred_px is not None:
        _draw_crosses(ax_hm, pred_px, _HM_MARK, size=54, lw=2.4)
    ax_hm.set_box_aspect(1.0)
    ax_hm.set_title('3 · 11 heatmaps, 112 x 112, sigma 2',
                    fontsize=8.6, color=_INK, pad=5)

    # ---------- 4 · 峰值 + EPnP ----------
    ax_out.imshow(hwc01(crop_img), interpolation='nearest')
    ax_out.scatter(gt_px[:, 0], gt_px[:, 1], s=26, facecolors='none',
                   edgecolors=_GT, linewidths=1.2, zorder=4)
    if pred_px is not None:
        err = np.linalg.norm(pred_px - gt_px, axis=1)
        for (gx, gy), (px, py), e in zip(gt_px, pred_px, err):
            ax_out.plot([gx, px], [gy, py], color=error_color(e),
                        linewidth=0.9, alpha=0.95, zorder=3)
        ax_out.scatter(pred_px[:, 0], pred_px[:, 1], s=24, c=_PRED, marker='x',
                       linewidths=1.2, zorder=5)
        _point_labels(ax_out, pred_px, 'white', offset=(3.0, -9.0))
        note = (f'peak err  mean {err.mean():.1f} / max {err.max():.1f} px\n'
                f'line colour: green <= {_ERR_KNOTS[0]:.0f} px, '
                f'amber <= {_ERR_KNOTS[1]:.0f} px, red beyond')
        if pose and np.isfinite(pose.get('Eq', float('nan'))):
            note += f"\nEPnP  E_q* {pose['Eq']:.2f} deg"
            if 'Et' in pose and np.isfinite(pose['Et']):
                note += f", E_t* {pose['Et']:.4f}"
        ax_out.text(0.03, 0.03, note, transform=ax_out.transAxes, va='bottom',
                    fontsize=6.6, color=_INK, zorder=6, linespacing=1.35,
                    bbox=dict(fc='white', ec='#cbd5e1', lw=0.4, alpha=0.88,
                              boxstyle='round,pad=0.35'))
    ax_out.set_box_aspect(1.0)
    ax_out.set_title('4 · UDP peaks + plain EPnP pose',
                     fontsize=8.6, color=_INK, pad=5)

    _gap_label(fig.add_subplot(gs[0, 1]), 'GT box -> square x1.2 -> warp')
    _gap_label(fig.add_subplot(gs[0, 3]), 'ViT-S/16 -> heatmap head')
    _gap_label(fig.add_subplot(gs[0, 5]), 'peak -> affine -> EPnP')

    head = title or 'zznet-S pipeline on one validation sample'
    fig.text(0.012, 0.955, head, fontsize=10.5, color=_INK,
             fontweight='bold', va='center')
    fig.text(0.012, 0.045,
             f'one forward pass, all 11 points, no filtering, no RANSAC  ·  '
             f'params {total:,}  ·  stages 1-2 model-free, stages 3-4 from the current weights',
             fontsize=7.0, color=_INK_SOFT, va='center')
    return fig


def write_pipeline(writer, cfg, logger, frame, images, targets,
                   pred: Optional[Dict[str, Any]] = None, step: int = 0,
                   tag: str = 'pipeline/stages',
                   params: Optional[Dict[str, Any]] = None) -> bool:
    """把第 1 张样本的四级流水线写进 TensorBoard。"""
    try:
        gt_px = keypoints_to_pixels(targets['keypoints'][0], cfg.DATASET.INPUT_SIZE)
        rois = targets.get('roi_affine')
        affine = rois[0].tolist() if rois is not None else [1.0, 1.0, 0.0, 0.0]
        pred_px = None if pred is None else np.asarray(pred['peaks'])[0]
        heatmap = None if pred is None else pred['heatmaps'][0]
        pose = None if pred is None else pred['pose'][0]
        title = None
        if 'imgpath' in targets:
            title = (f'zznet-S pipeline on {short_name(targets["imgpath"][0])} '
                     f'(epoch {step})')
        fig = pipeline_figure(cfg, frame, images[0], gt_px, affine,
                              pred_px=pred_px, heatmap=heatmap, pose=pose,
                              title=title, params=params)
    except Exception as exc:  # noqa: BLE001 - 出图失败不影响训练
        if logger is not None:
            logger.warning(f'TensorBoard pipeline figure skipped: {exc}')
        return False
    return safe_write(logger, tag, writer.add_figure, tag, fig, step)


# ---------------------------------------------------------------------------
# 推理细节：四层点 / 热图切片 / 三段误差，各一张大图
# ---------------------------------------------------------------------------
def _heatmap_scale(cfg, heatmap) -> Tuple[float, float]:
    """热图 1 像素在 crop 像素里对应的步长（与 UDP 解码一致）。"""
    h, w = heatmap.shape[-2:]
    in_w, in_h = [float(v) for v in cfg.DATASET.INPUT_SIZE]
    if bool(cfg.DATASET.UDP):
        return (in_w - 1.0) / max(w - 1.0, 1.0), (in_h - 1.0) / max(h - 1.0, 1.0)
    return in_w / w, in_h / h


def _peak_index(heatmap) -> np.ndarray:
    """每个通道的整数 argmax，返回 [K, 2] 的 (x, y) 热图像素坐标。"""
    hm = np.asarray(heatmap, dtype=np.float32)
    k, h, w = hm.shape
    idx = hm.reshape(k, -1).argmax(1)
    return np.stack((idx % w, idx // w), axis=-1)


def legend_line(color, marker, label):
    """图例句柄：不依赖画布，直接构造 Line2D。"""
    from matplotlib.lines import Line2D
    return Line2D([], [], color=color, marker=marker, linestyle='none',
                  markersize=5.0, label=label)


_INFERENCE_FOOTNOTE = (
    'strict spnv3: every heatmap peak, UDP/DARK sub-pixel, '
    'plain EPnP on all 11 points, no filtering, no RANSAC')


def _as_heatmap(heatmap) -> Optional[np.ndarray]:
    if heatmap is None:
        return None
    if isinstance(heatmap, torch.Tensor):
        return heatmap.detach().float().cpu().numpy()
    return np.asarray(heatmap, dtype=np.float32)


def _inference_bundle(cfg, crop_img, gt_px: np.ndarray, pred: Dict[str, Any],
                      heatmap=None) -> Dict[str, Any]:
    """同一帧推理细节的共用中间量；三张大图都从这里取。"""
    peak = np.asarray(pred['peaks'][0], dtype=np.float64)
    refined = pred.get('refined', [None])[0]
    reproj = pred.get('reproj', [None])[0]
    pose = (pred.get('pose') or [None])[0]
    err_peak = np.linalg.norm(peak - gt_px, axis=1)
    err_dark = (np.linalg.norm(refined - gt_px, axis=1)
                if refined is not None else np.full(len(peak), np.nan))
    err_reproj = (np.linalg.norm(reproj - refined, axis=1)
                  if (reproj is not None and refined is not None)
                  else np.full(len(peak), np.nan))
    return {
        'crop': crop_img,
        'gt_px': np.asarray(gt_px, dtype=np.float64),
        'peak': peak,
        'refined': refined,
        'reproj': reproj,
        'pose': pose,
        'err_peak': err_peak,
        'err_dark': err_dark,
        'err_reproj': err_reproj,
        'heatmap': _as_heatmap(heatmap),
        'cfg': cfg,
    }


def _inference_header(fig, title: str, footnote: Optional[str] = None) -> None:
    fig.text(0.018, 0.965, title, fontsize=13.0, color=_INK,
             fontweight='bold', va='center')
    fig.text(0.018, 0.028, footnote or _INFERENCE_FOOTNOTE,
             fontsize=8.4, color=_INK_SOFT, va='center')


def inference_points_figure(bundle: Dict[str, Any], title: Optional[str] = None,
                            footnote: Optional[str] = None,
                            dpi: int = 130) -> Figure:
    """大图 1：crop 上的 GT / argmax / DARK / EPnP 重投影四层点。"""
    gt_px = bundle['gt_px']
    peak = bundle['peak']
    refined = bundle['refined']
    reproj = bundle['reproj']
    pose = bundle['pose']
    err_peak = bundle['err_peak']
    err_dark = bundle['err_dark']

    fig = Figure(figsize=(10.4, 10.8), dpi=dpi)
    ax = fig.add_axes([0.06, 0.12, 0.88, 0.78])
    ax.set_axis_off()
    ax.imshow(hwc01(bundle['crop']), interpolation='nearest')
    ax.scatter(gt_px[:, 0], gt_px[:, 1], s=78, facecolors='none',
               edgecolors=_GT, linewidths=1.8, zorder=5)
    _point_labels(ax, gt_px, _GT, size=9.0, offset=(5.0, 4.0))
    ax.scatter(peak[:, 0], peak[:, 1], s=62, c=_PRED, marker='x',
               linewidths=1.7, zorder=6)
    if refined is not None:
        ax.scatter(refined[:, 0], refined[:, 1], s=48, c=_REFINED, marker='+',
                   linewidths=1.5, zorder=7)
    if reproj is not None:
        ax.scatter(reproj[:, 0], reproj[:, 1], s=56, facecolors='none',
                   edgecolors=_REPROJ, marker='^', linewidths=1.4, zorder=8)
    handles = [
        legend_line(_GT, 'o', 'GT (expected)'),
        legend_line(_PRED, 'x', 'argmax peak'),
        legend_line(_REFINED, '+', 'after UDP/DARK'),
        legend_line(_REPROJ, '^', 'EPnP reprojection'),
    ]
    ax.legend(handles=handles, loc='upper left', bbox_to_anchor=(0.0, -0.015),
              ncol=4, fontsize=9.0, frameon=False, handletextpad=0.35,
              columnspacing=1.2, borderpad=0.2, labelspacing=0.35)
    ax.set_title('per-point reasoning (crop px, all 11 points kept)',
                 fontsize=11.0, color=_INK, pad=8)

    summary = (f'peak  mean {np.nanmean(err_peak):.2f} / max {np.nanmax(err_peak):.2f} px\n'
               f'DARK  mean {np.nanmean(err_dark):.2f} px')
    if pose and np.isfinite(pose.get('Eq', float('nan'))):
        summary += f"\nE_q* {pose['Eq']:.2f} deg"
        if 'Et' in pose and np.isfinite(pose.get('Et', float('nan'))):
            summary += f"   E_t* {pose['Et']:.4f}"
    ax.text(0.02, 0.98, summary, transform=ax.transAxes, va='top', fontsize=10.0,
            color=_INK, zorder=9, linespacing=1.4,
            bbox=dict(fc='white', ec='#cbd5e1', lw=0.5, alpha=0.92,
                      boxstyle='round,pad=0.4'))
    _inference_header(fig, title or 'inference detail · points', footnote)
    return fig


def inference_heatmaps_figure(bundle: Dict[str, Any], title: Optional[str] = None,
                              footnote: Optional[str] = None,
                              dpi: int = 130) -> Figure:
    """大图 2：11 个 argmax 周围 25×25 热图切片。"""
    peak = bundle['peak']
    refined = bundle['refined']
    err_peak = bundle['err_peak']
    hm = bundle['heatmap']
    cfg = bundle['cfg']

    fig = Figure(figsize=(14.2, 11.4), dpi=dpi)
    gs = fig.add_gridspec(3, 4, left=0.03, right=0.985, top=0.88, bottom=0.07,
                          wspace=0.10, hspace=0.28)
    if hm is None:
        fig.text(0.5, 0.5, 'heatmaps unavailable', ha='center', va='center',
                 fontsize=12.0, color=_INK_SOFT)
    else:
        step_x, step_y = _heatmap_scale(cfg, hm)
        idx = _peak_index(hm)
        pad = 12
        n_tiles = min(int(hm.shape[0]), 12)
        for k in range(n_tiles):
            row, col = divmod(k, 4)
            tile = fig.add_subplot(gs[row, col])
            cx, cy = idx[k]
            y0, y1 = max(cy - pad, 0), min(cy + pad + 1, hm.shape[-2])
            x0, x1 = max(cx - pad, 0), min(cx + pad + 1, hm.shape[-1])
            patch = hm[k, y0:y1, x0:x1]
            tile.imshow(patch, cmap='inferno', interpolation='nearest',
                        extent=(x0 * step_x, x1 * step_x, y1 * step_y, y0 * step_y),
                        aspect='equal')
            _draw_crosses(tile, peak[k], _HM_MARK, size=90, lw=2.6)
            if refined is not None:
                tile.scatter([refined[k, 0]], [refined[k, 1]], s=70, c='#f8fafc',
                             marker='+', linewidths=2.2, zorder=6,
                             edgecolors=_MARK_EDGE)
            tile.set_xticks([])
            tile.set_yticks([])
            tile.set_title(f'k{k}   {err_peak[k]:.1f} px', fontsize=11.0,
                           color=error_color(err_peak[k]), pad=4)
            for side in tile.spines.values():
                side.set_linewidth(1.1)
                side.set_edgecolor(error_color(err_peak[k]))
        for k in range(n_tiles, 12):
            fig.add_subplot(gs[k // 4, k % 4]).set_axis_off()
        fig.text(0.03, 0.915,
                 'each tile: 25 x 25 patch around the argmax, '
                 'x = integer peak, + = after DARK',
                 fontsize=9.4, color=_INK_SOFT, ha='left', va='center')
    _inference_header(fig, title or 'inference detail · heatmaps', footnote)
    return fig


def inference_errors_figure(bundle: Dict[str, Any], title: Optional[str] = None,
                            footnote: Optional[str] = None,
                            dpi: int = 130) -> Figure:
    """大图 3：逐点 peak / DARK / 重投影三段误差。"""
    err_peak = bundle['err_peak']
    err_dark = bundle['err_dark']
    err_reproj = bundle['err_reproj']

    fig = Figure(figsize=(11.6, 8.6), dpi=dpi)
    ax_bar = fig.add_axes([0.10, 0.12, 0.84, 0.76])
    k = len(err_peak)
    ys = np.arange(k)
    h = 0.26
    ax_bar.barh(ys - h, err_peak, height=h, color=_PRED, label='peak (pre-DARK)')
    ax_bar.barh(ys, err_dark, height=h, color=_REFINED, label='after DARK')
    ax_bar.barh(ys + h, err_reproj, height=h, color=_REPROJ,
                label='EPnP reprojection')
    ax_bar.set_yticks(ys)
    ax_bar.set_yticklabels([f'k{i}' for i in range(k)], fontsize=11.0)
    ax_bar.invert_yaxis()
    ax_bar.tick_params(axis='x', labelsize=10.0, length=3)
    ax_bar.set_xlabel('error in crop pixels', fontsize=11.0, color=_INK_SOFT)
    for knot in _ERR_KNOTS:
        ax_bar.axvline(knot, color='#94a3b8', linewidth=0.9, linestyle=(0, (3, 3)))
    ax_bar.grid(axis='x', color='#e2e8f0', linewidth=0.8, alpha=0.8)
    ax_bar.set_axisbelow(True)
    for side in ('top', 'right'):
        ax_bar.spines[side].set_visible(False)
    ax_bar.legend(fontsize=10.0, frameon=False, loc='lower right')
    ax_bar.set_title('per-point error: localisation vs reprojection',
                     fontsize=11.0, color=_INK, pad=8)
    _inference_header(fig, title or 'inference detail · errors', footnote)
    return fig


def inference_figures(cfg, crop_img, gt_px: np.ndarray, pred: Dict[str, Any],
                      heatmap=None, title: Optional[str] = None,
                      footnote: Optional[str] = None,
                      dpi: int = 130) -> List[Tuple[str, Figure]]:
    """推理细节拆成三张大图：四层点、热图切片、逐点误差。"""
    bundle = _inference_bundle(cfg, crop_img, gt_px, pred, heatmap=heatmap)
    base = title or 'inference detail'
    return [
        ('pipeline/inference/points',
         inference_points_figure(bundle, title=f'{base} · points',
                                 footnote=footnote, dpi=dpi)),
        ('pipeline/inference/heatmaps',
         inference_heatmaps_figure(bundle, title=f'{base} · heatmaps',
                                   footnote=footnote, dpi=dpi)),
        ('pipeline/inference/errors',
         inference_errors_figure(bundle, title=f'{base} · errors',
                                 footnote=footnote, dpi=dpi)),
    ]


def write_inference(writer, cfg, logger, images, targets,
                    pred: Optional[Dict[str, Any]] = None, step: int = 0) -> bool:
    """写三张推理细节大图（与 pipeline 用同一张样本）。"""
    if pred is None or pred.get('pose') is None:
        return False
    try:
        gt_px = keypoints_to_pixels(targets['keypoints'][0], cfg.DATASET.INPUT_SIZE)
        title = 'inference detail'
        if 'imgpath' in targets:
            title = f'inference detail on {short_name(targets["imgpath"][0])} (epoch {step})'
        figures = inference_figures(cfg, images[0], gt_px, pred,
                                    heatmap=pred['heatmaps'][0], title=title)
    except Exception as exc:  # noqa: BLE001
        if logger is not None:
            logger.warning(f'TensorBoard inference figure skipped: {exc}')
        return False
    ok = True
    for tag, fig in figures:
        if not safe_write(logger, tag, writer.add_figure, tag, fig, step):
            ok = False
    return ok


# ---------------------------------------------------------------------------
# 文本面板
# ---------------------------------------------------------------------------
def metrics_guide_text() -> str:
    """TensorBoard TEXT 面板：单位、方向、口径，以及每类图在做什么。"""
    return '\n'.join([
        '### zznet-S TensorBoard 指标口径',
        '',
        '主指标是 `E_q*`（度，越小越好）；可靠性主指标是 `fail30`（原始角误差 >30° 的占比）。',
        '位姿级结论必须同时看 `E_t*` 与 `E_pose*`。GT RoI 下平移由裁剪框决定，`E_t*` 不作独立判据。',
        '',
        '| tag | 含义 | 单位 | 方向 |',
        '| --- | --- | --- | --- |',
        '| `val/heat_eR` | 合成验证 `E_q*` | 度 | ↓ |',
        '| `val/heat_eT_norm_HIL` | 合成验证 `E_t*` | 无量纲 | ↓ |',
        '| `val/heat_pose` | 合成验证 `eR + eT` 原始组合 | 弧度+无量纲 | ↓ |',
        '| `val/final_pose` | 合成验证 `E_pose*` | 无量纲 | ↓ |',
        '| `val/heat_fail30` | 原始角误差 >30° 的占比 | 份额 0–1 | ↓ |',
        '| `val/heat_median_eR` | 原始角误差中位数 | 度 | ↓ |',
        '| `val/reject` | 被拒识样本数（本协议恒为 0） | 个 | ↓ |',
        '| `train/hmap` | 训练热图 MSE | 损失 | 先降后平 |',
        '| `train/grad_norm` | 裁剪前全局梯度范数 | - | 观察 |',
        '| `train/clip_fraction` | 触发梯度裁剪的 batch 占比 | 份额 | ↓ |',
        '| `train/roi_outside` | 真值点落在裁剪框外的比例 | 份额 | 观察 |',
        '| `augment/cae_images` | 本 epoch 经过 CAE 的图像数 | 张 | 观察 |',
        '| `augment/cae_option5` | CAE 潜变量第 5 类（全局翻转）次数 | 次 | 观察 |',
        '| `augment/d2_trigger_rate` | D2 局部曝光触发率（触发图像 / 全部图像） | 份额 | 观察 |',
        '| `augment/d2_saturation_rate` | D2 触发图 ROI 饱和（≥0.98）像素份额 | 份额 | ↓ |',
        '| `augment/d2_underexposure_rate` | D2 触发图 ROI 欠曝（≤0.02）像素份额 | 份额 | ↓ |',
        '| `augment/d2_gradient_retention` | D2 前后梯度能量比（保留率） | 比值 | 接近 1 |',
        '| `augment/d2_keypoint_damage` | 触发图平均受损关键点邻域数（饱和/欠曝/局部二维梯度损伤） | 个/图 | ↓ |',
        '| `augment/d2_keypoint_original_damage` | 输入原始图像中已饱和/欠曝的关键点邻域数 | 个/图 | 观察 |',
        '| `augment/d2_keypoint_new_damage` | D2 新增损坏（原始未损坏、处理后损坏）的关键点邻域数 | 个/图 | ↓ |',
        '| `augment/d2_keypoint_touched` | 触发图平均被软掩码覆盖的关键点邻域数 | 个/图 | 观察 |',
        '| `augment/d2_weighted_area_px` | 归一化后软权重总和（加权扰动面积） | px | 观察 |',
        '| `augment/d2_brightness_abs_mean_support` | 支撑内实际亮度绝对变化均值 | 0–1 | 观察 |',
        '| `augment/d2_outside_foreground_weight_share` | 机身前景外软权重占总软权重的份额 | 份额 | ↓ |',
        '| `augment/d2_region_area_frac` | 触发图扰动区域面积 / RoI | 份额 | 观察 |',
        '| `augment/d2_region_compactness` | 扰动区域紧致度均值（4πA/P²） | 无量纲 | 观察 |',
        '| `augment/d2_region_components` | 扰动区域连通域个数均值 | 个 | 观察 |',
        '| `augment/d2_stack_*` | D2 触发图中与 style/DeepAugment/RC_mix/任意增强叠加的份额 | 份额 | 观察 |',
        '| `augment/d2_direction_violation_rate` | 阴影/高光方向约束未满足的触发图份额 | 份额 | ↓ |',
        '| `augment/d2_outside_support_changed_px` | 软掩码支撑外被改动的像素数（应为 0） | px | ↓ |',
        '| `augment/d2_highlight_count` | 本 epoch 含高光表面的样本数 | 个 | 观察 |',
        '| `augment/d2_reflectance_nonzero_rate` | 非零反射残差样本 / 全部训练图 | 份额 | 观察 |',
        '| `augment/d2_reflectance_rms` | 高光样本反射残差 RMS | 0–1 | 观察 |',
        '| `augment/d2_reflectance_abs_mean` | 高光支撑内反射残差平均绝对值 | 0–1 | 观察 |',
        '| `augment/d2_reflectance_conservation_error` | 高光支撑内每通道残差均值绝对值 | 0–1 | 接近 0 |',
        '| `augment/d2_highlight_saturation_rate` | 高光支撑内最终图像饱和份额 | 份额 | 观察 |',
        '| `augment/d2_reflectance_A_mean` | 高光支撑内有效反射调整空间 A 均值 | 0–1 | 观察 |',
        '| `opt/lr` | 学习率（warmup 1 + cosine） | - | - |',
        '| `perf/ms_per_batch` | 每 batch 训练耗时 | ms | ↓ |',
        '| `perf/epoch_seconds` | 每 epoch 训练耗时 | s | ↓ |',
        '',
        '**参考线**　`ref/baseline/*` 是三 seed 冻结基线（Lightbox 3.088° / Sunlamp 4.062°），'
        '`ref/target/*` 是第一阶段目标（≤2.80° / ≤3.70°，fail30 相对下降 20%）。',
        '参考线是常数，只用于目测差距，不参与任何判定。',
        '',
        '**面板**　`Accuracy` 与 `Reliability` 用合成验证曲线；`probe/*` 只在开启 target-domain probe 时出现，'
        '是监控值，不是上报数字。上报数字来自三域全量测试（`results/tables/`）。',
        '',
        '**图像**　默认关闭（`TRAIN.TB_IMAGES False`），只保留标量曲线用于训练监督；需要时再显式打开。'
        '打开后 `pipeline/stages` 把同一张验证样本按 原图→GT 裁剪→448 输入→11 张热图→峰值与 EPnP '
        '四级画在一起；`pipeline/inference/points`、`pipeline/inference/heatmaps`、'
        '`pipeline/inference/errors` 分别是四层点、11 个热图切片、逐点三段误差；'
        '`viz/augment_stages` 是同一张图的增强各阶段；`viz/val/sampleNN` 是固定验证样本'
        '随 epoch 的预测演变（拖动 step 查看）；`viz/final/sampleNN` 是上报权重补的最终帧。'
        '全部只来自合成验证集，不读取任何 HIL 图像。',
    ])


def run_summary_text(metrics_csv: Optional[str], max_columns: int = 9) -> str:
    """把 `experiments/<cat>/<EXP>/metrics.csv` 渲染成一张 markdown 表。

    兼容两种现有格式：`domain,seed,head,metric,value`（baseline_s 的汇总表，取
    `seed=mean` 的行）与 `domain,head,metric,value`。列名按首次出现顺序保留，
    某个域缺该指标时写 `missing`，不补零。
    """
    lines = ['### 全量测试汇总（metrics.csv）', '']
    if not metrics_csv or not os.path.isfile(metrics_csv):
        lines.append('`missing`：没有找到 metrics.csv。')
        return '\n'.join(lines)

    import csv as _csv

    with open(metrics_csv, newline='') as f:
        reader = _csv.reader(f)
        header = next(reader, None)
        if not header:
            lines.append('`missing`：metrics.csv 没有表头。')
            return '\n'.join(lines)
        header = [h.strip() for h in header]
        records = [dict(zip(header, (cell.strip() for cell in row)))
                   for row in reader if len(row) == len(header)]
    if not records:
        lines.append('`missing`：metrics.csv 没有数据行。')
        return '\n'.join(lines)

    mean_rows = [r for r in records if r.get('seed', 'mean') in ('', 'mean')]
    chosen = mean_rows or records

    table: Dict[str, Dict[str, str]] = {}
    columns: List[str] = []
    for row in chosen:
        domain = row.get('domain', '?')
        metric = row.get('metric')
        value = row.get('value', row.get('val'))
        if not metric or value is None:
            continue
        table.setdefault(domain, {})[metric] = value
        if metric not in columns:
            columns.append(metric)
    if not table:
        lines.append('`missing`：metrics.csv 没有可展示的 metric 行。')
        return '\n'.join(lines)
    columns = columns[:max_columns]

    lines.append('| domain | ' + ' | '.join(columns) + ' |')
    lines.append('| --- | ' + ' | '.join('---' for _ in columns) + ' |')
    for domain in sorted(table):
        cells = [table[domain].get(c, 'missing') for c in columns]
        lines.append(f'| {domain} | ' + ' | '.join(cells) + ' |')
    if not mean_rows:
        lines.append('')
        lines.append('（表中含逐 seed 行；没有 `seed=mean` 汇总行。）')
    return '\n'.join(lines)


def hparams_dict(cfg, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """HPARAMS 面板的键值；值只放 int/float/str，避免插件类型问题。"""
    total = int((params or {}).get('total', PARAMS_TOTAL))
    out: Dict[str, Any] = {
        'backbone': str(cfg.MODEL.BACKBONE.NAME),
        'vit': str(cfg.MODEL.BACKBONE.VIT_MODEL_NAME),
        'input': 'x'.join(str(int(v)) for v in cfg.DATASET.INPUT_SIZE),
        'heads': '+'.join(str(h) for h in cfg.MODEL.HEAD.NAMES),
        'head_kernel': int(cfg.MODEL.HEAD.VITPOSE_DECONV_KERNEL),
        'sigma': float(cfg.DATASET.SIGMA),
        'udp': str(bool(cfg.DATASET.UDP)),
        'params_M': round(total / 1e6, 3),
        'lr': float(cfg.TRAIN.LR),
        'scheduler': str(cfg.TRAIN.SCHEDULER),
        'warmup_epochs': int(cfg.TRAIN.WARMUP_EPOCHS),
        'epochs': int(cfg.TRAIN.END_EPOCH),
        'batch_per_gpu': int(cfg.TRAIN.IMAGES_PER_GPU),
        'amp': str(cfg.TRAIN.AMP_DTYPE),
        'seed': int(cfg.SEED),
        'val_freq': int(cfg.TRAIN.VALID_FREQ),
        'protocol': str(cfg.TEST.POSE_PROTOCOL),
        'cae_prob': float(cfg.AUGMENT.DEEPAUGMENT.PROB),
        'style_prob': float(cfg.AUGMENT.RANDOM_TEXTURE.PROB),
    }
    return out


def custom_scalars_layout() -> Dict[str, Dict[str, list]]:
    """SCALARS 面板的分组与图名，图名里写单位和方向。"""
    return {
        'Accuracy (synthetic val, lower better)': {
            'E_q* [deg]': ['Multiline', ['val/heat_eR']],
            'E_t* [normalized]': ['Multiline', ['val/heat_eT_norm_HIL']],
            'E_pose* [rad+norm]': ['Multiline', ['val/heat_pose', 'val/final_pose']],
        },
        'Reliability (synthetic val, lower better)': {
            'fail30 [share of frames >30 deg]': ['Multiline', ['val/heat_fail30']],
            'median E_q [deg]': ['Multiline', ['val/heat_median_eR']],
            'rejected samples': ['Multiline', ['val/reject']],
        },
        'Optimization': {
            'loss [MSE] and learning rate': ['Multiline', ['train/hmap', 'opt/lr']],
            'grad norm and clip fraction': ['Multiline', ['train/grad_norm', 'train/clip_fraction']],
        },
        'Data and augmentation': {
            'RoI outside share': ['Multiline', ['train/roi_outside']],
            'CAE counters': ['Multiline', ['augment/cae_images', 'augment/cae_option5']],
            'D2 local exposure trigger and stack': ['Multiline', [
                'augment/d2_trigger_rate', 'augment/d2_stack_any_rate',
                'augment/d2_stack_style_rate', 'augment/d2_stack_deepaug_rate',
                'augment/d2_stack_rcmix_rate']],
            'D2 photometric and morphology': ['Multiline', [
                'augment/d2_saturation_rate', 'augment/d2_underexposure_rate',
                'augment/d2_gradient_retention', 'augment/d2_keypoint_damage',
                'augment/d2_keypoint_original_damage',
                'augment/d2_keypoint_new_damage', 'augment/d2_weighted_area_px',
                'augment/d2_brightness_abs_mean_support',
                'augment/d2_outside_foreground_weight_share',
                'augment/d2_region_area_frac', 'augment/d2_region_compactness',
                'augment/d2_region_components']],
        },
        'Performance': {
            'ms per batch / s per epoch': ['Multiline', ['perf/ms_per_batch']],
            'seconds per epoch': ['Multiline', ['perf/epoch_seconds']],
        },
        'Reference (baseline 3.088/4.062 deg, target 2.80/3.70)': {
            'E_q* baseline and target': ['Multiline', [
                'ref/baseline/lightbox/Eq', 'ref/baseline/sunlamp/Eq',
                'ref/target/lightbox/Eq', 'ref/target/sunlamp/Eq']],
            'E_pose* baseline': ['Multiline', [
                'ref/baseline/lightbox/Epose', 'ref/baseline/sunlamp/Epose']],
            'fail30 baseline and target': ['Multiline', [
                'ref/baseline/lightbox/fail30', 'ref/baseline/sunlamp/fail30',
                'ref/target/lightbox/fail30', 'ref/target/sunlamp/fail30']],
        },
    }


def reference_scalars() -> Dict[str, float]:
    """水平参考线的常数；tag 名带单位和含义，便于在图例里直接读。"""
    out: Dict[str, float] = {}
    for domain in ('lightbox', 'sunlamp'):
        out[f'ref/baseline/{domain}/Eq'] = BASELINE[domain]['Eq']
        out[f'ref/baseline/{domain}/Epose'] = BASELINE[domain]['Epose']
        out[f'ref/baseline/{domain}/fail30'] = BASELINE[domain]['fail30']
        out[f'ref/target/{domain}/Eq'] = TARGET[domain]['Eq']
        out[f'ref/target/{domain}/fail30'] = TARGET[domain]['fail30']
    return out


def write_reference_lines(writer, steps: Iterable[int], logger=None) -> None:
    """把参考线写成 2 个点的常数序列（TB 标量至少两点才画线）。"""
    steps = [int(s) for s in steps]
    if not steps:
        return
    for tag, value in reference_scalars().items():
        for step in steps:
            safe_write(logger, f'ref {tag}', writer.add_scalar, tag, float(value), step)


def write_hparams(writer, cfg, params: Optional[Dict[str, Any]] = None,
                  logger=None) -> None:
    """HPARAMS 面板：写进 run 自己的 event 文件，不新建子目录 run。

    ``SummaryWriter.add_hparams`` 会在 logdir 下再建一层目录，TensorBoard 会把它
    显示成额外的一个 run。这里直接复用它的三个 summary proto，写同一个 file writer。
    失败时退回一张 markdown 表，仍然可在 TEXT 面板读到。
    """
    table = hparams_dict(cfg, params)
    try:
        from torch.utils.tensorboard.summary import hparams as _hparams
        experiment, session_start, session_end = _hparams(table, {})
        file_writer = writer._get_file_writer()
        for summary in (session_start, experiment, session_end):
            file_writer.add_summary(summary, 0)
        return
    except Exception as exc:  # noqa: BLE001 - 退回文本
        if logger is not None:
            logger.warning(f'HPARAMS plugin unavailable, writing text instead: {exc}')
    lines = ['### hyper-parameters', '', '| key | value |', '| --- | --- |']
    lines += [f'| `{k}` | {v} |' for k, v in table.items()]
    safe_write(logger, 'hparams/table', writer.add_text, 'hparams/table',
               '\n'.join(lines))


# ---------------------------------------------------------------------------
# 图像面板
# ---------------------------------------------------------------------------
def _draw_points(ax, keypoints, color, marker, label=None, size=30, connect=None):
    if keypoints is None:
        return
    kp = np.asarray(keypoints, dtype=np.float64).reshape(-1, 2)
    ax.scatter(kp[:, 0], kp[:, 1], s=size, c=color, marker=marker,
               linewidths=1.0, label=label, zorder=4)
    if connect is not None:
        other = np.asarray(connect, dtype=np.float64).reshape(-1, 2)
        for (x0, y0), (x1, y1) in zip(kp, other):
            ax.plot([x0, x1], [y0, y1], color=color, linewidth=0.6, alpha=0.7, zorder=3)


def _draw_gt_rings(ax, keypoints, label=None, size=52):
    """GT 用空心青圈加黑边，和实心误差叉号分开。"""
    if keypoints is None:
        return
    kp = np.asarray(keypoints, dtype=np.float64).reshape(-1, 2)
    ax.scatter(kp[:, 0], kp[:, 1], s=size + 16, facecolors='none',
               edgecolors=_MARK_EDGE, linewidths=2.8, marker='o', zorder=5)
    ax.scatter(kp[:, 0], kp[:, 1], s=size, facecolors='none',
               edgecolors=_GT, linewidths=1.9, marker='o', label=label, zorder=6)


def _draw_crosses(ax, keypoints, colours, label=None, size=64, lw=2.6):
    """解码叉号加粗，并先垫一层黑边，暗底和亮底都能看见。"""
    if keypoints is None:
        return
    kp = np.asarray(keypoints, dtype=np.float64).reshape(-1, 2)
    if isinstance(colours, str):
        colours = [colours] * len(kp)
    ax.scatter(kp[:, 0], kp[:, 1], s=size, c=_MARK_EDGE, marker='x',
               linewidths=lw + 1.5, zorder=6)
    ax.scatter(kp[:, 0], kp[:, 1], s=size, c=list(colours), marker='x',
               linewidths=lw, zorder=7, label=label)


def crop_px_to_heatmap(points, crop_size, heatmap_size, udp: bool = True) -> np.ndarray:
    """crop 像素 → 热图像素，和 ``heatmap_to_input_pixel`` 互逆。"""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    in_w, in_h = float(crop_size[0]), float(crop_size[1])
    hm_w, hm_h = float(heatmap_size[0]), float(heatmap_size[1])
    if udp:
        x = pts[:, 0] * (hm_w - 1.0) / max(in_w - 1.0, 1.0)
        y = pts[:, 1] * (hm_h - 1.0) / max(in_h - 1.0, 1.0)
    else:
        x = pts[:, 0] / max(in_w, 1.0) * hm_w
        y = pts[:, 1] / max(in_h, 1.0) * hm_h
    return np.stack((x, y), axis=-1)


def render_prediction(image, gt_kp=None, pred_kp=None, heatmap=None,
                      title: Optional[str] = None, footnote: Optional[str] = None,
                      colour=None, dpi: int = 110, udp: bool = True) -> Figure:
    """单帧：输入 crop + GT/解码点（crop 像素）；给了 heatmap 时右侧补最大投影图。

    ``colour`` 是每个点的误差，用来按分级着色；不传时统一用预测色。
    """
    img = denormalize(image)
    ncols = 2 if heatmap is not None else 1
    fig = Figure(figsize=(4.6 * ncols, 4.5), dpi=dpi)

    ax = fig.add_subplot(1, ncols, 1)
    ax.imshow(img, interpolation='nearest')
    ax.set_axis_off()
    _draw_gt_rings(ax, gt_kp, label='GT', size=52)
    if pred_kp is not None:
        pts = np.asarray(pred_kp, dtype=np.float64).reshape(-1, 2)
        colours = ([error_color(float(e)) for e in colour] if colour is not None
                   else [_PRED] * len(pts))
        if gt_kp is not None:
            gt = np.asarray(gt_kp, dtype=np.float64).reshape(-1, 2)
            for (gx, gy), (px, py), c in zip(gt, pts, colours):
                ax.plot([gx, px], [gy, py], color=c, linewidth=1.2, alpha=0.95,
                        zorder=3)
        _draw_crosses(ax, pts, colours, label='decoded', size=70, lw=2.6)
        _point_labels(ax, pts, 'white', offset=(7.0, -11.0))
    if gt_kp is not None:
        ax.legend(loc='lower right', fontsize=6.4, framealpha=0.5,
                  handletextpad=0.3)

    if heatmap is not None:
        hm = heatmap.detach().float().cpu().numpy() if isinstance(heatmap, torch.Tensor) \
            else np.asarray(heatmap, dtype=np.float32)
        if hm.ndim == 3:
            hm = hm.max(0)
        ax2 = fig.add_subplot(1, ncols, 2)
        im = ax2.imshow(hm, cmap='inferno', interpolation='nearest')
        ax2.set_axis_off()
        ax2.set_title('heatmap: max over 11 channels', fontsize=7.6, color=_INK_SOFT)
        if pred_kp is not None:
            hm_pts = crop_px_to_heatmap(
                pred_kp, (img.shape[1], img.shape[0]), (hm.shape[1], hm.shape[0]),
                udp=udp)
            _draw_crosses(ax2, hm_pts, _HM_MARK, size=58, lw=2.5)
        ax2.set_xlim(-0.5, hm.shape[1] - 0.5)
        ax2.set_ylim(hm.shape[0] - 0.5, -0.5)
        cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.02)
        cbar.ax.tick_params(labelsize=5.5, length=1.5)
        cbar.outline.set_linewidth(0.4)

    if title:
        fig.suptitle(title, fontsize=8.8, color=_INK)
    if footnote:
        fig.text(0.5, 0.012, footnote, ha='center', fontsize=6.6, color='#555555')
    fig.tight_layout(rect=(0.0, 0.035, 1.0, 0.94))
    return fig


def render_stages(stages: Sequence[Tuple[str, np.ndarray]],
                  suptitle: Optional[str] = None, dpi: int = 110) -> Figure:
    """一行展示若干张 HWC [0,1] 图像，每张带标题。"""
    n = max(1, len(stages))
    fig = Figure(figsize=(3.0 * n, 3.5), dpi=dpi)
    for i, (title, img) in enumerate(stages):
        ax = fig.add_subplot(1, n, i + 1)
        ax.imshow(hwc01(img), interpolation='nearest')
        ax.set_axis_off()
        ax.set_title(title, fontsize=7.5, color=_INK)
    if suptitle:
        fig.suptitle(suptitle, fontsize=9, color=_INK)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    return fig


def augment_stage_images(cfg, clean, style_aug=None, deepaug=None,
                         device=None) -> List[Tuple[str, np.ndarray]]:
    """按训练顺序重建单张图的增强链，返回 [(标题, HWC 图像), ...]。

    ``clean`` 是验证集 loader 输出的已归一化 CHW 张量（验证不做任何增强）。
    顺序与 train.py 打印的 augmentation order 一致：
    RC_mix -> DeepAugment(CAE) -> online style -> Table1 像素增强 -> ImageNet 归一化。
    仅用于出图，不写回任何训练统计（CAE 计数、扰动权重缓存与全局 RNG 状态
    都会原样恢复）。
    """
    if deepaug is not None:
        device = device if device is not None else getattr(deepaug, 'device', None)
    elif style_aug is not None:
        device = device if device is not None else getattr(style_aug, 'device', None)
    device = device or torch.device('cpu')

    prev_perturbed = None
    prev_counts = None
    if deepaug is not None:
        prev_perturbed = getattr(deepaug, '_perturbed', None)
        prev_counts = deepaug.latent_counts.copy()
    try:
        with preserve_rng(device=device, seed=getattr(cfg, 'SEED', 0)):
            return _augment_stage_images(cfg, clean, style_aug=style_aug,
                                         deepaug=deepaug, device=device)
    finally:
        if deepaug is not None:
            deepaug._perturbed = prev_perturbed
            deepaug.latent_counts[...] = prev_counts


def _augment_stage_images(cfg, clean, style_aug=None, deepaug=None,
                          device=None) -> List[Tuple[str, np.ndarray]]:
    from dataset.transforms import build_transforms
    from dataset.transforms.randconv import apply_rc_mix_batch

    base = denormalize(clean)
    stages: List[Tuple[str, np.ndarray]] = [('clean crop', base)]

    cur = torch.from_numpy(np.ascontiguousarray(base.transpose(2, 0, 1)))[None].float()

    if bool(getattr(cfg.AUGMENT, 'APPLY_RANDOM_CONV', False)):
        # 示意图固定 prob=1.0 强制展示 RC_mix，仅用于面板；开关与训练配置一致。
        zero_moment = bool(
            getattr(cfg.AUGMENT, 'RANDCONV_ZERO_MOMENT', False))
        alpha_dist = str(getattr(cfg.AUGMENT, 'RANDCONV_ALPHA_DIST', 'uniform'))
        cur = apply_rc_mix_batch(cur, [int(getattr(cfg, 'SEED', 0)) % (2 ** 31)],
                                 prob=1.0, zero_moment=zero_moment,
                                 alpha_dist=alpha_dist)
        rc_label = 'RC_mix' if alpha_dist == 'uniform' else (
            'RC_mix (Beta(2,2) mix)')
        stages.append((rc_label, hwc01(cur[0])))

    if deepaug is not None:
        cur = deepaug(cur.to(device), normalized=False).float().cpu()
        stages.append(('DeepAugment (CAE)', hwc01(cur[0])))

    if style_aug is not None:
        cur = style_aug(cur.to(device), normalized=False).float().cpu()
        stages.append(('online style (Ghiasi)', hwc01(cur[0])))

    transforms = build_transforms(cfg, is_train=True, load_labels=True,
                                  defer_online=False)
    uint8 = (cur.clamp(0.0, 1.0)[0].mul(255.0).round().byte()
             .permute(1, 2, 0).numpy())
    try:
        out = transforms(image=np.ascontiguousarray(uint8),
                         bboxes=[[0.0, 0.0, 1.0, 1.0]],
                         class_labels=['tango'])['image']
    except Exception:
        # BoxSunFlare 等需要 bbox 的算子在某些 albumentations 版本会挑剔输入，
        # 出图失败时退回只做归一化的路径，不影响训练。
        out = torch.from_numpy(np.ascontiguousarray(uint8.transpose(2, 0, 1))) \
            .float().div(255.0)
    stages.append(('Table1 x5 + ImageNet norm', denormalize(out)))
    return stages


def write_augment_stages(writer, cfg, images, targets, style_aug=None,
                         deepaug=None, device=None, step: int = 0,
                         tag: str = 'viz/augment_stages', logger=None) -> bool:
    """启动时写一次增强阶段图（同一张验证样本）。"""
    if images is None or len(images) == 0:
        return False
    try:
        stages = augment_stage_images(cfg, images[0], style_aug=style_aug,
                                      deepaug=deepaug, device=device)
        title = None
        if targets is not None and 'imgpath' in targets:
            title = f'augmentation stages: {short_name(targets["imgpath"][0])}'
        fig = render_stages(stages, suptitle=title)
    except Exception as exc:  # noqa: BLE001
        if logger is not None:
            logger.warning(f'TensorBoard augment stages skipped: {exc}')
        return False
    return safe_write(logger, tag, writer.add_figure, tag, fig, step)


def safe_write(logger, label: str, fn, *args, **kwargs) -> bool:
    """TensorBoard 写入绝不抛给训练；失败只告警一次。"""
    try:
        fn(*args, **kwargs)
        return True
    except Exception as exc:  # noqa: BLE001 - 监控不能影响训练
        if logger is not None:
            logger.warning(f'TensorBoard write failed ({label}): {exc}')
        return False


# ---------------------------------------------------------------------------
# 预测帧
# ---------------------------------------------------------------------------
def predict_batch(model, images, cfg, device=None, camera=None, xyz=None,
                  quats=None, trans=None, rois=None) -> Dict[str, Any]:
    """一次前向 + 一次标准解码，返回画图需要的全部中间量。

    返回值
        peaks      [N, K, 2]  热图整数峰（crop 像素，DARK 之前）
        refined    [N, K, 2]  UDP/DARK 亚像素细化后的点（crop 像素）
        reproj     [N, K, 2]  EPnP 位姿把 3D 点重投影回 crop 的坐标
        heatmaps   [N, K, h, w]
        pose       每个样本的 {'Eq': 度, 'Et': 归一化}

    ``quats``/``trans``/``rois`` 给出时按 strict spnv3 口径（全部峰值、plain EPnP、
    不筛点、不拒识）解算；只用于图上标注，不回写任何指标。
    """
    from utils.metrics import error_orientation
    from utils.postprocess import (project_keypoints, solve_pose_from_heatmaps)

    device = device or torch.device('cpu')
    was_training = model.training
    model.eval()
    try:
        with preserve_rng(device=device), torch.no_grad():
            outputs = model(images.to(device), is_train=False, gpu=device)
            hms = outputs[0].detach().float().cpu()
    finally:
        model.train(was_training)

    peaks = heatmap_peaks(hms, cfg.DATASET.INPUT_SIZE, udp=bool(cfg.DATASET.UDP))
    n = peaks.shape[0]
    refined: List[Optional[np.ndarray]] = [None] * n
    reproj: List[Optional[np.ndarray]] = [None] * n
    poses: List[Optional[Dict[str, float]]] = [None] * n

    if camera is not None and xyz is not None and rois is not None:
        for k in range(n):
            try:
                affine = rois[k].tolist() if isinstance(rois[k], torch.Tensor) \
                    else list(rois[k])
                sx, sy, ox, oy = [float(v) for v in affine]
                keypts, q_pr, t_pr, reject = solve_pose_from_heatmaps(
                    hms[k], cfg.DATASET.INPUT_SIZE, None, camera, xyz,
                    udp=bool(cfg.DATASET.UDP), roi_affine=tuple(affine),
                    use_ransac=False, camera_check=False,
                    sigma=cfg.DATASET.SIGMA)
                pose: Dict[str, float] = {'Eq': float('nan'), 'Et': float('nan')}
                if keypts is not None:
                    # solve 返回原图像素；画图统一换成 crop 像素
                    refined[k] = (np.asarray(keypts, dtype=np.float64)
                                  - np.array([ox, oy])) * np.array([sx, sy])
                if not reject and q_pr is not None:
                    if quats is not None:
                        pose['Eq'] = float(error_orientation(
                            q_pr, np.asarray(quats[k]), 'quaternion'))
                    if trans is not None:
                        t_gt = np.asarray(trans[k], dtype=np.float64).reshape(3)
                        pose['Et'] = float(np.linalg.norm(t_pr - t_gt)
                                           / max(np.linalg.norm(t_gt), 1e-12))
                    reproj[k] = (project_keypoints(
                        q_pr, t_pr, camera['cameraMatrix'], camera['distCoeffs'],
                        xyz).T - np.array([ox, oy])) * np.array([sx, sy])
                poses[k] = pose
            except Exception:  # noqa: BLE001 - 单帧解算失败只留空
                poses[k] = None
    return {'peaks': peaks, 'refined': refined, 'reproj': reproj,
            'heatmaps': hms, 'pose': poses}


def prediction_figures(pred: Dict[str, Any], images, keypoints, titles,
                       cfg, step: int) -> List[Tuple[str, Figure]]:
    """固定验证样本的预测帧，一个样本一张图（GT 与解码点都用 crop 像素）。"""
    peaks = pred['peaks']
    refined = pred.get('refined') or [None] * len(peaks)
    out = []
    for k in range(len(peaks)):
        gt = keypoints_to_pixels(keypoints[k], cfg.DATASET.INPUT_SIZE)
        point = refined[k] if refined[k] is not None else peaks[k]
        err = np.linalg.norm(point - gt, axis=1)
        note = (f'cyan o = GT keypoint (crop px)   coloured x = decoded point '
                f'(green <= {_ERR_KNOTS[0]:.0f} px, amber <= {_ERR_KNOTS[1]:.0f} px, red beyond)   '
                f'right: max over 11 heatmap channels, yellow x = decoded point')
        title = (f'{short_name(titles[k])}  ·  epoch {step}  ·  '
                 f'mean err {err.mean():.1f} px (max {err.max():.1f}, '
                 f'> {_ERR_KNOTS[1]:.0f} px: {int((err > _ERR_KNOTS[1]).sum())}/11)')
        pose = pred['pose'][k] if pred.get('pose') else None
        if pose and np.isfinite(pose.get('Eq', float('nan'))):
            title += f'  ·  E_q* {pose["Eq"]:.2f} deg'
        fig = render_prediction(images[k], gt_kp=gt, pred_kp=point,
                                heatmap=pred['heatmaps'][k], title=title,
                                footnote=note, colour=err,
                                udp=bool(cfg.DATASET.UDP))
        out.append((f'viz/val/sample{k:02d}', fig))
    return out


def render_epoch_predictions(model, images, keypoints, titles, cfg, step: int,
                             device=None, camera=None, xyz=None, quats=None,
                             trans=None, rois=None) -> List[Tuple[str, Figure]]:
    """固定验证样本在当前权重下的预测帧（内部只做一次前向）。"""
    pred = predict_batch(model, images, cfg, device=device, camera=camera,
                         xyz=xyz, quats=quats, trans=trans, rois=rois)
    return prediction_figures(pred, images, keypoints, titles, cfg, step)
