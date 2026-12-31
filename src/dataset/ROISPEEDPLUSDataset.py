'''
ROI-cropped SPEED+ dataset for SPNv3.

The ROI is the official GT bounding box used by
``speedplusbaseline/preprocess.py``: the min/max box of the 11 projected 2D
keypoints.  It contains every keypoint by construction, including projections
that fall outside the image.  ``CROP_MODE=warp`` pads with reflection or a
constant.  ``CROP_MODE=krn`` truncates the expanded box with ``int()``,
clamps it into the frame, and resizes that rectangle (speedplusbaseline
``RandomCrop``).  The old mask / annotation-box RoI and the legacy S1
mask-box cache were removed.

Training samples use a random expand factor in
[DATASET.ROI.K_MIN, DATASET.ROI.K_MAX].  Validation uses a deterministic
expand factor.  Crops are taken from the original 1920x1200 images, not from
the pre-resized 768x512 copies.
'''

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

from os.path import join, isabs
import random

import cv2
import numpy as np
import torch

from utils.roi import (
    square_expand_box, shift_box, crop_resize,
    points_to_crop, bbox_to_crop,
    krn_resized_crop,
)
from utils.surface import (
    load_surface_mask, warp_surface_mask, surface_tokens_from_warped,
)
from .SPEEDPLUSDataset import SPEEDPLUSDataset
from .target_generators import HeatmapGenerator


def energy_matched_coarse_aux(g2, g4):
    """Match per-keypoint square energy of G4 to G2; zero G2 stays zero."""
    e2 = np.sum(g2 * g2, axis=(-2, -1), keepdims=True, dtype=np.float32)
    e4 = np.sum(g4 * g4, axis=(-2, -1), keepdims=True, dtype=np.float32)
    scale = np.sqrt(e2 / np.maximum(e4, np.float32(1e-12)))
    aux = np.where(e2 > 0, g4 * scale, np.float32(0))
    return np.ascontiguousarray(aux, dtype=np.float32)


class ROISPEEDPLUSDataset(SPEEDPLUSDataset):
    """SPEED+ samples cropped by the official GT RoI (keypoint extent)."""

    def __init__(self, cfg, split='train', transforms=None, target_generators=None):
        super(ROISPEEDPLUSDataset, self).__init__(
            cfg, split, transforms, target_generators)

        if not cfg.DATASET.ROI.ENABLE:
            raise ValueError('ROISPEEDPLUSDataset requires DATASET.ROI.ENABLE')

        self.roi = cfg.DATASET.ROI
        self.imagefolder = self.roi.IMAGE_DIR

        if self.roi.BOX_SOURCE != 'keypoints':
            raise ValueError(
                "DATASET.ROI.BOX_SOURCE must be 'keypoints' (the official GT "
                "bbox = 11-keypoint min/max); the mask / annotation-box RoI "
                "has been removed")

        # Legrand surface masks are read only on the synthetic training split,
        # and only when a training-side mask consumer (consistency loss or D2
        # local exposure) is enabled.  Validation and test never load masks.
        self.local_exposure = bool(
            self.is_train
            and getattr(cfg, 'LOCAL_EXPOSURE', None) is not None
            and cfg.LOCAL_EXPOSURE.ENABLE)
        self.consistency_enabled = bool(self.is_train and cfg.CONSISTENCY.ENABLE)
        self.surface_mask_dir = None
        self.surface_purity = None
        if self.consistency_enabled or self.local_exposure:
            mask_dir = str(cfg.DATASET.SURFACE_MASK_DIR)
            if not isabs(mask_dir):
                mask_dir = join(cfg.DATASET.ROOT, mask_dir)
            self.surface_mask_dir = mask_dir
            self.surface_purity = float(cfg.CONSISTENCY.PATCH_PURITY)

        # CoarseAux: extra sigma=4 generator on the training path only.
        # Keep original target_generators order/length; do not add a third head.
        self.coarse_aux = bool(
            self.is_train
            and getattr(cfg.MIDDLE_SUPERVISION, 'COARSE_AUX', False))
        self.geom_heatmap_generator = None
        if self.coarse_aux:
            self.geom_heatmap_generator = HeatmapGenerator(
                [int(in_size / cfg.DATASET.OUTPUT_SIZE[0])
                 for in_size in cfg.DATASET.INPUT_SIZE],
                cfg.DATASET.NUM_KEYPOINTS, 4,
                udp=cfg.DATASET.UDP,
                input_size=cfg.DATASET.INPUT_SIZE,
                reflect_roi=cfg.DATASET.ROI.REFLECT_KEYPOINTS,
            )

    # ------------------------------------------------------------------
    # Raw files
    # ------------------------------------------------------------------
    def _load_image(self, index, folder=None):
        folder = self.imagefolder if folder is None else folder
        imgpath = join(self.root, self.domain, folder, self.csv.iloc[index, 0])
        image = cv2.imread(imgpath, cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f'Could not read image "{imgpath}"')
        return image

    def _roi_box(self, anno):
        """Official GT RoI in original-image pixels.

        Min/max box of all 11 projected keypoints, identical to the bbox
        written by ``speedplusbaseline/preprocess.py``.  It keeps every
        keypoint inside the square/expand crop by construction, even when a
        projection falls outside the image (the crop then pads with
        reflection).
        """
        if anno is None:
            raise ValueError('ROI cropping requires labels to build the box')

        width, height = self.image_size
        kp_px = anno['keypoints'] * np.array([width, height],
                                             dtype=np.float64)
        return np.array([kp_px[:, 0].min(), kp_px[:, 1].min(),
                         kp_px[:, 0].max(), kp_px[:, 1].max()],
                        dtype=np.float64)

    # ------------------------------------------------------------------
    # Sample
    # ------------------------------------------------------------------
    def __getitem__(self, index):
        assert index < len(self), 'Index range error'

        anno = self._load_annotations(index) if self.load_labels else None
        image = self._load_image(index)
        if image.shape[:2] != tuple(reversed(self.image_size)):
            raise ValueError(f'Unexpected source resolution at index {index}: {image.shape}')
        raw_box = self._roi_box(anno)
        width, height = self.image_size

        if self.is_train:
            k = random.uniform(float(self.roi.K_MIN), float(self.roi.K_MAX))
            box = square_expand_box(raw_box, k, self.roi.MIN_SIDE)

            jitter = float(self.roi.CENTER_JITTER) * (box[2] - box[0])
            if jitter > 0:
                if self.roi.KEEP_KEYPOINTS:
                    # 只在训练时限制平移。保证极值点落在 0..W-1、0..H-1。
                    size = np.asarray(self.input_size, dtype=np.float64)
                    span = raw_box[2:] - raw_box[:2]
                    side = max(box[2] - box[0], np.max(span * size / (size - 1)))
                    margin = (side * (size - 1) / size - span) / 2
                    bounds = np.clip(margin, 0, jitter)
                    offset = [random.uniform(-d, d) for d in bounds]
                    origin = raw_box[:2] - margin + offset
                    box = np.r_[origin, origin + side]
                else:
                    box = shift_box(box, random.uniform(-jitter, jitter),
                                    random.uniform(-jitter, jitter))
        else:
            box = square_expand_box(raw_box, self.roi.VAL_K, self.roi.MIN_SIDE)

        crop_mode = str(self.roi.CROP_MODE)
        if crop_mode == 'krn':
            image_crop, affine = krn_resized_crop(
                image, box, self.input_size, width, height)
        else:
            border = str(self.roi.CROP_BORDER)
            image_crop, affine = crop_resize(
                image, box, self.input_size, border_mode=border)

        if not self.load_labels:
            if self.transforms is not None:
                image_crop = self.transforms(image=image_crop)['image']
            return image_crop

        keypoints_px = anno['keypoints'] * np.array([width, height], dtype=np.float32)
        # bbox target / style region = official GT box (keypoint extent), not
        # the mask / annotation box.
        bbox_px = raw_box.astype(np.float32)

        anno['keypoints'] = points_to_crop(
            keypoints_px, affine, self.input_size).astype(np.float32)
        anno['boundingbox'] = np.clip(
            bbox_to_crop(bbox_px, affine, self.input_size),
            0.0, 1.0).astype(np.float32)

        warped_surface = None
        if self.surface_mask_dir is not None:
            # Same RoI affine as RGB; nearest-neighbour to the 448 crop.
            mask = load_surface_mask(
                self.surface_mask_dir, self.csv.iloc[index, 0])
            warped_surface = warp_surface_mask(
                mask, affine, self.input_size, self.image_size)

        if self.transforms is not None:
            transform_kwargs = dict(
                image=image_crop,
                bboxes=[anno['boundingbox']],
                class_labels=['tango'],
            )
            d2_transform = getattr(
                self.transforms, '_local_exposure_transform', None)
            keypoints_crop_px = (
                anno['keypoints'] * np.asarray(self.input_size, dtype=np.float32)
            ).astype(np.float32)
            if self.local_exposure and d2_transform is not None:
                # Non-deferred path: D2 runs inside this Compose call.
                transform_kwargs['surface_map'] = warped_surface
                transform_kwargs['keypoints_px'] = keypoints_crop_px
                transform_kwargs['sample_seed'] = int(
                    np.random.randint(0, 2 ** 31 - 1))
            transformed = self.transforms(**transform_kwargs)
            image_crop = transformed['image']
            # The bbox is only used to restrict the style/flare center; it is
            # not a loss target. Albumentations may drop it when the ROI
            # excludes the annotated box entirely.
            if len(transformed['bboxes']) == 0:
                anno['boundingbox'] = np.array(
                    [0.0, 0.0, 1.0, 1.0], dtype=np.float32)
            else:
                anno['boundingbox'] = np.array(
                    transformed['bboxes'][0], dtype=np.float32)

        anno['boundingbox'] *= np.array(
            [self.input_size[0], self.input_size[1],
             self.input_size[0], self.input_size[1]], dtype=np.float32)

        targets = {
            'domain':         anno['domain'],
            'imgpath':        anno['imgpath'],
            'boundingbox':    torch.from_numpy(anno['boundingbox']),
            'quaternion':     torch.from_numpy(anno['quaternion']),
            'rotationmatrix': torch.from_numpy(anno['rotationmatrix']),
            'translation':    torch.from_numpy(anno['translation']),
            'keypoints':      torch.from_numpy(anno['keypoints']),
            'roi_affine':     torch.tensor(affine, dtype=torch.float32),
        }

        if self.is_train:
            for i, h in enumerate(self.head_names):
                if h in ('heatmap', 'heatmap_ds'):
                    # A deep-supervision head shares the 11-keypoint heatmap.
                    heatmap = self.target_generators[i](anno['keypoints'])
                    g2 = heatmap
                    targets['heatmap'] = torch.from_numpy(
                        heatmap.astype(np.float32))
                    if self.coarse_aux and h == 'heatmap':
                        if self.geom_heatmap_generator is None:
                            raise RuntimeError(
                                'COARSE_AUX training requires the sigma=4 '
                                'heatmap generator')
                        g4 = self.geom_heatmap_generator(anno['keypoints'])
                        e2 = np.sum(g2 * g2, axis=(-2, -1), keepdims=True,
                                    dtype=np.float32)
                        e4 = np.sum(g4 * g4, axis=(-2, -1), keepdims=True,
                                    dtype=np.float32)
                        scale = np.sqrt(e2 / np.maximum(e4, np.float32(1e-12)))
                        aux = np.where(e2 > 0, g4 * scale, np.float32(0))
                        targets['geom_heatmap'] = torch.from_numpy(
                            np.ascontiguousarray(aux, dtype=np.float32))
                elif h == 'geom_dir':
                    # Reuse the already-loaded GT pose; object->camera is
                    # rotationmatrix.T (see project_keypoints).  The viewpoint
                    # frame also uses translation for the target-center ray.
                    direction = self.target_generators[i](
                        anno['rotationmatrix'], anno['translation'])
                    targets['direction'] = torch.from_numpy(
                        np.ascontiguousarray(direction, dtype=np.float32))
                else:
                    raise ValueError(
                        f'{h} needs a research data target adapter; this tree '
                        'only generates the heatmap / geom_dir targets')

            if self.surface_mask_dir is not None:
                if self.consistency_enabled:
                    # One value per 16x16 patch (28x28 tokens, 0 = invalid).
                    tokens = surface_tokens_from_warped(
                        warped_surface, self.surface_purity)
                    targets['surface'] = torch.from_numpy(tokens)
                if self.local_exposure:
                    targets['surface_map'] = torch.from_numpy(
                        np.ascontiguousarray(warped_surface, dtype=np.uint8))

        return image_crop, targets
