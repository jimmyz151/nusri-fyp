#!/usr/bin/env python3
"""Generate visible-surface (fine-grained) segmentation labels for SPEED+.

The labels are produced by rendering the NeuS-refined Tango mesh released by
team lava1302 (Wang et al., "Bridging the Domain Gap in Satellite Pose
Estimation", arXiv:2212.12103) with the SPEED+ pinhole camera model.  Only the
visible surface of the mesh is rasterized, so every foreground pixel carries
the id of the satellite part that is actually visible from the camera.

Classes follow the five categories used by lava1302's fine-grained masks:

    0 background, 1 body, 2 solar panel, 3 antenna 1, 4 antenna 2, 5 antenna 3

Per-face class ids are not stored in the .obj file.  They are recovered once by
multi-view voting against lava1302's `synthetic_mask` renders (which are already
aligned with the SPEED+ synthetic images) and cached under
`src/utils/models/tango_mesh_face_labels.npy`.  The cached labels are then used
to rasterize labels for any pose.  Since only front-facing surface points are
drawn, the result is a dense version of the "which surfaces are visible"
reasoning used by PVSAR (Wang et al., Aerospace 2024) for keypoint selection.

Examples
--------
# 1) Recover / refresh the per-face labels (one-off, ~1-2 min)
python3 src/tools/generate_surface_labels.py --domain synthetic --recover-only

# 2) Synthetic domain: ground-truth poses from train.json / validation.json
python3 src/tools/generate_surface_labels.py \
    --domain synthetic --split validation --limit 200

# 3) HIL domains: lava1302 submission poses (the provided zip or an extracted CSV)
python3 src/tools/generate_surface_labels.py \
    --domain lightbox --limit 200 \
    --pose-csv /opt/data/private/SPEED+/drive-download-20261127T092506Z-1-001.zip

python3 src/tools/generate_surface_labels.py \
    --domain sunlamp --limit 200 \
    --pose-csv /opt/data/private/SPEED+/drive-download-20261127T092506Z-1-001.zip

Output: <out-dir>/<image name>.png with uint8 class ids, plus an overlay
montage under results/visualizations/.  Pass --rgb to additionally write a
2x nearest-upscaled colorized copy under <out-dir>_rgb for human inspection.
Standard masks are optionally used for sanity-check IoU (`--eval`).
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import io
import json
import os
import zipfile

import cv2
import numpy as np

CLASS_NAMES = {0: 'background', 1: 'body', 2: 'solar_panel',
               3: 'antenna_1', 4: 'antenna_2', 5: 'antenna_3'}
CLASS_COLORS = np.array([
    [0, 0, 0],        # background
    [220, 80, 60],    # body         (BGR blue)
    [60, 60, 220],    # solar panel  (BGR red)
    [60, 200, 60],    # antenna 1    (BGR green)
    [60, 200, 240],   # antenna 2    (BGR yellow)
    [220, 60, 200],   # antenna 3    (BGR magenta)
], dtype=np.uint8)

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
DEFAULT_ROOT = '/opt/data/private/SPEED+/speedplusv2'
DEFAULT_MESH = '/opt/data/private/SPEED+/part-level_mask/neus_meshes/mesh20000.obj'
DEFAULT_LAVA_MASKS = '/opt/data/private/SPEED+/part-level_mask/synthetic_mask'
DEFAULT_FACE_LABELS = os.path.join(
    REPO_ROOT, 'src', 'utils', 'models', 'tango_mesh_face_labels.npy')


# --------------------------------------------------------------------------
# Geometry / rendering
# --------------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(
        description='Render visible-surface segmentation labels from the lava1302 mesh.')
    parser.add_argument('--domain', required=True,
                        choices=['synthetic', 'lightbox', 'sunlamp'])
    parser.add_argument('--split', default='validation',
                        choices=['train', 'validation'],
                        help='Synthetic split (ignored for HIL domains)')
    parser.add_argument('--pose-csv', default=None,
                        help='lava1302 submission CSV or the provided .zip '
                             '(required for lightbox / sunlamp)')
    parser.add_argument('--root', default=DEFAULT_ROOT,
                        help='SPEED+ dataset root (contains camera.json and domain folders)')
    parser.add_argument('--mesh', default=DEFAULT_MESH)
    parser.add_argument('--lava-mask-dir', default=DEFAULT_LAVA_MASKS)
    parser.add_argument('--face-labels', default=DEFAULT_FACE_LABELS)
    parser.add_argument('--out-dir', default=None)
    parser.add_argument('--size', nargs=2, type=int, default=[640, 400],
                        metavar=('W', 'H'))
    parser.add_argument('--limit', type=int, default=0, help='0 = all images')
    parser.add_argument('--stride', type=int, default=1)
    parser.add_argument('--nbins', type=int, default=96,
                        help='Depth bins for fast rasterization (0 = exact painter sort)')
    parser.add_argument('--vis', type=int, default=4,
                        help='Number of overlays in the output montage (0 = none)')
    parser.add_argument('--rgb', action='store_true',
                        help='Also write a 2x colorized PNG (human-readable) next to the labels')
    parser.add_argument('--eval', action='store_true',
                        help='Compare rendered silhouette with the reference masks')
    parser.add_argument('--recover-only', action='store_true',
                        help='Only recover / refresh the per-face labels')
    parser.add_argument('--n-views', type=int, default=300,
                        help='Synthetic views used for face-label voting')
    return parser.parse_args()


def load_obj(path):
    vertices, faces = [], []
    with open(path, 'r') as f:
        for line in f:
            if line.startswith('v '):
                vertices.append([float(x) for x in line.split()[1:4]])
            elif line.startswith('f '):
                idx = [int(t.split('/')[0]) - 1 for t in line.split()[1:]]
                if len(idx) == 3:
                    faces.append(idx)
    return np.asarray(vertices, np.float64), np.asarray(faces, np.int64)


def quat2dcm(q):
    """Quaternion (qw, qx, qy, qz) -> direction cosine matrix."""
    q = np.asarray(q, np.float64)
    q = q / np.linalg.norm(q)
    q0, q1, q2, q3 = q

    dcm = np.zeros((3, 3), dtype=np.float64)
    dcm[0, 0] = 2 * q0 ** 2 - 1 + 2 * q1 ** 2
    dcm[1, 1] = 2 * q0 ** 2 - 1 + 2 * q2 ** 2
    dcm[2, 2] = 2 * q0 ** 2 - 1 + 2 * q3 ** 2
    dcm[0, 1] = 2 * q1 * q2 + 2 * q0 * q3
    dcm[0, 2] = 2 * q1 * q3 - 2 * q0 * q2
    dcm[1, 0] = 2 * q1 * q2 - 2 * q0 * q3
    dcm[1, 2] = 2 * q2 * q3 + 2 * q0 * q1
    dcm[2, 0] = 2 * q1 * q3 + 2 * q0 * q2
    dcm[2, 1] = 2 * q2 * q3 - 2 * q0 * q1
    return dcm


class MeshRenderer:
    """Tiny CPU rasterizer for a texture-less triangle mesh."""

    def __init__(self, mesh_path, camera_json):
        self.vertices, self.faces = load_obj(mesh_path)
        with open(camera_json, 'r') as f:
            self.K0 = np.asarray(json.load(f)['cameraMatrix'], np.float64)

    def _project(self, q, t, width, height):
        # SPEED+ convention: camera_from_tango = R(q)^T, t_Vo2To_vbs
        K = self.K0.copy()
        K[0, :] *= width / 1920.
        K[1, :] *= height / 1200.
        rot = quat2dcm(q).T
        points = (rot @ self.vertices.T).T + np.asarray(t, np.float64)[None, :]
        depth = points[:, 2]
        uv = (K @ points.T).T
        uv = uv[:, :2] / uv[:, 2:3]
        return uv, depth

    def face_ids(self, q, t, width, height):
        """Exact painter's-algorithm face-id buffer (-1 = background)."""
        uv, depth = self._project(q, t, width, height)
        tri = uv[self.faces]
        buf = np.full((height, width), -1, np.int32)
        order = np.argsort(-depth[self.faces].mean(axis=1))
        for fi in order:
            if depth[self.faces[fi]].min() <= 0:
                continue
            pts = np.round(tri[fi]).astype(np.int32)
            if (pts[:, 0].max() < 0 or pts[:, 0].min() >= width or
                    pts[:, 1].max() < 0 or pts[:, 1].min() >= height):
                continue
            cv2.fillPoly(buf, [pts], int(fi))
        return buf

    def labels(self, q, t, face_labels, width, height, nbins=96):
        """Visible-surface class map (0 = background, 1..5 = parts)."""
        if nbins <= 0:
            ids = self.face_ids(q, t, width, height)
            out = np.zeros((height, width), np.uint8)
            fg = ids >= 0
            out[fg] = face_labels[ids[fg]]
            return out

        uv, depth = self._project(q, t, width, height)
        tri = uv[self.faces]
        face_depth = depth[self.faces].mean(axis=1)
        visible = ((depth[self.faces].min(axis=1) > 0) &
                   (tri[:, :, 0].max(axis=1) >= 0) &
                   (tri[:, :, 0].min(axis=1) < width) &
                   (tri[:, :, 1].max(axis=1) >= 0) &
                   (tri[:, :, 1].min(axis=1) < height))
        order = np.argsort(-face_depth)
        order = order[visible[order]]

        out = np.zeros((height, width), np.uint8)
        for chunk in np.array_split(order, nbins):
            if len(chunk) == 0:
                continue
            for c in range(1, 6):
                sel = chunk[face_labels[chunk] == c]
                if len(sel) == 0:
                    continue
                polys = [np.round(tri[f]).astype(np.int32).reshape(-1, 1, 2) for f in sel]
                cv2.fillPoly(out, polys, int(c))
        return out


# --------------------------------------------------------------------------
# Pose sources
# --------------------------------------------------------------------------
def load_synthetic_poses(root, split):
    path = os.path.join(root, 'synthetic', f'{split}.json')
    with open(path, 'r') as f:
        rows = json.load(f)
    return {r['filename']: {'q': r['q_vbs2tango_true'],
                            'r': r['r_Vo2To_vbs_true']} for r in rows}


def _iter_csv_lines(path, domain):
    """Yield lines of lava1302 submission CSV(s), accepting the original zip."""
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as outer:
            csv_entries = [n for n in outer.namelist() if n.lower().endswith('.csv')]
            nested = [n for n in outer.namelist() if n.lower().endswith('.zip')]
            handles = [io.TextIOWrapper(outer.open(n), encoding='utf-8')
                       for n in csv_entries]
            for n in nested:
                inner = zipfile.ZipFile(io.BytesIO(outer.read(n)))
                handles += [io.TextIOWrapper(inner.open(m), encoding='utf-8')
                            for m in inner.namelist()
                            if m.lower().endswith('.csv') and domain in os.path.basename(m).lower()]
            for h in handles:
                for line in h:
                    yield line
    else:
        with open(path, 'r') as f:
            for line in f:
                yield line


def load_hil_poses(path, domain):
    """Read lava1302 submission poses for one HIL domain.

    The CSV columns are: category, filename, q1..q4, r1..r3, ...
    Quaternions are (qw, qx, qy, qz), matching the SPEED+ convention used by
    the lava1302 submission script.
    """
    poses = {}
    for line in _iter_csv_lines(path, domain):
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        parts = [p.strip() for p in line.split(',')]
        if len(parts) < 9 or parts[0] != domain:
            continue
        poses[parts[1]] = {'q': [float(x) for x in parts[2:6]],
                           'r': [float(x) for x in parts[6:9]]}
    if not poses:
        raise ValueError(f'No "{domain}" rows found in {path}')
    return poses


# --------------------------------------------------------------------------
# Face-label recovery
# --------------------------------------------------------------------------
def recover_face_labels(renderer, pose_map, lava_mask_dir, n_views, width, height):
    """Vote per-face part ids using lava1302's synthetic fine-grained masks."""
    names = sorted(pose_map.keys())
    step = max(1, len(names) // n_views)
    names = names[::step][:n_views]

    num_faces = len(renderer.faces)
    votes = np.zeros((num_faces, 6), np.int64)

    for i, name in enumerate(names):
        mask_path = os.path.join(lava_mask_dir, os.path.splitext(name)[0] + '.png')
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            continue
        if mask.shape[:2] != (height, width):
            mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
        pose = pose_map[name]

        ids = renderer.face_ids(pose['q'], pose['r'], width, height)
        silhouette = (ids >= 0).astype(np.uint8)
        # ignore the 1-px rim: rasterization and anti-aliasing disagree there
        silhouette = cv2.erode(silhouette, np.ones((3, 3), np.uint8)) > 0
        sel = silhouette & (mask > 0)
        if not sel.any():
            continue

        key = ids[sel].astype(np.int64) * 6 + mask[sel].astype(np.int64)
        votes += np.bincount(key, minlength=num_faces * 6).reshape(num_faces, 6)

        if (i + 1) % 50 == 0 or i == len(names) - 1:
            print(f'  voting {i + 1}/{len(names)} ({name})')

    face_labels = votes.argmax(axis=1).astype(np.uint8)
    coverage = votes.sum(axis=1)
    confidence = votes.max(axis=1) / np.maximum(coverage, 1)

    # Give never-voted faces the majority label of their vertex neighbours
    unlabeled = coverage == 0
    if unlabeled.any():
        vert_faces = [[] for _ in range(len(renderer.vertices))]
        for fi, tri in enumerate(renderer.faces):
            for vi in tri:
                vert_faces[vi].append(fi)
        for _ in range(5):
            for fi in np.where(unlabeled)[0]:
                neigh = set()
                for vi in renderer.faces[fi]:
                    neigh.update(vert_faces[vi])
                neigh.discard(fi)
                labs = face_labels[list(neigh)]
                labs = labs[labs > 0]
                if len(labs):
                    face_labels[fi] = np.bincount(labs).argmax()
                    unlabeled[fi] = False
            if not unlabeled.any():
                break

    print(f'  face coverage: {float((coverage > 0).mean()):.4f}, '
          f'mean vote confidence: {float(confidence[coverage > 0].mean()):.4f}')
    print('  faces per class: ' + ', '.join(
        f'{CLASS_NAMES[c]}={int((face_labels == c).sum())}' for c in range(1, 6)))
    return face_labels


def evaluate(renderer, face_labels, pose_map, names, reference_dir,
             width, height, nbins, fine_reference):
    """Per-class / silhouette IoU against reference masks."""
    class_ious = {c: [] for c in range(1, 6)}
    silhouette_ious = []
    for name in names:
        ref_path = os.path.join(reference_dir, os.path.splitext(name)[0] + '.png')
        if not os.path.isfile(ref_path):
            ref_path = os.path.join(reference_dir, name)
        ref = cv2.imread(ref_path, cv2.IMREAD_GRAYSCALE)
        if ref is None:
            continue
        if ref.shape[:2] != (height, width):
            ref = cv2.resize(ref, (width, height), interpolation=cv2.INTER_NEAREST)

        pose = pose_map[name]
        pred = renderer.labels(pose['q'], pose['r'], face_labels,
                               width, height, nbins=nbins)
        gt_fg, pred_fg = ref > 0, pred > 0
        silhouette_ious.append((gt_fg & pred_fg).sum() / max((gt_fg | pred_fg).sum(), 1))

        if fine_reference:
            for c in range(1, 6):
                p, g = pred == c, ref == c
                if g.any():
                    class_ious[c].append((p & g).sum() / max((p | g).sum(), 1))

    if silhouette_ious:
        ious = np.asarray(silhouette_ious)
        print(f'  silhouette IoU: mean {ious.mean():.4f} / median {np.median(ious):.4f} '
              f'({len(ious)} images)')
    for c, vals in class_ious.items():
        if vals:
            print(f'  class {c} ({CLASS_NAMES[c]}) IoU: {float(np.mean(vals)):.4f}')


def save_palette(out_path):
    """Save a color legend for the class ids."""
    swatch_w, swatch_h = 150, 70
    canvas = np.zeros((swatch_h, swatch_w * 6, 3), np.uint8)
    for c in range(6):
        canvas[:, c * swatch_w:(c + 1) * swatch_w] = CLASS_COLORS[c]
        cv2.putText(canvas, CLASS_NAMES[c], (c * swatch_w + 6, swatch_h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cv2.imwrite(out_path, canvas)
    print(f'  color legend -> {out_path}')


def save_montage(renderer, face_labels, pose_map, names, image_dir, out_path,
                 width, height, nbins, n_vis=4):
    tiles = []
    for name in names[:n_vis]:
        image_path = os.path.join(image_dir, name)
        image = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if image is None:
            continue
        image = cv2.resize(image, (width, height))
        pose = pose_map[name]
        pred = renderer.labels(pose['q'], pose['r'], face_labels,
                               width, height, nbins=nbins)
        overlaid = cv2.addWeighted(image, 0.55, CLASS_COLORS[pred], 0.45, 0)
        cv2.putText(overlaid, name, (5, 16), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(overlaid)
    if tiles:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        cv2.imwrite(out_path, np.concatenate(tiles, axis=1))
        print(f'  overlay montage -> {out_path}')


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    args = parse_args()
    width, height = args.size

    renderer = MeshRenderer(
        args.mesh, os.path.join(args.root, 'camera.json'))

    if os.path.isfile(args.face_labels):
        print(f'Loading face labels from {args.face_labels}')
        face_labels = np.load(args.face_labels)
    else:
        print('Recovering per-face class ids from lava1302 synthetic masks...')
        synthetic_poses = load_synthetic_poses(args.root, 'train')
        synthetic_poses.update(load_synthetic_poses(args.root, 'validation'))
        face_labels = recover_face_labels(
            renderer, synthetic_poses, args.lava_mask_dir,
            args.n_views, width, height)
        os.makedirs(os.path.dirname(args.face_labels), exist_ok=True)
        np.save(args.face_labels, face_labels)
        print(f'  cached -> {args.face_labels}')

    if args.recover_only:
        return

    if args.domain == 'synthetic':
        pose_map = load_synthetic_poses(args.root, args.split)
        image_dir = os.path.join(args.root, 'synthetic', 'images')
        reference_dir = args.lava_mask_dir
        default_tag = f'synthetic_{args.split}'
    else:
        if args.pose_csv is None:
            raise ValueError('--pose-csv is required for lightbox / sunlamp')
        pose_map = load_hil_poses(args.pose_csv, args.domain)
        image_dir = os.path.join(args.root, args.domain, 'images')
        reference_dir = os.path.join(args.root, args.domain, 'masks')
        default_tag = args.domain

    names = sorted(pose_map.keys())[::args.stride]
    if args.limit > 0:
        names = names[:args.limit]
    if not names:
        raise ValueError('No images selected')

    out_dir = args.out_dir or os.path.join(
        REPO_ROOT, 'results', 'surface_labels',
        f'{default_tag}_{width}x{height}')
    os.makedirs(out_dir, exist_ok=True)
    rgb_dir = out_dir + '_rgb'
    if args.rgb:
        os.makedirs(rgb_dir, exist_ok=True)
    print(f'Rendering {len(names)} label maps to {out_dir}')
    print(f'  size {width}x{height}, nbins={args.nbins}, '
          f'classes: 1={CLASS_NAMES[1]}, 2={CLASS_NAMES[2]}, '
          f'3..5={CLASS_NAMES[3]}..{CLASS_NAMES[5]}')

    for i, name in enumerate(names):
        pose = pose_map[name]
        label = renderer.labels(pose['q'], pose['r'], face_labels,
                                width, height, nbins=args.nbins)
        stem = os.path.splitext(name)[0] + '.png'
        cv2.imwrite(os.path.join(out_dir, stem), label)
        if args.rgb:
            rgb = cv2.resize(CLASS_COLORS[label], None, fx=2, fy=2,
                             interpolation=cv2.INTER_NEAREST)
            cv2.imwrite(os.path.join(rgb_dir, stem), rgb)
        if (i + 1) % 100 == 0 or i == len(names) - 1:
            print(f'  {i + 1}/{len(names)}')

    if args.rgb:
        save_palette(os.path.join(REPO_ROOT, 'results', 'visualizations',
                                  'surface_labels_palette.png'))

    if args.eval:
        print('Evaluating rendered silhouettes against reference masks...')
        evaluate(renderer, face_labels, pose_map, names, reference_dir,
                 width, height, args.nbins, fine_reference=(args.domain == 'synthetic'))

    if args.vis > 0:
        montage = os.path.join(
            REPO_ROOT, 'results', 'visualizations',
            f'surface_labels_{default_tag}.png')
        save_montage(renderer, face_labels, pose_map, names, image_dir,
                     montage, width, height, args.nbins, args.vis)


if __name__ == '__main__':
    main()
