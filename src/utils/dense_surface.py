"""Deterministic surface-fragment asset and accelerated ray casting for dense P.

The asset is built once from the verified SPEED+ NeuS mesh
``mask_sets/part-level_mask/neus_meshes/mesh20000.obj``:

* The mesh vertex coordinates are already in metres in the Tango object frame
  used by ``src/utils/models/tangoPoints.mat``.  The fixed mesh->object
  transform is the identity matrix (recorded as ``MESH_TO_OBJECT``); the
  geometry check in ``verify_dense_p.py`` confirms that every annotated 3D
  keypoint lies within a few millimetres of the surface.
* Surface points are sampled by triangle area with a fixed NumPy seed.
* F=64 anchors are selected by deterministic farthest-point sampling, with
  ties resolved by the smallest sample index; the first anchor is the sample
  farthest from the sampled centroid (again smallest index on ties).
* Every sampled point is assigned to its nearest anchor (ties -> smallest
  anchor index).  Fragment radius r_f is the largest distance from anchor a_f
  to its assigned samples, lower-bounded by ``MIN_RADIUS``.  Empty fragments
  raise an error.
* The asset hash is SHA-256 over the mesh hash, parameters and canonical
  float64 anchor/radius bytes.  Training and inference call the same builder
  and verify the same mesh hash.

The ray caster uses a median-split BVH and a Numba-jitted Möller-Trumbore
traversal (double sided, nearest positive hit).  A pure NumPy fallback exists
for environments without Numba; it is intentionally simple and only meant for
correctness tests / small meshes.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import hashlib
import os
import struct

import numpy as np

# Verified fixed transform: mesh coordinates == Tango object-frame metres.
MESH_TO_OBJECT = np.eye(4, dtype=np.float64)
MESH_UNITS = 'm'

_LEAF_SIZE = 8
_ASSET_CACHE = {}


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _triangulate_polygon(indices):
    if len(indices) < 3:
        return []
    if len(indices) == 3:
        return [indices]
    return [[indices[0], indices[i], indices[i + 1]]
            for i in range(1, len(indices) - 1)]


def load_mesh(path, expected_sha256=None):
    """Load an OBJ or PLY mesh as ``(vertices [V,3] float64, faces [F,3] int64)``."""
    path = str(path)
    if not os.path.isfile(path):
        raise FileNotFoundError(f'Dense surface mesh not found: {path}')
    mesh_sha = sha256_file(path)
    if expected_sha256:
        expected = str(expected_sha256).strip().lower()
        if mesh_sha != expected:
            raise ValueError(
                f'Dense surface mesh SHA-256 mismatch for {path}: '
                f'expected {expected}, got {mesh_sha}')
    ext = os.path.splitext(path)[1].lower()
    if ext == '.obj':
        verts, faces = [], []
        with open(path, 'r', encoding='utf-8') as handle:
            for line in handle:
                if line.startswith('v '):
                    parts = line.split()
                    if len(parts) < 4:
                        raise ValueError(f'Malformed OBJ vertex line: {line!r}')
                    verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
                elif line.startswith('f '):
                    raw = line.split()[1:]
                    idx = []
                    for item in raw:
                        token = item.split('/')[0]
                        if not token:
                            raise ValueError(f'Malformed OBJ face line: {line!r}')
                        idx.append(int(token) - 1)
                    if any(i < 0 for i in idx):
                        raise ValueError('OBJ face index must be 1-based')
                    faces.extend(_triangulate_polygon(idx))
        vertices = np.asarray(verts, dtype=np.float64)
        triangles = np.asarray(faces, dtype=np.int64)
    elif ext == '.ply':
        from plyfile import PlyData
        data = PlyData.read(path)
        vertex = data['vertex']
        vertices = np.stack([np.asarray(vertex['x'], dtype=np.float64),
                             np.asarray(vertex['y'], dtype=np.float64),
                             np.asarray(vertex['z'], dtype=np.float64)], axis=-1)
        face_el = data['face']
        key = 'vertex_indices' if 'vertex_indices' in face_el.data.dtype.names \
            else 'vertex_index'
        polys = face_el[key]
        face_list = []
        for poly in polys:
            face_list.extend(_triangulate_polygon([int(i) for i in np.asarray(poly)]))
        triangles = np.asarray(face_list, dtype=np.int64)
    else:
        raise ValueError(f'Unsupported mesh format: {path}')

    if vertices.ndim != 2 or vertices.shape[1] != 3 or vertices.shape[0] < 3:
        raise ValueError(f'Invalid mesh vertices shape: {vertices.shape}')
    if triangles.ndim != 2 or triangles.shape[1] != 3 or triangles.shape[0] < 1:
        raise ValueError(f'Invalid mesh faces shape: {triangles.shape}')
    if triangles.min() < 0 or triangles.max() >= vertices.shape[0]:
        raise ValueError('Mesh face index out of range')
    if not np.isfinite(vertices).all():
        raise ValueError('Mesh contains non-finite vertices')
    return vertices, triangles, mesh_sha


def build_bvh(vertices, faces):
    """Build a median-split BVH and return contiguous arrays for ray casting."""
    tri = vertices[faces]  # [M, 3, 3]
    v0 = tri[:, 0]
    e1 = tri[:, 1] - tri[:, 0]
    e2 = tri[:, 2] - tri[:, 0]
    centroids = tri.mean(axis=1)
    tri_min = tri.min(axis=1)
    tri_max = tri.max(axis=1)
    order = np.arange(faces.shape[0], dtype=np.int64)

    bmin_list, bmax_list, left_list, right_list = [], [], [], []
    start_list, count_list, ids_list = [], [], []

    def build(indices):
        node = len(bmin_list)
        bmin_list.append(tri_min[indices].min(axis=0))
        bmax_list.append(tri_max[indices].max(axis=0))
        left_list.append(-1)
        right_list.append(-1)
        start_list.append(0)
        count_list.append(len(indices))
        ids_list.append(0)
        if len(indices) <= _LEAF_SIZE:
            left_list[node] = -1
            start_list[node] = 0
            count_list[node] = len(indices)
            ids_list[node] = node
            return node, indices
        center = centroids[indices]
        span = center.max(axis=0) - center.min(axis=0)
        axis = int(np.argmax(span))
        if span[axis] <= 0.0:
            # Degenerate identical centroids: split by index order.
            mid = len(indices) // 2
            left_idx = indices[:mid]
            right_idx = indices[mid:]
        else:
            sorter = np.argsort(center[:, axis], kind='stable')
            mid = len(indices) // 2
            left_idx = indices[sorter[:mid]]
            right_idx = indices[sorter[mid:]]
        lnode, left_sorted = build(left_idx)
        rnode, right_sorted = build(right_idx)
        left_list[node] = lnode
        right_list[node] = rnode
        start_list[node] = -1
        count_list[node] = len(indices)
        ids_list[node] = node
        return node, np.concatenate((left_sorted, right_sorted))

    root, sorted_indices = build(order)
    if root != 0:
        raise RuntimeError('BVH root must be node 0')
    # sorted_indices is the leaf-major permutation; leaf ranges are assigned below
    # by traversing leaves in node order.
    leaf_order = []
    leaf_start = {}
    leaf_count = {}
    for node in range(len(bmin_list)):
        if left_list[node] < 0:
            leaf_start[node] = len(leaf_order)
            # count_list still holds number of triangles under this node range
            # from build; for leaves it equals leaf size.
            leaf_count[node] = count_list[node]
            # We recompute leaf memberships deterministically below.
    # Reconstruct each leaf's triangles by recursing from root.
    leaf_members = {}

    def collect(node, indices):
        if left_list[node] < 0:
            leaf_members[node] = indices
            return
        # split again identically to recover the two child index sets
        center = centroids[indices]
        span = center.max(axis=0) - center.min(axis=0)
        axis = int(np.argmax(span))
        if span[axis] <= 0.0:
            mid = len(indices) // 2
            left_idx, right_idx = indices[:mid], indices[mid:]
        else:
            sorter = np.argsort(center[:, axis], kind='stable')
            mid = len(indices) // 2
            left_idx = indices[sorter[:mid]]
            right_idx = indices[sorter[mid:]]
        collect(left_list[node], left_idx)
        collect(right_list[node], right_idx)

    collect(0, order)
    ordered = []
    for node in range(len(bmin_list)):
        if left_list[node] < 0:
            members = leaf_members[node]
            start_list[node] = len(ordered)
            count_list[node] = len(members)
            ordered.extend(members.tolist())
    ordered = np.asarray(ordered, dtype=np.int64)
    if ordered.shape[0] != faces.shape[0]:
        raise RuntimeError('BVH leaf ordering did not cover all triangles')

    return {
        'v0': np.ascontiguousarray(v0[ordered]),
        'e1': np.ascontiguousarray(e1[ordered]),
        'e2': np.ascontiguousarray(e2[ordered]),
        'tri_id': np.ascontiguousarray(ordered),
        'bmin': np.ascontiguousarray(np.asarray(bmin_list, dtype=np.float64)),
        'bmax': np.ascontiguousarray(np.asarray(bmax_list, dtype=np.float64)),
        'left': np.ascontiguousarray(np.asarray(left_list, dtype=np.int32)),
        'right': np.ascontiguousarray(np.asarray(right_list, dtype=np.int32)),
        'start': np.ascontiguousarray(np.asarray(start_list, dtype=np.int32)),
        'count': np.ascontiguousarray(np.asarray(count_list, dtype=np.int32)),
    }


def sample_surface_points(vertices, faces, num_samples, seed):
    """Area-weighted random surface samples with a fixed seed."""
    tri = vertices[faces]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    total = float(areas.sum())
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError('Mesh has zero or non-finite surface area')
    cdf = np.cumsum(areas)
    cdf = cdf / total
    rng = np.random.default_rng(int(seed))
    u = rng.random(int(num_samples))
    face_idx = np.searchsorted(cdf, u, side='right')
    face_idx = np.clip(face_idx, 0, len(areas) - 1)
    r1 = np.sqrt(rng.random(int(num_samples)))
    r2 = rng.random(int(num_samples))
    t0 = tri[face_idx, 0]
    v1 = tri[face_idx, 1] - t0
    v2 = tri[face_idx, 2] - t0
    points = t0 + (r1 * (1.0 - r2))[:, None] * v1 + (r1 * r2)[:, None] * v2
    return points.astype(np.float64), areas


def deterministic_fps(points, num_anchors):
    """Deterministic farthest-point sampling (ties -> smallest point index)."""
    points = np.asarray(points, dtype=np.float64)
    n = points.shape[0]
    num_anchors = int(num_anchors)
    if num_anchors < 1 or num_anchors > n:
        raise ValueError('num_anchors must be in [1, num_samples]')
    centroid = points.mean(axis=0, keepdims=True)
    distances0 = np.linalg.norm(points - centroid, axis=1)
    first = int(np.argmax(distances0))  # first index on exact ties
    selected = [first]
    min_dist = np.linalg.norm(points - points[first], axis=1)
    for _ in range(1, num_anchors):
        idx = int(np.argmax(min_dist))
        selected.append(idx)
        if len(selected) == num_anchors:
            break
        dist = np.linalg.norm(points - points[idx], axis=1)
        np.minimum(min_dist, dist, out=min_dist)
    return np.asarray(selected, dtype=np.int64)


def assign_fragments(points, anchors):
    """Nearest anchor per point; ties -> smallest anchor index (row order)."""
    pts = np.asarray(points, dtype=np.float64)
    anc = np.asarray(anchors, dtype=np.float64)
    n = pts.shape[0]
    best = np.full(n, np.inf, dtype=np.float64)
    assign = np.zeros(n, dtype=np.int64)
    for f in range(anc.shape[0]):
        dist = np.linalg.norm(pts - anc[f], axis=1)
        update = dist < best  # strict: earlier anchor wins exact ties
        best[update] = dist[update]
        assign[update] = f
    return assign, best


def build_surface_asset(mesh_path, expected_sha256=None, num_anchors=64,
                        num_samples=65536, seed=20261222, min_radius=1e-3):
    """Build the deterministic anchors/radii asset from a mesh."""
    num_anchors = int(num_anchors)
    num_samples = int(num_samples)
    min_radius = float(min_radius)
    if num_anchors < 1:
        raise ValueError('num_anchors must be positive')
    if num_samples < num_anchors:
        raise ValueError('num_samples must be >= num_anchors')
    if not np.isfinite(min_radius) or min_radius <= 0.0:
        raise ValueError('min_radius must be finite and positive')

    vertices, faces, mesh_sha = load_mesh(mesh_path, expected_sha256)
    points, _ = sample_surface_points(vertices, faces, num_samples, seed)
    selected = deterministic_fps(points, num_anchors)
    anchors = points[selected].copy()
    assignment, _ = assign_fragments(points, anchors)

    counts = np.bincount(assignment, minlength=num_anchors)
    empty = np.flatnonzero(counts == 0)
    if empty.size:
        raise RuntimeError(
            f'Empty surface fragments after nearest-anchor assignment: {empty.tolist()}')
    radii = np.zeros(num_anchors, dtype=np.float64)
    dists = np.linalg.norm(points - anchors[assignment], axis=1)
    np.maximum.at(radii, assignment, dists)
    radii = np.maximum(radii, min_radius)
    if not np.isfinite(radii).all() or (radii <= 0).any():
        raise RuntimeError('Fragment radii must be finite and positive')

    h = hashlib.sha256()
    h.update(b'zznet-dense-surface-v1\0')
    h.update(mesh_sha.encode('ascii'))
    h.update(struct.pack('<IIId', num_anchors, num_samples, int(seed), min_radius))
    h.update(np.ascontiguousarray(anchors, dtype='<f8').tobytes())
    h.update(np.ascontiguousarray(radii, dtype='<f8').tobytes())
    asset_sha = h.hexdigest()

    bvh = build_bvh(vertices, faces)
    return {
        'mesh_path': str(mesh_path),
        'mesh_sha256': mesh_sha,
        'asset_sha256': asset_sha,
        'vertices': vertices,
        'faces': faces,
        'triangle_count': int(faces.shape[0]),
        'vertex_count': int(vertices.shape[0]),
        'bounds_min': vertices.min(axis=0),
        'bounds_max': vertices.max(axis=0),
        'num_anchors': num_anchors,
        'num_samples': num_samples,
        'sample_seed': int(seed),
        'min_radius': min_radius,
        'anchors': anchors,
        'radii': radii,
        'fragment_counts': counts,
        'bvh': bvh,
        'mesh_to_object': MESH_TO_OBJECT.copy(),
        'units': MESH_UNITS,
    }


def dense_mesh_path(cfg):
    path = str(cfg.DENSE.MESH)
    if not os.path.isabs(path):
        path = os.path.join(str(cfg.DATASET.ROOT), path)
    return path


def get_dense_asset(cfg, validate_keypoints=True):
    """Cached asset builder shared by training labels and inference decoding."""
    mesh_path = dense_mesh_path(cfg)
    key = (
        mesh_path,
        str(cfg.DENSE.MESH_SHA256),
        int(cfg.DENSE.NUM_ANCHORS),
        int(cfg.DENSE.SAMPLE_POINTS),
        int(cfg.DENSE.ASSET_SEED),
        float(cfg.DENSE.MIN_RADIUS),
    )
    cached = _ASSET_CACHE.get(key)
    if cached is not None:
        return cached
    asset = build_surface_asset(
        mesh_path,
        expected_sha256=str(cfg.DENSE.MESH_SHA256) if cfg.DENSE.MESH_SHA256 else None,
        num_anchors=cfg.DENSE.NUM_ANCHORS,
        num_samples=cfg.DENSE.SAMPLE_POINTS,
        seed=cfg.DENSE.ASSET_SEED,
        min_radius=cfg.DENSE.MIN_RADIUS,
    )
    if validate_keypoints:
        kp_path = str(cfg.DATASET.KEYPOINTS)
        if os.path.isfile(kp_path):
            from scipy.io import loadmat
            xyz = loadmat(kp_path)['tango3Dpoints'].astype(np.float64).T
            distances = point_to_surface_distances(xyz, asset['vertices'],
                                                    asset['faces'])
            max_dist = float(np.max(distances))
            asset['keypoint_surface_distance_m'] = distances
            asset['keypoint_surface_max_m'] = max_dist
            if not np.isfinite(max_dist) or max_dist > 0.02:
                raise ValueError(
                    'Dense surface mesh is not aligned with tangoPoints '
                    f'(max keypoint distance {max_dist:.4f} m > 0.02 m)')
    _ASSET_CACHE[key] = asset
    return asset


# ---------------------------------------------------------------------------
# Ray casting
# ---------------------------------------------------------------------------
try:
    from numba import njit
    _HAVE_NUMBA = True
except Exception:  # noqa: BLE001
    _HAVE_NUMBA = False
    def njit(*args, **kwargs):
        def wrap(fn):
            return fn
        return wrap


@njit(cache=True)
def _raycast_bvh_numba(origin, dirs, v0, e1, e2, bmin, bmax,
                       left, right, start, count, tri_id):
    n_rays = dirs.shape[0]
    hit_t = np.full(n_rays, np.inf, dtype=np.float64)
    hit_face = np.full(n_rays, -1, dtype=np.int64)
    stack = np.empty(128, dtype=np.int32)
    ox, oy, oz = origin[0], origin[1], origin[2]
    for r in range(n_rays):
        dx = dirs[r, 0]
        dy = dirs[r, 1]
        dz = dirs[r, 2]
        best = np.inf
        best_face = -1
        sp = 0
        stack[sp] = 0
        sp += 1
        while sp > 0:
            sp -= 1
            node = stack[sp]
            # Ray-AABB slab test, limited by current best hit distance.
            tmin = 0.0
            tmax = best
            miss = False
            if abs(dx) < 1e-15:
                if ox < bmin[node, 0] or ox > bmax[node, 0]:
                    miss = True
            else:
                inv = 1.0 / dx
                t1 = (bmin[node, 0] - ox) * inv
                t2 = (bmax[node, 0] - ox) * inv
                if t1 > t2:
                    t1, t2 = t2, t1
                if t1 > tmin:
                    tmin = t1
                if t2 < tmax:
                    tmax = t2
                if tmin > tmax:
                    miss = True
            if not miss:
                if abs(dy) < 1e-15:
                    if oy < bmin[node, 1] or oy > bmax[node, 1]:
                        miss = True
                else:
                    inv = 1.0 / dy
                    t1 = (bmin[node, 1] - oy) * inv
                    t2 = (bmax[node, 1] - oy) * inv
                    if t1 > t2:
                        t1, t2 = t2, t1
                    if t1 > tmin:
                        tmin = t1
                    if t2 < tmax:
                        tmax = t2
                    if tmin > tmax:
                        miss = True
            if not miss:
                if abs(dz) < 1e-15:
                    if oz < bmin[node, 2] or oz > bmax[node, 2]:
                        miss = True
                else:
                    inv = 1.0 / dz
                    t1 = (bmin[node, 2] - oz) * inv
                    t2 = (bmax[node, 2] - oz) * inv
                    if t1 > t2:
                        t1, t2 = t2, t1
                    if t1 > tmin:
                        tmin = t1
                    if t2 < tmax:
                        tmax = t2
                    if tmin > tmax:
                        miss = True
            if miss:
                continue
            lc = left[node]
            if lc < 0:
                s = start[node]
                end = s + count[node]
                for j in range(s, end):
                    e1x = e1[j, 0]
                    e1y = e1[j, 1]
                    e1z = e1[j, 2]
                    e2x = e2[j, 0]
                    e2y = e2[j, 1]
                    e2z = e2[j, 2]
                    pvecx = dy * e2z - dz * e2y
                    pvecy = dz * e2x - dx * e2z
                    pvecz = dx * e2y - dy * e2x
                    det = e1x * pvecx + e1y * pvecy + e1z * pvecz
                    if abs(det) < 1e-14:
                        continue
                    inv_det = 1.0 / det
                    tx = ox - v0[j, 0]
                    ty = oy - v0[j, 1]
                    tz = oz - v0[j, 2]
                    u = (tx * pvecx + ty * pvecy + tz * pvecz) * inv_det
                    if u < 0.0 or u > 1.0:
                        continue
                    qvecx = ty * e1z - tz * e1y
                    qvecy = tz * e1x - tx * e1z
                    qvecz = tx * e1y - ty * e1x
                    v = (dx * qvecx + dy * qvecy + dz * qvecz) * inv_det
                    if v < 0.0 or u + v > 1.0:
                        continue
                    t = (e2x * qvecx + e2y * qvecy + e2z * qvecz) * inv_det
                    if t > 1e-9 and t < best:
                        best = t
                        best_face = tri_id[j]
            else:
                rc = right[node]
                stack[sp] = rc
                sp += 1
                stack[sp] = lc
                sp += 1
        if best_face >= 0:
            hit_t[r] = best
            hit_face[r] = best_face
    return hit_t, hit_face


def _raycast_bvh_numpy_fallback(origin, dirs, bvh):
    """Slow but transparent reference ray caster (used only without Numba)."""
    origin = np.asarray(origin, dtype=np.float64).reshape(3)
    dirs = np.asarray(dirs, dtype=np.float64).reshape(-1, 3)
    v0 = bvh['v0']
    e1 = bvh['e1']
    e2 = bvh['e2']
    tri_id = bvh['tri_id']
    hit_t = np.full(dirs.shape[0], np.inf, dtype=np.float64)
    hit_face = np.full(dirs.shape[0], -1, dtype=np.int64)
    for r in range(dirs.shape[0]):
        d = dirs[r]
        best = np.inf
        best_f = -1
        # BVH stack traversal
        stack = [0]
        while stack:
            node = stack.pop()
            # AABB test
            tmin, tmax = 0.0, best
            miss = False
            for axis in range(3):
                if abs(d[axis]) < 1e-15:
                    if origin[axis] < bvh['bmin'][node, axis] or \
                            origin[axis] > bvh['bmax'][node, axis]:
                        miss = True
                        break
                else:
                    inv = 1.0 / d[axis]
                    t1 = (bvh['bmin'][node, axis] - origin[axis]) * inv
                    t2 = (bvh['bmax'][node, axis] - origin[axis]) * inv
                    if t1 > t2:
                        t1, t2 = t2, t1
                    tmin = max(tmin, t1)
                    tmax = min(tmax, t2)
                    if tmin > tmax:
                        miss = True
                        break
            if miss:
                continue
            if bvh['left'][node] < 0:
                s = int(bvh['start'][node])
                e = s + int(bvh['count'][node])
                pvec = np.cross(d[None, :], e2[s:e])
                det = np.einsum('ij,ij->i', e1[s:e], pvec)
                valid = np.abs(det) > 1e-14
                inv_det = np.zeros_like(det)
                inv_det[valid] = 1.0 / det[valid]
                tvec = origin[None, :] - v0[s:e]
                u = np.einsum('ij,ij->i', tvec, pvec) * inv_det
                valid &= (u >= 0.0) & (u <= 1.0)
                qvec = np.cross(tvec, e1[s:e])
                v = (qvec @ d) * inv_det
                valid &= (v >= 0.0) & (u + v <= 1.0)
                t = np.einsum('ij,ij->i', e2[s:e], qvec) * inv_det
                valid &= (t > 1e-9) & (t < best)
                if np.any(valid):
                    local = np.where(valid)[0]
                    j = local[np.argmin(t[local])]
                    best = float(t[j])
                    best_f = int(tri_id[s + j])
            else:
                stack.append(int(bvh['right'][node]))
                stack.append(int(bvh['left'][node]))
        if best_f >= 0:
            hit_t[r] = best
            hit_face[r] = best_f
    return hit_t, hit_face


def raycast_mesh(asset, origin, dirs):
    """Nearest positive intersection for unit ``dirs`` from ``origin``.

    Returns ``(t, face_id)`` with ``t=inf`` and ``face_id=-1`` for misses.
    """
    origin = np.ascontiguousarray(origin, dtype=np.float64).reshape(3)
    dirs = np.ascontiguousarray(dirs, dtype=np.float64).reshape(-1, 3)
    bvh = asset['bvh']
    if _HAVE_NUMBA:
        return _raycast_bvh_numba(
            origin, dirs, bvh['v0'], bvh['e1'], bvh['e2'],
            bvh['bmin'], bvh['bmax'], bvh['left'], bvh['right'],
            bvh['start'], bvh['count'], bvh['tri_id'])
    return _raycast_bvh_numpy_fallback(origin, dirs, bvh)


# ---------------------------------------------------------------------------
# Geometry validation helpers
# ---------------------------------------------------------------------------
def point_to_surface_distances(points, vertices, faces):
    """Exact point-to-triangle surface distance for a small set of points."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    tri = np.asarray(vertices, dtype=np.float64)[np.asarray(faces, dtype=np.int64)]
    out = np.zeros(pts.shape[0], dtype=np.float64)
    for i, p in enumerate(pts):
        a = tri[:, 0]
        b = tri[:, 1]
        c = tri[:, 2]
        ab = b - a
        ac = c - a
        ap = p[None, :] - a
        d1 = np.einsum('ij,ij->i', ab, ap)
        d2 = np.einsum('ij,ij->i', ac, ap)
        bp = p[None, :] - b
        d3 = np.einsum('ij,ij->i', ab, bp)
        d4 = np.einsum('ij,ij->i', ac, bp)
        cp = p[None, :] - c
        d5 = np.einsum('ij,ij->i', ab, cp)
        d6 = np.einsum('ij,ij->i', ac, cp)
        vc = d1 * d4 - d3 * d2
        vb = d5 * d2 - d1 * d6
        va = d3 * d6 - d5 * d4
        denom = va + vb + vc
        denom = np.where(np.abs(denom) < 1e-30, 1e-30, denom)
        v = vb / denom
        w = vc / denom
        closest = a + ab * v[:, None] + ac * w[:, None]
        m1 = (d1 <= 0) & (d2 <= 0)
        closest[m1] = a[m1]
        m2 = (d3 >= 0) & (d4 <= d3)
        closest[m2] = b[m2]
        m3 = (d6 >= 0) & (d5 <= d6)
        closest[m3] = c[m3]
        m4 = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
        t4 = d1[m4] / np.maximum(d1[m4] - d3[m4], 1e-30)
        closest[m4] = a[m4] + t4[:, None] * ab[m4]
        m5 = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
        t5 = d2[m5] / np.maximum(d2[m5] - d6[m5], 1e-30)
        closest[m5] = a[m5] + t5[:, None] * ac[m5]
        m6 = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
        den6 = np.maximum((d4[m6] - d3[m6]) + (d5[m6] - d6[m6]), 1e-30)
        t6 = (d4[m6] - d3[m6]) / den6
        closest[m6] = b[m6] + t6[:, None] * (c[m6] - b[m6])
        out[i] = float(np.min(np.linalg.norm(closest - p[None, :], axis=1)))
    return out


def mesh_geometry_summary(asset):
    """Metadata used by the pre-launch audit and verification report."""
    vertices = asset['vertices']
    faces = asset['faces']
    tri = vertices[faces]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = 0.5 * np.linalg.norm(cross, axis=1)
    signed_volume = float(np.einsum(
        'ij,ij->i', tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6.0)
    edges = {}
    for a, b, c in faces:
        for u, v in ((a, b), (b, c), (c, a)):
            key = (int(min(u, v)), int(max(u, v)))
            edges[key] = edges.get(key, 0) + 1
    edge_hist = {}
    for value in edges.values():
        edge_hist[str(value)] = edge_hist.get(str(value), 0) + 1
    return {
        'vertices': int(vertices.shape[0]),
        'faces': int(faces.shape[0]),
        'bounds_min': vertices.min(axis=0).tolist(),
        'bounds_max': vertices.max(axis=0).tolist(),
        'extent': (vertices.max(axis=0) - vertices.min(axis=0)).tolist(),
        'centroid': vertices.mean(axis=0).tolist(),
        'surface_area_m2': float(area.sum()),
        'signed_volume_m3': signed_volume,
        'negative_oriented_faces': int(
            (np.einsum('ij,ij->i', cross, tri.mean(axis=1) - vertices.mean(axis=0))
             < 0).sum()),
        'edge_incidence_histogram': edge_hist,
        'manifold_edges_only': set(edge_hist) <= {'2'},
        'mesh_sha256': asset['mesh_sha256'],
        'asset_sha256': asset['asset_sha256'],
        'units': asset['units'],
        'mesh_to_object': asset['mesh_to_object'].tolist(),
        'num_anchors': asset['num_anchors'],
        'num_samples': asset['num_samples'],
        'sample_seed': asset['sample_seed'],
        'min_radius': asset['min_radius'],
        'radii_min': float(np.min(asset['radii'])),
        'radii_max': float(np.max(asset['radii'])),
        'fragment_count_min': int(np.min(asset['fragment_counts'])),
        'fragment_count_max': int(np.max(asset['fragment_counts'])),
        'empty_fragments': int((asset['fragment_counts'] == 0).sum()),
    }
