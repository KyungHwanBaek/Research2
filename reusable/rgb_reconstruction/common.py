"""Shared, scene-independent geometry operations. No LiDAR or dataset paths."""
from pathlib import Path
import hashlib
import json
import shutil
import struct

import numpy as np
from scipy.spatial.transform import Rotation


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def scene(work):
    work = Path(work)
    c = dict(np.load(work / 'scene/cameras.npz'))
    return c, json.loads((work / 'scene/metadata.json').read_text(encoding='utf-8'))


def resize_K(K, old, new):
    """Pixel-center-preserving resize. old/new are (width,height)."""
    sx, sy = np.array(new) / np.array(old)
    out = K.copy()
    out[0, 0] *= sx
    out[1, 1] *= sy
    out[0, 2] = (K[0, 2] + .5) * sx - .5
    out[1, 2] = (K[1, 2] + .5) * sy - .5
    return out


def zbuffer(points, K, pose, shape):
    """World points -> optical-axis z in the target OpenCV camera."""
    h, w = shape
    q = (points - pose[:3, 3]) @ pose[:3, :3]
    valid = np.isfinite(q).all(1) & (q[:, 2] > 0)
    q = q[valid]
    uv = q[:, :2] / q[:, 2:] * [K[0, 0], K[1, 1]] + K[:2, 2]
    xy = np.rint(uv).astype('int64')
    good = (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
    q, xy = q[good], xy[good]
    d = np.full(h * w, np.inf, dtype='float32')
    np.minimum.at(d, xy[:, 1] * w + xy[:, 0], q[:, 2])
    d[~np.isfinite(d)] = 0
    return d.reshape(h, w)


def align_cameras(predicted, target):
    """One Sim(3) for an entire window; no per-image pose replacement."""
    R = Rotation.from_matrix(target[:, :3, :3] @ predicted[:, :3, :3].transpose(0, 2, 1)).mean().as_matrix()
    x = predicted[:, :3, 3] @ R.T
    y = target[:, :3, 3]
    weights = np.ones(len(x))
    for _ in range(8):
        a = np.average(x, axis=0, weights=weights)
        b = np.average(y, axis=0, weights=weights)
        xx, yy = x - a, y - b
        denom = np.sum(weights[:, None] * xx * xx)
        if denom < 1e-12:
            raise ValueError('Camera centers have no translation. Window scale cannot be aligned reliably.')
        scale = float(np.sum(weights[:, None] * xx * yy) / denom)
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError('Window has invalid Sim(3) scale; inspect camera alignment.')
        t = b - scale * a
        errors = np.linalg.norm(scale * x + t - y, axis=1)
        robust = max(float(np.median(errors)) * 1.5, float(np.ptp(y, axis=0).max()) * .005, 1e-9)
        weights = np.minimum(1., robust / np.maximum(errors, 1e-12))
    rmse = float(np.sqrt(np.mean(np.sum((scale * x + t - y) ** 2, axis=1))))
    return scale, R, t, rmse


def classic_colmap(rec, dest, names=None):
    """Export classic binary files understood by common 2DGS/3DGS loaders."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    names = names or {im.name: im.name for im in rec.images.values()}
    used = sorted({im.camera_id for im in rec.images.values()})
    with (dest / 'cameras.bin').open('wb') as f:
        f.write(struct.pack('<Q', len(used)))
        for cid in used:
            c = rec.cameras[cid]
            mid = {'SIMPLE_PINHOLE': 0, 'PINHOLE': 1}[c.model_name]
            f.write(struct.pack('<iiQQ', cid, mid, c.width, c.height))
            f.write(np.asarray(c.params, dtype='<f8').tobytes())
    with (dest / 'images.bin').open('wb') as f:
        f.write(struct.pack('<Q', rec.num_reg_images()))
        for iid, im in sorted(rec.images.items()):
            E = im.cam_from_world().matrix()
            q = Rotation.from_matrix(E[:3, :3]).as_quat()[[3, 0, 1, 2]]
            f.write(struct.pack('<i7di', iid, *q, *E[:3, 3], im.camera_id))
            f.write(names[im.name].encode('utf-8') + b'\0')
            f.write(struct.pack('<Q', len(im.points2D)))
            a = np.empty(len(im.points2D), dtype=[('x', '<f8'), ('y', '<f8'), ('id', '<q')])
            for j, p in enumerate(im.points2D):
                a[j] = (*p.xy, int(p.point3D_id) if p.has_point3D() else -1)
            f.write(a.tobytes())
    with (dest / 'points3D.bin').open('wb') as f:
        f.write(struct.pack('<Q', rec.num_points3D()))
        for pid, p in sorted(rec.points3D.items()):
            f.write(struct.pack('<Q3d3BdQ', pid, *p.xyz, *p.color, p.error, len(p.track.elements)))
            for el in p.track.elements:
                f.write(struct.pack('<ii', el.image_id, el.point2D_idx))


def copy_file(src, dst):
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)


def require_new(path):
    path = Path(path)
    if path.exists():
        raise FileExistsError(f'Output exists; use a new path instead of overwriting: {path}')
    path.mkdir(parents=True)
    return path
