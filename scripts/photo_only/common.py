"""Shared helpers for the photo-only (no LiDAR input) reconstruction experiments.

Rule of this folder: LiDAR may be read ONLY by gt_lidar.py / eval_*.py (answer key). Everything that builds a
reconstruction (prep_rectify, stereo_depth, colmap_rig, fuse_*, mvs_*) must never open storage.hdf5 or
cam2lidar.npy or any LiDAR-derived pose file.
"""
import os

import cv2
import numpy as np

TOOLS = r"C:\Users\chanwookim\3d_recon_data"
COLMAP = os.path.join(TOOLS, "colmap", "bin", "colmap.exe")
OPENMVS = os.path.join(TOOLS, "openmvs", "vc17", "x64", "Release")


def frames(seq):
    return sorted(d for d in os.listdir(seq) if os.path.isdir(os.path.join(seq, d)))


def imread(path, flags=cv2.IMREAD_COLOR):
    """cv2.imread that survives non-ASCII (Korean) paths on Windows."""
    return cv2.imdecode(np.fromfile(path, np.uint8), flags)


def imwrite(path, img, params=None):
    ext = os.path.splitext(path)[1]
    ok, buf = cv2.imencode(ext, img, params or [])
    assert ok, path
    buf.tofile(path)


def rectification(seq):
    """Stereo rectification from the camera calibration only (calibration.npz, checkerboard based)."""
    c = dict(np.load(os.path.join(seq, "calibration.npz")))
    first = os.path.join(seq, frames(seq)[0], "rgb")
    if os.path.exists(os.path.join(first, "left.png")):
        # sampled_540p: the delivered left.png / right.png are ALREADY rectified (raw row offset ~0.5 px).
        # Convention of the authors' loader (dataloader/points.py): f = mtx_left fx, principal point of
        # mtx_left, baseline |T|. Rectifying again with R, T breaks the pairs (5 px rows, ~26 px disparity).
        im = imread(os.path.join(first, "left.png"))
        size = (im.shape[1], im.shape[0])
        K = c["mtx_left"]
        f, cx, cy, B = float(K[0, 0]), float(K[0, 2]), float(K[1, 2]), float(np.linalg.norm(c["T"])) / 1000.0
        x, y = np.meshgrid(np.arange(size[0], dtype=np.float32), np.arange(size[1], dtype=np.float32))
        P1 = np.array([[f, 0, cx, 0], [0, f, cy, 0], [0, 0, 1, 0]])
        P2 = P1.copy(); P2[0, 3] = -f * B * 1000.0
        return dict(size=size, R1=np.eye(3), R2=np.eye(3), P1=P1, P2=P2, Q=np.eye(4), mapL=(x, y), mapR=(x, y),
                    f=f, cx=cx, cy=cy, B=B, roi1=(0, 0, *size), roi2=(0, 0, *size))
    if "image_size" in c:
        size = tuple(int(x) for x in c["image_size"])  # (w, h)
    else:
        im = imread(os.path.join(first, "left.png" if os.path.exists(os.path.join(first, "left.png")) else "left_distorted.png"))
        size = (im.shape[1], im.shape[0])
    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
        c["mtx_left"], c["dist_left"], c["mtx_right"], c["dist_right"], size, c["R"], c["T"],
        flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
    mapL = cv2.initUndistortRectifyMap(c["mtx_left"], c["dist_left"], R1, P1, size, cv2.CV_32FC1)
    mapR = cv2.initUndistortRectifyMap(c["mtx_right"], c["dist_right"], R2, P2, size, cv2.CV_32FC1)
    f = float(P1[0, 0])
    B = float(-P2[0, 3] / P2[0, 0]) / 1000.0  # metres (calibration T is in mm)
    return dict(size=size, R1=R1, R2=R2, P1=P1, P2=P2, Q=Q, mapL=mapL, mapR=mapR, f=f,
                cx=float(P1[0, 2]), cy=float(P1[1, 2]), B=B, roi1=roi1, roi2=roi2)


def load_rect(work):
    r = np.load(os.path.join(work, "rect.npz"))
    return {k: (r[k].item() if r[k].ndim == 0 else r[k]) for k in r.files}


def umeyama(src, dst, with_scale=True):
    """Least-squares similarity dst ~ s*R*src + t."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    U, S, Vt = np.linalg.svd(xd.T @ xs / len(src))
    D = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[2, 2] = -1
    R = U @ D @ Vt
    s = float((S * np.diag(D)).sum() / xs.var(0).sum()) if with_scale else 1.0
    t = mu_d - s * R @ mu_s
    return s, R, t


def write_ply(path, pts, colors=None, normals=None):
    import open3d as o3d
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.asarray(pts, np.float64)))
    if colors is not None:
        pc.colors = o3d.utility.Vector3dVector(np.asarray(colors, np.float64))
    if normals is not None:
        pc.normals = o3d.utility.Vector3dVector(np.asarray(normals, np.float64))
    o3d.io.write_point_cloud(path, pc)
