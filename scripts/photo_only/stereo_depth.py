"""Per-frame depth from the left/right pair (classical SGM; no learning, no LiDAR).

<calib> chooses whose stereo geometry is used to (re-)rectify each pair before matching:
    orig            the checkerboard calibration as shipped (images in <work>/images are already rectified with it)
    <sfm_name>      intrinsics + left->right pose taken from that COLMAP model (e.g. sfm_selfcal_rgb: one shared
                    re-estimated rig; sfm_relax_rgb: an individual left->right pose for every frame)
Matchers: rgb, nir, fuse (per-pixel: average where rgb and nir agree within 1 px, else the one with more texture)
Output: <work>/depth/<calib>__<method>[_s<scale>]/<frame>.npz
        z (m, 0 = invalid), K (3x3 for this depth map), R (depth-camera axes from the rectified-left camera axes)
Usage: python scripts/photo/stereo_depth.py <work_dir> <calib> [scale=0.5] [methods=rgb,nir,fuse]
"""
import os
import sys

import cv2
import numpy as np

from common import imread, load_rect


def sgbm_pair(L, R, ndisp, block=5):
    P1, P2 = 8 * block * block, 32 * block * block
    m = cv2.StereoSGBM_create(0, ndisp, block, P1=P1, P2=P2, disp12MaxDiff=-1, uniquenessRatio=5,
                              speckleWindowSize=0, mode=cv2.STEREO_SGBM_MODE_HH)
    pad = lambda a: cv2.copyMakeBorder(a, 0, 0, ndisp, 0, cv2.BORDER_CONSTANT, value=0)
    dl = m.compute(pad(L), pad(R)).astype(np.float32)[:, ndisp:] / 16.0
    Lf, Rf = L[:, ::-1].copy(), R[:, ::-1].copy()
    dr = m.compute(pad(Rf), pad(Lf)).astype(np.float32)[:, ndisp:][:, ::-1] / 16.0
    return dl, dr


def lr_error(dl, dr):
    h, w = dl.shape
    xs = np.tile(np.arange(w, dtype=np.float32), (h, 1))
    ys = np.repeat(np.arange(h, dtype=np.float32)[:, None], w, 1)
    drw = cv2.remap(dr, xs - dl, ys, cv2.INTER_LINEAR, borderValue=-1)
    e = np.abs(dl - drw)
    e[(dl <= 0) | (drw <= 0)] = np.inf
    return e


def texture(img, k=9):
    gx = cv2.Sobel(img.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    return cv2.boxFilter(np.abs(gx), -1, (k, k))


def clean(d, max_speckle=400, diff=1.0):
    d16 = (np.where(d > 0, d, -1) * 16).astype(np.int16)
    cv2.filterSpeckles(d16, -16, max_speckle, int(diff * 16))
    out = d16.astype(np.float32) / 16.0
    out[out <= 0] = 0
    return out


def disparity(L, R, ndisp, lr_tol=1.0):
    dl, dr = sgbm_pair(L, R, ndisp)
    e = lr_error(dl, dr)
    return clean(np.where(e <= lr_tol, dl, 0).astype(np.float32))


def gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def model_geometry(work, sfm, mod_hint="rgb"):
    """Per-frame (K_L, dist_L, K_R, dist_R, R, T) from a COLMAP model; R,T: X_right = R X_left + T (metres)."""
    import pycolmap
    rec = pycolmap.Reconstruction(os.path.join(work, sfm, "sparse", sorted(os.listdir(os.path.join(work, sfm, "sparse")))[0])
                                  if not os.path.exists(os.path.join(work, sfm, "summary.json")) else
                                  os.path.join(work, sfm, "sparse", __import__("json").load(
                                      open(os.path.join(work, sfm, "summary.json")))["model"]))
    P = np.load(os.path.join(work, sfm, "poses.npz"))
    pose = dict(zip(P["names"], P["T_world_cam"]))

    def kd(cam):
        p = np.array(cam.params)
        K = np.array([[p[0], 0, p[2]], [0, p[1], p[3]], [0, 0, 1]])
        return K, (p[4:8] if len(p) >= 8 else np.zeros(4))
    cams = {im.name: kd(rec.cameras[im.camera_id]) for im in rec.images.values()}
    out = {}
    for n in pose:
        if "L/" not in n:
            continue
        nr = n.replace("L/", "R/")
        if nr not in pose:
            continue
        rel = np.linalg.inv(pose[nr]) @ pose[n]
        out[os.path.basename(n)] = (*cams[n], *cams[nr], rel[:3, :3], rel[:3, 3])
    return out


def main(work, calib, scale=0.5, methods=("rgb", "nir", "fuse")):
    rect = load_rect(work)
    w, h = [int(x) for x in rect["size"]]
    img = os.path.join(work, "images", "rig1")
    names = sorted(os.listdir(os.path.join(img, "rgbL")))
    geo = None if calib == "orig" else model_geometry(work, calib)
    fixp = os.path.join(work, "stereo_fix.json")
    tz = __import__("json").load(open(fixp)).get("tz_m", 0.0) if (calib == "orig" and os.path.exists(fixp)) else 0.0
    tag = "" if scale == 1.0 else f"_s{scale:g}"
    for m in methods:
        os.makedirs(os.path.join(work, "depth", f"{calib}__{m}{tag}"), exist_ok=True)
    for n in names:
        if geo is None:
            f, B, cx, cy = rect["f"], rect["B"], rect["cx"], rect["cy"]
            Rn, maps = np.eye(3), None
        else:
            if n not in geo:
                continue
            KL, dL, KR, dR, R, T = geo[n]
            R1, R2, P1, P2, _, _, _ = cv2.stereoRectify(KL, dL, KR, dR, (w, h), R, T,
                                                        flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
            maps = (cv2.initUndistortRectifyMap(KL, dL, R1, P1, (w, h), cv2.CV_32FC1),
                    cv2.initUndistortRectifyMap(KR, dR, R2, P2, (w, h), cv2.CV_32FC1))
            f, cx, cy, B, Rn = P1[0, 0], P1[0, 2], P1[1, 2], -P2[0, 3] / P2[0, 0], R1
        ndisp = int(np.ceil(f * scale * B / 1.2 / 16) * 16)
        res = {}
        col = imread(os.path.join(img, "rgbL", n))
        if maps is not None:
            col = cv2.remap(col, maps[0][0], maps[0][1], cv2.INTER_LINEAR)
        col = cv2.resize(col, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        for mod in ("rgb", "nir"):
            L = gray(imread(os.path.join(img, mod + "L", n)))
            R_ = gray(imread(os.path.join(img, mod + "R", n)))
            if maps is not None:
                L = cv2.remap(L, maps[0][0], maps[0][1], cv2.INTER_LINEAR)
                R_ = cv2.remap(R_, maps[1][0], maps[1][1], cv2.INTER_LINEAR)
            if scale != 1.0:
                L = cv2.resize(L, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                R_ = cv2.resize(R_, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            cl = cv2.createCLAHE(2.0, (8, 8))
            L, R_ = cl.apply(L), cl.apply(R_)
            res[mod] = (disparity(L, R_, ndisp), texture(L))
        if "fuse" in methods:
            (dr_, tr), (dn, tn) = res["rgb"], res["nir"]
            vr, vn = dr_ > 0, dn > 0
            agree = vr & vn & (np.abs(dr_ - dn) <= 1.0)
            pick_r = vr & (~vn | (vn & ~agree & (tr >= tn)))
            pick_n = vn & (~vr | (vr & ~agree & (tn > tr)))
            d = np.where(agree, 0.5 * (dr_ + dn), np.where(pick_r, dr_, np.where(pick_n, dn, 0)))
            res["fuse"] = (clean(d.astype(np.float32)), None)
        K = np.array([[f * scale, 0, cx * scale], [0, f * scale, cy * scale], [0, 0, 1]])
        for m in methods:
            d = res[m][0]
            xs = np.arange(d.shape[1], dtype=np.float32)[None, :]
            num = f * scale * B - (xs - d - cx * scale) * tz   # right camera tz metres ahead of the left one
            z = np.where(d > 0, num / np.maximum(d, 1e-6), 0).astype(np.float32)
            np.savez_compressed(os.path.join(work, "depth", f"{calib}__{m}{tag}", n[:-4] + ".npz"), z=z, K=K, R=Rn)
            cv2.imencode(".jpg", col)[1].tofile(os.path.join(work, "depth", f"{calib}__{m}{tag}", n[:-4] + ".jpg"))
        print(n, {m: f"{(res[m][0] > 0).mean():.2f}" for m in methods}, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 0.5,
         tuple(sys.argv[4].split(",")) if len(sys.argv) > 4 else ("rgb", "nir", "fuse"))
