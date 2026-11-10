"""Photo-only estimate of the stereo disparity offset (left/right convergence error). No LiDAR.

For a rectified pair, disparity d = f*B/Z + delta. A wrong relative yaw of the two cameras (0.02 deg = 0.7 px
here) adds a constant delta, which hardly matters at 3 m but makes 15 m points 5-10 % too far or too near.
delta is observable without any range sensor: points triangulated ONLY from the left camera at different
key-frames (metres of baseline, independent of the stereo pair) give Z up to one global scale s, so
    d = (f*B/s) * (1/Z) + delta
is a straight line in 1/Z whose intercept is delta (the slope absorbs the unknown scale).
Usage: python scripts/photo_only/disp_offset.py <work_dir> <sfm_name>  -> <work>/<sfm_name>/disp_offset.json
"""
import json
import os
import sys

import numpy as np
import pycolmap

from common import load_rect


def triangulate(Ps, xs):
    A = []
    for P, x in zip(Ps, xs):
        A.append(x[0] * P[2] - P[0]); A.append(x[1] * P[2] - P[1])
    X = np.linalg.svd(np.array(A))[2][-1]
    return X[:3] / X[3]


def main(work, sfm):
    rect = load_rect(work)
    f, cx, cy, B = rect["f"], rect["cx"], rect["cy"], rect["B"]
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]])
    model = json.load(open(os.path.join(work, sfm, "summary.json")))["model"]
    rec = pycolmap.Reconstruction(os.path.join(work, sfm, "sparse", model))
    M, name = {}, {}
    for iid, im in rec.images.items():
        if im.has_pose:
            cfw = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
            M[iid] = cfw.matrix(); name[iid] = im.name
    by_name = {v: k for k, v in name.items()}
    invZ, disp, dy, px = [], [], [], []
    VX, VY, VD = [], [], []  # every left/right observation pair: vertical misalignment model
    for p in rec.points3D.values():
        obs = {e.image_id: rec.images[e.image_id].points2D[e.point2D_idx].xy for e in p.track.elements
               if e.image_id in M}
        left = [i for i in obs if "L/" in name[i]]
        for i in left:
            r = by_name.get(name[i].replace("L/", "R/"))
            if r in obs:
                VX.append(obs[r][0]); VY.append(obs[r][1]); VD.append(obs[i][1] - obs[r][1])
        if len(left) < 3:
            continue
        C = np.array([-M[i][:, :3].T @ M[i][:, 3] for i in left])
        if np.linalg.norm(C.max(0) - C.min(0)) < 1.0:   # need a real temporal baseline
            continue
        X = triangulate([K @ M[i] for i in left], [obs[i] for i in left])
        err = [np.linalg.norm((K @ (M[i][:, :3] @ X + M[i][:, 3]))[:2] / (M[i][2, :3] @ X + M[i][2, 3]) - obs[i]) for i in left]
        if max(err) > 1.5:
            continue
        for i in left:
            r = by_name.get(name[i].replace("L/", "R/"))
            if r in obs:
                Z = M[i][2, :3] @ X + M[i][2, 3]
                if Z > 1.5:
                    invZ.append(1 / Z); disp.append(obs[i][0] - obs[r][0]); dy.append(obs[i][1] - obs[r][1]); px.append(obs[r])
    invZ, disp, dy, px = np.array(invZ), np.array(disp), np.array(dy), np.array(px)
    ok = np.abs(dy - np.median(dy)) < 3.0
    invZ, disp, px = invZ[ok], disp[ok], px[ok]
    w = np.ones(len(disp))
    for _ in range(20):  # IRLS (Cauchy)
        A = np.c_[invZ, np.ones(len(invZ))] * w[:, None]
        a, delta = np.linalg.lstsq(A, disp * w, rcond=None)[0]
        r = disp - (a * invZ + delta)
        w = 1 / np.sqrt(1 + (r / 0.5) ** 2)
    # bootstrap spread
    rng = np.random.default_rng(0)
    bs = []
    for _ in range(200):
        j = rng.integers(0, len(disp), len(disp))
        A = np.c_[invZ[j], np.ones(len(j))] * w[j, None]
        bs.append(np.linalg.lstsq(A, disp[j] * w[j], rcond=None)[0][1])
    # extended model: delta varies over the image (focal / scale mismatch of the right camera -> term in x,
    # roll -> term in y) and a forward offset tz of the right camera (term x/Z, depth dependent)
    xn, yn = (px[:, 0] - cx) / 1000, (px[:, 1] - cy) / 1000
    A2 = np.c_[invZ, np.ones(len(invZ)), xn, yn, xn * invZ]
    w2 = np.ones(len(disp))
    for _ in range(30):
        c2 = np.linalg.lstsq(A2 * w2[:, None], disp * w2, rcond=None)[0]
        w2 = 1 / np.sqrt(1 + ((disp - A2 @ c2) / 0.5) ** 2)
    bs2 = []
    for _ in range(200):
        j = rng.integers(0, len(disp), len(disp))
        bs2.append(np.linalg.lstsq(A2[j] * w2[j, None], disp[j] * w2[j], rcond=None)[0])
    ext = dict(slope=float(c2[0]), d0=float(c2[1]), dx_per_kpx=float(c2[2]), dy_per_kpx=float(c2[3]),
               xz_term=float(c2[4]), tz_mm_equiv=float(c2[4] / f * 1000 * 1000), std=np.std(bs2, 0).tolist(),
               resid_simple_px=float(np.median(np.abs(disp - (a * invZ + delta)))),
               resid_ext_px=float(np.median(np.abs(disp - A2 @ c2))))
    VX, VY, VD = np.array(VX), np.array(VY), np.array(VD)
    m = np.abs(VD - np.median(VD)) < 3
    wv = np.ones(m.sum())
    for _ in range(20):  # dy = c0 + c1*(x-cx)/1000 + c2*(y-cy)/1000 as a function of the RIGHT pixel
        A = np.c_[np.ones(m.sum()), (VX[m] - cx) / 1000, (VY[m] - cy) / 1000]
        cv = np.linalg.lstsq(A * wv[:, None], VD[m] * wv, rcond=None)[0]
        wv = 1 / np.sqrt(1 + ((VD[m] - A @ cv) / 0.5) ** 2)
    res = dict(points=int(len(disp)), ext=ext, dy_model=cv.tolist(), dy_pairs=int(m.sum()),
               dy_residual_px=float(np.median(np.abs(VD[m] - A @ cv))), delta_px=float(delta), delta_std_px=float(np.std(bs)), slope=float(a),
               slope_over_fB=float(a / (f * B)), median_dy_px=float(np.median(dy)),
               depth_range_m=[float(1 / invZ.max()), float(np.percentile(1 / invZ, 95))])
    print(json.dumps(res, indent=1))
    json.dump(res, open(os.path.join(work, sfm, "disp_offset.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
