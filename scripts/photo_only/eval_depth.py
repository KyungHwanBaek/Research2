"""EVALUATION (reads LiDAR). Pose-free check: image depth of each frame vs that frame's own LiDAR returns.

For every LiDAR return projected in the rectified-left image (gt/depth/<frame>.npz) look up the image depth at
that pixel. Reported per range bin (LiDAR range):
    cover   fraction of LiDAR returns where the method gives a depth
    med     median |z_img - z_lidar| (cm)        rel  median relative error (%)
    <10cm   fraction of covered returns within 10 cm,   bad10% fraction with relative error > 10 %
    R@10cm  fraction of ALL LiDAR returns reconstructed within 10 cm (= cover x <10cm; accuracy and coverage
            in one number),  R@5%  same with a 5 % relative tolerance
--scale additionally multiplies each method's depth by ONE global factor (median LiDAR/photo ratio below 10 m)
before scoring: separates shape quality from the metric-scale error of the stereo calibration.
Usage: python scripts/photo_only/eval_depth.py <work_dir> <method> [<method> ...] [--scale]
"""
import json
import os
import sys

import numpy as np

BINS = [(1, 5), (5, 10), (10, 20), (20, 40), (1, 40)]


def evaluate(work, method, fix_scale=False, *, gt_depth_dir=None, frame_names=None, scale=None):
    gdir = gt_depth_dir or os.path.join(work, "gt", "depth")
    ddir = os.path.join(work, "depth", method)
    Z, D = [], []
    for fn in sorted(os.listdir(gdir) if frame_names is None else frame_names):
        p = os.path.join(ddir, fn)
        if not os.path.exists(p):
            if frame_names is not None:
                raise FileNotFoundError(p)
            continue
        g = np.load(os.path.join(gdir, fn))
        d = np.load(p)
        z, K, R = d["z"], d["K"], d["R"]
        X = g["xyz"] @ R.T  # LiDAR returns in the (possibly re-rectified) depth camera
        u = K[0, 0] * X[:, 0] / X[:, 2] + K[0, 2]
        v = K[1, 1] * X[:, 1] / X[:, 2] + K[1, 2]
        h, w = z.shape
        ui, vi = np.round(u).astype(int), np.round(v).astype(int)
        ok = (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
        Z.append(X[ok, 2]); D.append(z[vi[ok], ui[ok]])
    Z, D = np.concatenate(Z), np.concatenate(D)
    rows = {}
    if scale is not None:
        D = D * scale
        rows["scale"] = scale
    elif fix_scale:  # one global factor per method (what a single tape-measured distance would give)
        m = (D > 0) & (Z < 10)
        s = float(np.median(Z[m] / D[m]))
        D = D * s
        rows["scale"] = s
    for lo, hi in BINS:
        m = (Z >= lo) & (Z < hi)
        ok = m & (D > 0)
        e = np.abs(D[ok] - Z[ok])
        rows[f"{lo}-{hi}m"] = dict(n=int(m.sum()), cover=float(ok.sum() / max(m.sum(), 1)),
                                   med_cm=float(np.median(e) * 100) if len(e) else None,
                                   rel_pct=float(np.median(e / Z[ok]) * 100) if len(e) else None,
                                   in10cm=float((e < 0.10).mean()) if len(e) else None,
                                   bad10pct=float((e / Z[ok] > 0.10).mean()) if len(e) else None,
                                   bias_cm=float(np.median(D[ok] - Z[ok]) * 100) if len(e) else None,
                                   recall10cm=float((e < 0.10).sum() / max(m.sum(), 1)),
                                   recall5pct=float((e / Z[ok] < 0.05).sum() / max(m.sum(), 1)) if len(e) else 0.0)
    return rows


if __name__ == "__main__":
    fs = "--scale" in sys.argv
    args = [a for a in sys.argv[1:] if a != "--scale"]
    work = args[0]
    out = {}
    for m0 in args[1:]:
        m = m0 + ("|scale-corrected" if fs else "")
        out[m] = evaluate(work, m0, fs)
        print(f"== {m}" + (f"  (global scale x{out[m].pop('scale'):.4f})" if fs else ""))
        print(f"{'range':>8} {'n':>8} {'cover':>6} {'med cm':>7} {'bias cm':>8} {'rel %':>6} {'<10cm':>6} {'bad10%':>7} {'R@10cm':>7} {'R@5%':>6}")
        for k, r in out[m].items():
            if r["med_cm"] is None:
                continue
            print(f"{k:>8} {r['n']:>8} {r['cover']:>6.2f} {r['med_cm']:>7.1f} {r['bias_cm']:>8.1f} {r['rel_pct']:>6.2f} "
                  f"{r['in10cm']:>6.2f} {r['bad10pct']:>7.2f} {r['recall10cm']:>7.3f} {r['recall5pct']:>6.3f}")
    os.makedirs(os.path.join(work, "eval"), exist_ok=True)
    prev = {}
    pth = os.path.join(work, "eval", "depth.json")
    if os.path.exists(pth):
        prev = json.load(open(pth))
    prev.update(out)
    json.dump(prev, open(pth, "w"), indent=1)
