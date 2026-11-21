"""Vertical stereo misalignment from left/right feature matches only (no SfM, no LiDAR).

Some sequences (sampled_540p) are several pixels off vertically after rectifying with the shipped calibration,
too much for a rigid-rig SfM to start from. This fits dy = c0 + c1*x + c2*y on SIFT matches of every N-th pair
and writes it in the format prep_fix.py reads (horizontal terms zero), so that
    python prep_fix.py <work> prefix <new_work>
produces row-aligned pairs. The horizontal terms are estimated later by disp_offset.py on the SfM model.
Usage: python scripts/photo_only/dy_prefix.py <work_dir> [every=6]
"""
import json
import os
import sys

import cv2
import numpy as np

from common import imread, load_rect


def main(work, every=6):
    rect = load_rect(work)
    d = os.path.join(work, "images", "rig1")
    names = sorted(os.listdir(os.path.join(d, "rgbL")))[::int(every)]
    sift = cv2.SIFT_create(4000)
    X, Y, D = [], [], []
    for n in names:
        L = imread(os.path.join(d, "rgbL", n), cv2.IMREAD_GRAYSCALE)
        R = imread(os.path.join(d, "rgbR", n), cv2.IMREAD_GRAYSCALE)
        k1, d1 = sift.detectAndCompute(L, None)
        k2, d2 = sift.detectAndCompute(R, None)
        good = [a for a, b in cv2.BFMatcher().knnMatch(d1, d2, 2) if a.distance < 0.7 * b.distance]
        p1 = np.array([k1[a.queryIdx].pt for a in good]); p2 = np.array([k2[a.trainIdx].pt for a in good])
        dy = p1[:, 1] - p2[:, 1]
        ok = (np.abs(dy - np.median(dy)) < 4) & (p1[:, 0] - p2[:, 0] > -2)
        X += list(p2[ok, 0]); Y += list(p2[ok, 1]); D += list(dy[ok])
    X, Y, D = np.array(X), np.array(Y), np.array(D)
    A = np.c_[np.ones(len(D)), (X - rect["cx"]) / 1000, (Y - rect["cy"]) / 1000]
    w = np.ones(len(D))
    for _ in range(20):
        c = np.linalg.lstsq(A * w[:, None], D * w, rcond=None)[0]
        w = 1 / np.sqrt(1 + ((D - A @ c) / 0.5) ** 2)
    os.makedirs(os.path.join(work, "prefix"), exist_ok=True)
    res = dict(dy_model=c.tolist(), dy_pairs=int(len(D)), median_dy_px=float(np.median(D)),
               dy_residual_px=float(np.median(np.abs(D - A @ c))),
               ext=dict(d0=0.0, dx_per_kpx=0.0, dy_per_kpx=0.0, xz_term=0.0), delta_px=0.0)
    json.dump(res, open(os.path.join(work, "prefix", "disp_offset.json"), "w"), indent=1)
    print(f"{len(D)} matches from {len(names)} pairs: median dy {np.median(D):.2f} px, model {np.round(c, 3)}, "
          f"residual {res['dy_residual_px']:.2f} px")


if __name__ == "__main__":
    main(*sys.argv[1:])
