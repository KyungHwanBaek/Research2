"""Rectify the stereo pairs (RGB + NIR) with the checkerboard calibration. No LiDAR.

Output layout (COLMAP rig convention: same file name in every sensor folder):
    <work>/images/rig1/{rgbL,rgbR,nirL,nirR}/<frame>.png      rectified, pinhole, identical K
    <work>/rect.npz                                           f, cx, cy, B (m), R1 (left -> rect-left)
Usage: python scripts/photo_only/prep_rectify.py <seq_dir> <work_dir> [start end step | keyframes.txt]   (frame subset)
Works for the original-resolution sequences (left_distorted.png) and sampled_540p (left.png, undistorted).
"""
import os
import sys

import cv2
import numpy as np

from common import frames, imread, imwrite, rectification


def gray_world(img):
    """Simple white balance (the RGB sensor output is pink-ish): scale channels to equal means."""
    m = img.reshape(-1, 3).mean(0)
    return np.clip(img * (m.mean() / m), 0, 255).astype(np.uint8)


def main(seq, work, start=0, end=None, step=1):
    r = rectification(seq)
    for s in ("rgbL", "rgbR", "nirL", "nirR"):
        os.makedirs(os.path.join(work, "images", "rig1", s), exist_ok=True)
    if os.path.isfile(str(start)):   # a key-frame list written by select_keyframes.py
        sel = [l.strip() for l in open(start) if l.strip()]
    else:
        sel = frames(seq)[int(start):(int(end) if end else None):int(step)]
    for f in sel:
        for mod in ("rgb", "nir"):
            for side, m in (("left", r["mapL"]), ("right", r["mapR"])):
                p = os.path.join(seq, f, mod, f"{side}_distorted.png")
                img = imread(p if os.path.exists(p) else os.path.join(seq, f, mod, f"{side}.png"))
                out = cv2.remap(img, m[0], m[1], cv2.INTER_LINEAR)
                if mod == "rgb":
                    out = gray_world(out.astype(np.float32))
                imwrite(os.path.join(work, "images", "rig1", f"{mod}{side[0].upper()}", f + ".png"), out)
    np.savez(os.path.join(work, "rect.npz"), f=r["f"], cx=r["cx"], cy=r["cy"], B=r["B"], R1=r["R1"],
             R2=r["R2"], P1=r["P1"], P2=r["P2"], size=np.array(r["size"]))
    print(f"{len(sel)} frames  f={r['f']:.2f} cx={r['cx']:.2f} cy={r['cy']:.2f} B={r['B']*1000:.2f} mm "
          f"roi={r['roi1']} {r['roi2']}")


if __name__ == "__main__":
    main(*sys.argv[1:])
