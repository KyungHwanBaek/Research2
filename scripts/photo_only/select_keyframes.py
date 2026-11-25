"""Key-frame selection by image motion (photos only): keep a frame when the scene has moved enough in the image.

Taking every N-th frame fails where the robot turns on the spot: with a 44 degree field of view, 20-70 degrees
between kept frames leaves no overlap and the SfM model breaks into pieces. Here Lucas-Kanade tracks from the
last kept frame are followed; a new key-frame is taken when their median displacement exceeds <flow_px>
(fast turns -> many key-frames, slow straight driving -> few), or after <max_gap> frames.
Usage: python scripts/photo_only/select_keyframes.py <seq_dir> <out_list.txt> <start> <end> [flow_px=45] [max_gap=6]
"""
import os
import sys

import cv2
import numpy as np

from common import frames, imread


def left_path(seq, f):
    p = os.path.join(seq, f, "rgb", "left.png")
    return p if os.path.exists(p) else os.path.join(seq, f, "rgb", "left_distorted.png")


def main(seq, out, start, end, flow_px=45.0, max_gap=6):
    fr = frames(seq)[int(start):int(end)]
    keep = [fr[0]]
    ref = imread(left_path(seq, fr[0]), cv2.IMREAD_GRAYSCALE)
    pts = cv2.goodFeaturesToTrack(ref, 600, 0.01, 8)
    prev, gap = ref, 0
    for f in fr[1:]:
        img = imread(left_path(seq, f), cv2.IMREAD_GRAYSCALE)
        gap += 1
        take = gap >= int(max_gap)
        if pts is not None and len(pts) >= 30:
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev, img, pts, None, winSize=(21, 21), maxLevel=3)
            ok = st.ravel() == 1
            pts, ref_pts_ok = nxt[ok].reshape(-1, 1, 2), ok
            start_pts = main.start_pts[ok] if hasattr(main, "start_pts") and len(main.start_pts) == len(ok) else None
            if start_pts is None:
                main.start_pts = nxt[ok].reshape(-1, 2).copy()
                disp = 0.0
            else:
                main.start_pts = start_pts
                disp = float(np.median(np.linalg.norm(pts.reshape(-1, 2) - start_pts, axis=1))) if len(pts) else 1e9
            take |= disp > float(flow_px) or len(pts) < 60
        else:
            take = True
        prev = img
        if take:
            keep.append(f)
            pts = cv2.goodFeaturesToTrack(img, 600, 0.01, 8)
            main.start_pts = pts.reshape(-1, 2).copy() if pts is not None else np.zeros((0, 2))
            gap = 0
    open(out, "w").write("\n".join(keep) + "\n")
    print(f"{len(keep)} key-frames from {len(fr)} frames")


if __name__ == "__main__":
    a = sys.argv
    main(a[1], a[2], a[3], a[4], float(a[5]) if len(a) > 5 else 45.0, int(a[6]) if len(a) > 6 else 6)
