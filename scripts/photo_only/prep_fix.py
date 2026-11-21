"""Apply the photo-only stereo corrections (disp_offset.py) by re-warping the RIGHT rectified images.

    horizontal: remove the disparity error delta(x, y) = d0 + dx*x + dy*y (convergence error + focal/scale
                mismatch of the right camera); the depth-dependent part (right camera forward offset tz) is
                stored in stereo_fix.json and used by colmap_sfm.py (rig translation) and stereo_depth.py
    vertical:   remove the row misalignment dy(x, y) = c0 + c1*x + c2*y (pitch / roll / focal mismatch)
The result is a new work folder with the same layout, so every other script runs unchanged on it.
Usage: python scripts/photo_only/prep_fix.py <work_dir> <sfm_name> <new_work_dir>
"""
import json
import os
import shutil
import sys

import cv2
import numpy as np

from common import imread, imwrite, load_rect


def main(work, sfm, new):
    rect = load_rect(work)
    fix = json.load(open(os.path.join(work, sfm, "disp_offset.json")))
    w, h = [int(x) for x in rect["size"]]
    x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    c = fix["dy_model"]
    dy = c[0] + c[1] * (x - rect["cx"]) / 1000 + c[2] * (y - rect["cy"]) / 1000
    # corrected(x, y) = right(x - delta, y - dy): features move by (+delta, +dy) so that d and rows match
    e = fix["ext"]
    xn, yn = (x - rect["cx"]) / 1000, (y - rect["cy"]) / 1000
    delta = e["d0"] + e["dx_per_kpx"] * xn + e["dy_per_kpx"] * yn   # image-position dependent disparity error
    mx, my = (x - delta).astype(np.float32), (y - dy).astype(np.float32)
    for s in ("rgbL", "nirL", "rgbR", "nirR"):
        os.makedirs(os.path.join(new, "images", "rig1", s), exist_ok=True)
        for n in sorted(os.listdir(os.path.join(work, "images", "rig1", s))):
            src = os.path.join(work, "images", "rig1", s, n)
            dst = os.path.join(new, "images", "rig1", s, n)
            if s.endswith("L"):
                shutil.copy(src, dst)
            else:
                imwrite(dst, cv2.remap(imread(src, cv2.IMREAD_UNCHANGED), mx, my, cv2.INTER_CUBIC))
    shutil.copy(os.path.join(work, "rect.npz"), os.path.join(new, "rect.npz"))
    prev = os.path.join(work, "stereo_fix.json")
    # xz_term is in model units; a model without the rig (mode free) has an arbitrary scale s = f*B/slope
    s_model = rect["f"] * rect["B"] / e["slope"] if e.get("slope") else 1.0
    tz = -e["xz_term"] / 1000.0 * s_model + (json.load(open(prev))["tz_m"] if os.path.exists(prev) else 0.0)
    json.dump(dict(source=work, sfm=sfm, tz_m=tz, **fix), open(os.path.join(new, "stereo_fix.json"), "w"), indent=1)
    print(f"right images re-warped: d0={e['d0']:.3f} px, x-slope {e['dx_per_kpx']:.2f} px/kpx, y-slope "
          f"{e['dy_per_kpx']:.2f} px/kpx, dy model {np.round(c, 3)}; right camera forward offset tz={tz*1000:.1f} mm")


if __name__ == "__main__":
    main(*sys.argv[1:])
