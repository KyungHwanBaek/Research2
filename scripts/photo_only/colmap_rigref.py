"""Refine only the left->right rig pose (not the intrinsics) by bundle adjustment on the rig model. No LiDAR.

The intrinsics stay at the checkerboard values (freeing them in this forward-motion capture drifts the focal
length and the metric scale, see reports). Only the 6-DOF pose of the right camera in the rig is re-estimated
from the scene; the model is rescaled afterwards so the baseline length stays the calibrated 132 mm.
Usage: python scripts/photo_only/colmap_rigref.py <work_dir> [mod=rgb]   -> <work>/sfm_rigref_<mod>/
"""
import json
import os
import shutil
import sys

import numpy as np
import pycolmap
from scipy.spatial.transform import Rotation

from colmap_sfm import export_poses, run
from common import load_rect


def main(work, mod="rgb"):
    rect = load_rect(work)
    src = os.path.join(work, f"sfm_rig_{mod}")
    model = json.load(open(os.path.join(src, "summary.json")))["model"]
    out = os.path.join(work, f"sfm_rigref_{mod}")
    if os.path.exists(out):
        shutil.rmtree(out)
    os.makedirs(os.path.join(out, "sparse", "0"))
    run("bundle_adjuster", "--input_path", os.path.join(src, "sparse", model), "--output_path",
        os.path.join(out, "sparse", "0"), "--BundleAdjustment.refine_focal_length", 0,
        "--BundleAdjustment.refine_extra_params", 0, "--BundleAdjustment.refine_principal_point", 0,
        "--BundleAdjustment.refine_sensor_from_rig", 1)
    rec, T = export_poses(os.path.join(out, "sparse", "0"), os.path.join(out, "poses.npz"))
    n = sorted(k for k in T if "L/" in k)[0]
    rel = np.linalg.inv(T[n]) @ T[n.replace("L/", "R/")]
    s = rect["B"] / np.linalg.norm(rel[:3, 3])
    rec.transform(pycolmap.Sim3d(s, np.array([0, 0, 0, 1.0]), np.zeros(3)))
    rec.write(os.path.join(out, "sparse", "0"))
    export_poses(os.path.join(out, "sparse", "0"), os.path.join(out, "poses.npz"))
    rv = Rotation.from_matrix(rel[:3, :3]).as_rotvec(degrees=True)
    print(f"right-in-left after refinement: t(mm) {np.round(rel[:3, 3] * s * 1000, 2)}, rot(deg x,y,z) {np.round(rv, 4)}, "
          f"rescale {s:.4f}, reproj {rec.compute_mean_reprojection_error():.3f}px")
    json.dump(dict(model="0", registered=rec.num_reg_images(), rel_t_mm=(rel[:3, 3] * s * 1000).tolist(),
                   rel_rot_deg=rv.tolist(), rescale=float(s)), open(os.path.join(out, "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
