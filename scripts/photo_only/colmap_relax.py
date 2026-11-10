"""Rig SfM first, then let every image move on its own ("relaxed rig"). Photos only, no LiDAR.

Why: the rigid-rig assumption (right camera = left camera shifted 132 mm) does not hold exactly per frame in
this data (see docs/photo_only_log.md). The rig run registers every image robustly; here its poses seed a
second bundle adjustment in which left and right images are independent, so each pair gets its own true
relative pose. Metric scale is then re-fixed from the lateral (x) component of the left->right translation,
which is insensitive to forward motion between the two exposures.

Usage: python scripts/photo/colmap_relax.py <work_dir> [mod=rgb]
Needs <work>/sfm_rig_<mod>/poses.npz and <work>/sfm_free_<mod>/db.db (features+matches without rig).
Output: <work>/sfm_relax_<mod>/{sparse/0, poses.npz, pairs.json}
"""
import json
import os
import shutil
import sqlite3
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from colmap_sfm import export_poses, run
from common import load_rect


def main(work, mod="rgb"):
    rect = load_rect(work)
    out = os.path.join(work, f"sfm_relax_{mod}")
    if os.path.exists(out):
        shutil.rmtree(out)
    init = os.path.join(out, "init"); tri = os.path.join(out, "tri"); ba = os.path.join(out, "sparse", "0")
    for d in (init, tri, ba):
        os.makedirs(d)
    db = os.path.join(out, "db.db")
    shutil.copy(os.path.join(work, f"sfm_free_{mod}", "db.db"), db)
    P = np.load(os.path.join(work, f"sfm_rig_{mod}", "poses.npz"))
    pose = dict(zip(P["names"], P["T_world_cam"]))
    con = sqlite3.connect(db)
    rows = con.execute("SELECT image_id, name, camera_id FROM images").fetchall()
    cams = con.execute("SELECT camera_id, width, height FROM cameras").fetchall()
    con.close()
    with open(os.path.join(init, "cameras.txt"), "w") as fh:
        for cid, w, h in cams:
            fh.write(f"{cid} PINHOLE {w} {h} {rect['f']} {rect['f']} {rect['cx']} {rect['cy']}\n")
    with open(os.path.join(init, "images.txt"), "w") as fh:
        for iid, name, cid in rows:
            if name not in pose:
                continue
            M = np.linalg.inv(pose[name])
            q = Rotation.from_matrix(M[:3, :3]).as_quat()  # x y z w
            t = M[:3, 3]
            fh.write(f"{iid} {q[3]} {q[0]} {q[1]} {q[2]} {t[0]} {t[1]} {t[2]} {cid} {name}\n\n")
    open(os.path.join(init, "points3D.txt"), "w").close()
    img = os.path.join(work, "images")
    fixed = ["--Mapper.ba_refine_focal_length", 0, "--Mapper.ba_refine_extra_params", 0,
             "--Mapper.ba_refine_principal_point", 0]
    run("point_triangulator", "--database_path", db, "--image_path", img, "--input_path", init,
        "--output_path", tri, "--clear_points", 1, *fixed)
    run("bundle_adjuster", "--input_path", tri, "--output_path", ba,
        "--BundleAdjustment.refine_focal_length", 0, "--BundleAdjustment.refine_extra_params", 0,
        "--BundleAdjustment.refine_principal_point", 0)
    # a second triangulation + BA round with the improved poses
    run("point_triangulator", "--database_path", db, "--image_path", img, "--input_path", ba,
        "--output_path", tri, "--clear_points", 1, *fixed)
    run("bundle_adjuster", "--input_path", tri, "--output_path", ba,
        "--BundleAdjustment.refine_focal_length", 0, "--BundleAdjustment.refine_extra_params", 0,
        "--BundleAdjustment.refine_principal_point", 0)
    rec, T = export_poses(ba, os.path.join(out, "poses_unscaled.npz"))
    print(f"relaxed: {rec.num_reg_images()} images, {rec.num_points3D()} points, "
          f"reproj {rec.compute_mean_reprojection_error():.2f}px")
    names = sorted(n.split("/")[-1] for n in T if f"/{mod}L/" in n)
    rel = {}
    for n in names:
        a, b = T.get(f"rig1/{mod}L/{n}"), T.get(f"rig1/{mod}R/{n}")
        if a is not None and b is not None:
            rel[n] = np.linalg.inv(a) @ b
    tx = np.array([r[0, 3] for r in rel.values()])
    s = rect["B"] / np.median(tx)
    print(f"lateral baseline (model units): median {np.median(tx):.4f}, spread (MAD) "
          f"{np.median(np.abs(tx - np.median(tx))):.4f}  -> scale {s:.4f}")
    pairs = {}
    for n, r in rel.items():
        t = r[:3, 3] * s
        rv = Rotation.from_matrix(r[:3, :3]).as_rotvec(degrees=True)
        pairs[n] = dict(t_mm=(t * 1000).round(1).tolist(), rot_deg=rv.round(3).tolist())
        print(n[:-4], "t(mm)", np.round(t * 1000, 1), "rot(deg x,y,z)", np.round(rv, 3))
    # rescale the whole model so that poses.npz and the sparse model are metric
    import pycolmap
    rec.transform(pycolmap.Sim3d(s, np.array([0, 0, 0, 1.0]), np.zeros(3)))
    rec.write(ba)
    export_poses(ba, os.path.join(out, "poses.npz"))
    json.dump(dict(scale=float(s), tx_median=float(np.median(tx)), pairs=pairs,
                   reproj=float(rec.compute_mean_reprojection_error())),
              open(os.path.join(out, "pairs.json"), "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
