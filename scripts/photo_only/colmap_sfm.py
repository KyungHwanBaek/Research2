"""Camera poses from photos only with COLMAP (no LiDAR).

Modes:
    rig   left/right rectified images as a rigid stereo rig with the calibrated baseline -> metric scale
    free  every image has its own pose (rig not enforced); intrinsics still fixed to the rectified pinhole.
          Scale is then fixed afterwards from the median left-right camera distance (= calibrated baseline).
Usage: python scripts/photo_only/colmap_sfm.py <work_dir> <rig|free|selfcal> [mod=rgb] [name|-] [exhaustive|sequential]
Output: <work>/<name>/sparse/0 (COLMAP model) and <work>/<name>/poses.npz (T_world_cam per left/right image)
"""
import json
import os
import shutil
import subprocess
import sys

import numpy as np

from common import COLMAP, load_rect


def run(*args):
    cmd = [COLMAP] + [str(a) for a in args]
    print(">", " ".join(cmd[1:]), flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        print(r.stdout[-3000:], r.stderr[-3000:])
        raise SystemExit(f"colmap {args[0]} failed")
    return r.stdout + r.stderr


def export_poses(model_dir, out_npz):
    import pycolmap
    rec = pycolmap.Reconstruction(model_dir)
    names, T = [], []
    for im in rec.images.values():
        if not im.has_pose:
            continue
        cfw = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
        M = np.eye(4); M[:3] = cfw.matrix()
        names.append(im.name); T.append(np.linalg.inv(M))
    np.savez(out_npz, names=np.array(names), T_world_cam=np.array(T))
    return rec, dict(zip(names, T))


def main(work, mode, mod="rgb", name=None, matcher="exhaustive"):
    seq = matcher == "sequential"
    name = None if name in (None, "-") else name
    rect = load_rect(work)
    name = name or f"sfm_{mode}_{mod}"
    out = os.path.join(work, name)
    if os.path.exists(out):
        shutil.rmtree(out)
    os.makedirs(os.path.join(out, "sparse"))
    db = os.path.join(out, "db.db")
    img = os.path.join(work, "images")
    lst = os.path.join(out, "images.txt")
    names = sorted(os.listdir(os.path.join(img, "rig1", mod + "L")))
    with open(lst, "w") as fh:
        for n in names:
            fh.write(f"rig1/{mod}L/{n}\nrig1/{mod}R/{n}\n")
    params = f"{rect['f']},{rect['f']},{rect['cx']},{rect['cy']}"
    model = "PINHOLE"
    if mode == "selfcal":  # let BA re-estimate focal, distortion and the left-right pose from the scene itself
        model, params = "OPENCV", params + ",0,0,0,0"
    run("feature_extractor", "--database_path", db, "--image_path", img, "--image_list_path", lst,
        "--ImageReader.camera_model", model, "--ImageReader.camera_params", params,
        "--ImageReader.single_camera_per_folder", 1, "--SiftExtraction.max_num_features", 12000,
        *([] if seq else ["--SiftExtraction.estimate_affine_shape", 1, "--SiftExtraction.domain_size_pooling", 1]))
    fixp = os.path.join(work, "stereo_fix.json")  # photo-only stereo correction (prep_fix.py), if any
    tz = json.load(open(fixp)).get("tz_m", 0.0) if os.path.exists(fixp) else 0.0
    if mode in ("rig", "selfcal"):
        cfg = [{"cameras": [
            {"image_prefix": f"rig1/{mod}L/", "ref_sensor": True},
            {"image_prefix": f"rig1/{mod}R/", "cam_from_rig_rotation": [1, 0, 0, 0],
             "cam_from_rig_translation": [-rect["B"], 0, -tz]}]}]
        json.dump(cfg, open(os.path.join(out, "rig.json"), "w"), indent=1)
        run("rig_configurator", "--database_path", db, "--rig_config_path", os.path.join(out, "rig.json"))
    if seq:   # dense video-like sequences: match each image with its neighbours in time only
        run("sequential_matcher", "--database_path", db, "--SequentialMatching.overlap", 12,
            "--SequentialMatching.quadratic_overlap", 1)
    else:
        run("exhaustive_matcher", "--database_path", db, "--FeatureMatching.guided_matching", 1)
    extra = ["--Mapper.ba_refine_sensor_from_rig", 0] if mode == "rig" else []
    ref = 1 if mode == "selfcal" else 0
    log = run("mapper", "--database_path", db, "--image_path", img, "--output_path", os.path.join(out, "sparse"),
              "--Mapper.ba_refine_focal_length", ref, "--Mapper.ba_refine_extra_params", ref,
              "--Mapper.ba_refine_principal_point", 0, "--Mapper.min_num_matches", 10,
              "--Mapper.init_min_tri_angle", 4, *extra)
    open(os.path.join(out, "mapper.log"), "w", encoding="utf-8").write(log)
    models = sorted(os.listdir(os.path.join(out, "sparse")))
    best, best_n = None, -1
    import pycolmap
    for m in models:
        rec = pycolmap.Reconstruction(os.path.join(out, "sparse", m))
        print(f"model {m}: {rec.num_reg_images()} images, {rec.num_points3D()} points, "
              f"reproj {rec.compute_mean_reprojection_error():.2f}px")
        if rec.num_reg_images() > best_n:
            best, best_n = m, rec.num_reg_images()
    rec, P = export_poses(os.path.join(out, "sparse", best), os.path.join(out, "poses.npz"))
    base = []
    for n in names:
        a, b = P.get(f"rig1/{mod}L/{n}"), P.get(f"rig1/{mod}R/{n}")
        if a is not None and b is not None:
            rel = np.linalg.inv(a) @ b  # right camera pose in the left camera frame
            base.append(np.r_[rel[:3, 3], np.degrees(np.arctan2(rel[0, 2], rel[2, 2])),  # yaw
                              np.degrees(np.arcsin(-rel[1, 2])), np.degrees(np.arctan2(rel[1, 0], rel[1, 1]))])
    base = np.array(base)
    d = np.linalg.norm(base[:, :3], axis=1)
    print(f"best model {best}: {best_n}/{2*len(names)} images; left-right distance median {np.median(d):.4f} "
          f"(min {d.min():.4f}, max {d.max():.4f}) vs calibrated {rect['B']:.4f} m")
    if mode == "selfcal":
        # the baseline LENGTH cannot be learned from images; keep the calibrated 132 mm and rescale the model
        s = rect["B"] / float(np.median(d))
        rec.transform(pycolmap.Sim3d(s, np.array([0, 0, 0, 1.0]), np.zeros(3)))
        rec.write(os.path.join(out, "sparse", best))
        export_poses(os.path.join(out, "sparse", best), os.path.join(out, "poses.npz"))
        np.set_printoptions(precision=4, suppress=True, linewidth=200)
        print(f"rescaled by {s:.4f}; right-in-left t(mm) {base[0, :3] * s * 1000}, yaw/pitch/roll deg {base[0, 3:]}")
        for c in rec.cameras.values():
            print("camera", c.camera_id, c.model.name, np.array(c.params))
    if mode == "free":
        np.set_printoptions(precision=3, suppress=True, linewidth=200)
        print("per-frame right-in-left: t/|t| , yaw pitch roll (deg)")
        print(np.c_[base[:, :3] / d[:, None], base[:, 3:]])
    json.dump(dict(model=best, registered=best_n, total=2 * len(names), lr_dist_median=float(np.median(d)),
                   B=rect["B"]), open(os.path.join(out, "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
