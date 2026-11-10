"""EVALUATION (reads LiDAR-derived poses). Photo-only camera trajectory vs LiDAR odometry.

Reports for the left cameras:
    scale   Sim(3) scale that best maps the photo trajectory onto the LiDAR one (1.000 = metric scale is right)
    ATE     RMS position error after rigid SE(3) alignment (no scale correction)  -> what a user really gets
    ATE_s   same after Sim(3) alignment (shape error only)
Also writes <sfm>/T_gt_from_photo.npz (SE3 and Sim3) used ONLY by the evaluation scripts to bring a
reconstruction into the LiDAR frame for scoring.
Usage: python scripts/photo/eval_traj.py <work_dir> <sfm_name> [<sfm_name> ...]
"""
import json
import os
import sys

import numpy as np

from common import umeyama


def main(work, sfm):
    G = np.load(os.path.join(work, "gt", "cams.npz"))
    gt = dict(zip(G["names"], G["T_world_cam"]))
    P = np.load(os.path.join(work, sfm, "poses.npz"))
    src, dst, used = [], [], []
    for n, T in sorted(zip(P["names"], P["T_world_cam"]), key=lambda x: x[0]):
        k = os.path.basename(n)[:-4]
        if "L/" in n and k in gt:
            src.append(T[:3, 3]); dst.append(gt[k][:3, 3]); used.append(k)
    src, dst = np.array(src), np.array(dst)
    s, R, t = umeyama(src, dst, True)
    _, R1, t1 = umeyama(src, dst, False)
    e_s = np.linalg.norm((s * src @ R.T + t) - dst, axis=1)
    e_1 = np.linalg.norm((src @ R1.T + t1) - dst, axis=1)
    path = np.linalg.norm(np.diff(dst, axis=0), axis=1).sum()
    res = dict(frames=len(src), path_m=float(path), scale=float(s), ate_se3_cm=float(np.sqrt((e_1 ** 2).mean()) * 100),
               ate_sim3_cm=float(np.sqrt((e_s ** 2).mean()) * 100), max_se3_cm=float(e_1.max() * 100))
    print(f"{sfm:>22}: {len(src)} frames, path {path:.1f} m, scale {s:.4f}, ATE(SE3) {res['ate_se3_cm']:.1f} cm "
          f"(max {res['max_se3_cm']:.1f}), ATE(Sim3) {res['ate_sim3_cm']:.1f} cm")
    np.savez(os.path.join(work, sfm, "T_gt_from_photo.npz"), s=s, R=R, t=t, R_se3=R1, t_se3=t1)
    return res


if __name__ == "__main__":
    work = sys.argv[1]
    out = {m: main(work, m) for m in sys.argv[2:]}
    os.makedirs(os.path.join(work, "eval"), exist_ok=True)
    p = os.path.join(work, "eval", "traj.json")
    prev = json.load(open(p)) if os.path.exists(p) else {}
    prev.update(out)
    json.dump(prev, open(p, "w"), indent=1)
