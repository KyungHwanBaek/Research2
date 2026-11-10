"""EVALUATION (reads LiDAR). Scores a photo-only reconstruction against the accumulated LiDAR cloud.

The reconstruction is brought into the LiDAR frame with the camera-trajectory alignment written by eval_traj.py:
    se3   rigid only           -> includes the method's own scale error (primary numbers)
    sim3  with scale           -> shape only
    --icp optional rigid ICP refinement after either (same for every method)
Region scored: within <roi> m (default 12) of any camera centre (GT cameras); GT points must also lie inside
some camera's view cone (the photos cannot reconstruct what they never saw).
    accuracy      recon -> GT distance (median cm, % within 10/20 cm); recon points farther than 1 m from any
                  GT point are also reported as "far" (outlier or outside LiDAR coverage)
    completeness  GT -> recon distance (% within 10/20 cm)
    F@10, F@20    harmonic mean of the two
Usage: python scripts/photo/eval_cloud.py <work_dir> <sfm_name> <recon_name> [se3|sim3] [roi=12] [--icp]
"""
import json
import os
import sys

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree


def load_points(path, spacing=0.03):
    mesh = o3d.io.read_triangle_mesh(path)
    if len(mesh.triangles) > 0:
        n = int(min(max(mesh.get_surface_area() / spacing ** 2, 1e5), 6e6))
        pc = mesh.sample_points_uniformly(n)
    else:
        pc = o3d.io.read_point_cloud(path)
    return np.asarray(pc.voxel_down_sample(spacing).points)


def in_view(pts, cams, f, w, h, zmax):
    ok = np.zeros(len(pts), bool)
    for T in cams:
        Ti = np.linalg.inv(T)
        Y = pts @ Ti[:3, :3].T + Ti[:3, 3]
        z = Y[:, 2]
        u = f * Y[:, 0] / np.maximum(z, 1e-6)
        v = f * Y[:, 1] / np.maximum(z, 1e-6)
        ok |= (z > 1.0) & (z < zmax) & (np.abs(u) < w / 2) & (np.abs(v) < h / 2)
    return ok


def main(work, sfm, recon, align="se3", roi=12.0, icp=False):
    A = np.load(os.path.join(work, sfm, "T_gt_from_photo.npz"))
    rect = np.load(os.path.join(work, "rect.npz"))
    G = np.load(os.path.join(work, "gt", "cams.npz"))
    P = np.load(os.path.join(work, sfm, "poses.npz"))
    used = {os.path.basename(n)[:-4] for n in P["names"]}
    cams = np.array([T for n, T in zip(G["names"], G["T_world_cam"]) if n in used])
    pts = load_points(os.path.join(work, "recon", recon + ".ply"))
    if align == "sim3":
        pts = float(A["s"]) * pts @ A["R"].T + A["t"]
    else:
        pts = pts @ A["R_se3"].T + A["t_se3"]
    gt = np.load(os.path.join(work, "gt", "cloud.npy")).astype(np.float64)
    ctree = cKDTree(cams[:, :3, 3])
    gt = gt[ctree.query(gt, workers=-1)[0] < roi]
    w, h = [int(x) for x in rect["size"]]
    gt = gt[in_view(gt, cams, float(rect["f"]), w, h, roi)]
    pts = pts[ctree.query(pts, workers=-1)[0] < roi]
    if icp:
        a = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
        b = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(gt))
        b.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(0.3, 30))
        est = o3d.pipelines.registration.TransformationEstimationPointToPlane()
        r = o3d.pipelines.registration.registration_icp(a, b, 0.5, np.eye(4), est)
        r = o3d.pipelines.registration.registration_icp(a, b, 0.2, r.transformation, est)
        pts = pts @ r.transformation[:3, :3].T + r.transformation[:3, 3]
    d_acc = cKDTree(gt).query(pts, workers=-1)[0]
    d_comp = cKDTree(pts).query(gt, workers=-1)[0]
    near = d_acc < 1.0
    res = dict(recon_pts=int(len(pts)), gt_pts=int(len(gt)), far_frac=float(1 - near.mean()),
               acc_med_cm=float(np.median(d_acc[near]) * 100), comp_med_cm=float(np.median(d_comp) * 100))
    for t in (0.05, 0.10, 0.20):
        p, r_ = float((d_acc < t).mean()), float((d_comp < t).mean())
        k = int(t * 100)
        res[f"P@{k}"], res[f"R@{k}"], res[f"F@{k}"] = p, r_, 2 * p * r_ / max(p + r_, 1e-9)
    tag = f"{recon}|{sfm}|{align}{'+icp' if icp else ''}"
    print(f"{tag}\n   acc med {res['acc_med_cm']:.1f} cm, comp med {res['comp_med_cm']:.1f} cm, "
          f"far {res['far_frac']*100:.1f}% | P/R/F @10cm {res['P@10']*100:.1f}/{res['R@10']*100:.1f}/"
          f"{res['F@10']*100:.1f}  @20cm {res['P@20']*100:.1f}/{res['R@20']*100:.1f}/{res['F@20']*100:.1f}")
    os.makedirs(os.path.join(work, "eval"), exist_ok=True)
    p = os.path.join(work, "eval", "cloud.json")
    prev = json.load(open(p)) if os.path.exists(p) else {}
    prev[tag] = res
    json.dump(prev, open(p, "w"), indent=1)
    np.savez_compressed(os.path.join(work, "eval", tag.replace("|", "__") + ".npz"), pts=pts.astype(np.float32),
                        d_acc=d_acc.astype(np.float32), gt=gt.astype(np.float32), d_comp=d_comp.astype(np.float32))


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if x != "--icp"]
    main(a[0], a[1], a[2], a[3] if len(a) > 3 else "se3", float(a[4]) if len(a) > 4 else 12.0, "--icp" in sys.argv)
