"""EVALUATION SIDE ONLY. Refines the LiDAR->camera extrinsic used to build the per-frame depth answer key.

Why: with the shipped cam2lidar.npy the LiDAR returns land a few pixels off in the image; on the ground a
few pixels of vertical shift is a 3-5 % depth change, which showed up as a fake "bias" of every photo method.
How: sparse SfM points (rig COLMAP, tracks >= 4 images) of every frame, expressed in that frame's camera, are
registered to the SAME frame's LiDAR scan with one rigid 6-DOF correction shared by the whole sequence
(point-to-plane ICP on all frames jointly). No scale is estimated, so a scale error of the photo method stays
visible. The correction changes only where the answer key is sampled; it is applied identically to all methods.
With <lidar_poses.txt> a camera-LiDAR time offset is estimated too (the robot moves ~1 m/s, so 50 ms = 5 cm):
each frame's LiDAR returns are moved by (v + w x p) * dt using the LiDAR-odometry velocity of that frame.
Usage: python scripts/photo_only/eval_extrinsic.py <seq_dir> <work_dir> <sfm_name> [<lidar_poses.txt>]
       -> <work>/gt/extr_fix.npy, motion_fix.npz
"""
import json
import os
import sys

import h5py
import numpy as np
import open3d as o3d
import pycolmap

from common import load_rect


def frame_motion(poses_path, R_cam_lidar):
    """Per-frame sensor velocity v (m/s) and rotation rate w (rad/s) in camera axes, from LiDAR odometry."""
    from scipy.spatial.transform import Rotation
    rows = [l.split() for l in open(poses_path)]
    names = [r[0] for r in rows]
    T = [np.array([float(x) for x in r[1:]]).reshape(4, 4) for r in rows]
    sec = [sum(float(a) * b for a, b in zip(n.split("_"), (3600, 60, 1, 1e-3))) for n in names]
    out = {}
    for i, n in enumerate(names):
        a, b = max(i - 1, 0), min(i + 1, len(names) - 1)
        rel = np.linalg.inv(T[i]) @ T[b] @ np.linalg.inv(np.linalg.inv(T[i]) @ T[a]) if False else np.linalg.inv(T[a]) @ T[b]
        tau = sec[b] - sec[a]
        Ri = T[i][:3, :3].T @ T[a][:3, :3]  # express the a-frame motion in frame i axes
        v = Ri @ rel[:3, 3] / tau
        w = Ri @ Rotation.from_matrix(rel[:3, :3]).as_rotvec() / tau
        out[n] = (R_cam_lidar @ v, R_cam_lidar @ w)
    return out


def main(seq, work, sfm, poses_path=None, scale=1.0):
    rect = load_rect(work)
    cam2lidar = np.load(os.path.join(seq, "cam2lidar.npy")); cam2lidar[:3, 3] /= 1000.0
    Tr = np.eye(4); Tr[:3, :3] = rect["R1"]
    T_rect_lidar = np.linalg.inv(cam2lidar @ np.linalg.inv(Tr))
    g = h5py.File(os.path.join(seq, "storage.hdf5"), "r")["frame"]
    model = json.load(open(os.path.join(work, sfm, "summary.json")))["model"]
    rec = pycolmap.Reconstruction(os.path.join(work, sfm, "sparse", model))
    motion = frame_motion(poses_path, T_rect_lidar[:3, :3]) if poses_path else {}
    src, dst, off, mot = [], [], 0.0, []
    for im in rec.images.values():
        if "L/" not in im.name or not im.has_pose:
            continue
        k = os.path.basename(im.name)[:-4]
        cfw = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
        M = cfw.matrix()
        X = np.array([rec.points3D[p.point3D_id].xyz for p in im.points2D
                      if p.has_point3D() and rec.points3D[p.point3D_id].track.length() >= 4
                      and rec.points3D[p.point3D_id].error < 1.0])
        if len(X) < 30:
            continue
        Xc = X @ M[:, :3].T + M[:, 3]
        Xc = Xc * scale   # optional global scale of the photo model (sequences whose baseline is unreliable)
        Xc = Xc[(Xc[:, 2] > 1.0) & (Xc[:, 2] < 15.0)]
        p = g[k]["lidar/points"][()].reshape(-1, 3)
        r = np.linalg.norm(p, axis=1)
        p = p[(r > 1.0) & (r < 25.0)]
        pc = p @ T_rect_lidar[:3, :3].T + T_rect_lidar[:3, 3]
        pc = pc[pc[:, 2] > 0.5]
        # put every frame in its own far-apart cell so one ICP solves a single shared correction
        shift = np.array([off, 0, 0]); off += 200.0
        src.append((Xc, shift)); dst.append((pc, shift)); mot.append(motion.get(k, (np.zeros(3), np.zeros(3))))
    # the correction C acts in camera coordinates: X_cam_true = C * X_lidar_in_nominal_cam.
    # Solve by iterating: correspondences per frame (KD-tree), then one joint point-to-plane step.
    C = np.eye(4)
    dt = 0.0
    trees = []
    for pc, _ in dst:
        pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pc))
        pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(0.4, 30))
        trees.append((o3d.geometry.KDTreeFlann(pcd), pc, np.asarray(pcd.normals)))
    for it in range(30):
        A, b = [], []
        Ci = np.linalg.inv(C)
        thr = 0.6 if it < 10 else 0.3
        for (Xc, _), (tree, pc, nrm), (vel, om) in zip(src, trees, mot):
            Y = Xc @ Ci[:3, :3].T + Ci[:3, 3]  # SfM points moved into the nominal-extrinsic LiDAR camera frame
            M = np.cross(om, Y) + vel            # apparent motion of a static point per second of time offset
            Y = Y + M * dt
            for y, mrow in zip(Y, M):
                _, idx, d2 = tree.search_knn_vector_3d(y, 1)
                if d2[0] < thr ** 2:
                    n = nrm[idx[0]]
                    A.append(np.r_[np.cross(y, n), n, (n @ mrow) if motion else 0.0]); b.append(n @ (pc[idx[0]] - y))
        A, b = np.array(A), np.array(b)
        w = 1.0 / (1.0 + (b / 0.1) ** 2)
        x = np.linalg.lstsq(A * w[:, None], b * w, rcond=None)[0]
        dt += x[6]
        from scipy.spatial.transform import Rotation
        D = np.eye(4); D[:3, :3] = Rotation.from_rotvec(x[:3]).as_matrix(); D[:3, 3] = x[3:6]
        Ci = D @ Ci
        C = np.linalg.inv(Ci)
        if np.linalg.norm(x) < 1e-7:
            break
    rv = Rotation.from_matrix(C[:3, :3]).as_rotvec(degrees=True)
    print(f"{len(src)} frames, {len(b)} correspondences, residual median {np.median(np.abs(b))*100:.1f} cm")
    print(f"correction: rotation (deg, cam x/y/z) {np.round(rv, 3)}, translation (cm) {np.round(C[:3, 3]*100, 1)}")
    print(f"camera-minus-LiDAR time offset: {dt*1000:.0f} ms")
    np.save(os.path.join(work, "gt", "extr_fix.npy"), C)
    np.savez(os.path.join(work, "gt", "motion_fix.npz"), dt=dt, names=np.array(list(motion.keys())),
             v=np.array([m[0] for m in motion.values()]), w=np.array([m[1] for m in motion.values()]))


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--scale=")]
    sc = [float(x.split("=")[1]) for x in sys.argv[1:] if x.startswith("--scale=")]
    main(a[0], a[1], a[2], a[3] if len(a) > 3 else None, sc[0] if sc else 1.0)
