"""ANSWER KEY ONLY. Builds LiDAR ground truth for evaluation; nothing here feeds a reconstruction.

Outputs in <work>/gt/:
    depth/<frame>.npz   u, v, z, xyz (rect-left camera coords): that frame's own LiDAR returns projected into the rectified-left image
                                    (needs no trajectory -> a pose-free check of image depth)
    cams.npz            names, T_world_cam (rect-left camera in the LiDAR world, from LiDAR odometry)
    cloud.ply / cloud.npy  accumulated LiDAR points (world, m), 3 cm voxel, range 1-40 m
Usage: python scripts/photo/gt_lidar.py <seq_dir> <lidar_poses.txt> <work_dir>
"""
import os
import sys

import h5py
import numpy as np

from common import frames, load_rect, write_ply


def zbuffer_keep(u, v, z, cell=6, tol=0.08):
    """Drop returns hidden behind nearer ones (LiDAR sits ~0.2 m from the camera)."""
    key = (v // cell).astype(np.int64) * 100000 + (u // cell).astype(np.int64)
    order = np.lexsort((z, key))
    k, first = np.unique(key[order], return_index=True)
    zmin = dict(zip(k, z[order][first]))
    near = np.array([zmin[x] for x in key])
    return z <= near * (1 + tol) + 0.05


def main(seq, poses_path, work):
    rect = load_rect(work)
    f, cx, cy, R1 = rect["f"], rect["cx"], rect["cy"], rect["R1"]
    w, h = [int(x) for x in rect["size"]]
    cam2lidar = np.load(os.path.join(seq, "cam2lidar.npy"))  # left camera -> LiDAR, mm
    cam2lidar[:3, 3] /= 1000.0
    T_rect_cam = np.eye(4); T_rect_cam[:3, :3] = R1  # original left -> rectified left
    T_lidar_rect = cam2lidar @ np.linalg.inv(T_rect_cam)
    fix = os.path.join(work, "gt", "extr_fix.npy")  # evaluation-side extrinsic refinement (eval_extrinsic.py)
    if os.path.exists(fix):
        T_lidar_rect = T_lidar_rect @ np.linalg.inv(np.load(fix))
        print("using refined LiDAR->camera extrinsic")
    T_rect_lidar = np.linalg.inv(T_lidar_rect)
    T_nom = np.linalg.inv(cam2lidar @ np.linalg.inv(T_rect_cam))
    mfix = os.path.join(work, "gt", "motion_fix.npz")
    motion, dt = {}, 0.0
    if os.path.exists(fix) and os.path.exists(mfix):
        m = np.load(mfix); dt = float(m["dt"]); motion = {n: (v, w) for n, v, w in zip(m["names"], m["v"], m["w"])}
        C = np.load(fix)
    g = h5py.File(os.path.join(seq, "storage.hdf5"), "r")["frame"]
    L = {l.split()[0]: np.array([float(x) for x in l.split()[1:]]).reshape(4, 4) for l in open(poses_path)}
    os.makedirs(os.path.join(work, "gt", "depth"), exist_ok=True)
    names, cams, cloud = [], [], []
    sel = sorted(f[:-4] for f in os.listdir(os.path.join(work, "images", "rig1", "rgbL")))  # frames of this work folder
    for k in sel:
        p = g[k]["lidar/points"][()].reshape(-1, 3)
        r = np.linalg.norm(p, axis=1)
        p = p[(r > 1.0) & (r < 40.0)]
        pc = p @ T_rect_lidar[:3, :3].T + T_rect_lidar[:3, 3]
        if k in motion:  # move the returns to the camera exposure time (evaluation-side motion compensation)
            pn = p @ T_nom[:3, :3].T + T_nom[:3, 3]
            pn = pn - (np.cross(motion[k][1], pn) + motion[k][0]) * dt
            pc = pn @ C[:3, :3].T + C[:3, 3]
        m = pc[:, 2] > 0.5
        u = f * pc[m, 0] / pc[m, 2] + cx
        v = f * pc[m, 1] / pc[m, 2] + cy
        z = pc[m, 2]
        ok = (u >= 0) & (u < w - 1) & (v >= 0) & (v < h - 1)
        u, v, z = u[ok], v[ok], z[ok]
        keep = zbuffer_keep(u, v, z)
        xyz = pc[m][ok][keep]
        np.savez_compressed(os.path.join(work, "gt", "depth", k + ".npz"), u=u[keep].astype(np.float32),
                            v=v[keep].astype(np.float32), z=z[keep].astype(np.float32), xyz=xyz.astype(np.float32))
        if k in L:
            names.append(k)
            cams.append(L[k] @ T_lidar_rect)
            cloud.append(p @ L[k][:3, :3].T + L[k][:3, 3])
    cloud = np.concatenate(cloud)
    vox = np.unique(np.round(cloud / 0.03).astype(np.int64), axis=0) * 0.03
    np.savez(os.path.join(work, "gt", "cams.npz"), names=np.array(names), T_world_cam=np.array(cams))
    np.save(os.path.join(work, "gt", "cloud.npy"), vox.astype(np.float32))
    write_ply(os.path.join(work, "gt", "cloud.ply"), vox)
    print(f"{len(names)} frames, GT cloud {len(vox)} pts")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
