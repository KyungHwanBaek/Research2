"""Fuse per-frame stereo depth maps into one mesh with a TSDF (Open3D). Photos only, no LiDAR.

Usage: python scripts/photo/fuse_tsdf.py <work_dir> <sfm_name> <depth_name> <out_name> [voxel=0.04] [zmax=10]
       [min_views=2]
min_views=2 keeps a depth pixel only if at least one other frame's depth map agrees with it within 5 %
(cross-frame consistency); 1 fuses everything.
Output: <work>/recon/<out_name>.ply (mesh, metres, in the photo SfM frame)
"""
import os
import sys

import cv2
import numpy as np
import open3d as o3d

from common import imread


def consistent(depths, poses, Ks, i, tol=0.05, need=1, zmax=10.0):
    """Keep pixels of depth map i that at least `need` other frames confirm (reproject and compare depth)."""
    z = depths[i]
    h, w = z.shape
    K = Ks[i]
    v, u = np.nonzero((z > 0) & (z < zmax))
    zz = z[v, u]
    X = np.stack([(u - K[0, 2]) / K[0, 0] * zz, (v - K[1, 2]) / K[1, 1] * zz, zz], 1)
    Xw = X @ poses[i][:3, :3].T + poses[i][:3, 3]
    votes = np.zeros(len(zz), np.int32)
    for j in range(len(depths)):
        if j == i or np.linalg.norm(poses[j][:3, 3] - poses[i][:3, 3]) > zmax * 1.5:
            continue
        Tj = np.linalg.inv(poses[j])
        Y = Xw @ Tj[:3, :3].T + Tj[:3, 3]
        ok = Y[:, 2] > 0.5
        uj = np.round(Ks[j][0, 0] * Y[:, 0] / np.maximum(Y[:, 2], 1e-6) + Ks[j][0, 2]).astype(int)
        vj = np.round(Ks[j][1, 1] * Y[:, 1] / np.maximum(Y[:, 2], 1e-6) + Ks[j][1, 2]).astype(int)
        ok &= (uj >= 0) & (uj < w) & (vj >= 0) & (vj < h)
        zj = np.zeros(len(zz), np.float32)
        zj[ok] = depths[j][vj[ok], uj[ok]]
        votes += ok & (zj > 0) & (np.abs(zj - Y[:, 2]) < tol * Y[:, 2])
    keep = votes >= need
    out = np.zeros_like(z)
    out[v[keep], u[keep]] = zz[keep]
    return out


def load(work, sfm, depth_name):
    P = np.load(os.path.join(work, sfm, "poses.npz"))
    pose = {os.path.basename(n)[:-4]: T for n, T in zip(P["names"], P["T_world_cam"]) if "L/" in n}
    ddir = os.path.join(work, "depth", depth_name)
    keys = [k for k in sorted(pose) if os.path.exists(os.path.join(ddir, k + ".npz"))]
    depths, poses, Ks, cols = [], [], [], []
    for k in keys:
        d = np.load(os.path.join(ddir, k + ".npz"))
        Tr = np.eye(4); Tr[:3, :3] = d["R"]
        depths.append(d["z"]); Ks.append(d["K"]); poses.append(pose[k] @ np.linalg.inv(Tr))
        cols.append(cv2.cvtColor(imread(os.path.join(ddir, k + ".jpg")), cv2.COLOR_BGR2RGB))
    return keys, depths, poses, Ks, cols


def main(work, sfm, depth_name, out_name, voxel=0.04, zmax=10.0, min_views=2):
    keys, depths, poses, Ks, cols = load(work, sfm, depth_name)
    vol = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel, sdf_trunc=4 * voxel, color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
    for i, k in enumerate(keys):
        z = depths[i]
        if min_views > 1:
            z = consistent(depths, poses, Ks, i, need=min_views - 1, zmax=zmax)
        h, w = z.shape
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(np.ascontiguousarray(cols[i])), o3d.geometry.Image(np.ascontiguousarray(z)),
            depth_scale=1.0, depth_trunc=zmax, convert_rgb_to_intensity=False)
        K = Ks[i]
        intr = o3d.camera.PinholeCameraIntrinsic(w, h, K[0, 0], K[1, 1], K[0, 2], K[1, 2])
        vol.integrate(rgbd, intr, np.linalg.inv(poses[i]))
    mesh = vol.extract_triangle_mesh()
    mesh.compute_vertex_normals()
    tri_c, n_tri, _ = mesh.cluster_connected_triangles()  # drop small floating pieces
    tri_c, n_tri = np.asarray(tri_c), np.asarray(n_tri)
    mesh.remove_triangles_by_mask(n_tri[tri_c] < 200)
    mesh.remove_unreferenced_vertices()
    os.makedirs(os.path.join(work, "recon"), exist_ok=True)
    o3d.io.write_triangle_mesh(os.path.join(work, "recon", out_name + ".ply"), mesh)
    print(f"{out_name}: {len(keys)} frames, {len(mesh.vertices)} vertices, {len(mesh.triangles)} triangles")


if __name__ == "__main__":
    a = sys.argv
    main(a[1], a[2], a[3], a[4], float(a[5]) if len(a) > 5 else 0.04, float(a[6]) if len(a) > 6 else 10.0,
         int(a[7]) if len(a) > 7 else 2)
