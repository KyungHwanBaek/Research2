"""Fuse per-frame depth maps into a surface by weighted point merging + screened Poisson. Photos only.

Compared with the plain TSDF (fuse_tsdf.py) this tolerates the centimetre-to-decimetre disagreement between
key-frames better: every depth pixel becomes an oriented point with weight 1/sigma^2 (sigma from the stereo
geometry, z^2/(f*B)*0.35 px, or the 'sigma' stored by depth_adaptive.py), points are merged per voxel by their
weighted mean, voxels supported by too little weight are dropped, and Poisson fits one watertight surface which
is then trimmed to where merged points actually exist.
Usage: python scripts/photo_only/fuse_poisson.py <work_dir> <sfm_name> <depth_name> <out_name>
       [voxel=0.05] [zmax=10] [depth=10] [trim_m=0.15] [step=2]
Output: <work>/recon/<out_name>.ply (mesh) and <out_name>_pts.ply (merged oriented points)
"""
import os
import sys

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

from fuse_tsdf import load


def backproject(z, K, T, col, sigma, step):
    h, w = z.shape
    # normals from the depth map (camera frame), central differences on the 3-D points
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    X = np.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z], -1)
    dx = np.zeros_like(X); dy = np.zeros_like(X)
    dx[:, 2:-2] = X[:, 4:] - X[:, :-4]
    dy[2:-2, :] = X[4:, :] - X[:-4, :]
    n = np.cross(dx, dy)
    nn = np.linalg.norm(n, axis=-1)
    valid = (z > 0) & (nn > 0)
    for sh in ((0, 2), (0, -2), (2, 0), (-2, 0)):  # all 4 neighbours used for the normal must be valid
        valid &= np.roll(z, sh, (0, 1)) > 0
    # reject near-grazing surfaces / depth jumps: normal must face the camera reasonably
    n = n / np.maximum(nn, 1e-9)[..., None]
    ray = X / np.maximum(np.linalg.norm(X, axis=-1), 1e-9)[..., None]
    cosang = -(n * ray).sum(-1)
    n[cosang < 0] *= -1
    valid &= np.abs(cosang) > 0.12
    m = np.zeros_like(valid); m[::step, ::step] = True
    valid &= m
    P = X[valid] @ T[:3, :3].T + T[:3, 3]
    N = n[valid] @ T[:3, :3].T
    return P, N, col[valid] / 255.0, 1.0 / np.maximum(sigma[valid], 0.005) ** 2


def main(work, sfm, depth_name, out_name, voxel=0.05, zmax=10.0, depth=10, trim=0.15, step=2):
    keys, depths, poses, Ks, cols = load(work, sfm, depth_name)
    ddir = os.path.join(work, "depth", depth_name)
    P, N, C, W = [], [], [], []
    for i, k in enumerate(keys):
        z = np.where(depths[i] < zmax, depths[i], 0)
        d = np.load(os.path.join(ddir, k + ".npz"))
        sigma = d["sigma"] if "sigma" in d.files else z ** 2 / (Ks[i][0, 0] * 0.132) * 0.35
        p, n, c, w = backproject(z, Ks[i], poses[i], cols[i], sigma, step)
        P.append(p); N.append(n); C.append(c); W.append(w)
    P, N, C, W = np.concatenate(P), np.concatenate(N), np.concatenate(C), np.concatenate(W)
    key = np.floor(P / voxel).astype(np.int64)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    ws = np.bincount(inv, W)
    Pm = np.stack([np.bincount(inv, W * P[:, a]) / ws for a in range(3)], 1)
    Nm = np.stack([np.bincount(inv, W * N[:, a]) for a in range(3)], 1)
    Cm = np.stack([np.bincount(inv, W * C[:, a]) / ws for a in range(3)], 1)
    nn = np.linalg.norm(Nm, axis=1)
    keep = (cnt >= 3) & (nn / ws > 0.5)          # a few pixels and mutually consistent normals
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(Pm[keep]))
    pc.normals = o3d.utility.Vector3dVector(Nm[keep] / nn[keep, None])
    pc.colors = o3d.utility.Vector3dVector(np.clip(Cm[keep], 0, 1))
    pc, _ = pc.remove_statistical_outlier(20, 2.0)
    os.makedirs(os.path.join(work, "recon"), exist_ok=True)
    o3d.io.write_point_cloud(os.path.join(work, "recon", out_name + "_pts.ply"), pc)
    mesh, dens = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pc, depth=depth, linear_fit=True)
    v = np.asarray(mesh.vertices)
    d = cKDTree(np.asarray(pc.points)).query(v, workers=-1)[0]
    mesh.remove_vertices_by_mask(d > trim)
    tri_c, n_tri, _ = mesh.cluster_connected_triangles()
    mesh.remove_triangles_by_mask(np.asarray(n_tri)[np.asarray(tri_c)] < 300)
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    o3d.io.write_triangle_mesh(os.path.join(work, "recon", out_name + ".ply"), mesh)
    print(f"{out_name}: {len(keys)} frames, {len(pc.points)} merged points, {len(mesh.triangles)} triangles")


if __name__ == "__main__":
    a = sys.argv
    f = lambda i, d: type(d)(a[i]) if len(a) > i else d
    main(a[1], a[2], a[3], a[4], f(5, 0.05), f(6, 10.0), f(7, 10), f(8, 0.15), f(9, 2))
