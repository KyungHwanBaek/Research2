"""Fuse per-frame depth maps into a surface by weighted point merging + screened Poisson. Photos only.

Compared with the plain TSDF (fuse_tsdf.py) this tolerates the centimetre-to-decimetre disagreement between
key-frames better: every depth pixel becomes an oriented point with weight 1/sigma^2 (sigma from the stereo
geometry, z^2/(f*B)*0.35 px, or the 'sigma' stored by depth_adaptive.py), points are merged per voxel by their
weighted mean, voxels supported by too little weight are dropped, and Poisson fits one watertight surface which
is then trimmed to where merged points actually exist.
Usage: python scripts/photo_only/fuse_poisson.py <work_dir> <sfm_name> <depth_name> <out_name>
       [voxel=0.05] [zmax=10] [depth=10] [trim_m=0.15] [step=2] [consist=N] [tol=0.03] [dsmooth=5] [taubin=10]
       [mincnt=3] [mls=0.35] [mlsrms=0.08]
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


def smooth_depth(z, k=5):
    """Median filter on inverse depth, applied only where the whole k x k window is valid (keeps edges/holes)."""
    import cv2
    inv = np.where(z > 0, 1.0 / np.maximum(z, 1e-6), 0).astype(np.float32)
    med = cv2.medianBlur(inv, k)
    full = cv2.erode((z > 0).astype(np.uint8), np.ones((k, k), np.uint8)) > 0
    jump = np.abs(med - inv) > 0.03 * inv        # do not move a pixel across a depth edge
    out = np.where(full & ~jump, med, inv)
    return np.where(out > 0, 1.0 / np.maximum(out, 1e-9), 0).astype(np.float32)


def mls_planar(P, N, W, radius=0.35, max_rms=0.08, iters=2):
    """Local-plane (moving least squares) projection of the merged points - a piecewise-planar prior.

    Stereo depth errors at 5-10 m are 5-15 cm and spatially correlated, so walls come out bumpy at the
    decimetre scale and no pixel-level filter removes that. For every point a plane is fitted to the neighbours
    within `radius` whose normals agree with it (weights: gaussian in distance x point weight). If the
    neighbourhood really is a surface patch (RMS to the plane < max_rms and clearly two-dimensional) the point
    is moved onto the plane and takes its normal; otherwise (edges, thin objects, vegetation) it is left alone.
    """
    from scipy.spatial import cKDTree
    P, N = P.copy(), N.copy()
    moved = 0
    for _ in range(int(iters)):
        tree = cKDTree(P)
        nbs = tree.query_ball_point(P, radius, workers=-1)
        Pn, Nn = P.copy(), N.copy()
        moved = 0
        for i, ids in enumerate(nbs):
            if len(ids) < 12:
                continue
            ids = np.asarray(ids)
            ids = ids[(N[ids] @ N[i]) > 0.7]
            if len(ids) < 12:
                continue
            Q = P[ids]
            w = W[ids] * np.exp(-((Q - P[i]) ** 2).sum(1) / (2 * (radius / 2) ** 2))
            c = (w[:, None] * Q).sum(0) / w.sum()
            X = Q - c
            ev, evec = np.linalg.eigh((w[:, None] * X).T @ X / w.sum())
            if ev[0] < 0 or np.sqrt(ev[0]) > max_rms or ev[0] > 0.15 * ev[1] or ev[1] < 0.2 * ev[2]:
                continue
            n = evec[:, 0] if evec[:, 0] @ N[i] > 0 else -evec[:, 0]
            Pn[i] = P[i] - ((P[i] - c) @ n) * n
            Nn[i] = n
            moved += 1
        P, N = Pn, Nn
    return P, N, moved / max(len(P), 1)


def main(work, sfm, depth_name, out_name, voxel=0.05, zmax=10.0, depth=10, trim=0.15, step=2,
         consist=0, tol=0.03, dsmooth=0, taubin=0, mincnt=3, mls=0, mlsrms=0.08):
    """consist: keep a depth pixel only if >= consist other key-frames agree within tol (removes floaters);
    dsmooth: median window on inverse depth; taubin: mesh smoothing iterations; mincnt: pixels per voxel."""
    keys, depths, poses, Ks, cols = load(work, sfm, depth_name)
    ddir = os.path.join(work, "depth", depth_name)
    if dsmooth:
        depths = [smooth_depth(z, int(dsmooth)) for z in depths]
    if consist:
        from fuse_tsdf import consistent
        depths = [consistent(depths, poses, Ks, i, tol=float(tol), need=int(consist), zmax=zmax)
                  for i in range(len(depths))]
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
    keep = (cnt >= int(mincnt)) & (nn / ws > 0.5)          # a few pixels and mutually consistent normals
    Pk, Nk = Pm[keep], Nm[keep] / nn[keep, None]
    if mls:
        Pk, Nk, frac = mls_planar(Pk, Nk, ws[keep], radius=float(mls), max_rms=float(mlsrms))
        print(f"local-plane projection moved {frac*100:.0f}% of the merged points")
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(Pk))
    pc.normals = o3d.utility.Vector3dVector(Nk)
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
    if taubin:
        mesh = mesh.filter_smooth_taubin(number_of_iterations=int(taubin))
    mesh.compute_vertex_normals()
    o3d.io.write_triangle_mesh(os.path.join(work, "recon", out_name + ".ply"), mesh)
    print(f"{out_name}: {len(keys)} frames, {len(pc.points)} merged points, {len(mesh.triangles)} triangles")


if __name__ == "__main__":
    a = sys.argv
    f = lambda i, d: type(d)(a[i]) if len(a) > i else d
    kw = {x.split("=")[0]: float(x.split("=")[1]) for x in a[5:] if "=" in x}
    a = [x for x in a if "=" not in x]
    main(a[1], a[2], a[3], a[4], f(5, 0.05), f(6, 10.0), f(7, 10), f(8, 0.15), f(9, 2), **kw)
