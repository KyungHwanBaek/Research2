"""EVALUATION helper (does not read LiDAR itself). Renders a reconstruction into every left camera.

A global comparison against the accumulated LiDAR map mixes surface quality with trajectory drift of BOTH
systems (photo SfM and LiDAR odometry differ by ~0.5 m over the 185 m route). Instead the mesh is rendered
with the photo-only camera poses into each key-frame; eval_depth.py then compares the rendered depth with
that frame's own LiDAR returns (frame-local, no global alignment, no ICP).
Usage: python scripts/photo_only/eval_render.py <work_dir> <sfm_name> <recon_name> [scale=0.5]
Output: <work>/depth/render__<recon_name>/<frame>.npz  -> python eval_depth.py <work> render__<recon_name>
"""
import os
import sys

import numpy as np
import open3d as o3d

from common import load_rect


def main(work, sfm, recon, scale=0.5):
    rect = load_rect(work)
    w, h = [int(round(x * scale)) for x in rect["size"]]
    K = np.array([[rect["f"] * scale, 0, rect["cx"] * scale], [0, rect["f"] * scale, rect["cy"] * scale], [0, 0, 1]])
    mesh = o3d.io.read_triangle_mesh(os.path.join(work, "recon", recon + ".ply"))
    if len(mesh.triangles) == 0:
        # dense point cloud: turn points into small discs is overkill; use a ball-pivot-free fallback (Poisson is
        # a different method) -> evaluate point clouds by splatting
        return splat(work, sfm, recon, scale, K, w, h)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    P = np.load(os.path.join(work, sfm, "poses.npz"))
    out = os.path.join(work, "depth", "render__" + recon)
    os.makedirs(out, exist_ok=True)
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    d = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u, float)], -1)
    norm = np.linalg.norm(d, axis=-1)
    for n, T in zip(P["names"], P["T_world_cam"]):
        if "L/" not in n:
            continue
        dw = (d / norm[..., None]) @ T[:3, :3].T
        rays = np.concatenate([np.broadcast_to(T[:3, 3], dw.shape), dw], -1).astype(np.float32)
        t = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
        z = np.where(np.isfinite(t), t / norm, 0).astype(np.float32)
        np.savez_compressed(os.path.join(out, os.path.basename(n)[:-4] + ".npz"), z=z, K=K, R=np.eye(3))
    print("rendered", recon)


def splat(work, sfm, recon, scale, K, w, h, radius=1):
    pts = np.asarray(o3d.io.read_point_cloud(os.path.join(work, "recon", recon + ".ply")).points)
    P = np.load(os.path.join(work, sfm, "poses.npz"))
    out = os.path.join(work, "depth", "render__" + recon)
    os.makedirs(out, exist_ok=True)
    for n, T in zip(P["names"], P["T_world_cam"]):
        if "L/" not in n:
            continue
        Ti = np.linalg.inv(T)
        Y = pts @ Ti[:3, :3].T + Ti[:3, 3]
        Y = Y[Y[:, 2] > 0.5]
        ui = np.round(K[0, 0] * Y[:, 0] / Y[:, 2] + K[0, 2]).astype(int)
        vi = np.round(K[1, 1] * Y[:, 1] / Y[:, 2] + K[1, 2]).astype(int)
        z = np.full((h, w), np.inf, np.float32)
        for du in range(-radius, radius + 1):
            for dv in range(-radius, radius + 1):
                uu, vv = ui + du, vi + dv
                ok = (uu >= 0) & (uu < w) & (vv >= 0) & (vv < h)
                np.minimum.at(z, (vv[ok], uu[ok]), Y[ok, 2].astype(np.float32))
        z[~np.isfinite(z)] = 0
        np.savez_compressed(os.path.join(out, os.path.basename(n)[:-4] + ".npz"), z=z, K=K, R=np.eye(3))
    print("splatted", recon)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]) if len(sys.argv) > 4 else 0.5)
