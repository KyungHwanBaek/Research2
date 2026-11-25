"""Surface roughness of a mesh (no ground truth needed): how far the surface deviates from a local plane.

For random surface samples, a plane is fitted to the samples within <radius> m and the RMS distance to it is
the local roughness. Reported separately for floor-like (normal near vertical) and wall-like patches; "vertical"
is the dominant normal direction of the floor-like half of the mesh, estimated from the mesh itself.
A real flat pavement or wall should be close to 0; a noisy reconstruction is 2-5 cm. Smoothing lowers this
number trivially, so always read it next to the LiDAR accuracy from eval_depth.py.
Usage: python scripts/photo_only/eval_rough.py <work_dir> <recon_name> [<recon_name> ...] [radius=0.25]
"""
import os
import sys

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree


def main(work, recon, radius=0.25, n=400000, probes=6000):
    mesh = o3d.io.read_triangle_mesh(os.path.join(work, "recon", recon + ".ply"))
    mesh.compute_triangle_normals()
    pc = mesh.sample_points_uniformly(n, use_triangle_normal=True)
    P, N = np.asarray(pc.points), np.asarray(pc.normals)
    # up direction = principal axis of the normals (floors dominate area in these scenes)
    w, v = np.linalg.eigh(N.T @ N)
    up = v[:, -1]
    tree = cKDTree(P)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(P), probes, replace=False)
    nb = tree.query_ball_point(P[idx], radius, workers=-1)
    rough, kind = [], []
    for i, ids in zip(idx, nb):
        if len(ids) < 30:
            continue
        Q = P[ids] - P[ids].mean(0)
        s = np.linalg.svd(Q, compute_uv=False)
        if s[1] < 0.3 * s[0]:            # thin strip / edge: not a surface patch
            continue
        rough.append(s[2] / np.sqrt(len(ids)))
        kind.append(abs(N[i] @ up))
    rough, kind = np.array(rough) * 100, np.array(kind)
    fl, wl = kind > 0.9, kind < 0.4
    print(f"{recon}: local-plane RMS (cm, radius {radius} m)  floor-like median {np.median(rough[fl]):.2f} "
          f"p90 {np.percentile(rough[fl], 90):.2f} (n={fl.sum()})   wall-like median {np.median(rough[wl]):.2f} "
          f"p90 {np.percentile(rough[wl], 90):.2f} (n={wl.sum()})")


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if "=" not in x]
    r = [float(x.split("=")[1]) for x in sys.argv[1:] if x.startswith("radius=")]
    for name in a[1:]:
        main(a[0], name, r[0] if r else 0.25)
