#!/usr/bin/env python3
"""Optional RGB-supported edge preservation, requiring an RGB-only scaffold.

All distances are explicit scene units. Does not create an RGB scaffold itself.
"""
from pathlib import Path
import argparse
import numpy as np
import open3d as o
from scipy.spatial import cKDTree
from common import require_new, save, sha


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mesh', type=Path, required=True)
    p.add_argument('--rgb-scaffold', type=Path, required=True)
    p.add_argument('--rgb-points', type=Path, required=True, help='Dense, multi-view-validated RGB point cloud, not LiDAR')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--sample-voxel', type=float, required=True)
    p.add_argument('--density-radius', type=float, required=True)
    p.add_argument('--point-radius', type=float, required=True)
    p.add_argument('--scaffold-radius', type=float, required=True)
    p.add_argument('--strength', type=float, default=.5)
    a = p.parse_args()
    if min(a.sample_voxel, a.density_radius, a.point_radius, a.scaffold_radius) <= 0 or not 0 <= a.strength <= 1:
        raise ValueError('Positive distances and strength in [0,1] are required')
    dest = require_new(a.output)
    points = np.asarray(o.io.read_point_cloud(str(a.rgb_points)).voxel_down_sample(a.sample_voxel).points)
    if len(points) < 16:
        raise ValueError('Need at least 16 RGB points after downsampling')
    tree = cKDTree(points)
    curvature, density = np.zeros(len(points)), np.zeros(len(points))
    for start in range(0, len(points), 10000):
        stop = min(start + 10000, len(points))
        dist, idx = tree.query(points[start:stop], k=16, workers=2)
        q = points[idx]
        q -= q.mean(1, keepdims=True)
        values = np.linalg.eigvalsh(np.einsum('nki,nkj->nij', q, q) / 16)
        curvature[start:stop] = values[:, 0] / np.maximum(values.sum(1), 1e-12)
        density[start:stop] = dist[:, -1]
    mesh = o.io.read_triangle_mesh(str(a.mesh))
    v = np.asarray(mesh.vertices)
    dist, idx = tree.query(v, k=1, workers=2)
    weight = np.clip((curvature[idx] - .025) / .075, 0, 1)
    weight *= (density[idx] < a.density_radius) * np.maximum(0, 1 - (dist / a.point_radius) ** 2)
    scaffold = o.io.read_triangle_mesh(str(a.rgb_scaffold))
    if not len(mesh.triangles) or not len(scaffold.triangles):
        raise ValueError('Both meshes must contain triangles')
    scene = o.t.geometry.RaycastingScene(nthreads=2)
    scene.add_triangles(o.t.geometry.TriangleMesh.from_legacy(scaffold))
    target = scene.compute_closest_points(o.core.Tensor(v.astype('float32')), nthreads=2)['points'].numpy()
    gap = np.linalg.norm(target - v, axis=1)
    weight *= np.maximum(0, 1 - (gap / a.scaffold_radius) ** 2)
    mesh.vertices = o.utility.Vector3dVector(v + (a.strength * weight)[:, None] * (target - v))
    mesh.remove_degenerate_triangles()
    mesh.compute_vertex_normals()
    o.io.write_triangle_mesh(str(dest / 'surface.ply'), mesh)
    save(dest / 'edge_preservation.json', {
        'mesh_sha256': sha(a.mesh), 'scaffold_sha256': sha(a.rgb_scaffold), 'rgb_points_sha256': sha(a.rgb_points),
        'changed_vertices': int((weight > .01).sum()), 'strength': a.strength,
        'distances_in_scene_units': {'sample_voxel': a.sample_voxel, 'density_radius': a.density_radius,
                                    'point_radius': a.point_radius, 'scaffold_radius': a.scaffold_radius},
        'LiDAR_input': False, 'template_stairs_inserted': False,
        'requirement': 'Caller must provide RGB-only scaffold/points in the exact same world frame',
        'quality_improvement_on_new_scene_not_established': True})
    print('EDGE_PRESERVATION', int((weight > .01).sum()), 'supported vertices')


if __name__ == '__main__':
    main()
