"""Browser viewer export (display only). Puts photo-only meshes and the LiDAR points into one frame.

For DISPLAY the photo reconstructions are moved into the LiDAR frame with a Sim(3) fitted on the camera
centres of the student-hall section (key-frames <first>..end). This alignment (and its scale) is never used by
the reconstruction or the scores; it only lets the browser overlay things.
Usage: python scripts/photo_only/export_viewer.py <out_dir> <first_frame_idx> <radius_m> <label=work::recon> ...
       [--lidar <work_with_gt>]
Writes <out_dir>/<label>.ply (cropped, vertex-coloured where a *_pts.ply exists) and models.json
"""
import json
import os
import sys

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

from common import umeyama


def section_alignment(work, sfm, first):
    G = np.load(os.path.join(work, "gt", "cams.npz"))
    gt = dict(zip(G["names"], G["T_world_cam"]))
    keys_all = sorted(gt)
    keep = set(keys_all[first:])
    P = np.load(os.path.join(work, sfm, "poses.npz"))
    src, dst = [], []
    for n, T in zip(P["names"], P["T_world_cam"]):
        k = os.path.basename(n)[:-4]
        if "L/" in n and k in keep:
            src.append(T[:3, 3]); dst.append(gt[k][:3, 3])
    s, R, t = umeyama(np.array(src), np.array(dst), True)
    res = np.linalg.norm(s * np.array(src) @ R.T + t - np.array(dst), axis=1)
    return s, R, t, np.array(dst), float(np.sqrt((res ** 2).mean()))


def main(out, first, radius, items, lidar_work=None, sfm="sfm_rig_rgb"):
    os.makedirs(out, exist_ok=True)
    models = []
    centre = None
    for it in items:
        label, spec = it.split("=")
        work, recon = spec.split("::")
        s, R, t, cams, rms = section_alignment(work, sfm, first)
        centre = cams.mean(0) if centre is None else centre
        mesh = o3d.io.read_triangle_mesh(os.path.join(work, "recon", recon + ".ply"))
        v = s * np.asarray(mesh.vertices) @ R.T + t
        ptsp = os.path.join(work, "recon", recon + "_pts.ply")
        if os.path.exists(ptsp):  # vertex colours from the merged photo points
            pc = o3d.io.read_point_cloud(ptsp)
            pp = s * np.asarray(pc.points) @ R.T + t
            idx = cKDTree(pp).query(v, workers=-1)[1]
            mesh.vertex_colors = o3d.utility.Vector3dVector(np.asarray(pc.colors)[idx])
        mesh.vertices = o3d.utility.Vector3dVector(v - centre)
        far = cKDTree(cams - centre).query(v - centre, workers=-1)[0] > radius
        mesh.remove_vertices_by_mask(far)
        if len(mesh.triangles) > 450000:
            mesh = mesh.simplify_quadric_decimation(450000)
        mesh.compute_vertex_normals()
        o3d.io.write_triangle_mesh(os.path.join(out, label + ".ply"), mesh, write_ascii=False)
        models.append(dict(id=label, file=label + ".ply", type="mesh", triangles=len(mesh.triangles),
                           color=mesh.has_vertex_colors(), display_scale=float(s), align_rms_cm=rms * 100))
        print(label, len(mesh.triangles), "triangles, display scale", round(s, 4), "align rms cm", round(rms * 100, 1))
    if lidar_work:
        G = np.load(os.path.join(lidar_work, "gt", "cams.npz"))
        cams = G["T_world_cam"][first:, :3, 3]
        cloud = np.load(os.path.join(lidar_work, "gt", "cloud.npy")).astype(np.float64)
        cloud = cloud[cKDTree(cams).query(cloud, workers=-1)[0] < radius]
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(cloud - centre)).voxel_down_sample(0.10)
        z = np.asarray(pc.points)[:, 2]
        tt = np.clip((z - np.percentile(z, 2)) / (np.percentile(z, 98) - np.percentile(z, 2)), 0, 1)
        col = np.stack([0.25 + 0.7 * tt, 0.55 + 0.2 * np.sin(tt * 3.14), 0.85 - 0.6 * tt], 1)
        pc.colors = o3d.utility.Vector3dVector(col)
        o3d.io.write_point_cloud(os.path.join(out, "lidar.ply"), pc, write_ascii=False)
        models.append(dict(id="lidar", file="lidar.ply", type="points", points=len(pc.points)))
        np.save(os.path.join(out, "cams.npy"), (cams - centre).astype(np.float32))
        print("lidar", len(pc.points), "points")
    json.dump(dict(models=models, path=(cams - centre).round(3).tolist() if lidar_work else []),
              open(os.path.join(out, "models.json"), "w"))


if __name__ == "__main__":
    a = sys.argv[1:]
    lw = None
    if "--lidar" in a:
        i = a.index("--lidar"); lw = a[i + 1]; a = a[:i] + a[i + 2:]
    main(a[0], int(a[1]), float(a[2]), a[3:], lw)
