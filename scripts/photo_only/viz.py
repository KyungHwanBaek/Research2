"""Figures for the photo-only reconstruction experiments (reads evaluation outputs; LiDAR only as answer key).

    python scripts/photo_only/viz.py views  <work> <sfm> <out.jpg> <frame_idx,frame_idx,...> <recon>[,<recon>...] [lidar_mesh.ply]
        shaded renders of each reconstruction from the same key-frame cameras, next to the photo
        (optional LiDAR mesh is rendered with the LiDAR-derived camera of the same frame)
    python scripts/photo_only/viz.py depth  <work> <out.jpg> <frame_idx,...> <depth_name>[,<depth_name>...]
        photo | depth map | per-return error against that frame's LiDAR
    python scripts/photo_only/viz.py bars   <work> <out.png> <metric> <label=method> [<label=method> ...]
        grouped bars of a depth.json metric (e.g. recall5pct) per range bin
"""
import json
import os
import sys

import cv2
import numpy as np

from common import imread, imwrite, load_rect


def shade(mesh_path, T, K, w, h):
    import open3d as o3d
    mesh = o3d.io.read_triangle_mesh(mesh_path)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    d = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u, float)], -1)
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    dw = d @ T[:3, :3].T
    rays = np.concatenate([np.broadcast_to(T[:3, 3], dw.shape), dw], -1).astype(np.float32)
    r = scene.cast_rays(o3d.core.Tensor(rays))
    t, n = r["t_hit"].numpy(), r["primitive_normals"].numpy()
    hit = np.isfinite(t)
    n_cam = n @ T[:3, :3]                      # normals in camera axes
    facing = np.abs((n_cam * d).sum(-1))       # headlight
    up = np.abs(n_cam[..., 1])                 # floors a bit brighter
    img = np.clip(0.25 + 0.6 * facing + 0.15 * up, 0, 1)
    out = np.full((h, w, 3), 255, np.uint8)
    out[hit] = (img[hit, None] * np.array([235, 225, 215])).astype(np.uint8)
    return out


def label(img, text):
    cv2.rectangle(img, (0, 0), (12 + 11 * len(text), 30), (255, 255, 255), -1)
    cv2.putText(img, text, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    return img


def views(work, sfm, out, idx, recons, lidar_mesh=None, scale=0.5):
    rect = load_rect(work)
    w, h = [int(round(x * scale)) for x in rect["size"]]
    K = np.array([[rect["f"] * scale, 0, rect["cx"] * scale], [0, rect["f"] * scale, rect["cy"] * scale], [0, 0, 1]])
    P = np.load(os.path.join(work, sfm, "poses.npz"))
    pose = {os.path.basename(n)[:-4]: T for n, T in zip(P["names"], P["T_world_cam"]) if "L/" in n}
    G = np.load(os.path.join(work, "gt", "cams.npz"))
    gpose = dict(zip(G["names"], G["T_world_cam"]))
    keys = sorted(pose)
    rows = []
    for i in idx:
        k = keys[i]
        photo = cv2.resize(imread(os.path.join(work, "images", "rig1", "rgbL", k + ".png")), (w, h))
        row = [label(photo, f"photo {k}")]
        for r in recons:
            name, path = r.split("=") if "=" in r else (r, r)
            w2, pz = work, pose
            if "::" in path:  # <other_work_dir>::<recon> -> that work folder's own photo poses
                w2, path = path.split("::")
                P2 = np.load(os.path.join(w2, sfm, "poses.npz"))
                pz = {os.path.basename(n)[:-4]: T for n, T in zip(P2["names"], P2["T_world_cam"]) if "L/" in n}
            row.append(label(shade(os.path.join(w2, "recon", path + ".ply"), pz[k], K, w, h), name))
        if lidar_mesh:
            row.append(label(shade(lidar_mesh, gpose[k], K, w, h), "LiDAR mesh (reference)"))
        rows.append(np.hstack(row))
    imwrite(out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])


def depth(work, out, idx, names, scale=0.5):
    rect = load_rect(work)
    w, h = [int(round(x * scale)) for x in rect["size"]]
    keys = sorted(f[:-4] for f in os.listdir(os.path.join(work, "gt", "depth")))
    rows = []
    for i in idx:
        k = keys[i]
        photo = cv2.resize(imread(os.path.join(work, "images", "rig1", "rgbL", k + ".png")), (w, h))
        row = [label(photo, f"photo {k}")]
        g = np.load(os.path.join(work, "gt", "depth", k + ".npz"))
        for nm in names:
            lab, name = nm.split("=") if "=" in nm else (nm, nm)
            d = np.load(os.path.join(work, "depth", name, k + ".npz"))
            z = cv2.resize(d["z"], (w, h), interpolation=cv2.INTER_NEAREST)
            inv = np.where(z > 0, np.clip(1.5 / np.maximum(z, 1e-3), 0, 1), 0)
            col = cv2.applyColorMap((inv * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
            col[z <= 0] = 255
            row.append(label(col, lab + " depth"))
            err = (photo * 0.35 + 255 * 0.65 * 0).astype(np.uint8) // 1
            err = (photo * 0.4).astype(np.uint8)
            X = g["xyz"] @ d["R"].T
            Kd = d["K"] * (w / d["z"].shape[1]); Kd[2, 2] = 1
            u = np.round(Kd[0, 0] * X[:, 0] / X[:, 2] + Kd[0, 2]).astype(int)
            v = np.round(Kd[1, 1] * X[:, 1] / X[:, 2] + Kd[1, 2]).astype(int)
            ok = (u >= 1) & (u < w - 1) & (v >= 1) & (v < h - 1)
            u, v, zl = u[ok], v[ok], X[ok, 2]
            zp = z[v, u]
            rel = np.where(zp > 0, np.abs(zp - zl) / zl, np.nan)
            c = cv2.applyColorMap((np.clip(np.nan_to_num(rel, nan=0) / 0.10, 0, 1) * 255).astype(np.uint8),
                                  cv2.COLORMAP_JET)[:, 0]
            c[np.isnan(rel)] = (255, 255, 255)   # white = no depth where LiDAR has a return
            for du in (-1, 0, 1):
                for dv in (-1, 0, 1):
                    err[v + dv, u + du] = c
            row.append(label(err, lab + " error (blue 0, red >=10%, white none)"))
        rows.append(np.hstack(row))
    imwrite(out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])


def bars(work, out, metric, items):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    D = json.load(open(os.path.join(work, "eval", "depth.json")))
    bins = ["1-5m", "5-10m", "10-20m"]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    wd = 0.8 / len(items)
    for j, it in enumerate(items):
        lab, m = it.split("=")
        vals = [D[m][b][metric] * 100 for b in bins]
        ax.bar(np.arange(len(bins)) + j * wd, vals, wd, label=lab)
        for x, vv in zip(np.arange(len(bins)) + j * wd, vals):
            ax.text(x, vv + 0.8, f"{vv:.0f}", ha="center", fontsize=7)
    ax.set_xticks(np.arange(len(bins)) + 0.4 - wd / 2); ax.set_xticklabels(["LiDAR range " + b for b in bins])
    ax.set_ylabel({"recall5pct": "LiDAR returns reconstructed within 5 % (%)",
                   "recall10cm": "LiDAR returns reconstructed within 10 cm (%)"}.get(metric, metric))
    ax.legend(fontsize=8, frameon=False); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(out, dpi=160)


if __name__ == "__main__":
    a = sys.argv
    ints = lambda s: [int(x) for x in s.split(",")]
    if a[1] == "views":
        views(a[2], a[3], a[4], ints(a[5]), a[6].split(","), a[7] if len(a) > 7 else None)
    elif a[1] == "depth":
        depth(a[2], a[3], ints(a[4]), a[5].split(","))
    elif a[1] == "bars":
        bars(a[2], a[3], a[4], a[5:])
