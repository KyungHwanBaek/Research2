"""Uncertainty-aware per-pixel fusion of two photo-only depth sources (no LiDAR, no learning).

The capture has two very different triangulation geometries:
    stereo   left/right pair, baseline 0.132 m, same instant      -> good near (< ~8 m) and around the image
                                                                    centre, error grows as z^2 / (f * 0.132)
    temporal neighbouring key-frames 1-4 m apart, forward motion  -> long baseline for points off the driving
                                                                    direction (facades, far ground), useless
                                                                    near the epipole (straight ahead)
For every pixel the expected depth standard deviation of each source is predicted from geometry only:
    sigma = z^2 / (f * B_perp) * sigma_disp ,   B_perp = baseline component perpendicular to the viewing ray
(stereo: B_perp ~ 0.132 m; temporal: the largest B_perp among the registered frames within 6 m).
Fusion: both valid and consistent -> inverse-variance average; inconsistent -> keep the lower-sigma one;
then drop pixels whose fused sigma exceeds max(rel * z, abs_cm).

Usage: python scripts/photo_only/depth_adaptive.py <work_dir> <sfm_name> <stereo_depth_name> <colmap_mvs_folder>
       <out_depth_name> [rel=0.03] [mode=adaptive|stereo|mvs] [--require-support]
       mode stereo / mvs apply the same sigma gate to one source only (ablation).
       --require-support counts a temporal baseline only if the source depth agrees after reprojection.
"""
import os
import struct
import sys
from functools import lru_cache

import cv2
import numpy as np

SIG_STEREO_PX = 0.35   # disparity noise of SGM at its working resolution (px)
SIG_MVS_PX = 0.7       # matching noise of PatchMatch across key-frames at full resolution (px)


def read_colmap_array(path):
    with open(path, "rb") as fh:
        head = b""
        n = 0
        while n < 3:
            c = fh.read(1)
            head += c
            n += c == b"&"
        w, h, ch = [int(x) for x in head.decode().split("&")[:3]]
        data = np.frombuffer(fh.read(), np.float32)
    return data.reshape((ch, h, w)).transpose(1, 2, 0).squeeze()


def supported_baseline(depth, K, name, neighbours, pose, load_depth, ray_w):
    """Use a baseline only where another MVS view corroborates the surface."""
    v, u = np.nonzero(depth > 0)
    z = depth[v, u]
    camera = np.column_stack(((u - K[0, 2]) * z / K[0, 0],
                              (v - K[1, 2]) * z / K[1, 1], z))
    reference = pose[name]
    world = camera @ reference[:3, :3].T + reference[:3, 3]
    baseline = np.zeros(len(z))
    for neighbour in neighbours:
        source = load_depth(neighbour)
        if source is None:
            continue
        source_depth, source_K = source
        transform = pose[neighbour]
        points = (world - transform[:3, 3]) @ transform[:3, :3]
        visible = np.flatnonzero(points[:, 2] > 0.3)
        x, y, expected = points[visible].T
        sx = np.rint(source_K[0, 0] * x / expected + source_K[0, 2]).astype(int)
        sy = np.rint(source_K[1, 1] * y / expected + source_K[1, 2]).astype(int)
        h, w = source_depth.shape
        inside = (sx >= 0) & (sx < w) & (sy >= 0) & (sy < h)
        measured = source_depth[sy[inside], sx[inside]]
        expected = expected[inside]
        agrees = (measured > 0.3) & (np.abs(measured - expected) < np.maximum(0.05, 0.02 * expected))
        index = visible[inside][agrees]
        offset = transform[:3, 3] - reference[:3, 3]
        along = ray_w[v[index], u[index]] @ offset
        perpendicular = np.sqrt(np.maximum(offset @ offset - along ** 2, 0))
        baseline[index] = np.maximum(baseline[index], perpendicular)
    result = np.zeros_like(depth)
    result[v, u] = baseline
    return result


def main(work, sfm, stereo_name, mvs_folder, out_name, rel=0.03, mode="adaptive", reach=6.0,
         require_support=False):
    P = np.load(os.path.join(work, sfm, "poses.npz"))
    pose = {n: T for n, T in zip(P["names"], P["T_world_cam"])}
    left = sorted(n for n in pose if "L/" in n)
    centres = np.array([pose[n][:3, 3] for n in left])
    sdir = os.path.join(work, "depth", stereo_name)
    odir = os.path.join(work, "depth", out_name)
    os.makedirs(odir, exist_ok=True)
    configured_sources = {}
    config = os.path.join(work, mvs_folder, "stereo", "patch-match.cfg")
    if require_support and os.path.isfile(config):
        with open(config, encoding="utf-8") as stream:
            lines = stream.read().splitlines()
        configured_sources = {name: source.replace(" ", "").split(",")
                              for name, source in zip(lines[::2], lines[1::2])
                              if not source.startswith("__auto__")}

    @lru_cache(maxsize=48)
    def load_depth(name):
        filename = os.path.basename(name)[:-4] + ".npz"
        stereo_path = os.path.join(sdir, filename)
        mvs_path = os.path.join(work, mvs_folder, "stereo", "depth_maps", name + ".geometric.bin")
        if not (os.path.exists(stereo_path) and os.path.exists(mvs_path)):
            return None
        depth = read_colmap_array(mvs_path)
        with np.load(stereo_path) as stereo:
            intrinsics = stereo["K"]
            h, w = stereo["z"].shape
        intrinsics[0] *= depth.shape[1] / w
        intrinsics[1] *= depth.shape[0] / h
        return depth, intrinsics

    stats = []
    for i, n in enumerate(left):
        k = os.path.basename(n)[:-4]
        sp = os.path.join(sdir, k + ".npz")
        if not os.path.exists(sp):
            continue
        d = np.load(sp)
        zs, K, R = d["z"], d["K"], d["R"]
        assert np.allclose(R, np.eye(3)), "stereo depth must be in the SfM left-camera frame (calib 'orig' or a rig model)"
        h, w = zs.shape
        f = K[0, 0]
        B = float(np.linalg.norm(pose[n.replace("L/", "R/")][:3, 3] - pose[n][:3, 3])) if n.replace("L/", "R/") in pose else 0.132
        # MVS depth of the same image (COLMAP geometric depth map), resampled to the stereo resolution
        mp = os.path.join(work, mvs_folder, "stereo", "depth_maps", n + ".geometric.bin")
        zm = np.zeros_like(zs)
        f_m = f
        if os.path.exists(mp):
            m = read_colmap_array(mp)
            f_m = f * m.shape[1] / w
            zm = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
            zm[~np.isfinite(zm) | (zm < 0.3)] = 0
        # viewing rays in the world, perpendicular baseline to the nearest key-frames
        u, v = np.meshgrid(np.arange(w), np.arange(h))
        ray = np.stack([(u - K[0, 2]) / f, (v - K[1, 2]) / f, np.ones_like(u, float)], -1)
        ray /= np.linalg.norm(ray, axis=-1, keepdims=True)
        ray_w = ray @ pose[n][:3, :3].T
        dist = np.linalg.norm(centres - centres[i], axis=1)
        # every registered key-frame within reach, not only the nearest ones: in a dense sequence the nearest
        # frames are 10-50 cm away and would make the temporal baseline look useless
        nb = [j for j in np.argsort(dist)[1:] if 0.2 < dist[j] < reach][:40]
        if require_support:
            sources = configured_sources.get(n, [left[j] for j in nb])
            temporal_sources = [source for source in sources
                                if source in pose and os.path.basename(source) != os.path.basename(n)]
            bperp = supported_baseline(zm, K, n, temporal_sources, pose, load_depth, ray_w)
        else:
            bperp = np.full((h, w), B)
            for j in nb:
                t = centres[j] - centres[i]
                along = ray_w @ t
                bperp = np.maximum(bperp, np.sqrt(np.maximum(t @ t - along ** 2, 0)))
        sig_s = np.where(zs > 0, zs ** 2 / (f * B) * SIG_STEREO_PX, np.inf)
        sig_m = np.full_like(zm, np.inf)
        np.divide(zm ** 2 * SIG_MVS_PX, f_m * bperp, out=sig_m, where=(zm > 0) & (bperp > 0))
        if mode == "stereo":
            sig_m[:] = np.inf
        if mode == "mvs":
            sig_s[:] = np.inf
        both = np.isfinite(sig_s) & np.isfinite(sig_m)
        agree = both & (np.abs(zs - zm) < 3 * np.sqrt(sig_s ** 2 + sig_m ** 2) + 0.02 * zs)
        ws, wm = 1 / np.maximum(sig_s, 1e-6) ** 2, 1 / np.maximum(sig_m, 1e-6) ** 2
        z = np.where(sig_s <= sig_m, zs, zm)
        sig = np.minimum(sig_s, sig_m)
        weight = ws[agree] + wm[agree]
        z[agree] = (ws[agree] * zs[agree] + wm[agree] * zm[agree]) / weight
        sig[agree] = 1 / np.sqrt(weight)
        ok = np.isfinite(sig) & (sig < np.maximum(rel * z, 0.03))
        z = np.where(ok, z, 0).astype(np.float32)
        src = np.where(~ok, 0, np.where(agree, 3, np.where(sig_s <= sig_m, 1, 2))).astype(np.uint8)
        np.savez_compressed(os.path.join(odir, k + ".npz"), z=z, K=K, R=R, src=src, sigma=np.where(ok, sig, 0).astype(np.float32))
        jpg = os.path.join(sdir, k + ".jpg")
        if os.path.exists(jpg):
            import shutil
            shutil.copy(jpg, os.path.join(odir, k + ".jpg"))
        stats.append([(src == 1).mean(), (src == 2).mean(), (src == 3).mean()])
    s = np.mean(stats, 0)
    print(f"{out_name}: {len(stats)} frames; pixels kept from stereo only {s[0]*100:.1f}%, MVS only {s[1]*100:.1f}%, "
          f"both (averaged) {s[2]*100:.1f}%")


if __name__ == "__main__":
    a = [arg for arg in sys.argv if arg != "--require-support"]
    main(a[1], a[2], a[3], a[4], a[5], float(a[6]) if len(a) > 6 else 0.03,
         a[7] if len(a) > 7 else "adaptive", require_support="--require-support" in sys.argv)
