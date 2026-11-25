"""COLMAP PatchMatch MVS (CUDA) + fusion + meshing on a photo-only COLMAP model (no LiDAR).

Presets (PatchMatch):
    half      half resolution (720 px), 4 iterations: what a 4 GB laptop GPU finishes in reasonable time
    default   COLMAP defaults except max_image_size 1440 and a small cache (4 GB GPU)
    weaktex   larger matching window (radius 7, step 2) and a lower NCC filter (0.05) for weakly textured
              pavement/walls, fusion with min 2 pixels (each frame has only a stereo pair + few neighbours)
Usage: python scripts/photo_only/mvs_colmap.py <work_dir> <sfm_name> <preset> [stage=all|dense|fuse|mesh] [--shared-views]
Output: <work>/recon/colmap_<preset>__<sfm>_{dense,delaunay,poisson}.ply (metres, photo SfM frame)
"""
import json
import os
import shutil
import subprocess
import sys

import numpy as np

from common import COLMAP

PM = {
    # 4 GB laptop GPU: the 1440-px presets need ~3.5 h for 90 images; this one runs at half resolution
    "half": ["--PatchMatchStereo.max_image_size", 720, "--PatchMatchStereo.cache_size", 8,
             "--PatchMatchStereo.geom_consistency", 1, "--PatchMatchStereo.num_iterations", 4],
    "default": ["--PatchMatchStereo.max_image_size", 1440, "--PatchMatchStereo.cache_size", 8,
                "--PatchMatchStereo.geom_consistency", 1],
    "weaktex": ["--PatchMatchStereo.max_image_size", 1440, "--PatchMatchStereo.cache_size", 8,
                "--PatchMatchStereo.geom_consistency", 1, "--PatchMatchStereo.window_radius", 7,
                "--PatchMatchStereo.window_step", 2, "--PatchMatchStereo.filter_min_ncc", 0.05],
}
FUSE = {
    "half": ["--StereoFusion.max_image_size", 720, "--StereoFusion.cache_size", 8, "--StereoFusion.min_num_pixels", 3],
    "default": ["--StereoFusion.max_image_size", 1440, "--StereoFusion.cache_size", 8],
    "weaktex": ["--StereoFusion.max_image_size", 1440, "--StereoFusion.cache_size", 8,
                "--StereoFusion.min_num_pixels", 2, "--StereoFusion.max_reproj_error", 2,
                "--StereoFusion.max_depth_error", 0.02],
}


def sh(*args):
    cmd = [COLMAP] + [str(a) for a in args]
    print(">", " ".join(cmd[1:]), flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        print((r.stdout + r.stderr)[-3000:])
        raise SystemExit(f"colmap {args[0]} failed")


def select_shared_views(folder, model_dir, limit=8):
    """Choose PatchMatch sources using SfM overlap and triangulation angle."""
    import pycolmap

    reconstruction = pycolmap.Reconstruction(model_dir)
    config = os.path.join(folder, "stereo", "patch-match.cfg")
    with open(config, encoding="utf-8") as stream:
        names = stream.read().splitlines()[::2]
    images = {image.name: image for image in reconstruction.images.values()}
    tracks = {name: {point.point3D_id for point in images[name].points2D if point.has_point3D()}
              for name in names}
    centres = {name: np.asarray(images[name].projection_center()) for name in names}
    xyz = {point_id: point.xyz for point_id, point in reconstruction.points3D.items()}
    with open(config, "w", encoding="utf-8") as stream:
        for name in names:
            partner = name.replace("L/", "R/") if "L/" in name else name.replace("R/", "L/")
            selected = [partner] if partner != name and partner in tracks else []
            candidates = []
            for source in names:
                if source == name or os.path.dirname(source) != os.path.dirname(name):
                    continue
                distance = np.linalg.norm(centres[source] - centres[name])
                if not 0.2 < distance < 6.0:
                    continue
                shared = sorted(tracks[name] & tracks[source])
                if len(shared) < 12:
                    continue
                points = np.array([xyz[point_id] for point_id in shared])
                reference_rays = points - centres[name]
                source_rays = points - centres[source]
                norms = np.linalg.norm(reference_rays, axis=1) * np.linalg.norm(source_rays, axis=1)
                sine = np.linalg.norm(np.cross(reference_rays, source_rays), axis=1) / np.maximum(norms, 1e-8)
                quality = float(np.median(sine))
                if quality >= 0.015:
                    candidates.append((len(shared) ** 0.5 * min(quality, 0.25), source))
            candidates.sort(reverse=True)
            selected.extend(source for _, source in candidates[:limit - len(selected)])
            stream.write(f"{name}\n{', '.join(selected) if selected else '__auto__, 8'}\n")


def main(work, sfm, preset, stage="all", shared_views=False):
    model = json.load(open(os.path.join(work, sfm, "summary.json")))["model"]
    model_dir = os.path.join(work, sfm, "sparse", model)
    label = f"{preset}_shared" if shared_views else preset
    folder = os.path.join(work, f"colmapmvs_{label}__{sfm}")
    os.makedirs(os.path.join(work, "recon"), exist_ok=True)
    tag = os.path.join(work, "recon", f"colmap_{label}__{sfm}")
    if stage in ("all", "dense"):
        if os.path.exists(folder):
            shutil.rmtree(folder)
        sh("image_undistorter", "--image_path", os.path.join(work, "images"), "--input_path",
           model_dir, "--output_path", folder, "--output_type", "COLMAP")
        if shared_views:
            select_shared_views(folder, model_dir)
        sh("patch_match_stereo", "--workspace_path", folder, *PM[preset])
    if stage in ("all", "dense", "fuse"):
        sh("stereo_fusion", "--workspace_path", folder, "--output_path", tag + "_dense.ply", *FUSE[preset])
    if stage in ("all", "mesh"):
        sh("delaunay_mesher", "--input_path", folder, "--output_path", tag + "_delaunay.ply")
        sh("poisson_mesher", "--input_path", tag + "_dense.ply", "--output_path", tag + "_poisson.ply",
           "--PoissonMeshing.trim", 7)
    print("done", tag)


if __name__ == "__main__":
    main(*(arg for arg in sys.argv[1:] if arg != "--shared-views"),
         shared_views="--shared-views" in sys.argv)
