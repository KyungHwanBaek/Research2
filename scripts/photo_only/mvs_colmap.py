"""COLMAP PatchMatch MVS (CUDA) + fusion + meshing on a photo-only COLMAP model (no LiDAR).

Presets (PatchMatch):
    half      half resolution (720 px), 4 iterations: what a 4 GB laptop GPU finishes in reasonable time
    default   COLMAP defaults except max_image_size 1440 and a small cache (4 GB GPU)
    weaktex   larger matching window (radius 7, step 2) and a lower NCC filter (0.05) for weakly textured
              pavement/walls, fusion with min 2 pixels (each frame has only a stereo pair + few neighbours)
Usage: python scripts/photo_only/mvs_colmap.py <work_dir> <sfm_name> <preset> [stage=all|dense|fuse|mesh]
Output: <work>/recon/colmap_<preset>__<sfm>_{dense,delaunay,poisson}.ply (metres, photo SfM frame)
"""
import json
import os
import shutil
import subprocess
import sys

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


def main(work, sfm, preset, stage="all"):
    model = json.load(open(os.path.join(work, sfm, "summary.json")))["model"]
    folder = os.path.join(work, f"colmapmvs_{preset}__{sfm}")
    os.makedirs(os.path.join(work, "recon"), exist_ok=True)
    tag = os.path.join(work, "recon", f"colmap_{preset}__{sfm}")
    if stage in ("all", "dense"):
        if os.path.exists(folder):
            shutil.rmtree(folder)
        sh("image_undistorter", "--image_path", os.path.join(work, "images"), "--input_path",
           os.path.join(work, sfm, "sparse", model), "--output_path", folder, "--output_type", "COLMAP")
        sh("patch_match_stereo", "--workspace_path", folder, *PM[preset])
    if stage in ("all", "dense", "fuse"):
        sh("stereo_fusion", "--workspace_path", folder, "--output_path", tag + "_dense.ply", *FUSE[preset])
    if stage in ("all", "mesh"):
        sh("delaunay_mesher", "--input_path", folder, "--output_path", tag + "_delaunay.ply")
        sh("poisson_mesher", "--input_path", tag + "_dense.ply", "--output_path", tag + "_poisson.ply",
           "--PoissonMeshing.trim", 7)
    print("done", tag)


if __name__ == "__main__":
    main(*sys.argv[1:])
