"""Classical multi-view stereo + meshing with OpenMVS on a photo-only COLMAP model (no LiDAR).

Presets:
    default   OpenMVS defaults (half resolution, automatic ROI)             -> the "out of the box" baseline
    tuned     full resolution, more neighbours, no ROI cropping (long corridor-like route),
              free-space support for weakly observed walls/floors
Usage: python scripts/photo_only/mvs_openmvs.py <work_dir> <sfm_name> <preset> [stage=all|dense|mesh|refine]
Output: <work>/recon/openmvs_<preset>__<sfm>_{dense,mesh,refined}.ply (metres, photo SfM frame)
"""
import json
import os
import shutil
import subprocess
import sys

from common import COLMAP, OPENMVS, TOOLS

PRESETS = {
    "default": dict(dense=[], mesh=[]),
    "tuned": dict(dense=["--resolution-level", "0", "--max-resolution", "1440", "--number-views", "8",
                         "--number-views-fuse", "2", "--estimate-roi", "0", "--crop-to-roi", "0",
                         "--geometric-iters", "2", "--iters", "4"],
                  mesh=["--free-space-support", "1", "--crop-to-roi", "0"]),
    # half resolution (weak texture is easier to match on a coarser image), otherwise as tuned
    "tuned_half": dict(dense=["--resolution-level", "1", "--number-views", "8", "--number-views-fuse", "2",
                              "--estimate-roi", "0", "--crop-to-roi", "0", "--geometric-iters", "2", "--iters", "4"],
                       mesh=["--free-space-support", "1", "--crop-to-roi", "0"]),
}


def sh(cmd, cwd=None):
    print(">", " ".join(os.path.basename(str(c)) if i == 0 else str(c) for i, c in enumerate(cmd)), flush=True)
    r = subprocess.run([str(c) for c in cmd], cwd=cwd, capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    if r.returncode != 0:
        print((r.stdout + r.stderr)[-3000:])
        raise SystemExit("failed: " + str(cmd[0]))


def main(work, sfm, preset, stage="all"):
    model = json.load(open(os.path.join(work, sfm, "summary.json")))["model"]
    # OpenMVS cannot open images under a non-ASCII (Korean) path -> run it in an ASCII scratch folder
    folder = os.path.join(TOOLS, "work", os.path.basename(os.path.normpath(work)), f"openmvs_{preset}__{sfm}")
    und = os.path.join(folder, "colmap")
    os.makedirs(os.path.join(work, "recon"), exist_ok=True)
    tag = os.path.join(work, "recon", f"openmvs_{preset}__{sfm}")
    exe = lambda n: os.path.join(OPENMVS, n + ".exe")
    p = PRESETS[preset]
    if stage in ("all", "dense"):
        if os.path.exists(folder):
            shutil.rmtree(folder)
        os.makedirs(folder)
        sh([COLMAP, "image_undistorter", "--image_path", os.path.join(work, "images"), "--input_path",
            os.path.join(work, sfm, "sparse", model), "--output_path", und, "--output_type", "COLMAP"])
        sh([exe("InterfaceCOLMAP"), "-i", "colmap", "-o", "scene.mvs", "--image-folder", "images"], cwd=folder)
        sh([exe("DensifyPointCloud"), "-i", "scene.mvs", "-o", "scene_dense.mvs", *p["dense"]], cwd=folder)
        shutil.copy(os.path.join(folder, "scene_dense.ply"), tag + "_dense.ply")
    if stage in ("all", "mesh"):
        sh([exe("ReconstructMesh"), "-i", "scene_dense.mvs", "-p", "scene_dense.ply", "-o", "scene_mesh.mvs",
            *p["mesh"]], cwd=folder)
        shutil.copy(os.path.join(folder, "scene_mesh.ply"), tag + "_mesh.ply")
    if stage in ("all", "refine"):
        sh([exe("RefineMesh"), "-i", "scene_dense.mvs", "-m", "scene_mesh.ply", "-o", "scene_refined.mvs",
            "--scales", "1", "--max-face-area", "16"], cwd=folder)
        shutil.copy(os.path.join(folder, "scene_refined.ply"), tag + "_refined.ply")
    for f in os.listdir(folder):
        if f.endswith(".log"):
            os.replace(os.path.join(folder, f), os.path.join(folder, "log_" + f[-10:]))
    print("done", tag)


if __name__ == "__main__":
    main(*sys.argv[1:])
