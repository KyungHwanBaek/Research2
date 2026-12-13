"""Isolated continuation experiments. RGB geometry only; LiDAR evaluator separate."""
from pathlib import Path
import json,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'experiments/rgb_expansion_20261204';OUT.mkdir(exist_ok=True)
PREV=ROOT/'experiments/rgb_improve_20261204';OLD_CAM=ROOT/'experiments/rgb_major_recovery_20261124/multitrack/isotropic/cameras.npz';C=dict(np.load(OLD_CAM));NAMES=C['names'].tolist();IMAGES=ROOT/'experiments/student_hall_refinement_20261027/sfm_full/images';RAW=ROOT/'data/extracted/01-26-15-41-24';CAL=dict(np.load(RAW/'calibration.npz'))
def save(p,x):p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def design():
 save(OUT/'design.json',{'date_KST':'2026-12-04','goal':'Substantially improve RGB reconstruction beyond previous36.756cm development result.','excluded':['LiDAR geometry, scale, pose, depth as reconstruction input','PatchMatch invocation','Word authoring'],'branches':['Long, high-parallax RGB track robust bundle adjustment; known metric stereo rig; fixed or re-estimated focal lengths','FoundationStereo zero-shot stereo inference on Mac; no CUDA-only kernels; compare calibration and prior-guided recovery','Depth/source consensus and local structural surface regularization beyond uniform fusion'],'RGB_calibration_selection':'Track-ID-held-out reprojection checks; same scene, initial cameras already estimated from project data. Not independent scene testing.','evaluation':'Hash completed geometries, then common155754 raw sensor returns. No fitted LiDAR alignment or supervision. New camera variants evaluated with their own RGB poses and same raw samples. All scores are development scores.'})
if __name__=='__main__':design()
