"""2026-12-07 mentor follow-up. Construction never reads sensor references."""
from pathlib import Path
import json,hashlib,numpy as np
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'experiments/mentor_metric_followup_20261207';OUT.mkdir(parents=True,exist_ok=True)
RAW=ROOT/'data/extracted/01-26-15-41-24';CAL=dict(np.load(RAW/'calibration.npz'));CAM=ROOT/'experiments/rgb_major_recovery_20261124/multitrack/isotropic/cameras.npz';C=dict(np.load(CAM));NAMES=C['names'].tolist();FRAMES=sorted(p for p in RAW.iterdir() if (p/'rgb/left_distorted.png').exists());PRIOR=ROOT/'experiments/rgb_improve_20261204';BASE_RECORD=ROOT/'experiments/rgb_surface_recovery_20261204/research_record.json'
def save(p,v):p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,ensure_ascii=False,indent=2))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def setup():
 save(OUT/'protocol.json',{'date_KST':'2026-12-07','advisor_guidance':['Calibrate stereo/MapAnything to metric geometry.','Prioritize accuracy of observed structure before filling holes.','PatchMatch belongs to teammate.'],'already_completed':['RAFT factory and RGB-only rig calibration; rectify, known13.2cm stereo depth; all44 pairs.','MapAnything intrinsics-only and intrinsics+RGB poses, uniform stereo scale and RGB-anchor corrections.','Factory intrinsics/rig and RGB bundle-adjustment controls.'],'new_checks_our_implementation_choices':['RAFT other official pretrained checkpoints, same rectification/units; store bidirectional consistency and report accuracy separately from coverage.','MapAnything native predicted3D points and relative poses aligned using all known RGB cameras; compare first-camera rigid, all-camera rigid, all-camera Sim3.','Metric errors without1m clipping on valid predictions, range-specific bias and coverage curves; separate single-view depth from mesh ray range.'],'excluded':['LiDAR input, shape/scale/pose fitting or supervision','PatchMatch or DensifyPointCloud invocation','Hole completion or arbitrary caps','Word generation'],'RGB_views':88,'camera':str(CAM),'camera_sha256':sha(CAM),'baseline_m':float(np.linalg.norm(CAL['T'])/1000),'evaluation':'Same155754 raw sensor returns as earlier work. Freeze complete batch before sensor access. Development scene, not independent generalization.','Map_3D_representation':'Native predicted camera-space points are transformed consistently, then z-buffer rasterized in known RGB pinhole cameras for TSDF. This discretization is explicit, not claimed lossless native-point meshing.'})
if __name__=='__main__':setup()
