"""Focused RGB hole-completion revisit. Construction never loads LiDAR."""
from pathlib import Path
import json,hashlib,numpy as np
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/rgb_hole_revisit_20261211'
CAM=ROOT/'experiments/rgb_major_recovery_20261124/multitrack/isotropic/cameras.npz'
C=dict(np.load(CAM));NAMES=C['names'].tolist()
RECORD=ROOT/'experiments/rgb_surface_recovery_20261204/research_record.json'
BASE=Path(json.loads(RECORD.read_text())['selected_mesh'])
PRECISE=ROOT/'experiments/rgb_surface_recovery_20261204/depths/precise384'
PRIOR=ROOT/'experiments/rgb_conditioned_completion_20261207/depths/map_sparse_gp'
IMAGES=ROOT/'experiments/student_hall_refinement_20261027/sfm_full/images'
def save(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def protocol():
    save(OUT/'protocol.json',{'date_KST':'2026-12-11','objective':'Revisit large actual voids, distinguish photo coverage from geometry failure; try boundary-constrained height-field completion and additional RGB views.',
      'inputs':'RGB-only metric camera, RGB triangulated measured points, selected RGB mesh, pretrained RGB depth prior.',
      'novel_relative_to_previous_trials':'Not independent plane insertion or TSDF parameter sweep: infer curved height patches from closed hole boundaries using harmonic/biharmonic surface interpolation, optionally screened by RGB neural prior; spatial RGB-only hide-and-recover validation.',
      'controls':['harmonic','biharmonic','screened_biharmonic'],
      'known_limit':'Height field cannot represent arbitrary vertical/multilayer structure. Completed hidden surface is an inference, not a direct observation.',
      'evaluation':'All earlier development scene scores known. Freeze full new patches before reading sensor references. Report local hole effects and whole-scene effects separately.',
      'LiDAR_for_construction_or_tuning':False,'PatchMatch_or_DensifyPointCloud':False,
      'camera_sha256':sha(CAM),'baseline_sha256':sha(BASE)})
