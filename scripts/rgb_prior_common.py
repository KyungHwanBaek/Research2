"""Final public-prior experiment batch. Construction code never opens scene LiDAR."""
from pathlib import Path
import json,hashlib
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'experiments/rgb_prior_completion_20261124'
PREVIOUS=ROOT/'experiments/rgb_major_recovery_20261124'
CAM=PREVIOUS/'multitrack/isotropic/cameras.npz'
IMAGES=ROOT/'experiments/student_hall_refinement_20261027/sfm_full/images'
OUTPUT=ROOT/'outputs/rgb_prior_completion_20261124'
def save(p,r):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(r,ensure_ascii=False,indent=2))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
