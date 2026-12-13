"""Paths and immutable design for the second, hypothesis-driven RGB experiment."""
from pathlib import Path
import hashlib, json, time

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/'experiments/student_hall_rgb_20261124'
OUT=ROOT/'experiments/rgb_research_20261124'
IMAGES=ROOT/'experiments/student_hall_refinement_20261027/sfm_full/images'
DELIVERY=ROOT/'outputs/rgb_research_20261124'
BASELINE=.1321332142413074

def initialize():
    for p in [OUT,OUT/'logs',OUT/'models',DELIVERY]:p.mkdir(parents=True,exist_ok=True)
    path=OUT/'preregistered_design.json'
    if not path.exists():
        path.write_text(json.dumps({
            'created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
            'inputs':'RGB photos, RGB camera calibration and known stereo baseline only. No NIR or scene LiDAR for construction.',
            'prior_exposure':'All original student-hall LiDAR scores were already inspected in round 1; these are exploratory diagnostics, not a fresh blind test.',
            'hypotheses':[
                {'id':'H1','question':'Can a shared stereo self-calibration in joint bundle adjustment remove metric drift without the collapse of free per-image stereo poses?',
                 'controls':['original independent RGB SfM','fixed rig, fixed K'],
                 'interventions':['shared stereo R/T refined, fixed K','shared stereo R/T and focal length refined'],
                 'RGB_selection':'Lowest median held-out-track leave-one-view-out reprojection error; reject implausible rig changes or degenerate baseline. Rescale by known physical stereo baseline.'},
                {'id':'H2','question':'Can long-baseline learned dense correspondence reduce depth uncertainty compared with 13 cm same-timestamp stereo?',
                 'implementation':'RoMa family dense RGB matches, epipolar/reprojection checks, multi-ray triangulation and uncertainty-aware multi-view fusion.',
                 'controls':['same-timestamp stereo triangulation','wide-baseline triangulation without multi-view support']},
                {'id':'H3','question':'Can an explicit ordered tread/riser model fit RGB-supported stair structure better than a generic noisy triangle surface?',
                 'implementation':'RGB-geometry scaffold plus multi-view projected edge evidence. Fit structural parameters, test held-out RGB edge alignment; preserve supported surfaces outside the stair region.',
                 'risk':'Repeating texture can create wrong step counts; inferred geometry is a prior, not a measured observation.'}],
            'separate_scene':{'sequence':'01-26-15-36-18','selection':'Chosen from RGB first/middle/last contact sheet, before new LiDAR reads; bright outdoor courtyard with steps and 16 stereo captures.',
                'limit':'Other sequences may have appeared in historical exploratory work. Independence here means no sensor depths from this sequence used in this round development or model selection.',
                'policy':'Freeze method parameters and model hashes before opening this sequence LiDAR. No tuning or replacement after its evaluation.'},
            'evaluation':'Original-scene factory-extrinsics ray first-hit consistency: clipped MAE with missing penalty 1m, coverage, within10/20cm. Includes pose and extrinsic uncertainty; not survey ground truth.',
            'failure_reporting':'Retain failed branches, RGB checks, commands and causes; do not select on new test LiDAR.'
        },ensure_ascii=False,indent=2))

def save(path,obj):Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2))
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for x in iter(lambda:f.read(1048576),b''):h.update(x)
    return h.hexdigest()
