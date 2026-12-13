"""RGB-derived depth completion; evaluator is the only LiDAR reader."""
from mentor_metric_common import ROOT,C,CAM,NAMES,CAL,RAW,save,sha
OUT=ROOT/'experiments/rgb_conditioned_completion_20261207'
PRIOR=ROOT/'experiments/rgb_improve_20261204'
NATIVE=ROOT/'experiments/mentor_metric_followup_20261207/depths/map_native_sim3'
IMAGES=ROOT/'experiments/student_hall_refinement_20261027/sfm_full/images'
def test_ids(ids):
    import numpy as np
    a=np.asarray(ids,dtype=np.uint64).copy()
    with np.errstate(over='ignore'):a=(a^(a>>30))*np.uint64(0xbf58476d1ce4e5b9);a=(a^(a>>27))*np.uint64(0x94d049bb133111eb)
    return ((a^(a>>31))%5)==0
def design():
    OUT.mkdir(parents=True,exist_ok=True)
    save(OUT/'protocol.json',{'date_KST':'2026-12-07','construction_input':'88 RGB photographs, RGB SfM poses/metric scale from calibrated stereo, RGB-derived sparse/dense depth, existing public MapAnything weights. No LiDAR.','source_camera_sha256':sha(CAM),'hypotheses':['Condition the pretrained MapAnything network with RGB metric depths at its INPUT, unlike previous output-only calibration.','Adapt depth response to RGB metric anchors, then propagate residuals with a Gaussian-process model and quantify uncertainty.','Remove contiguous blocks of RGB-derived geometry, predict from surrounding information and report accuracy/abstention instead of assuming every hole can be filled.'],'network_variants':['map_sparse: reliable SfM depths; global point-ID80/20 split, no dilation to invent extra inputs','map_dense: only directly triangulated measured=True RGB pixels, never learned prior depths as measurements'],'residual_variants':['response_global','response_gp','response_gp_confident'],'evaluation':'Freeze all batch geometries before evaluation-only raw LiDAR; report uncapped errors, coverage and legacy1m cap/missing score separately. Development scene, no independent generalization claim.','internal_validation':'SfM point-ID holdout is RGB-internal. Initial SfM cameras historically saw these tracks. Dense conditioning may also use related image measurements. No claim of ground-truth independence.','references':[{'url':'https://github.com/facebookresearch/map-anything','use':'Documented calibrated depth_z conditioning; public network, not our new architecture'},{'url':'https://arxiv.org/abs/2609.36168','use':'Inspiration for adaptive metric response; our robust fit and GP residual are an adaptation, not a faithful reproduction or its reported benchmark'}],'exclusions':['LiDAR supervision, geometry, scale/pose fitting','PatchMatch/DensifyPointCloud','New Word document','Replacing unknown geometry with an unverified stair template']})
if __name__=='__main__':design()
