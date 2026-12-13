"""RGB surface recovery experiments, separate from all existing results."""
from rgb_expansion_common import ROOT,PREV,C,NAMES,IMAGES,OLD_CAM,CAL,save,sha
OUT=ROOT/'experiments/rgb_surface_recovery_20261204'
SOURCE=PREV/'depths/rgb_measured_plus_map'
RAYS=ROOT/'experiments/rgb_major_recovery_20261124/isotropic_geometry/ray_depth_factory/multi'
def design():
 OUT.mkdir(parents=True,exist_ok=True)
 save(OUT/'design.json',{'date_KST':'2026-12-04','construction_input':'Only RGB geometry, RGB colors, pretrained RGB prior. No target LiDAR.','exclusions':['PatchMatch','DensifyPointCloud','Word creation','LiDAR-derived camera fitting, shape, scale or surface selection'],'hypotheses':['Propagate directly triangulated RGB geometry between timestamps before fusion; do not rely only on same-time sparse pixels. Require visibility/color checks and robust temporal depth consensus.','Constrain the finished surface to locally planar high-support RGB measured points, with smooth deformation and edge-normal checks. No stair template.','Separate confidence of directly triangulated pixels from neural prior during integration.'],'evaluation':'Freeze each batch, same155754 sensor returns and1m cap/missing penalty. Repeated development scene; not independent generalization.','previous_best_cm':36.75614110189453})
if __name__=='__main__':design()
