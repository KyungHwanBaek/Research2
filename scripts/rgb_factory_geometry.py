"""Re-triangulate unchanged RGB correspondences after physical rig calibration."""
from pathlib import Path
import sys,json,subprocess,time,shutil
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'experiments/rgb_major_recovery_20261124';PREV=ROOT/'experiments/rgb_research_20261124';MODE=sys.argv[1] if len(sys.argv)>1 else 'factory';OUT=BASE/(MODE+'_geometry');CAM=BASE/'multitrack'/MODE;B=ROOT/'third_party/openmvs'
def run():
 OUT.mkdir(exist_ok=True);(OUT/'logs').mkdir(exist_ok=True)
 for name,target in [('dense_matches',PREV/'dense_matches'),('dense_bundle',CAM)]:
  if not (OUT/name).exists():(OUT/name).symlink_to(target,target_is_directory=True)
 import rgb_research_triangulate as tr
 tr.OUT=OUT;tr.camera_file=lambda *args:CAM/'cameras.npz'
 if not (OUT/'ray_depth_factory/report.json').exists():tr.generate('factory')
 if not (OUT/'ray_depth_dense').exists():(OUT/'ray_depth_dense').symlink_to(OUT/'ray_depth_factory',target_is_directory=True)
 scene=OUT/'dense_graphcut/scene.mvs';scene.parent.mkdir(exist_ok=True)
 if scene.is_symlink():scene.unlink()
 if not scene.exists():
  col=scene.parent/'colmap';col.mkdir(exist_ok=True)
  for n,target in [('sparse',CAM/'sparse'),('images',ROOT/'experiments/student_hall_refinement_20261027/sfm_full/images')]:
   if not (col/n).exists():(col/n).symlink_to(target,target_is_directory=True)
  with (OUT/'logs/import.log').open('w') as log:subprocess.run(list(map(str,[B/'InterfaceCOLMAP','-i',col,'-o',scene,'--image-folder',ROOT/'experiments/student_hall_refinement_20261027/sfm_full/images','--max-threads','2'])),stdout=log,stderr=subprocess.STDOUT,check=True)
 import rgb_followup_variables as v
 v.OUT=OUT;v.PREV=OUT;v.CASES={'support1':v.CASES['support1']};v.init=lambda:None;(OUT/'models').mkdir(exist_ok=True);v.run('support1');source=OUT/'models/support1';case=MODE+'_rgb_graphcut';dest=BASE/'models'/case;dest.mkdir(exist_ok=True);shutil.copyfile(source/'surface.ply',dest/'surface.ply');info=json.loads((source/'reconstruction.json').read_text());info.update(method=case,camera=str(CAM/'cameras.npz'),description=f'RGB calibration mode{MODE}; same RoMa image correspondences re-triangulated, support1 graphcut. No LiDAR.');(dest/'reconstruction.json').write_text(json.dumps(info,ensure_ascii=False,indent=2));print('FACTORY_GRAPH_DONE',case,info['triangles'],flush=True)
if __name__=='__main__':run()
