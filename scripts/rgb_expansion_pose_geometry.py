"""Re-triangulate the same RGB matches with alternative RGB-only cameras.
No LiDAR or PatchMatch. Reuse a neural prior, recondition it on new RGB rays.
"""
import argparse,sys,numpy as np
from rgb_expansion_common import ROOT,OUT,PREV,C,NAMES,save
def run(mode):
 import rgb_research_triangulate as tr
 folder=OUT/'pose_geometry'/mode;folder.mkdir(parents=True,exist_ok=True)
 cam=OUT/'cameras'/(mode+'_validated')/'cameras.npz';new=dict(np.load(cam))
 link=folder/'dense_matches'
 if not link.exists():link.symlink_to(ROOT/'experiments/rgb_research_20261124/dense_matches',target_is_directory=True)
 tr.OUT=folder;tr.initialize=lambda:None;tr.camera_file=lambda *args:cam
 if not (folder/'ray_depth_dense/report.json').exists():tr.generate('dense')
 source=folder/'depths/new12_local';source.mkdir(parents=True,exist_ok=True)
 for p in (PREV/'depths/new12_local').glob('[0-9][0-9][0-9].npz'):
  z=dict(np.load(p));j=int(p.stem);crop=z['K']@np.linalg.inv(C['K'][j]);z['K']=crop@new['K'][j];z['pose']=new['poses'][j];np.savez_compressed(source/p.name,**z)
 # Adapt the prior-guidance routine without changing the established version.
 import rgb_improve_guided_20261204 as guided
 code=(ROOT/'scripts/rgb_improve_guided_20261204.py').read_text()
 code=code.replace("ro=ROOT/'experiments/rgb_major_recovery_20261124/isotropic_geometry/ray_depth_factory/multi'","ro=OUT/'ray_depth_dense/multi'")
 ns={'__name__':'pose_guidance'};exec(compile(code,'pose_guidance','exec'),ns);ns['OUT']=folder;ns['C']=new;ns['run']()
 target=OUT/'depths'/('camera_'+mode)
 if not target.exists():target.symlink_to(folder/'depths/rgb_measured_plus_map',target_is_directory=True)
 save(folder/'construction.json',{'camera':str(cam),'method':'Long-track rig BA, re-triangulated existing RoMa RGB correspondences, neural prior reconditioned using new measured RGB geometry. Crop intrinsics recomputed from new cameras.','neural_prior_reinferred':False,'LiDAR_used':False,'PatchMatch_used':False})
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode');run(p.parse_args().mode)
