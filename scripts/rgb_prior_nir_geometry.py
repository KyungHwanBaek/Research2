"""NIR-only and RGB+NIR multiview clouds with fixed RGB camera calibration."""
import sys,shutil
import numpy as np,cv2
from rgb_prior_common import *
def prepare(kind):
 folder=BASE/kind;folder.mkdir(exist_ok=True);d=folder/'ray_depth_dense/multi';d.mkdir(parents=True,exist_ok=True)
 nir_source=kind.replace('rgbnir','nir');
 for p in (BASE/nir_source/'ray_depth_nir/multi').glob('*.npz'):
  z=dict(np.load(p))
  if kind.startswith('rgbnir'):
   a=dict(np.load(PREVIOUS/'isotropic_geometry/ray_depth_factory/multi'/p.name));valid=a['depth']>0;z['depth']=np.where(valid,a['depth'],z['depth']);z['confidence']=np.where(valid,a['confidence'],z['confidence'])
  np.savez_compressed(d/p.name,**z)
 (folder/'dense_bundle').symlink_to(CAM.parent,target_is_directory=True) if not (folder/'dense_bundle').exists() else None
 (folder/'dense_graphcut').mkdir(exist_ok=True)
 target=folder/'dense_graphcut/scene.mvs'
 if not target.exists():target.symlink_to(PREVIOUS/'isotropic_geometry/dense_graphcut/scene.mvs')
 save(folder/'construction_policy.json',{'camera':str(CAM),'kind':kind,'policy':'NIR alone or keep all supported RGB depths and use NIR only at missing RGB depth pixels; additional temporal depth consistency follows','target_LiDAR_used':False})
def run(kind,support):
 import rgb_followup_variables as v
 folder=BASE/kind;name=f'{kind}_graph_s{support}';v.OUT=folder;v.PREV=folder;v.init=lambda:None;v.CASES={name:dict(support=int(support),voxel=.06,free=1,holes=10,refine=True,label=name)};(folder/'models').mkdir(exist_ok=True);(folder/'logs').mkdir(exist_ok=True);v.run(name);src=folder/'models'/name;dest=BASE/'models'/name;dest.mkdir(exist_ok=True);shutil.copyfile(src/'surface.ply',dest/'surface.ply');r=json.loads((src/'reconstruction.json').read_text());r.update(camera=str(CAM),source=kind,target_LiDAR_used=False);save(dest/'reconstruction.json',r)
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
