"""Recover geometry from aligned NIR observations using RGB-only camera poses."""
import sys,os,time,json
import cv2,numpy as np
from rgb_prior_common import *
def prepare():
 raw=ROOT/'data/extracted/01-26-15-41-24';frames=sorted(p for p in raw.iterdir() if (p/'rgb').is_dir());cal=np.load(raw/'calibration.npz');c=np.load(CAM);folder=BASE/'nir/images';manifest=[]
 for name in c['names']:
  side,filename=name.split('/');frame=int(Path(filename).stem);p=frames[frame]/'nir'/f'{side}_distorted.png';target=folder/name;target.parent.mkdir(parents=True,exist_ok=True)
  if not target.exists():
   im=cv2.imread(str(p));assert im is not None and im.shape[:2]==(1080,1440)
   im=cv2.undistort(im,cal['mtx_'+side],cal['dist_'+side]);cv2.imwrite(str(target),im)
  manifest.append({'name':str(name),'original':str(p),'sha256':sha(p)})
 save(BASE/'nir/input_manifest.json',{'inputs':manifest,'geometry':'Dataset pixel-aligned NIR shares RGB calibrated pixel grid; undistort with same factory K D, no RGB-NIR fitted warp. Fixed C26 RGB poses and K.','LiDAR_used':False})
 print('NIR_PREPARED',len(manifest),flush=True)
def infer():
 variant=os.environ.get('NIR_VARIANT','nir')
 os.environ['TORCH_HOME']=str(ROOT/'experiments/rgb_research_20261124/torch_cache')
 sys.path[:0]=[str(ROOT/'third_party/roma_v2/src'),str(ROOT/'experiments/student_hall_imageonly_20261106/deps')]
 import torch
 from romav2 import RoMaV2
 torch.set_num_threads(3);model=RoMaV2(RoMaV2.Cfg(setting='fast',compile=False));model.bidirectional=True
 c=np.load(CAM);names=c['names'].tolist();pairs=json.loads((ROOT/'experiments/rgb_research_20261124/dense_pairs.json').read_text())['pairs'];folder=BASE/variant/'dense_matches';folder.mkdir(parents=True,exist_ok=True)
 for a,b,kind in pairs:
  target=folder/f'{a:03d}_{b:03d}.npz'
  if target.exists():continue
  t=time.time();pred=model.match(BASE/variant/'images'/names[a],BASE/variant/'images'/names[b]);arrays={k:pred[k].detach().float().cpu().numpy().astype('float16') for k in ['warp_AB','warp_BA','overlap_AB','overlap_BA','precision_AB','precision_BA'] if k in pred and pred[k] is not None};np.savez_compressed(target,**arrays,a=a,b=b,kind=kind,names=np.array([names[a],names[b]]));del pred;torch.mps.empty_cache();print('NIR_MATCH',a,b,round(time.time()-t,2),flush=True)
 save(BASE/variant/'match_complete.json',{'pairs':len(pairs),'model':'Public RoMa v2 pretrained, no target RGB-NIR stereo checkpoint or LiDAR training','camera':str(CAM)})
def triangulate():
 variant=os.environ.get('NIR_VARIANT','nir')
 import rgb_research_triangulate as tr
 tr.OUT=BASE/variant;tr.IMAGES=BASE/variant/'images';tr.initialize=lambda:None;tr.camera_file=lambda *args:CAM;tr.generate('nir')
 # Keep RGB color separate from NIR geometry.
 c=np.load(CAM)
 for mode in ['multi','wide','stereo']:
  for p in (BASE/variant/'ray_depth_nir'/mode).glob('*.npz'):
   z=dict(np.load(p));z['rgb']=cv2.resize(cv2.imread(str(IMAGES/c['names'][int(p.stem)]))[:,:,::-1],(z['depth'].shape[1],z['depth'].shape[0]));np.savez_compressed(p,**z)
if __name__=='__main__':globals()[sys.argv[1]]()
