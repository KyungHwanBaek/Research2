"""Official RoMa v2 precise800/1280 RGB matches, float32 storage.
Original match files preserved; no PatchMatch or sensor input.
"""
import os,sys,time,argparse,numpy as np,cv2
from rgb_surface_common import ROOT,OUT,IMAGES,C,save
OLD=ROOT/'experiments/rgb_research_20261124/dense_matches'
def epipolar(z):
 j,k=int(z['a']),int(z['b']);R=C['poses'][k,:3,:3].T@C['poses'][j,:3,:3];t=C['poses'][k,:3,:3].T@(C['poses'][j,:3,3]-C['poses'][k,:3,3]);T=np.array([[0,-t[2],t[1]],[t[2],0,-t[0]],[-t[1],t[0],0]]);F=np.linalg.inv(C['K'][k]).T@T@R@np.linalg.inv(C['K'][j]);flow=z['warp_AB'][0];h,w=flow.shape[:2];yy,xx=np.indices((h,w));p=np.stack(((xx+.5)*1440/w-.5,(yy+.5)*1080/h-.5,np.ones((h,w))),-1);q=np.concatenate([(flow+1)*[720,540]-.5,np.ones((h,w,1))],-1);l=p@F.T;ll=q@F;v=(l*q).sum(-1);e=np.abs(v)/np.sqrt(np.maximum((l[...,:2]**2).sum(-1)+(ll[...,:2]**2).sum(-1),1e-12));good=z['overlap_AB'][0,:,:,0]>.75;return float(np.median(e[good]))
def run(pilot=False,hall=False):
 os.environ['PYTORCH_ENABLE_MPS_FALLBACK']='1';os.environ['TORCH_HOME']=str(ROOT/'experiments/rgb_research_20261124/torch_cache');sys.path[:0]=[str(ROOT/'third_party/roma_v2/src'),str(ROOT/'experiments/student_hall_imageonly_20261106/deps')]
 import torch
 from romav2 import RoMaV2
 torch.set_num_threads(3);torch.set_float32_matmul_precision('highest');model=RoMaV2(RoMaV2.Cfg(setting='precise',compile=False));folder=OUT/'precise_matches';folder.mkdir(parents=True,exist_ok=True);paths=sorted(OLD.glob('*.npz'));rows=[]
 if pilot:paths=[OLD/'048_052.npz',OLD/'064_068.npz']
 for path in paths:
  original=dict(np.load(path));dest=folder/path.name
  if str(original['kind'])=='stereo' or (hall and min(int(ROOT.__class__(n).stem) for n in original['names'])<20):
   if not dest.exists():dest.symlink_to(path.resolve())
   continue
  if dest.exists():
   if (folder/(path.stem+'.json')).exists():rows.append(__import__('json').loads((folder/(path.stem+'.json')).read_text()))
   continue
  names=original['names'].tolist();t=time.time();pred=model.match(IMAGES/names[0],IMAGES/names[1]);arrays={k:original[k] for k in ['a','b','kind','names']}
  for name in ['warp_AB','warp_BA','overlap_AB','overlap_BA']:
   v=pred[name].detach().float().permute(0,3,1,2);v=torch.nn.functional.interpolate(v,(512,512),mode='bilinear',align_corners=False).permute(0,2,3,1);arrays[name]=v.cpu().numpy().astype('float32')
  np.savez_compressed(dest,**arrays);row={'pair':path.stem,'seconds':time.time()-t,'old_fixed_camera_epipolar_median_px':epipolar(original),'precise_fixed_camera_epipolar_median_px':epipolar(arrays)};rows.append(row);save(folder/(path.stem+'.json'),row);print('PRECISE',row,flush=True);del pred;torch.mps.empty_cache()
 save(folder/('pilot_report.json' if pilot else 'report.json'),{'method':'Official RoMa v2 precise800 coarse,1280 refinement, bidirectional. Absolute correspondence vector field downsampled to512 for geometry grid, storedfloat32 instead of oldfloat16.','LiDAR_used':False,'PatchMatch_used':False,'stereo_matches':'Original44 same-time pairs retained as controls','refined_scope':'student-hall temporal pairs frames>=20; approach-route matches retained' if hall else 'all temporal pairs','refined_pairs':len(rows),'total_pair_files':len(list(folder.glob('*.npz'))),'rows':rows})
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--pilot',action='store_true');p.add_argument('--hall',action='store_true');a=p.parse_args();run(a.pilot,a.hall)
