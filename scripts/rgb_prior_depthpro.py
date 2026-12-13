"""Official Depth Pro 2 pretrained depth; known RGB focal, no target depth input."""
import os,sys,time,json
from pathlib import Path
import cv2,numpy as np
from rgb_prior_common import *
os.environ['TORCH_HOME']=str(BASE/'torch_cache')
sys.path.insert(0,str(ROOT/'third_party/depth_pro_2/src'))

def run(size='b',width=960,window=8,smoke=False):
 import torch
 from dataclasses import replace
 from depth_pro_2 import create_model_and_transforms
 from depth_pro_2.model import PRESETS
 torch.set_num_threads(3);cv2.setNumThreads(2);device='mps' if torch.backends.mps.is_available() else 'cpu'
 name=f'dp2_{size}_{width}_w{window}';folder=BASE/(name+('_smoke' if smoke else ''));folder.mkdir(exist_ok=True)
 config=replace(PRESETS['depthpro2-'+size],fov_checkpoint_uri=None)
 model,transform=create_model_and_transforms(config,device=device,precision=torch.float16 if device=='mps' else torch.float32)
 c=np.load(CAM);names=c['names'].tolist();height=width*3//4;indices=list(range(len(names)))
 if smoke:indices=[names.index('left/000024.png')+i for i in range(min(window,4))]
 # Alternating stereo sequence remains one physical path; all cameras have a shared isotropic focal.
 starts=list(range(0,max(0,len(indices)-window)+1,max(1,window//2)));starts=sorted(set(starts+[max(0,len(indices)-window)]));rows=[]
 for b,start in enumerate(starts):
  ids=indices[start:start+window];file=folder/f'batch_{b:03d}.npz'
  if file.exists() and not smoke:continue
  t=time.time();rgb=np.array([cv2.resize(cv2.imread(str(IMAGES/names[i]))[:,:,::-1],(width,height),interpolation=cv2.INTER_AREA) for i in ids]);tensor=torch.stack([transform(im) for im in rgb]);f=float(np.mean(c['K'][ids,0,0])*width/1440)
  with torch.inference_mode():pred=model.infer(tensor,f_px=f)
  d=pred['depth'].float().cpu().numpy();d=np.where(np.isfinite(d)&(d>0)&(d<1000),d,0).astype('float32');K=c['K'][ids].copy();K[:,0]*=width/1440;K[:,1]*=height/1080
  np.savez_compressed(file,ids=ids,depth=d,rgb=rgb,K=K,poses=c['poses'][ids]);row={'batch':b,'ids':ids,'seconds':time.time()-t,'positive':int((d>0).sum()),'median_depth':float(np.median(d[d>0]))};rows.append(row);print('DP2',name,row,flush=True)
  del pred,tensor;torch.mps.empty_cache() if device=='mps' else None
  if smoke:break
 save(folder/('smoke.json' if smoke else 'run.json'),{'name':name,'model':'Official Apple Depth Pro 2 '+size,'resolution':[width,height],'window':window,'all_input_views':len(indices),'batches':rows,'device':device,'camera':str(CAM),'known_focal_input':True,'target_LiDAR_used':False,'external_weights_sha256':sha(BASE/'torch_cache/hub/checkpoints'/Path(config.checkpoint_uri).name),'checkpoint_url':config.checkpoint_uri,'repository_commit':os.popen('git -C '+str(ROOT/'third_party/depth_pro_2')+' rev-parse HEAD').read().strip()})
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--size',default='b');p.add_argument('--width',type=int,default=960);p.add_argument('--window',type=int,default=8);p.add_argument('--smoke',action='store_true');a=p.parse_args();run(a.size,a.width,a.window,a.smoke)
