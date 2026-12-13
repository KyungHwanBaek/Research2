"""FoundationStereo on Metal using standard PyTorch operators, calibrated RGB.
Official full checkpoint loaded strictly. No fabricated disparity / no CUDA kernels.
"""
import os,sys,time,types,argparse
import numpy as np,cv2
from rgb_expansion_common import ROOT,OUT,RAW,CAL,C,NAMES,save,sha
def model_load(device):
 os.environ['PYTORCH_ENABLE_MPS_FALLBACK']='1';os.environ['XFORMERS_DISABLED']='1';sys.path[:0]=[str(OUT/'deps'),str(ROOT/'third_party/foundation_stereo')]
 import torch,timm
 from omegaconf import OmegaConf
 torch.set_num_threads(3)
 utility=types.ModuleType('Utils')
 def resize(H,W,divider=16,max_H=1232,max_W=1232):
  rd=lambda x:int(np.ceil(x/divider)*divider);hr,wr=rd(H),rd(W)
  if hr>max_H or wr>max_W:
   if hr>wr:wr=rd(wr*max_H/hr);hr=max_H
   else:hr=rd(hr*max_W/wr);wr=max_W
  return int(hr),int(wr)
 def freeze(model):
  model.eval()
  for p in model.parameters():p.requires_grad=False
  return model
 utility.get_resize_keep_aspect_ratio=resize;utility.freeze_model=freeze;sys.modules['Utils']=utility
 original=timm.create_model
 def create(*args,**kw):kw['pretrained']=False;return original(*args,**kw)
 timm.create_model=create
 from core.foundation_stereo import FoundationStereo
 weights=OUT/'foundation_weights/model_best_bp2.pth';cfg=OmegaConf.load(OUT/'foundation_weights/cfg.yaml');cfg.mixed_precision=False;cfg.low_memory=True;model=FoundationStereo(cfg);checkpoint=torch.load(weights,map_location='cpu',weights_only=False);state=checkpoint['model'] if 'model' in checkpoint else checkpoint;model.load_state_dict(state,strict=True);model=model.eval().to(device);save(OUT/'foundation_weights/runtime.json',{'checkpoint_sha256':sha(weights),'device':device,'torch':torch.__version__,'strict_checkpoint_load':True,'mixed_precision':False,'CUDA_used':False,'runtime_compatibility':'Only replace unused Utils visualisation imports by exact resize/freeze helpers; timm initialisation skips redundant pretrained download because complete checkpoint fills weights. No changes to network forward.'});return model,torch
def run(limit=0,width=640,device='mps',frames_selected=None):
 model,torch=model_load(device);folder=OUT/('foundation_raw_'+str(width));folder.mkdir(exist_ok=True);h=width*3//4;r1,r2,p1,p2,*_=cv2.stereoRectify(CAL['mtx_left'],CAL['dist_left'],CAL['mtx_right'],CAL['dist_right'],(1440,1080),CAL['R'],CAL['T'].reshape(3,1)/1000,newImageSize=(width,h),alpha=0,flags=cv2.CALIB_ZERO_DISPARITY);maps=[cv2.initUndistortRectifyMap(CAL['mtx_'+s],CAL['dist_'+s],r,p[:3,:3],(width,h),cv2.CV_32FC1) for s,r,p in [('left',r1,p1),('right',r2,p2)]];frames=sorted(p for p in RAW.iterdir() if (p/'rgb/left_distorted.png').exists());count=0
 for j,n in enumerate(NAMES):
  if not n.startswith('left/'):continue
  frame=int(ROOT.__class__(n).stem);dest=folder/f'{frame:03d}.npz'
  if frames_selected is not None and frame not in frames_selected:continue
  if dest.exists() and 'depth_right' in np.load(dest):continue
  start=time.time();images=[cv2.remap(cv2.imread(str(frames[frame]/'rgb'/f'{side}_distorted.png')),*mp,cv2.INTER_LINEAR)[:,:,::-1].copy() for side,mp in zip(['left','right'],maps)];tensors=[torch.from_numpy(im).permute(2,0,1)[None].float().to(device) for im in images];pad=(-h)%32;tensors=[torch.nn.functional.pad(t,(0,0,0,pad),mode='replicate') for t in tensors]
  with torch.inference_mode():
   dl=model(*tensors,iters=20,test_mode=True,low_memory=True)[0,0,:h,:width].float().cpu().numpy();dr=model(tensors[1].flip(-1),tensors[0].flip(-1),iters=20,test_mode=True,low_memory=True)[0,0,:h,:width].float().cpu().numpy()[:,::-1].copy()
  yy,xx=np.indices(dl.shape,dtype='float32');other=cv2.remap(dr,(xx-dl).astype('float32'),yy,cv2.INTER_LINEAR,borderValue=-999);depth=abs(p2[0,3])/np.maximum(dl,1e-5);valid=(dl>.1)&(xx-dl>=0)&(np.abs(dl-other)<1.5)&(depth>1)&(depth<45)&np.isfinite(depth);P=C['poses'][j].copy();P[:3,:3]=P[:3,:3]@r1.T
  other_right=cv2.remap(dl,(xx+dr).astype('float32'),yy,cv2.INTER_LINEAR,borderValue=-999);depth_right=abs(p2[0,3])/np.maximum(dr,1e-5);vr=(dr>.1)&(xx+dr<width-1)&(np.abs(dr-other_right)<1.5)&(depth_right>1)&(depth_right<45)&np.isfinite(depth_right);Pr=C['poses'][j+1].copy();Pr[:3,:3]=Pr[:3,:3]@r2.T
  np.savez_compressed(dest,depth=np.where(valid,depth,0).astype('float32'),disparity=dl,rgb=images[0],K=p1[:3,:3],pose=P,Rrect=r1,depth_right=np.where(vr,depth_right,0).astype('float32'),rgb_right=images[1],K_right=p2[:3,:3],pose_right=Pr,Rrect_right=r2,frame=frame,view=j);count+=1;print('FOUNDATION',frame,round(time.time()-start,1),'valid',float(valid.mean()),flush=True)
  if device=='mps':torch.mps.empty_cache()
  if limit and count>=limit:break
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--limit',type=int,default=0);p.add_argument('--width',type=int,default=640);p.add_argument('--device',default='mps');p.add_argument('--frames',type=int,nargs='+');a=p.parse_args();run(a.limit,a.width,a.device,a.frames)
