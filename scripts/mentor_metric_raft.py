"""Official RAFT-Stereo, calibrated meters; no target sensor access."""
import os,sys,time,argparse,numpy as np,cv2
from types import SimpleNamespace
from mentor_metric_common import ROOT,OUT,RAW,CAL,C,NAMES,FRAMES,save,sha
def run(checkpoint,limit=0,local_frames=False,width=960,height=720,output_name=None):
 os.environ['PYTORCH_ENABLE_MPS_FALLBACK']='1';import torch
 import torch.nn.functional as F
 sys.path.insert(0,str(ROOT/'third_party/raft_stereo'));from core.raft_stereo import RAFTStereo
 assert torch.backends.mps.is_available();torch.set_num_threads(3);cv2.setNumThreads(3)
 model=RAFTStereo(SimpleNamespace(hidden_dims=[128]*3,corr_levels=4,corr_radius=4,n_downsample=2,context_norm='batch',n_gru_layers=3,shared_backbone=False,mixed_precision=False,corr_implementation='reg',slow_fast_gru=False));weights=ROOT/'third_party/raft_stereo'/f'raftstereo-{checkpoint}.pth';state=torch.load(weights,map_location='cpu',weights_only=True);model.load_state_dict({k.removeprefix('module.'):v for k,v in state.items()},strict=True);model.eval().to('mps');folder=OUT/('raft_'+(output_name or checkpoint));folder.mkdir(exist_ok=True)
 r1,r2,p1,p2,*_=cv2.stereoRectify(CAL['mtx_left'],CAL['dist_left'],CAL['mtx_right'],CAL['dist_right'],(1440,1080),CAL['R'],CAL['T'].reshape(3,1)/1000,newImageSize=(width,height),alpha=0,flags=cv2.CALIB_ZERO_DISPARITY);maps=[cv2.initUndistortRectifyMap(CAL['mtx_'+s],CAL['dist_'+s],r,p[:3,:3],(width,height),cv2.CV_32FC1) for s,r,p in [('left',r1,p1),('right',r2,p2)]];rig=np.eye(4);rig[:3,:3]=CAL['R'];rig[:3,3]=CAL['T'].ravel()/1000;rows=[];done=0
 for j,n in enumerate(NAMES):
  if not n.startswith('left/'):continue
  frame=int(ROOT.__class__(n).stem);path=folder/f'{frame:03d}.npz'
  if path.exists():continue
  start=time.time();ims=[cv2.remap(cv2.imread(str(FRAMES[frame]/'rgb'/f'{s}_distorted.png')),*mp,cv2.INTER_LINEAR)[:,:,::-1].copy() for s,mp in zip(['left','right'],maps)];ts=[F.pad(torch.from_numpy(im).permute(2,0,1)[None].float().to('mps'),(0,(-width)%32,0,(-height)%32),mode='replicate') for im in ims];old=ROOT/'experiments/metric_calibration_20261204/raft_factory'/f'{frame:03d}.npz'
  with torch.inference_mode():
   dl=np.load(old)['disparity'].copy() if checkpoint=='middlebury' and width==960 and height==720 and RAW.name=='01-26-15-41-24' and old.exists() else -model(*ts,iters=20,test_mode=True)[1][0,0,:height,:width].cpu().numpy()
   dr=-model(ts[1].flip(-1),ts[0].flip(-1),iters=20,test_mode=True)[1][0,0,:height,:width].cpu().numpy()[:,::-1].copy()
  yy,xx=np.indices(dl.shape,dtype='float32');lr=np.abs(dl-cv2.remap(dr,xx-dl,yy,cv2.INTER_LINEAR,borderValue=-999));rr=np.abs(dr-cv2.remap(dl,xx+dr,yy,cv2.INTER_LINEAR,borderValue=-999));den=dl-(p1[0,2]-p2[0,2]);denr=dr-(p1[0,2]-p2[0,2]);d=abs(p2[0,3])/np.maximum(den,1e-6);dright=abs(p2[0,3])/np.maximum(denr,1e-6);valid=(den>.1)&(xx-dl>=0)&(xx-dl<width-1)&(d>1)&(d<45);validr=(denr>.1)&(xx+dr<width-1)&(dright>1)&(dright<45)
  for vi,mp in enumerate(maps):
   v=(mp[0]>=0)&(mp[0]<1439)&(mp[1]>=0)&(mp[1]<1079)
   if vi==0:valid&=v
   else:validr&=v
  window=max(3,2*round(4*width/960)+1);g=cv2.cvtColor(ims[0],cv2.COLOR_RGB2GRAY).astype('float32');other=cv2.cvtColor(ims[1],cv2.COLOR_RGB2GRAY).astype('float32');warp=cv2.remap(other,xx-dl,yy,cv2.INTER_LINEAR);a=cv2.boxFilter(g,-1,(window,window));b=cv2.boxFilter(warp,-1,(window,window));va=np.maximum(cv2.boxFilter(g*g,-1,(window,window))-a*a,0);vb=np.maximum(cv2.boxFilter(warp*warp,-1,(window,window))-b*b,0);ncc=(cv2.boxFilter(g*warp,-1,(window,window))-a*b)/np.maximum(np.sqrt(va*vb),1e-6)
  P=C['poses'][j].copy();P[:3,:3]=P[:3,:3]@r1.T;Pr=C['poses'][j]@np.linalg.inv(rig);Pr[:3,:3]=Pr[:3,:3]@r2.T
  np.savez_compressed(path,frame=frame,view=j,depth=np.where(valid,d,0).astype('float32'),depth_right=np.where(validr,dright,0).astype('float32'),disparity=dl,disparity_right=dr,lr_error=lr*(960/width),rl_error=rr*(960/width),photo_ncc=ncc.astype('float32'),texture_variance=va.astype('float32'),rgb=ims[0],rgb_right=ims[1],K=p1[:3,:3],K_right=p2[:3,:3],pose=P,pose_right=Pr,Rrect=r1,Rrect_right=r2);row={'frame':frame,'seconds':time.time()-start,'median_LR_px':float(np.median(lr[valid])) if valid.any() else None};rows.append(row);print('RAFT_METRIC',checkpoint,frame,round(time.time()-start,1),flush=True);torch.mps.empty_cache();done+=1
  if limit and done>=limit:break
 count=len(list(folder.glob('[0-9][0-9][0-9].npz')));expected=sum(n.startswith('left/') for n in NAMES);save(folder/'inference.json',{'checkpoint':checkpoint,'checkpoint_sha256':sha(weights),'sequence':RAW.name,'pairs':count,'expected_pairs':expected,'complete':count==expected,'pose_coordinate_frame':'Each capture has its own local stereo frame; no global trajectory' if local_frames else 'Global RGB SfM trajectory','strict_checkpoint_load':True,'resolution':[width,height],'LR_residual_units':'equivalent960px; native residual multiplied by960/width','photo_window_pixels':max(3,2*round(4*width/960)+1),'iterations':20,'baseline_m':float(np.linalg.norm(CAL['T'])/1000),'depth_equation':'z=abs(P2[0,3])/(disparity-(cx_left-cx_right))','right_camera':'derived from same calibrated stereo rig as rectification, not unrelated estimated right pose','LiDAR_used':False,'PatchMatch_used':False,'rows':rows})
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('checkpoint',choices=['middlebury','eth3d','sceneflow','middlebury1440']);p.add_argument('--limit',type=int,default=0);a=p.parse_args();run('middlebury',a.limit,width=1440,height=1080,output_name='middlebury1440') if a.checkpoint=='middlebury1440' else run(a.checkpoint,a.limit)
