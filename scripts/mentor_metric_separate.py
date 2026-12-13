"""Frozen small adjacent-sequence depth check, not a global3D scene test."""
import argparse,json,numpy as np
from mentor_metric_common import ROOT,OUT,save,sha
SEQUENCE='01-26-15-36-18';CHOSEN=[0,3,6,9,12,15]
def infer():
 import mentor_metric_raft as m
 m.RAW=ROOT/'data/extracted'/SEQUENCE;m.CAL=dict(np.load(m.RAW/'calibration.npz'));m.FRAMES=sorted(p for p in m.RAW.iterdir() if (p/'rgb/left_distorted.png').exists());m.NAMES=[f'{s}/{f:06d}.png' for f in CHOSEN for s in ['left','right']];m.C={'poses':np.repeat(np.eye(4)[None],len(m.NAMES),axis=0)};m.OUT=OUT/'separate_sequence'/SEQUENCE;m.OUT.mkdir(parents=True,exist_ok=True);save(m.OUT/'protocol.json',{'sequence':SEQUENCE,'frames':CHOSEN,'selection':'Uniform endpoints/interior chosen before sensor evaluation, no fitting to this sequence','scope':'Per-capture metric stereo depth only. Same collection and adjacent area; not an independently verified global3D reconstruction.','global_trajectory_provided':False,'LiDAR_used_in_inference':False})
 for checkpoint in ['middlebury','eth3d','sceneflow']:m.run(checkpoint,local_frames=True)
def evaluate():
 import h5py
 from mentor_metric_eval import stats
 folder=OUT/'separate_sequence'/SEQUENCE;raw=ROOT/'data/extracted'/SEQUENCE;frames=sorted(p for p in raw.iterdir() if (p/'rgb/left_distorted.png').exists());cal=np.load(raw/'calibration.npz');records=[]
 for name in ['middlebury','eth3d','sceneflow']:
  p=folder/('raft_'+name);assert json.loads((p/'inference.json').read_text())['complete'];files=sorted(p.glob('[0-9][0-9][0-9].npz'));assert len(files)==6;records.append({'checkpoint':name,'files':{str(x):sha(x) for x in files}})
 save(folder/'frozen.json',{'records':records,'LiDAR_fitting':False});E=np.load(raw/'cam2lidar.npy').copy();E[:3,3]/=1000;E[3]=[0,0,0,1];L=np.linalg.inv(E);reference=[]
 with h5py.File(raw/'storage.hdf5','r') as h:
  for frame in CHOSEN:
   pts=h['frame'][frames[frame].name]['lidar/points'][:].reshape(-1,3);r=np.linalg.norm(pts,axis=1);q=pts@L[:3,:3].T+L[:3,3];K=cal['mtx_left'];uv=q[:,:2]/np.maximum(q[:,2:],1e-8)*[K[0,0],K[1,1]]+K[:2,2];valid=np.isfinite(pts).all(1)&(r>=3)&(r<=35)&(q[:,2]>1)&(uv[:,0]>=0)&(uv[:,0]<1440)&(uv[:,1]>=0)&(uv[:,1]<1080);q,r,uv=q[valid],r[valid],uv[valid];pix=np.floor(uv).astype(int);order=np.argsort(q[:,2]);_,ii=np.unique(pix[order,1]*1440+pix[order,0],return_index=True);ii=order[ii];q,r=q[ii],r[ii];z=np.load(folder/'raft_middlebury'/f'{frame:03d}.npz');v=q@z['Rrect'].T;k=z['K'];uv=v[:,:2]/np.maximum(v[:,2:],1e-8)*[k[0,0],k[1,1]]+k[:2,2];inside=(v[:,2]>1)&(uv[:,0]>=0)&(uv[:,0]<959)&(uv[:,1]>=0)&(uv[:,1]<719);reference.append((frame,v[inside,2],np.rint(uv[inside]).astype(int),r[inside]))
 result={}
 for name in ['middlebury','eth3d','sceneflow']:
  for quality in ['standard','strict']:
   ps=[];ts=[];rs=[]
   for frame,gt,uv,r in reference:
    z=np.load(folder/('raft_'+name)/f'{frame:03d}.npz');x,y=uv[:,0],uv[:,1];depth=z['depth'][y,x];keep=(depth>0)&(z['lr_error'][y,x]<(1.5 if quality=='standard' else .5))
    if quality=='strict':keep&=(z['photo_ncc'][y,x]>.6)&(z['texture_variance'][y,x]>9)
    ps.append(np.where(keep,depth,np.nan));ts.append(gt);rs.append(r)
   p,t,r=map(np.concatenate,[ps,ts,rs]);result[name+'_'+quality]={'all':stats(p,t,r),'near3to10m':stats(p[r<10],t[r<10],r[r<10]),'far10to35m':stats(p[r>=10],t[r>=10],r[r>=10])}
 save(folder/'results.json',{'scope':'Additional adjacent-sequence per-frame depth only, no global mesh or trajectory evaluation. Same collection, not unseen sensor/domain.','frames':CHOSEN,'results':result});print('SEPARATE_EVALUATED',result,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['infer','evaluate']);a=p.parse_args();infer() if a.stage=='infer' else evaluate()
