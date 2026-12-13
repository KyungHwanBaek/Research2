"""Recover excluded RGB stereo timestamps using learned2D-3D correspondences."""
from pathlib import Path
import sys,os,json,time
import numpy as np,cv2
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'experiments/rgb_major_recovery_20261124';SRC=ROOT/'experiments/student_hall_refinement_20261027/sfm_full';PREV=ROOT/'experiments/rgb_research_20261124';DEST=OUT/'pose_recovery'
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2))
def infer():
 DEST.mkdir(exist_ok=True);os.environ['TORCH_HOME']=str(PREV/'torch_cache');sys.path[:0]=[str(ROOT/'third_party/roma_v2/src'),str(ROOT/'experiments/student_hall_imageonly_20261106/deps')]
 import torch
 from romav2 import RoMaV2
 torch.set_num_threads(2);assert torch.backends.mps.is_available();m=RoMaV2(RoMaV2.Cfg(setting='fast',compile=False));m.bidirectional=True;c=np.load(PREV/'dense_bundle/cameras.npz');names=c['names'].tolist()
 for f in [18,19,46,47]:
  for side in ['left','right']:
   query=f'{side}/{f:06d}.png';refs=[16,17,20,21] if f<20 else [42,43,44,45]
   for r in refs:
    target=DEST/f'{side}_{f}_{r}.npz'
    if target.exists():continue
    name=f'left/{r:06d}.png';j=names.index(name);pred=m.match(SRC/'images'/name,SRC/'images'/query);warp=pred['warp_AB'][0].detach().float().cpu().numpy();over=pred['overlap_AB'][0,:,:,0].detach().float().cpu().numpy();back=pred['warp_BA'][0].detach().float().cpu().numpy();z=np.load(PREV/'ray_depth_dense/multi'/f'{j:03d}.npz');d=z['depth'];K=z['K'];P=z['pose'];yy,xx=np.indices(d.shape);ok=(d>1)&(xx%4==0)&(yy%4==0);y,x=np.where(ok);dd=d[y,x];world=np.c_[(x-K[0,2])/K[0,0]*dd,(y-K[1,2])/K[1,1]*dd,dd]@P[:3,:3].T+P[:3,3];uv=np.c_[(x+.5)*1440/384-.5,(y+.5)*1080/384-.5];grid=(uv+.5)/[1440,1080]*512-.5
    def remap(a,g):return cv2.remap(a,g[:,0].astype('float32').reshape(-1,1),g[:,1].astype('float32').reshape(-1,1),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=9).reshape(len(g),-1)
    flow=remap(warp,grid);conf=remap(over,grid).ravel();reverse=remap(back,(flow+1)*256-.5);cycle=np.linalg.norm((reverse+1)*256-(grid+.5),axis=1);good=(conf>.8)&(cycle<1);q=(flow+1)*[720,540]-.5;np.savez_compressed(target,world=world[good],uv=q[good],reference_uv=uv[good],reference_name=name,query=query);print('POSE_MATCH',query,r,int(good.sum()),flush=True);del pred;torch.mps.empty_cache()
def fit():
 c=np.load(PREV/'dense_bundle/cameras.npz');names=c['names'].tolist();Kl=c['K'][names.index('left/000000.png')];Kr=c['K'][names.index('right/000000.png')];El=np.linalg.inv(c['poses'][names.index('left/000000.png')]);Er=np.linalg.inv(c['poses'][names.index('right/000000.png')]);rel=Er@np.linalg.inv(El);rows=[];accepted=[]
 for f in [18,19,46,47]:
  data={};initial=None
  for side,K in [('left',Kl),('right',Kr)]:
   files=sorted(DEST.glob(f'{side}_{f}_*.npz'));zs=[dict(np.load(p)) for p in files];xyz=np.concatenate([z['world'] for z in zs]);uv=np.concatenate([z['uv'] for z in zs]);refuv=np.concatenate([z['reference_uv'] for z in zs]);rn=np.concatenate([np.full(len(z['uv']),str(z['reference_name'])) for z in zs]);keys=np.floor(uv/8).astype(int);_,idx=np.unique(keys[:,1]*1000+keys[:,0],return_index=True);xyz,uv,refuv,rn=xyz[idx],uv[idx],refuv[idx],rn[idx];train=(np.arange(len(xyz))%5)!=0;row={'frame':f,'side':side,'matches':len(xyz),'accepted':False};ok=False;ins=None
   if len(xyz)>=100:ok,r,t,ins=cv2.solvePnPRansac(xyz[train],uv[train],K,None,iterationsCount=10000,reprojectionError=3,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
   if ok and ins is not None:
    r,t=cv2.solvePnPRefineLM(xyz[train][ins.ravel()],uv[train][ins.ravel()],K,None,r,t);E=np.eye(4);E[:3,:3]=cv2.Rodrigues(r)[0];E[:3,3]=t.ravel();err=np.linalg.norm(cv2.projectPoints(xyz, r,t,K,None)[0][:,0]-uv,axis=1);good=err<3;data[side]=dict(xyz=xyz,uv=uv,refuv=refuv,rn=rn,good=good,train=train,K=K,E=E);row.update(inliers=int(good.sum()),inlier_ratio=float(good.mean()),heldout_median_px=float(np.median(err[~train])))
    if side=='left':initial=np.r_[r.ravel(),t.ravel()]
   rows.append(row)
  if initial is None or len(data)!=2:continue
  def residual(v):
   E=np.eye(4);E[:3,:3]=cv2.Rodrigues(v[:3])[0];E[:3,3]=v[3:];out=[]
   for side,z in data.items():
    EE=E if side=='left' else rel@E;ids=z['good']&z['train'];q=z['xyz'][ids]@EE[:3,:3].T+EE[:3,3];pred=q[:,:2]/np.maximum(q[:,2:],1e-6)*[z['K'][0,0],z['K'][1,1]]+z['K'][:2,2];out.extend((pred-z['uv'][ids]).ravel())
   return np.array(out)
  fit=least_squares(residual,initial,loss='soft_l1',f_scale=1,max_nfev=150);E=np.eye(4);E[:3,:3]=cv2.Rodrigues(fit.x[:3])[0];E[:3,3]=fit.x[3:];passes=[];items=[]
  for side,z in data.items():
   EE=E if side=='left' else rel@E;P=np.linalg.inv(EE);q=z['xyz']@EE[:3,:3].T+EE[:3,3];uv=q[:,:2]/np.maximum(q[:,2:],1e-6)*[z['K'][0,0],z['K'][1,1]]+z['K'][:2,2];er=np.linalg.norm(uv-z['uv'],axis=1);good=(er<3)&(q[:,2]>1);near=float(np.min(np.linalg.norm(c['poses'][:,:3,3]-P[:3,3],axis=1)));hold=float(np.median(er[~z['train']]));valid=int(good.sum())>=100 and good.mean()>.25 and hold<4 and near<15;passes.append(valid);row=next(r for r in rows if r['frame']==f and r['side']==side);row.update(joint_inliers=int(good.sum()),joint_heldout_median_px=hold,nearest_camera_m=near,accepted=bool(valid));items.append((f'{side}/{f:06d}.png',P,z['K'],z,good))
  if all(passes):accepted.extend(items)
  else:
   for r in rows:
    if r['frame']==f:r['accepted']=False
 save(DEST/'report.json',{'method':'RoMa dense RGB-to-existing-RGB-depth anchors, PnP RANSAC, stereo-constrained joint refinement, held-out pixel matches','caveat':'Held-out matches come from same scenes/learned matcher, not independent ground truth; pose and anchor uncertainty remain.','accepted_photos':len(accepted),'rows':rows,'LiDAR_used':False});print('RECOVERY',len(accepted),rows,flush=True)
 if not accepted:return
 n=c['names'].tolist()+[r[0] for r in accepted];ps=np.concatenate([c['poses'],np.array([r[1] for r in accepted])]);ks=np.concatenate([c['K'],np.array([r[2] for r in accepted])]);order=sorted(range(len(n)),key=lambda j:(int(Path(n[j]).stem),n[j]));np.savez(DEST/'cameras.npz',names=np.array(n)[order],poses=ps[order],K=ks[order],scale=1.)
 np.savez_compressed(DEST/'accepted_anchors.npz',**{f'a{i}_{key}':val for i,item in enumerate(accepted) for key,val in [('name',item[0]),('xyz',item[3]['xyz'][item[4]]),('uv',item[3]['uv'][item[4]]),('refuv',item[3]['refuv'][item[4]]),('rn',item[3]['rn'][item[4]])]})
if __name__=='__main__':globals()[sys.argv[1]]()
