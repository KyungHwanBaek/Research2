"""Coarse learned correspondences -> native RGB subpixel refinement -> geometry.
No PatchMatch and no target-sensor observations.
"""
import argparse,time,numpy as np,cv2
from rgb_improve_20261204 import ROOT,OUT,CAM,C,NAMES,IMAGES,save
SOURCE=ROOT/'experiments/rgb_research_20261124/dense_matches'
def patch_ncc(a,b,p,q):
 result=[];offset=np.array([[x,y] for y in [-3,0,3] for x in [-3,0,3]],'float32')
 for s in range(0,len(p),8000):
  pp=p[s:s+8000,None]+offset;qq=q[s:s+8000,None]+offset;aa=cv2.remap(a,pp[:,:,0],pp[:,:,1],cv2.INTER_LINEAR).astype('float32');bb=cv2.remap(b,qq[:,:,0],qq[:,:,1],cv2.INTER_LINEAR).astype('float32');aa-=aa.mean(1,keepdims=True);bb-=bb.mean(1,keepdims=True);score=(aa*bb).sum(1)/np.maximum(np.linalg.norm(aa,axis=1)*np.linalg.norm(bb,axis=1),1e-6);result.append(score)
 return np.concatenate(result)
def matches():
 cv2.setNumThreads(3);folder=OUT/'lk_matches';folder.mkdir(exist_ok=True);photos={j:cv2.imread(str(IMAGES/n),0) for j,n in enumerate(NAMES)};size=192;yy,xx=np.indices((size,size));uv=np.stack(((xx+.5)*1440/size-.5,(yy+.5)*1080/size-.5),-1).astype('float32');grid=(np.stack((xx,yy),-1).astype('float32')+.5)*512/size-.5;rows=[]
 for path in sorted(SOURCE.glob('*.npz')):
  dest=folder/path.name
  if dest.exists():continue
  z=dict(np.load(path));a,b=int(z['a']),int(z['b']);record={'pair':path.stem};start=time.time()
  for direction,j,k,reverse in [('AB',a,b,'BA'),('BA',b,a,'AB')]:
   warp=z['warp_'+direction][0].astype('float32');flow=cv2.remap(warp,grid[:,:,0],grid[:,:,1],cv2.INTER_LINEAR);confidence=cv2.remap(z['overlap_'+direction][0,:,:,0].astype('float32'),grid[:,:,0],grid[:,:,1],cv2.INTER_LINEAR);other=(flow+1)*[720,540]-.5;reverseflow=cv2.remap(z['warp_'+reverse][0].astype('float32'),((flow[:,:,0]+1)*256-.5).astype('float32'),((flow[:,:,1]+1)*256-.5).astype('float32'),cv2.INTER_LINEAR,borderValue=9);cycle=np.linalg.norm((reverseflow+1)*[720,540]-.5-uv,axis=2);inside=(other[:,:,0]>12)&(other[:,:,0]<1428)&(other[:,:,1]>12)&(other[:,:,1]<1068)&(uv[:,:,0]>12)&(uv[:,:,0]<1428)&(uv[:,:,1]>12)&(uv[:,:,1]<1068);good=(confidence>.75)&(cycle<4.5)&inside;ids=np.flatnonzero(good);p=uv.reshape(-1,2)[ids].astype('float32');q=other.reshape(-1,2)[ids].astype('float32')
   if len(ids)<10:continue
   found,status,error=cv2.calcOpticalFlowPyrLK(photos[j],photos[k],p[:,None],q[:,None].copy(),flags=cv2.OPTFLOW_USE_INITIAL_FLOW,winSize=(15,15),maxLevel=1,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,20,.005));found=found[:,0];back,bs,be=cv2.calcOpticalFlowPyrLK(photos[k],photos[j],found[:,None],p[:,None].copy(),flags=cv2.OPTFLOW_USE_INITIAL_FLOW,winSize=(15,15),maxLevel=1,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,20,.005));fb=np.linalg.norm(back[:,0]-p,axis=1);delta=found-q;ncc_before=patch_ncc(photos[j],photos[k],p,q);ncc_after=patch_ncc(photos[j],photos[k],p,found);accepted=(status.ravel()>0)&(bs.ravel()>0)&(fb<.75)&(np.linalg.norm(delta,axis=1)<5)&(ncc_after>.8)&(ncc_after>=ncc_before+.005)
   shift=np.zeros((size*size,2),'float32');mask=np.zeros(size*size,'float32');shift[ids[accepted]]=delta[accepted]/[720,540];mask[ids[accepted]]=1;shift=shift.reshape(size,size,2);mask=mask.reshape(size,size);up_mask=cv2.resize(mask,(512,512),interpolation=cv2.INTER_LINEAR)>.99;up_shift=cv2.resize(shift,(512,512),interpolation=cv2.INTER_LINEAR);z['warp_'+direction]=np.where(up_mask[None,:,:,None],z['warp_'+direction]+up_shift[None],z['warp_'+direction]).astype('float32');record[direction]={'tested':len(ids),'accepted':int(accepted.sum()),'updated_pixels512':int(up_mask.sum()),'median_move_native_px':float(np.median(np.linalg.norm(delta[accepted],axis=1))) if accepted.any() else 0,'mean_ncc_gain':float(np.mean(ncc_after[accepted]-ncc_before[accepted])) if accepted.any() else 0}
  np.savez_compressed(dest,**z);record['seconds']=time.time()-start;rows.append(record);save(folder/(path.stem+'.json'),record);print('LK',path.stem,round(record['seconds'],1),[record.get(k,{}).get('accepted',0) for k in ['AB','BA']],flush=True)
 save(folder/'report.json',{'method':'Native1440x1080 Lucas-Kanade refinement seeded by RoMa; accept only improving NCC,FB<0.75px,move<5px; interpolate only fully accepted coarse cells. Original matches retained otherwise.','PatchMatch':False,'LiDAR':False,'rows':rows})
def triangulate():
 import rgb_research_triangulate as tr
 dest=OUT/'lk_triangulation';dest.mkdir(exist_ok=True)
 if not (dest/'dense_matches').exists():(dest/'dense_matches').symlink_to(OUT/'lk_matches',target_is_directory=True)
 tr.OUT=dest;tr.initialize=lambda:None;tr.camera_file=lambda *args:CAM;tr.generate('dense')
 target=OUT/'depths/lk_measured';target.mkdir(parents=True,exist_ok=True)
 for path in (dest/'ray_depth_dense/multi').glob('[0-9][0-9][0-9].npz'):
  if not (target/path.name).exists():(target/path.name).symlink_to(path.resolve())
 print('LK_GEOMETRY_READY',flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['matches','triangulate']);a=p.parse_args();globals()[a.stage]()
