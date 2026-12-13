"""Partial virtual rectification for temporal stereo with forward camera motion.

Ordinary full-frame stereoRectify makes invalid focal values on these pairs.
Keep its rotations, construct a finite common virtual image of each visible
hemisphere, and triangulate the resulting subpixel disparities explicitly.
"""
from pathlib import Path
import json,time,warnings
import cv2,numpy as np
from rgb_temporal_sgm import OUT,CAM,IM,save

def virtual_intrinsics(R1,R2,K1,K2,size):
 x,y=np.meshgrid(np.linspace(3,size[0]-4,64),np.linspace(3,size[1]-4,48));pixel=np.c_[x.ravel(),y.ravel(),np.ones(x.size)];bounds=[]
 for R,K in [(R1,K1),(R2,K2)]:
  d=pixel@np.linalg.inv(K).T@R.T;d=d[d[:,2]>.12]
  if len(d)<100:return None
  uv=d[:,:2]/d[:,2:];bounds.append(np.percentile(uv,[5,95],axis=0))
 low=np.maximum(bounds[0][0],bounds[1][0]);high=np.minimum(bounds[0][1],bounds[1][1]);span=high-low
 if np.any(span<.05):return None
 low-=span*.1;high+=span*.1;span=high-low;f=float(min((size[0]-20)/span[0],(size[1]-20)/span[1]))
 if not 10<f<5000:return None
 center=(low+high)/2;return np.array([[f,0,size[0]/2-f*center[0]],[0,f,size[1]/2-f*center[1]],[0,0,1.]])

def run():
 OUT.mkdir(exist_ok=True);cv2.setNumThreads(2);c=np.load(CAM);names=c['names'].tolist();size=(960,720);K=c['K'].copy();K[:,0]*=2/3;K[:,1]*=2/3;clahe=cv2.createCLAHE(1.5,(8,8));photos={j:clahe.apply(cv2.resize(cv2.imread(str(IM/n),0),size,interpolation=cv2.INTER_AREA)) for j,n in enumerate(names)};pairs=[];maps={};rows=[]
 for eye in ['left','right']:
  ids=[j for j,n in enumerate(names) if n.startswith(eye+'/')];pairs.extend(zip(ids[:-1],ids[1:]))
 save(OUT/'virtual_design.json',{'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'inputs':'All88RGB considered. Adjacent same-eye temporal pairs,86candidates;RGB denseBA camera poses and calibration-derived metric scale.','rectification':'stereoRectify rotations only;rotate vertical baseline tohorizontal. Two180deg baseline-axis orientations cover both image hemispheres. Common finite normalized-ray5..95percentile bounds plus10percent margin.','SGM':'960px,CLAHE1.5,block5,256or512disparities,LR1.5px. Disparity padding prevents artificial left-image exclusion by maximumdisparity.','triangulation':'Explicit Z=-fx*Tx/disparity;invertrectification intoRGB world. Positive1..60m depth inboth cameras,min1deg ray angle.','fusion':'Per-view384pixel zbuffer,median acrosspairs,support1and2 graphcut6cm. NoLiDAR input.'})
 for pairid,(j,k) in enumerate(pairs):
  PA,PB=c['poses'][j],c['poses'][k];E=np.linalg.inv(PB)@PA;T=E[:3,3].copy().reshape(3,1);baseline=float(np.linalg.norm(T));rotation=np.degrees(np.arccos(np.clip((np.trace(E[:3,:3])-1)/2,-1,1)))
  if not .3<baseline<15 or rotation>=30:rows.append({'a':j,'b':k,'status':'pose_gate'});continue
  R1,R2,_,_,_,_,_=cv2.stereoRectify(K[j].copy(),np.zeros(5),K[k].copy(),np.zeros(5),size,E[:3,:3].copy(),T,flags=cv2.CALIB_ZERO_DISPARITY,alpha=-1);rectT=R2@T
  if abs(rectT[1,0])>abs(rectT[0,0]):S=np.array([[0,1,0],[-1,0,0],[0,0,1.]]);R1=S@R1;R2=S@R2
  for hemisphere,flip in enumerate([np.eye(3),np.diag([1.,-1,-1])]):
   RA,RB=flip@R1,flip@R2;virtual=virtual_intrinsics(RA,RB,K[j],K[k],size);row={'a':j,'b':k,'hemisphere':hemisphere,'baseline_m':baseline}
   if virtual is None:row['status']='no_finite_common_virtual_view';rows.append(row);continue
   m1=cv2.initUndistortRectifyMap(K[j],np.zeros(5),RA,virtual,size,cv2.CV_32FC1);m2=cv2.initUndistortRectifyMap(K[k],np.zeros(5),RB,virtual,size,cv2.CV_32FC1);valid1=(m1[0]>=3)&(m1[0]<size[0]-3)&(m1[1]>=3)&(m1[1]<size[1]-3);valid2=(m2[0]>=3)&(m2[0]<size[0]-3)&(m2[1]>=3)&(m2[1]<size[1]-3)
   if min(valid1.mean(),valid2.mean())<.05:row['status']='virtual_FoV_gate';rows.append(row);continue
   A=cv2.remap(photos[j],*m1,cv2.INTER_LINEAR);B=cv2.remap(photos[k],*m2,cv2.INTER_LINEAR);tx=float((RB@T)[0,0]);f=virtual[0,0];nd=512 if f>300 else 256;minimum=0 if tx<0 else -nd+1;kwargs=dict(numDisparities=nd,blockSize=5,P1=200,P2=800,disp12MaxDiff=1,preFilterCap=31,uniquenessRatio=8,speckleWindowSize=80,speckleRange=2,mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY);padding=((0,0),(nd,nd));paddedA=np.pad(A,padding);paddedB=np.pad(B,padding);left=cv2.StereoSGBM_create(minDisparity=minimum,**kwargs).compute(paddedA,paddedB).astype('float32')[:,nd:-nd]/16;right=cv2.StereoSGBM_create(minDisparity=-minimum-nd+1,**kwargs).compute(paddedB,paddedA).astype('float32')[:,nd:-nd]/16;yy,xx=np.indices(left.shape);u=(xx-left).astype('float32');v=yy.astype('float32');reverse=cv2.remap(right,u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT,borderValue=9999);vm=cv2.remap(valid2.astype('uint8'),u,v,cv2.INTER_NEAREST).astype(bool);good=valid1&vm&(left>minimum-.5)&(left<minimum+nd-.5)&(np.abs(left+reverse)<=1.5)&(np.abs(left)>.25)&(yy%2==0)&(xx%2==0)
   z=-f*tx/np.where(np.abs(left)>.001,left,np.nan);rect=np.stack(((xx-virtual[0,2])/f*z,(yy-virtual[1,2])/f*z,z),-1);original=rect@RA;world=original@PA[:3,:3].T+PA[:3,3];other=(world-PB[:3,3])@PB[:3,:3];a=world-PA[:3,3];b=world-PB[:3,3];cos=np.sum(a*b,2)/np.maximum(np.linalg.norm(a,axis=2)*np.linalg.norm(b,axis=2),1e-9);good&=np.isfinite(world).all(2)&(z>0)&(original[:,:,2]>1)&(original[:,:,2]<60)&(other[:,:,2]>1)&(other[:,:,2]<60)&(cos<np.cos(np.deg2rad(1)));points=world[good];row.update(status='processed',points=len(points),virtual_focal=float(f),image_valid_fraction=float(valid1.mean()))
   if len(points):
    for view in [j,k]:
     P=c['poses'][view];q=(points-P[:3,3])@P[:3,:3];kk=c['K'][view].copy();kk[0]*=384/1440;kk[1]*=384/1080;uv=q[:,:2]/q[:,2:]*[kk[0,0],kk[1,1]]+kk[:2,2];x=np.floor(uv[:,0]).astype(int);y=np.floor(uv[:,1]).astype(int);valid=(x>=0)&(x<384)&(y>=0)&(y<384);depth=np.full(384*384,np.inf,dtype='float32');np.minimum.at(depth,y[valid]*384+x[valid],q[valid,2]);depth[~np.isfinite(depth)]=0;maps.setdefault(view,[]).append(depth.reshape(384,384))
   rows.append(row);save(OUT/'virtual_pairs.json',rows);print('VIRTUAL_SGM',pairid,j,k,hemisphere,len(points),flush=True)
 dest=OUT/'ray_depth_dense/multi';dest.mkdir(parents=True,exist_ok=True);views=[]
 for j,depths in maps.items():
  ds=np.stack(depths);ds[ds<=0]=np.nan
  with warnings.catch_warnings():warnings.simplefilter('ignore',RuntimeWarning);depth=np.nanmedian(ds,axis=0)
  count=np.isfinite(ds).sum(0);depth=np.nan_to_num(depth,nan=0).astype('float32');kk=c['K'][j].copy();kk[0]*=384/1440;kk[1]*=384/1080;rgb=cv2.cvtColor(cv2.resize(cv2.imread(str(IM/names[j])),(384,384)),cv2.COLOR_BGR2RGB);np.savez_compressed(dest/f'{j:03d}.npz',depth=depth,confidence=count,rgb=rgb,K=kk,pose=c['poses'][j]);views.append({'view':j,'pixels':int((depth>1).sum()),'pair_hemispheres':len(depths)})
 save(OUT/'depth_complete.json',{'method':'virtual temporal SGM','candidate_pairs':len(pairs),'processed_hemispheres':sum(r['status']=='processed' for r in rows),'views_with_depth':len(views),'views':views,'LiDAR_used':False});assert len(views)>=4,'No usable virtual SGM depths'
if __name__=='__main__':run()
