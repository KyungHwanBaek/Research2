"""Subpixel temporal stereo with longer RGB baselines than the13cm rig.

Camera estimation, metric scale, rectification, consistency and mesh generation
all use RGB only. Sensor evaluation is a separate frozen-geometry program.
"""
from pathlib import Path
import json,time,sys,subprocess,shutil
import numpy as np,cv2,open3d as o
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'experiments/rgb_major_recovery_20261124';PREV=ROOT/'experiments/rgb_research_20261124';OUT=BASE/'temporal_sgm';IM=ROOT/'experiments/student_hall_refinement_20261027/sfm_full/images';CAM=PREV/'dense_bundle/cameras.npz'
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2))
def depth():
 OUT.mkdir(exist_ok=True);cv2.setNumThreads(2);c=np.load(CAM);names=c['names'].tolist();size=(960,720);maps={};rows=[];gray={};clahe=cv2.createCLAHE(1.5,(8,8));K=c['K'].copy();K[:,0]*=size[0]/1440;K[:,1]*=size[1]/1080
 for j,n in enumerate(names):gray[j]=clahe.apply(cv2.resize(cv2.imread(str(IM/n),0),size,interpolation=cv2.INTER_AREA))
 pairs=[]
 for eye in ['left','right']:
  ids=[j for j,n in enumerate(names) if n.startswith(eye+'/')]
  for a,j in enumerate(ids):
   for delta in [1,2]:
    if a+delta<len(ids):pairs.append((j,ids[a+delta]))
 save(OUT/'design.json',{'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'hypothesis':'Learned correspondences at512px may limit depth precision. Temporal SGBM at960px provides subpixel disparity and longer baselines, potentially restoring texture-poor floors differently from PatchMatch.','candidates':len(pairs),'images_considered':88,'relative_poses':'RGB denseBA;knownRGB stereo baseline only. Temporal same-eye neighbors1and2;both eyes considered.','gates':'Baseline0.3..15m,relative rotation<30deg;valid rectification map,LR disparity1.5px,positive1..60m depth inboth cameras,>=1deg triangulation angle.','SGM':'CLAHE gray,block5,256or512disparities,uniqueness8,speckle80;originalK zero distortion after known undistortion.','fusion':'Per-view384 depth zbuffer and median acrosspairs;support1and2 graphcut6cm,RGB refinement.','LiDAR_used':False})
 for pairid,(j,k) in enumerate(pairs):
  PA,PB=c['poses'][j],c['poses'][k];E=np.linalg.inv(PB)@PA;baseline=np.linalg.norm(E[:3,3]);angle=np.degrees(np.arccos(np.clip((np.trace(E[:3,:3])-1)/2,-1,1)));row={'a':j,'b':k,'baseline_m':float(baseline),'rotation_deg':float(angle)}
  if not .3<baseline<15 or angle>=30:row['status']='pose_gate';rows.append(row);continue
  try:R1,R2,P1,P2,Q,_,_=cv2.stereoRectify(K[j],np.zeros(5),K[k],np.zeros(5),size,E[:3,:3],E[:3,3],flags=cv2.CALIB_ZERO_DISPARITY,alpha=1)
  except cv2.error:row['status']='rectification_error';rows.append(row);continue
  if not np.isfinite(P1).all() or not 100<P1[0,0]<5000:row['status']='rectification_focal_gate';rows.append(row);continue
  m1=cv2.initUndistortRectifyMap(K[j],np.zeros(5),R1,P1[:3,:3],size,cv2.CV_32FC1);m2=cv2.initUndistortRectifyMap(K[k],np.zeros(5),R2,P2[:3,:3],size,cv2.CV_32FC1);valid1=(m1[0]>=3)&(m1[0]<size[0]-3)&(m1[1]>=3)&(m1[1]<size[1]-3);valid2=(m2[0]>=3)&(m2[0]<size[0]-3)&(m2[1]>=3)&(m2[1]<size[1]-3)
  if min(valid1.mean(),valid2.mean())<.05:row['status']='rectification_FoV_gate';rows.append(row);continue
  A=cv2.remap(gray[j],*m1,cv2.INTER_LINEAR);B=cv2.remap(gray[k],*m2,cv2.INTER_LINEAR);vertical=abs(P2[1,3])>abs(P2[0,3]);translation=P2[1 if vertical else 0,3]
  if vertical:A=A.T.copy();B=B.T.copy();valid1=valid1.T.copy();valid2=valid2.T.copy()
  nd=256 if A.shape[1]<700 else 512;minimum=0 if translation<0 else -nd+1;args=dict(numDisparities=nd,blockSize=5,P1=8*25,P2=32*25,disp12MaxDiff=1,preFilterCap=31,uniquenessRatio=8,speckleWindowSize=80,speckleRange=2,mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY);left=cv2.StereoSGBM_create(minDisparity=minimum,**args).compute(A,B).astype('float32')/16;right=cv2.StereoSGBM_create(minDisparity=-minimum-nd+1,**args).compute(B,A).astype('float32')/16;yy,xx=np.indices(left.shape);otherx=(xx-left).astype('float32');othery=yy.astype('float32');sample=cv2.remap(right,otherx,othery,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT,borderValue=9999);vm=cv2.remap(valid2.astype('uint8'),otherx,othery,cv2.INTER_NEAREST).astype(bool);good=valid1&vm&(left>minimum-.5)&(left<minimum+nd-.5)&(np.abs(left+sample)<=1.5)
  if vertical:left=left.T.copy();good=good.T.copy()
  yy,xx=np.indices(good.shape);good&=(yy%2==0)&(xx%2==0);xyz=cv2.reprojectImageTo3D(left,Q);orig=xyz@R1;world=orig@PA[:3,:3].T+PA[:3,3];other=(world-PB[:3,3])@PB[:3,:3];da=world-PA[:3,3];db=world-PB[:3,3];cos=np.sum(da*db,2)/np.maximum(np.linalg.norm(da,axis=2)*np.linalg.norm(db,axis=2),1e-9);good&=np.isfinite(world).all(2)&(orig[:,:,2]>1)&(orig[:,:,2]<60)&(other[:,:,2]>1)&(other[:,:,2]<60)&(cos<np.cos(np.deg2rad(1)));points=world[good];row.update(status='processed',points=len(points),vertical=bool(vertical),rectified_focal=float(P1[0,0]),disparities=nd)
  if len(points):
   for view in [j,k]:
    P=c['poses'][view];q=(points-P[:3,3])@P[:3,:3];kk=c['K'][view].copy();kk[0]*=384/1440;kk[1]*=384/1080;uv=q[:,:2]/q[:,2:]*[kk[0,0],kk[1,1]]+kk[:2,2];u=np.floor(uv[:,0]).astype(int);v=np.floor(uv[:,1]).astype(int);ok=(u>=0)&(u<384)&(v>=0)&(v<384);d=np.full(384*384,np.inf,dtype='float32');np.minimum.at(d,v[ok]*384+u[ok],q[ok,2]);d[~np.isfinite(d)]=0;maps.setdefault(view,[]).append(d.reshape(384,384))
  rows.append(row);save(OUT/'pairs.json',rows);print('TEMPORAL_SGM',pairid,j,k,row['points'],flush=True)
 dest=OUT/'ray_depth_dense/multi';dest.mkdir(parents=True,exist_ok=True);views=[]
 for j,depths in maps.items():
  ds=np.stack(depths);ds[ds<=0]=np.nan
  import warnings
  with warnings.catch_warnings():warnings.simplefilter('ignore',RuntimeWarning);d=np.nanmedian(ds,axis=0)
  count=np.isfinite(ds).sum(0);d=np.nan_to_num(d,nan=0).astype('float32');kk=c['K'][j].copy();kk[0]*=384/1440;kk[1]*=384/1080;rgb=cv2.cvtColor(cv2.resize(cv2.imread(str(IM/names[j])),(384,384)),cv2.COLOR_BGR2RGB);np.savez_compressed(dest/f'{j:03d}.npz',depth=d,confidence=count,rgb=rgb,K=kk,pose=c['poses'][j]);views.append({'view':j,'pixels':int((d>1).sum()),'pairs':len(depths)})
 save(OUT/'depth_complete.json',{'attempted_pairs':len(pairs),'processed_pairs':sum(r['status']=='processed' for r in rows),'views_with_depth':len(views),'views':views,'LiDAR_used':False});assert len(views)>=4,'No usable temporal-SGM surface input'
def surfaces():
 (OUT/'logs').mkdir(exist_ok=True);(OUT/'models').mkdir(exist_ok=True);(OUT/'dense_graphcut/colmap').mkdir(parents=True,exist_ok=True)
 if not (OUT/'dense_bundle').exists():(OUT/'dense_bundle').symlink_to(PREV/'dense_bundle',target_is_directory=True)
 for n,p in [('sparse',PREV/'dense_bundle/sparse'),('images',IM)]:
  link=OUT/'dense_graphcut/colmap'/n
  if not link.exists():link.symlink_to(p,target_is_directory=True)
 scene=OUT/'dense_graphcut/scene.mvs'
 if not scene.exists():
  with (OUT/'logs/import.log').open('w') as f:subprocess.run(list(map(str,[ROOT/'third_party/openmvs/InterfaceCOLMAP','-i',OUT/'dense_graphcut/colmap','-o',scene,'--image-folder',IM,'--max-threads','2'])),stdout=f,stderr=subprocess.STDOUT,check=True)
 import rgb_followup_variables as v
 v.OUT=OUT;v.PREV=OUT;v.init=lambda:None;v.CASES={'support1':dict(support=1,voxel=.06,free=1,holes=10,refine=True,label='Temporal SGM support1'),'support2':dict(support=2,voxel=.06,free=1,holes=10,refine=True,label='Temporal SGM support2')}
 for mode in v.CASES:
  v.run(mode);src=OUT/'models'/mode;case='wide_sgm_s'+str(v.CASES[mode]['support']);dest=BASE/'models'/case;dest.mkdir(exist_ok=True);shutil.copyfile(src/'surface.ply',dest/'surface.ply');info=json.loads((src/'reconstruction.json').read_text());info.update(method=case,camera=str(CAM),source='CPU temporal wide-baseline SGBM from original RGB images; noLiDAR.');save(dest/'reconstruction.json',info);cloud=BASE/case;cloud.mkdir(exist_ok=True);shutil.copyfile(OUT/f'points_s{v.CASES[mode]["support"]}_v0.06.ply',cloud/'dense.ply')
if __name__=='__main__':
 if sys.argv[1]=='depth':depth()
 else:surfaces()
