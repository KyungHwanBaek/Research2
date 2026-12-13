"""Public VGGT baseline on all88 RGB photos with RGB-only metric anchoring.

PyCOLMAP anchor export and Torch inference deliberately run in separate Python
environments because their OpenMP runtimes conflict on this Mac.
"""
from pathlib import Path
import sys,os,json,time,gc
import numpy as np,cv2
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'experiments/rgb_major_recovery_20261124';OUT=BASE/'vggt';PREV=ROOT/'experiments/rgb_research_20261124';SRC=ROOT/'experiments/student_hall_refinement_20261027/sfm_full/images';CAM=PREV/'dense_bundle/cameras.npz'
CONFIG=sys.argv[2] if len(sys.argv)>2 else 'base'
RES=(518,392) if CONFIG in ['high','long','pred'] else (336,252)
WINDOW,STRIDE=(16,8) if CONFIG=='long' else (8,4)
WEIGHT=BASE/'vggt/model.pt';ANCHORS=BASE/'vggt'
if CONFIG!='base':OUT=BASE/('vggt_'+CONFIG)
OUT.mkdir(exist_ok=True)
PREFIX='vggt' if CONFIG=='base' else 'vggt_'+CONFIG
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2))
def anchors():
 import pycolmap
 rec=pycolmap.Reconstruction(PREV/'dense_bundle/sparse');c=np.load(CAM);ims={im.name:im for im in rec.images.values()};rows=[]
 for j,n in enumerate(c['names']):
  uv=[];depth=[];ids=[];P=c['poses'][j]
  for point in ims[n].points2D:
   if not point.has_point3D():continue
   p=rec.points3D[point.point3D_id]
   if p.error>1.5 or len(p.track.elements)<3:continue
   q=(p.xyz-P[:3,3])@P[:3,:3]
   if 1<q[2]<60:uv.append(point.xy);depth.append(q[2]);ids.append(point.point3D_id)
  np.savez_compressed(OUT/f'anchors_{j:03d}.npz',uv=uv,depth=depth,ids=ids);rows.append({'view':j,'points':len(uv)})
 save(OUT/'anchor_manifest.json',rows);print('ANCHORS',len(rows),flush=True)
def infer():
 import torch
 from scipy.spatial.transform import Rotation
 sys.path.insert(0,str(ROOT/'third_party/vggt'))
 from vggt.models.vggt import VGGT
 from vggt.utils.pose_enc import pose_encoding_to_extri_intri
 torch.set_num_threads(2);cv2.setNumThreads(2);assert torch.backends.mps.is_available();assert WEIGHT.stat().st_size==5026874952
 save(OUT/'design.json',{'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'model':'Official facebook/VGGT-1B original public noncommercial checkpoint. Different from gated VGGT Omega.','source':'https://github.com/facebookresearch/vggt','images':f'All88 registered original undistorted RGB photos;{WINDOW}-image windows,{STRIDE}-image stride;{RES} inference on MPS.','metric':'Predicted camera orientation aligned to RGB SfM orientations;scale from RGB camera centers only. Each depth placed at original RGB camera pose and known K.','variants':'Camera-scale-only depth vs robust inverse-depth correction from RGB SfM tracks;train80percent by pointID,20percent diagnostic.','fusion':'Confidence>=35th percentile,other-view depth support1,10cm+3percent tolerance;6cm TSDF,trunc18cm. No LiDAR input/fitting.','limits':'Exploratory development scene. Low-resolution windows are a hardware adaptation; not an official benchmark reproduction.'})
 torch.set_default_dtype(torch.float16);model=VGGT(enable_point=False,enable_track=False);torch.set_default_dtype(torch.float32);state=torch.load(WEIGHT,map_location='cpu',mmap=True,weights_only=True);status=model.load_state_dict(state,strict=False,assign=True);assert not status.missing_keys,status.missing_keys;del state;model.eval().to(device='mps',dtype=torch.float16);model.camera_head.float();model.depth_head.float();gc.collect();c=np.load(CAM);names=c['names'].tolist();times=[]
 for start in range(0,len(names)-WINDOW+1,STRIDE):
  target=OUT/f'batch_{start:03d}.npz'
  if target.exists():continue
  ids=np.arange(start,start+WINDOW);images=np.array([cv2.cvtColor(cv2.resize(cv2.imread(str(SRC/names[j])),RES,interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB) for j in ids]);tensor=torch.from_numpy(images).permute(0,3,1,2).to('mps',dtype=torch.float16)/255;t=time.time()
  with torch.inference_mode():
   with torch.autocast('mps',dtype=torch.float16):tokens,patch=model.aggregator(tensor[None])
   tokens=[x.float() if x is not None else None for x in tokens]
   with torch.autocast('mps',enabled=False):
    pose=model.camera_head(tokens)[-1];depth,confidence=model.depth_head(tokens,tensor[None].float(),patch,frames_chunk_size=2);pred={'pose_enc':pose,'depth':depth,'depth_conf':confidence};E,KK=pose_encoding_to_extri_intri(pose,(RES[1],RES[0]))
  dep=pred['depth'][0,:,:,:,0].float().cpu().numpy();conf=pred['depth_conf'][0].float().cpu().numpy();ee=E[0].float().cpu().numpy();pp=np.broadcast_to(np.eye(4),(len(ids),4,4)).copy();pp[:,:3]=ee;pp=np.linalg.inv(pp);targetp=c['poses'][ids];R=Rotation.from_matrix(targetp[:,:3,:3]@pp[:,:3,:3].transpose(0,2,1)).mean().as_matrix();a=pp[:,:3,3]@R.T;b=targetp[:,:3,3];aa=a-a.mean(0);bb=b-b.mean(0);scale=float(np.sum(aa*bb)/max(np.sum(aa*aa),1e-9));rms=float(np.sqrt(np.mean(np.sum((aa*scale-bb)**2,axis=1))));relative=rms/max(float(np.sqrt(np.mean(np.sum(bb**2,axis=1)))),.1);assert np.isfinite(dep).all() and scale>0,(start,scale);K=c['K'][ids].copy();K[:,0]*=RES[0]/1440;K[:,1]*=RES[1]/1080;np.savez_compressed(target,ids=ids,depth=dep*scale,confidence=conf,rgb=images,K=K,poses=targetp,predicted_poses=pp,predicted_K=KK[0].float().cpu().numpy(),scale=scale,pose_RMS_m=rms,pose_relative_RMS=relative,seconds=time.time()-t);times.append({'start':start,'seconds':time.time()-t,'scale':scale,'pose_RMS_m':rms,'pose_relative_RMS':relative});save(OUT/'inference_runs.json',times);print('VGGT_BATCH',times[-1],flush=True);del pred,tensor,E,KK,tokens,pose,depth,confidence;torch.mps.empty_cache()
 save(OUT/'inference_complete.json',{'batches':len(list(OUT.glob('batch_*.npz'))),'expected':(len(names)-WINDOW)//STRIDE+1,'RGB_photos':88,'LiDAR_used':False})
def fuse():
 import open3d as o
 from scipy.optimize import least_squares
 c=np.load(CAM);names=c['names'].tolist();data={};diagnostics=[]
 for path in sorted(OUT.glob('batch_*.npz')):
  z=np.load(path)
  if float(z['pose_relative_RMS'])>.5:continue
  for k,j in enumerate(z['ids']):data.setdefault(int(j),[]).append((z['depth'][k],z['confidence'][k],z['rgb'][k],z['K'][k],z['poses'][k]))
 assert len(data)==88,('VGGT RGB coverage incomplete',len(data));variants={PREFIX+'_scaled':{},PREFIX+'_anchor':{}}
 for j,rr in data.items():
  dep=np.median(np.array([r[0] for r in rr]),axis=0);conf=np.median(np.array([r[1] for r in rr]),axis=0);rgb,K,P=rr[0][2:];anchor=np.load(ANCHORS/f'anchors_{j:03d}.npz');uv=np.asarray(anchor['uv'])*[RES[0]/1440,RES[1]/1080];a=cv2.remap(dep,uv[:,0].astype('float32').reshape(-1,1),uv[:,1].astype('float32').reshape(-1,1),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT).ravel();target=anchor['depth'];train=(anchor['ids']%5!=0)&(a>1)&(a<60);test=(anchor['ids']%5==0)&(a>1)&(a<60);coef=np.array([1.,0.])
  if train.sum()>=30:
   x=1/a[train];y=1/target[train];fit=least_squares(lambda v:(v[0]*x+v[1]-y)*target[train],coef,bounds=([.25,-.15],[4,.15]),loss='soft_l1',f_scale=.1);coef=fit.x
  corrected=1/np.maximum(coef[0]/np.maximum(dep,1e-4)+coef[1],1e-4);diagnostics.append({'view':j,'anchors_train':int(train.sum()),'anchors_test':int(test.sum()),'inverse_coeff':coef.tolist(),'test_median_relative_before':float(np.median(np.abs(a[test]-target[test])/target[test])) if test.any() else None,'test_median_relative_after':float(np.median(np.abs(1/np.maximum(coef[0]/a[test]+coef[1],1e-4)-target[test])/target[test])) if test.any() else None})
  for name,d in [(PREFIX+'_scaled',dep),(PREFIX+'_anchor',corrected)]:variants[name][j]={'depth':d.astype('float32'),'rgb':rgb,'K':K,'pose':P,'mask':(conf>=np.percentile(conf,35))&(d>1)&(d<60)}
 save(OUT/'anchor_diagnostic.json',diagnostics)
 for name,ds in variants.items():
  volume=o.pipelines.integration.ScalableTSDFVolume(.06,.18,o.pipelines.integration.TSDFVolumeColorType.RGB8);counts=[]
  for j,z in sorted(ds.items()):
   dep,K,P=z['depth'],z['K'],z['pose'];y,x=np.indices(dep.shape);d=dep.reshape(-1);world=np.c_[(x.ravel()-K[0,2])/K[0,0]*d,(y.ravel()-K[1,2])/K[1,1]*d,d]@P[:3,:3].T+P[:3,3];near=sorted([k for k in ds if k!=j],key=lambda k:np.linalg.norm(ds[k]['pose'][:3,3]-P[:3,3]))[:8];support=np.zeros(len(world),int)
   for k in near:
    v=ds[k];q=(world-v['pose'][:3,3])@v['pose'][:3,:3];kk=v['K'];uv=q[:,:2]/np.maximum(q[:,2:],1e-6)*[kk[0,0],kk[1,1]]+kk[:2,2];h,w=dep.shape;inside=(q[:,2]>1)&(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h);u=np.clip(np.rint(uv[:,0]).astype(int),0,w-1);vv=np.clip(np.rint(uv[:,1]).astype(int),0,h-1);other=v['depth'][vv,u];support+=inside&v['mask'][vv,u]&(np.abs(q[:,2]-other)<(.1+.03*q[:,2]))
   keep=z['mask']&(support.reshape(dep.shape)>=1);depth=np.where(keep,dep,0).astype('float32');rgbd=o.geometry.RGBDImage.create_from_color_and_depth(o.geometry.Image(z['rgb'].copy()),o.geometry.Image(depth),depth_scale=1,depth_trunc=60,convert_rgb_to_intensity=False);volume.integrate(rgbd,o.camera.PinholeCameraIntrinsic(dep.shape[1],dep.shape[0],K[0,0],K[1,1],K[0,2],K[1,2]),np.linalg.inv(P));counts.append({'view':j,'kept_pixels':int(keep.sum())})
  mesh=volume.extract_triangle_mesh();mesh.compute_vertex_normals();dest=BASE/'models'/name;dest.mkdir(exist_ok=True);o.io.write_triangle_mesh(str(dest/'surface.ply'),mesh);cloud_folder=BASE/name;cloud_folder.mkdir(exist_ok=True);o.io.write_point_cloud(str(cloud_folder/'dense.ply'),volume.extract_point_cloud());save(dest/'reconstruction.json',{'method':name,'camera':str(CAM),'triangles':len(mesh.triangles),'LiDAR_used':False,'per_view':counts,'source':f'Official VGGT-1B at{RES} and{WINDOW}-view windows for all88RGB photos;RGB camera scale only or additional RGB sparse anchors.'});print('VGGT_FUSED',name,len(mesh.triangles),flush=True)
if __name__=='__main__':globals()[sys.argv[1]]()
