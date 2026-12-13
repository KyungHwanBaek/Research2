"""Isolated RAFT/MapAnything metric audit. No PatchMatch, no LiDAR in inference.
Run inference with .venv-gs-refine; evaluation/fusion with .venv-mesh312.
"""
from pathlib import Path
import os,sys,json,time,hashlib,argparse
import numpy as np,cv2
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'experiments/metric_calibration_20261204';RAW=ROOT/'data/extracted/01-26-15-41-24'
OLD=ROOT/'experiments/student_hall_rgb_20261124';CAM=ROOT/'experiments/rgb_major_recovery_20261124/multitrack/isotropic/cameras.npz'
OUT.mkdir(exist_ok=True);CAL=dict(np.load(RAW/'calibration.npz'));C=dict(np.load(CAM));NAMES=C['names'].tolist();FRAMES=sorted(p for p in RAW.iterdir() if (p/'rgb/left_distorted.png').exists())
def save(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2))
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
 return h.hexdigest()
def setup():
 rows=[]
 for n in NAMES:
  frame=int(Path(n).stem);side=n.split('/')[0];p=FRAMES[frame]/'rgb'/f'{side}_distorted.png';rows.append({'name':n,'sha256':sha(p),'size':list(cv2.imread(str(p)).shape[:2])})
 T=CAL['T'].ravel()/1000;b=np.linalg.norm(T);assert .13<b<.14
 tests=[]
 for n in NAMES:
  if not n.startswith('left/'):continue
  j=NAMES.index(n);k=NAMES.index(n.replace('left/','right/'));tests.append(np.linalg.norm(C['poses'][j,:3,3]-C['poses'][k,:3,3]))
 save(OUT/'protocol.json',{'date':'2026-12-04','scope':'RAFT-Stereo and MapAnything only. No PatchMatch files edited or executed. No fine tuning or hole filling.','RGB_views':len(NAMES),'physical_baseline_m':float(b),'camera_stereo_baseline_median':float(np.median(tests)),'camera_file':str(CAM),'camera_sha256':sha(CAM),'factory_calibration_sha256':sha(RAW/'calibration.npz'),'cases':['raft_factory','raft_rgb_calibrated','map_intrinsics','map_intrinsics_pose'],'fixed_parameters':{'raft_size':[960,720],'raft_iterations':20,'map_size':518,'map_window':8,'no_LiDAR_scale_fit':True,'no_output_depth_rescaling':True,'depth_bounds_m':[1,45],'TSDF_voxel_m':.06},'evaluation':'Same raw LiDAR returns projected through factory extrinsics; per-frame optical-axis depth evaluated before multi-view fusion. Geometry then evaluated separately. Scene already exposed during prior development.','inputs':rows})
 print('SETUP',len(rows),'baseline',b,flush=True)
def torch_setup():
 os.environ['PYTORCH_ENABLE_MPS_FALLBACK']='1';os.environ['HF_HUB_OFFLINE']='1';os.environ['HF_HOME']=str(ROOT/'experiments/student_hall_imageonly_20261106/hf_cache')
 import torch
 assert torch.backends.mps.is_available();torch.set_num_threads(3);return torch
def raft(case,limit=0):
 from types import SimpleNamespace
 torch=torch_setup();import torch.nn.functional as F
 sys.path.insert(0,str(ROOT/'third_party/raft_stereo'));from core.raft_stereo import RAFTStereo
 model=RAFTStereo(SimpleNamespace(hidden_dims=[128]*3,corr_levels=4,corr_radius=4,n_downsample=2,context_norm='batch',n_gru_layers=3,shared_backbone=False,mixed_precision=False,corr_implementation='reg',slow_fast_gru=False))
 weights=ROOT/'third_party/raft_stereo/raftstereo-middlebury.pth';model.load_state_dict({k.removeprefix('module.'):v for k,v in torch.load(weights,map_location='cpu',weights_only=True).items()},strict=True);model.eval().to('mps')
 rig=dict(np.load(OLD/'rgb_stereo_calibration.npz')) if case=='raft_rgb_calibrated' else CAL
 T=rig['T'].reshape(3,1).copy();T=T/1000 if np.linalg.norm(T)>1 else T
 r1,r2,p1,p2,Q,_,_=cv2.stereoRectify(CAL['mtx_left'],CAL['dist_left'],CAL['mtx_right'],CAL['dist_right'],(1440,1080),rig['R'],T,newImageSize=(960,720),alpha=0,flags=cv2.CALIB_ZERO_DISPARITY)
 maps=[cv2.initUndistortRectifyMap(CAL['mtx_'+s],CAL['dist_'+s],r,p[:3,:3],(960,720),cv2.CV_32FC1) for s,r,p in [('left',r1,p1),('right',r2,p2)]]
 folder=OUT/case;folder.mkdir(exist_ok=True)
 for j,n in enumerate(NAMES):
  if not n.startswith('left/'):continue
  frame=int(Path(n).stem);dest=folder/f'{frame:03d}.npz'
  if dest.exists():continue
  start=time.time();ims=[cv2.remap(cv2.imread(str(FRAMES[frame]/'rgb'/f'{side}_distorted.png')),*mp,cv2.INTER_LINEAR)[:,:,::-1].copy() for side,mp in zip(['left','right'],maps)]
  tensors=[F.pad(torch.from_numpy(im).permute(2,0,1)[None].float().to('mps'),(0,0,0,16),mode='replicate') for im in ims]
  with torch.inference_mode():
   dl=-model(*tensors,iters=20,test_mode=True)[1][0,0,:720,:960].cpu().numpy();dr=-model(tensors[1].flip(-1),tensors[0].flip(-1),iters=20,test_mode=True)[1][0,0,:720,:960].cpu().numpy()[:,::-1].copy()
  y,x=np.indices(dl.shape);other=cv2.remap(dr,(x-dl).astype('float32'),y.astype('float32'),cv2.INTER_LINEAR,borderValue=-999);denom=dl-(p1[0,2]-p2[0,2]);depth=abs(p2[0,3])/np.maximum(denom,1e-5)
  valid=(denom>.1)&(x-dl>=0)&(np.abs(dl-other)<1.5)&(depth>1)&(depth<45)&np.isfinite(depth)
  pose=C['poses'][j].copy();pose[:3,:3]=pose[:3,:3]@r1.T
  np.savez_compressed(dest,depth=np.where(valid,depth,0).astype('float32'),rgb=ims[0],K=p1[:3,:3],pose=pose,Rrect=r1,frame=frame,disparity=dl)
  save(folder/'progress.json',{'last_frame':frame,'completed':len(list(folder.glob('*.npz'))),'weight_sha256':sha(weights)})
  print(case,frame,round(time.time()-start,1),float(valid.mean()),flush=True);torch.mps.empty_cache()
  if limit and len(list(folder.glob('*.npz')))>=limit:break
def map_run(case,limit=0):
 torch=torch_setup();sys.path[:0]=[str(ROOT/'experiments/student_hall_imageonly_20261106/deps'),str(ROOT/'third_party/map_anything')]
 from PIL import Image
 from mapanything.models import MapAnything
 from mapanything.utils.image import preprocess_inputs
 model=MapAnything.from_pretrained(str(OLD/'map_research_weights'),local_files_only=True).to('mps').eval();folder=OUT/case;folder.mkdir(exist_ok=True)
 batches=list(range(0,len(NAMES),8));diagnostics=[]
 for b,startid in enumerate(batches):
  ids=list(range(startid,min(startid+8,len(NAMES))));dest=folder/f'batch_{b:03d}.npz'
  if dest.exists():continue
  start=time.time();views=[]
  for j in ids:
   n=NAMES[j];frame=int(Path(n).stem);side=n.split('/')[0];im=cv2.imread(str(FRAMES[frame]/'rgb'/f'{side}_distorted.png'));K=CAL['mtx_'+side];im=cv2.undistort(im,K,CAL['dist_'+side],None,K)
   v={'img':Image.fromarray(im[:,:,::-1]),'intrinsics':K.astype('float32')}
   if case=='map_intrinsics_pose':v.update(camera_poses=C['poses'][j].astype('float32'),is_metric_scale=True)
   views.append(v)
  processed=preprocess_inputs(views,resize_mode='longest_side',size=518,verbose=False)
  with torch.inference_mode():pred=model.infer(processed,memory_efficient_inference=True,minibatch_size=1,use_amp=False,apply_mask=True,mask_edges=True,apply_confidence_mask=False)
  ds=[];ks=[];ps=[];ims=[];conf=[];input_ks=[]
  for j,p,v in zip(ids,pred,processed):
   d=p['depth_z'][0,:,:,0].float().cpu().numpy();mask=p['mask'][0,:,:,0].cpu().numpy();k=p['intrinsics'][0].float().cpu().numpy();pin=v['intrinsics'][0].cpu().numpy();input_ks.append(pin)
   pose=p['camera_poses'][0].float().cpu().numpy();rgb=np.uint8(np.clip(p['img_no_norm'][0].float().cpu().numpy(),0,1)*255)
   ds.append(np.where(mask&np.isfinite(d)&(d>1)&(d<45),d,0).astype('float32'));ks.append(k);ps.append(pose);ims.append(rgb);conf.append(p['conf'][0].float().cpu().numpy())
  # Preserve predicted inter-camera geometry. Rigidly anchor each batch once,
  # without replacing individual poses and without fitting scale to LiDAR/RGB.
  align=C['poses'][ids[0]]@np.linalg.inv(ps[0]);aligned=np.array([align@p for p in ps])
  baseline=[float(np.linalg.norm(ps[k+1][:3,3]-ps[k][:3,3])) for k in range(0,len(ps)-1,2)]
  np.savez_compressed(dest,ids=ids,depth=ds,K=ks,input_K=input_ks,poses=aligned,rgb=ims,confidence=conf,target_poses=C['poses'][ids])
  for i,j in enumerate(ids):
   frame=int(Path(NAMES[j]).stem);side=NAMES[j].split('/')[0]
   if side=='left':np.savez_compressed(folder/f'{frame:03d}.npz',depth=ds[i],K=ks[i],input_K=input_ks[i],pose=aligned[i],rgb=ims[i],Rrect=np.eye(3),frame=frame)
  diagnostics.append({'batch':b,'ids':ids,'seconds':time.time()-start,'predicted_stereo_baselines_m':baseline,'K_output_max_abs_difference_px':float(np.max(np.abs(np.array(ks)-input_ks))),'pose_translation_median_difference_m':float(np.median(np.linalg.norm(aligned[:,:3,3]-C['poses'][ids,:3,3],axis=1))),'no_scale_rescaling':True})
  save(folder/f'batch_{b:03d}.json',diagnostics[-1]);print(case,b,round(time.time()-start,1),baseline,flush=True);torch.mps.empty_cache()
  if limit and b+1>=limit:break
def evaluate():
 import h5py
 E=np.load(RAW/'cam2lidar.npy').copy();E[:3,3]/=1000;E[3]=[0,0,0,1];L=np.linalg.inv(E);reports=[]
 for case in ['raft_factory','raft_rgb_calibrated','map_intrinsics','map_intrinsics_pose']:
  paths=sorted((OUT/case).glob('[0-9][0-9][0-9].npz'));assert len(paths)==44,(case,len(paths));errors=[];rel=[];hits=[];per=[]
  with h5py.File(RAW/'storage.hdf5','r') as h:
   for path in paths:
    z=np.load(path);f=int(z['frame']);raw=h['frame'][FRAMES[f].name]['lidar/points'][:].reshape(-1,3);rr=np.linalg.norm(raw,axis=1);q=raw@L[:3,:3].T+L[:3,3];K=z['K'];v=q@z['Rrect'].T;uv=v[:,:2]/np.maximum(v[:,2:],1e-9)*[K[0,0],K[1,1]]+K[:2,2];d=z['depth'];height,width=d.shape
    ok=np.isfinite(raw).all(1)&(rr>=3)&(rr<=35)&(v[:,2]>1)&(uv[:,0]>=0)&(uv[:,0]<width-.5)&(uv[:,1]>=0)&(uv[:,1]<height-.5)
    uv,v=uv[ok],v[ok];idx=np.floor(uv).astype(int);order=np.argsort(v[:,2]);_,ix=np.unique(idx[order,1]*width+idx[order,0],return_index=True);ix=order[ix];u=idx[ix];gt=v[ix,2];pd=d[u[:,1],u[:,0]];hit=pd>0;er=np.where(hit,np.abs(pd-gt),np.inf);re=er/gt
    errors.append(er);rel.append(re);hits.append(hit);per.append({'frame':f,'returns':len(er),'coverage_percent':float(hit.mean()*100),'clipped_MAE_m':float(np.minimum(er,1).mean())})
  er=np.concatenate(errors);re=np.concatenate(rel);hit=np.concatenate(hits);report={'method':case,'frames':44,'returns':len(er),'coverage_percent':float(hit.mean()*100),'clipped_MAE_m':float(np.minimum(er,1).mean()),'within5percent_all_percent':float((re<.05).mean()*100),'hit_only_median_m':float(np.median(er[hit])),'per_frame':per,'warning':'Per-view optical-axis depth, not mesh ray metric. Pixels differ by rectification/model resolution; per-case own valid image footprint. Not a blinded scene.'};reports.append(report);save(OUT/'evaluation'/f'{case}.json',report)
 save(OUT/'evaluation/summary.json',reports);print(json.dumps([{k:v for k,v in x.items() if k!='per_frame'} for x in reports]),flush=True)
def fuse(only=None):
 import open3d as o
 for case in ['raft_factory','raft_rgb_calibrated','map_intrinsics','map_intrinsics_pose','map_intrinsics_stereo_scale','map_intrinsics_pose_stereo_scale','map_rgb_anchors']:
  if only and case!=only:continue
  if (OUT/'models'/case/'frozen.json').exists():continue
  assert len(list((OUT/case).glob('[0-9][0-9][0-9].npz')))==44,(case,'Incomplete inference')
  dest=OUT/'models'/case;dest.mkdir(parents=True,exist_ok=True);vol=o.pipelines.integration.ScalableTSDFVolume(.06,.24,o.pipelines.integration.TSDFVolumeColorType.RGB8)
  for path in sorted((OUT/case).glob('[0-9][0-9][0-9].npz')):
   z=np.load(path);d=z['depth'];h,w=d.shape;k=z['K'];rgbd=o.geometry.RGBDImage.create_from_color_and_depth(o.geometry.Image(z['rgb'].copy()),o.geometry.Image(d.copy()),depth_scale=1,depth_trunc=45,convert_rgb_to_intensity=False);vol.integrate(rgbd,o.camera.PinholeCameraIntrinsic(w,h,k[0,0],k[1,1],k[0,2],k[1,2]),np.linalg.inv(z['pose']))
  mesh=vol.extract_triangle_mesh();mesh.compute_vertex_normals();o.io.write_triangle_mesh(str(dest/'surface.ply'),mesh);o.io.write_triangle_mesh(str(dest/'surface.glb'),mesh);save(dest/'frozen.json',{'method':case,'sha256':sha(dest/'surface.ply'),'triangles':len(mesh.triangles),'LiDAR_used':False});print('FUSED',case,len(mesh.triangles),flush=True)
def calibrate_map():
 # One uniform scale per batch from measured RGB stereo baseline, NEVER LiDAR.
 # Preserve predicted relative poses, and scale depth and translations together.
 baseline=np.linalg.norm(CAL['T'])/1000
 for source in ['map_intrinsics','map_intrinsics_pose']:
  dest=OUT/(source+'_stereo_scale');dest.mkdir(exist_ok=True);rows=[]
  for path in sorted((OUT/source).glob('batch_*.npz')):
   z=np.load(path);ids=z['ids'];poses=z['poses'].copy();ds=z['depth'].copy();bs=[np.linalg.norm(poses[i+1,:3,3]-poses[i,:3,3]) for i in range(0,len(ids)-1,2)];scale=baseline/np.median(bs);assert .05<scale<20
   origin=poses[0,:3,3].copy();poses[:,:3,3]=origin+scale*(poses[:,:3,3]-origin);ds*=scale
   ds[(ds<1)|(ds>45)]=0
   for i,j in enumerate(ids):
    if NAMES[j].startswith('left/'):
     frame=int(Path(NAMES[j]).stem);np.savez_compressed(dest/f'{frame:03d}.npz',depth=ds[i],K=z['K'][i],input_K=z['input_K'][i],pose=poses[i],rgb=z['rgb'][i],Rrect=np.eye(3),frame=frame)
   rows.append({'batch':path.name,'scale':float(scale),'physical_baseline_m':float(baseline),'predicted_median_baseline':float(np.median(bs))})
  assert len(rows)==11;save(dest/'scale_calibration.json',{'LiDAR_used':False,'method':'Single scale per batch from known stereo baseline; scales both depth and all relative translations; no per-camera pose replacement. Fixed before LiDAR evaluation.','batches':rows})
  print('CALIBRATED',source,[round(r['scale'],3) for r in rows],flush=True)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('stage');ap.add_argument('--case');ap.add_argument('--limit',type=int,default=0);a=ap.parse_args()
 if a.stage=='setup':setup()
 elif a.stage=='infer':(raft if a.case.startswith('raft') else map_run)(a.case,a.limit)
 elif a.stage=='evaluate':raise SystemExit('Use metric_calibration_evaluate_20261204.py for frozen common-return evaluation.')
 elif a.stage=='fuse':fuse(a.case)
 elif a.stage=='calibrate_map':calibrate_map()
