"""RGB-only depth improvement. No LiDAR access, no PatchMatch invocation.
Run neural inference / sparse-anchor extraction with .venv-gs-refine.
"""
from pathlib import Path
import os,sys,json,time,argparse
import numpy as np,cv2
from scipy.optimize import least_squares
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'experiments/rgb_improve_20261204';OUT.mkdir(exist_ok=True)
OLD=ROOT/'experiments/metric_calibration_20261204';CAM=ROOT/'experiments/rgb_major_recovery_20261124/multitrack/isotropic/cameras.npz';C=dict(np.load(CAM));NAMES=C['names'].tolist();IMAGES=ROOT/'experiments/student_hall_refinement_20261027/sfm_full/images';CAL=dict(np.load(ROOT/'data/extracted/01-26-15-41-24/calibration.npz'))
def save(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2))
def design():
 save(OUT/'design.json',{'date':'2026-12-04','objective':'Improve actual RGB geometry, not just run alternative pretrained tools.','LiDAR_in_reconstruction':False,'PatchMatch':False,'old_results_known':True,'hypotheses':['Use measured image observations for anchors and camera K consistent with RGB SfM instead of projecting through a different focal length.','Spatially varying depth residual correction can address local bias missed by global inverse-depth affine fitting.','Overlapping 12-view windows and all88 depth maps can reduce window discontinuity and recover observation coverage.','Multi-view support and broader TSDF integration can reduce fragmented surfaces; compare to graph-cut surface construction without running depth estimation or PatchMatch.'],'fixed_RGB_selection':'Point reprojection <=1.5px, >=4 observations. Point-ID held-out split 80/20 for internal depth calibration. Grid 10x8, regularization selected only by held-out RGB anchor residual, not LiDAR.','surface_conditions':['TSDF truncation 0.24,0.48,0.8m, voxel0.06m','RGB multi-view supported cloud + graph cut; original best RGB scaffold retained in additional controlled hybrid'],'evaluation':'Freeze each complete batch before sensor evaluation; same155754 raw returns and1m missing/clipping metric as previous run. Development scene, not blind test.'})
 print('DESIGNED',flush=True)
def anchors():
 import pycolmap
 rec=pycolmap.Reconstruction(str(CAM.parent/'sparse'));ims={x.name:x for x in rec.images.values()};folder=OUT/'anchors';folder.mkdir(exist_ok=True);rows=[]
 for j,name in enumerate(NAMES):
  im=ims[name];P=C['poses'][j];uv=[];xyz=[];pid=[]
  for obs in im.points2D:
   if not obs.has_point3D():continue
   p=rec.points3D[obs.point3D_id]
   if p.error<=1.5 and p.track.length()>=4:uv.append(obs.xy);xyz.append(p.xyz);pid.append(obs.point3D_id)
  q=(np.array(xyz)-P[:3,3])@P[:3,:3];uv=np.array(uv);pid=np.array(pid,dtype='uint64');keep=(q[:,2]>1)&(q[:,2]<45)
  np.savez_compressed(folder/f'{j:03d}.npz',uv=uv[keep],depth=q[keep,2],point_id=pid[keep]);rows.append({'view':j,'anchors':int(keep.sum())})
 save(folder/'report.json',rows);print('ANCHORS',sum(x['anchors'] for x in rows),flush=True)
def infer():
 os.environ['PYTORCH_ENABLE_MPS_FALLBACK']='1';os.environ['HF_HUB_OFFLINE']='1';os.environ['HF_HOME']=str(ROOT/'experiments/student_hall_imageonly_20261106/hf_cache');sys.path[:0]=[str(ROOT/'experiments/student_hall_imageonly_20261106/deps'),str(ROOT/'third_party/map_anything')]
 import torch
 from PIL import Image
 from mapanything.models import MapAnything
 from mapanything.utils.image import preprocess_inputs
 assert torch.backends.mps.is_available();torch.set_num_threads(3);torch.manual_seed(20261204)
 model=MapAnything.from_pretrained(str(ROOT/'experiments/student_hall_rgb_20261124/map_research_weights'),local_files_only=True).to('mps').eval();folder=OUT/'map12';folder.mkdir(exist_ok=True)
 starts=list(range(0,len(NAMES)-11,6));starts=sorted(set(starts+[len(NAMES)-12]))
 for b,s in enumerate(starts):
  dest=folder/f'batch_{b:03d}.npz'
  if dest.exists():continue
  ids=list(range(s,s+12));raw=[{'img':Image.open(IMAGES/NAMES[j]).convert('RGB'),'intrinsics':C['K'][j].astype('float32'),'camera_poses':C['poses'][j].astype('float32'),'is_metric_scale':True} for j in ids];v=preprocess_inputs(raw,resize_mode='longest_side',size=518,verbose=False);start=time.time()
  with torch.inference_mode():pred=model.infer(v,memory_efficient_inference=True,minibatch_size=1,use_amp=False,apply_mask=True,mask_edges=False,apply_confidence_mask=False)
  arrays={'depth':[],'confidence':[],'rgb':[],'K':[],'raw_points_cam':[],'predicted_pose':[]}
  for p,inp in zip(pred,v):
   arrays['depth'].append(p['depth_z'][0,:,:,0].float().cpu().numpy());arrays['confidence'].append(p['conf'][0].float().cpu().numpy());arrays['rgb'].append(np.uint8(np.clip(p['img_no_norm'][0].float().cpu().numpy(),0,1)*255));arrays['K'].append(inp['intrinsics'][0].cpu().numpy());arrays['raw_points_cam'].append(p['pts3d_cam'][0].float().cpu().numpy());arrays['predicted_pose'].append(p['camera_poses'][0].float().cpu().numpy())
  np.savez_compressed(dest,ids=ids,**arrays);print('MAP12',b,len(starts),round(time.time()-start,1),flush=True);del pred;torch.mps.empty_cache()
def basis(uv,w,h,nx=10,ny=8):
 x=np.clip(uv[:,0]/(w-1)*(nx-1),0,nx-1-1e-5);y=np.clip(uv[:,1]/(h-1)*(ny-1),0,ny-1-1e-5);ix=x.astype(int);iy=y.astype(int);dx=x-ix;dy=y-iy;B=np.zeros((len(uv),nx*ny),np.float64);r=np.arange(len(uv))
 for ox,oy,weight in [(0,0,(1-dx)*(1-dy)),(1,0,dx*(1-dy)),(0,1,(1-dx)*dy),(1,1,dx*dy)]:B[r,(iy+oy)*nx+ix+ox]=weight
 return B
def smoothness(nx=10,ny=8):
 rows=[]
 for y in range(ny):
  for x in range(nx):
   for dx,dy in [(1,0),(0,1)]:
    if x+2*dx<nx and y+2*dy<ny:
     row=np.zeros(nx*ny);row[y*nx+x]=1;row[(y+dy)*nx+x+dx]=-2;row[(y+2*dy)*nx+x+2*dx]=1;rows.append(row)
 return np.array(rows)
def calibrate(d,K,j,spatial):
 # K maps the original undistorted image to this cropped/resized input.
 # Anchor coordinates are MEASURED image observations, not reprojections with a mismatched K.
 h,w=d.shape;a=np.load(OUT/'anchors'/f'{j:03d}.npz');A=K@np.linalg.inv(C['K'][j]);uv=cv2.perspectiveTransform(a['uv'].astype('float32')[:,None],A)[:,0];gt=a['depth'];ids=a['point_id'];ok=(uv[:,0]>=1)&(uv[:,0]<w-2)&(uv[:,1]>=1)&(uv[:,1]<h-2);uv,gt,ids=uv[ok],gt[ok],ids[ok]
 pd=cv2.remap(d,uv[:,0].astype('float32').reshape(-1,1),uv[:,1].astype('float32').reshape(-1,1),cv2.INTER_LINEAR).ravel();ok=(pd>1)&np.isfinite(pd);uv,pd,gt,ids=uv[ok],pd[ok],gt[ok],ids[ok];test=ids%5==0;train=~test;assert train.sum()>=30,(j,train.sum())
 fit=least_squares(lambda ab:(ab[0]/pd[train]+ab[1])*gt[train]-1,[1,0],bounds=([.05,-.15],[20,.15]),loss='soft_l1',f_scale=.03);aa,bb=fit.x;inv=aa/np.maximum(d,1e-6)+bb;global_d=1/np.maximum(inv,1e-6);pred_a=1/np.maximum(aa/pd+bb,1e-6);before=float(np.median(np.abs(pd[test]/gt[test]-1)));global_error=float(np.median(np.abs(pred_a[test]/gt[test]-1)));used_lambda=None;local_error=global_error;corr=np.zeros(80)
 if spatial:
  B=basis(uv,w,h);target=np.clip(np.log(gt/pred_a),-.5,.5);L=smoothness();best=(global_error,None,corr)
  for lam in [1.,10.,100.]:
   X=B[train];y=target[train];coef=np.zeros(80)
   for _ in range(4):
    residual=X@coef-y;weight=np.minimum(1,.025/np.maximum(np.abs(residual),1e-6));coef=np.linalg.solve(X.T@(weight[:,None]*X)+lam*L.T@L+.1*np.eye(80),X.T@(weight*y))
   er=float(np.median(np.abs(pred_a[test]*np.exp(np.clip(B[test]@coef,-.35,.35))/gt[test]-1)))
   if er<best[0]:best=(er,lam,coef)
  local_error,used_lambda,corr=best
  # A grid interpolation avoids allocating a full H*W by80 design matrix.
  yy,xx=np.indices(d.shape);mx=(xx/(w-1)*9).astype('float32');my=(yy/(h-1)*7).astype('float32');field=cv2.remap(corr.reshape(8,10).astype('float32'),mx,my,cv2.INTER_LINEAR);global_d*=np.exp(np.clip(field,-.35,.35))
 valid=(d>0)&(inv>0)&np.isfinite(global_d)&(global_d>1)&(global_d<45);out=np.where(valid,global_d,0).astype('float32');return out,{'view':j,'anchors':len(gt),'heldout':int(test.sum()),'raw_RGB_relative':before,'global_RGB_relative':global_error,'local_RGB_relative':local_error,'lambda':used_lambda,'inverse_depth_a':float(aa),'inverse_depth_b':float(bb)}
def process(source,spatial=False):
 folder=OLD/'map_intrinsics_pose' if source=='cached8' else OUT/'map12';tag=source+('_local' if spatial else '_global');dest=OUT/'depths'/tag;dest.mkdir(parents=True,exist_ok=True);data={};reports=[]
 for path in sorted(folder.glob('batch_*.npz')):
  z=np.load(path)
  for a,j in enumerate(z['ids']):
   if source=='cached8':
    side=NAMES[j].split('/')[0];A=z['input_K'][a]@np.linalg.inv(CAL['mtx_'+side]);K=A@C['K'][j]
   else:K=z['K'][a]
   d,report=calibrate(z['depth'][a],K,int(j),spatial);data.setdefault(int(j),[]).append((d,z['rgb'][a],K));report['batch']=path.name;reports.append(report)
 for j,rows in data.items():
  ds=np.array([r[0] for r in rows]);ds=np.where(ds>0,ds,np.nan)
  import warnings
  with warnings.catch_warnings():warnings.simplefilter('ignore');d=np.nanmedian(ds,axis=0);spread=np.nanmedian(np.abs(ds-d),axis=0)/np.maximum(d,1)
  valid=np.isfinite(d)&(spread<.1);d=np.where(valid,d,0).astype('float32');np.savez_compressed(dest/f'{j:03d}.npz',depth=d,rgb=rows[0][1],K=rows[0][2],pose=C['poses'][j],spread=np.nan_to_num(spread,nan=1).astype('float32'),view=j)
 assert len(data)==88;save(dest/'report.json',{'source':source,'spatial':spatial,'input_RGB_views':88,'measured_anchor_coordinates':True,'RGB_internal_checks':reports,'RGB_internal_median_relative':{k:float(np.median([r[k] for r in reports])) for k in ['raw_RGB_relative','global_RGB_relative','local_RGB_relative']}});print('PROCESSED',tag,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['design','anchors','infer','process']);p.add_argument('--source',default='cached8');p.add_argument('--spatial',action='store_true');a=p.parse_args()
 if a.stage=='process':process(a.source,a.spatial)
 else:globals()[a.stage]()
