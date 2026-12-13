"""Replace independent two-view added points with4+view RGB tracks for BA."""
from pathlib import Path
import sys,json,struct,time
import numpy as np,cv2,pycolmap
from rgb_research_selfcal import cameras,heldout,validate
ROOT=Path(__file__).resolve().parents[1];PREV=ROOT/'experiments/rgb_research_20261124';OUT=ROOT/'experiments/rgb_major_recovery_20261124';DEST=OUT/'multitrack';SRC=ROOT/'experiments/student_hall_refinement_20261027/sfm_full'
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2))
def build_tracks():
 DEST.mkdir(exist_ok=True);c=np.load(PREV/'dense_bundle/cameras.npz');names=c['names'].tolist();files={}
 for p in (PREV/'dense_matches').glob('*.npz'):
  a,b=map(int,p.stem.split('_'));files.setdefault(a,[]).append((b,p));files.setdefault(b,[]).append((a,p))
 chosen={};counts=[]
 for p in sorted((PREV/'ray_depth_dense/multi').glob('*.npz')):
  j=int(p.stem);z=np.load(p);dep,K,P=z['depth'],z['K'],z['pose'];yy,xx=np.indices(dep.shape);valid=(dep>1)&(xx%8==0)&(yy%8==0);y,x=np.where(valid);d=dep[y,x];world=np.c_[(x-K[0,2])/K[0,0]*d,(y-K[1,2])/K[1,1]*d,d]@P[:3,:3].T+P[:3,3];uv=np.c_[(x+.5)*1440/384-.5,(y+.5)*1080/384-.5];grid=(uv+.5)/[1440,1080]*512-.5;N=len(uv);observations=[[(j,uv[a])] for a in range(N)]
  def sample(ar,g):return cv2.remap(ar.astype('float32'),g[:,0].astype('float32').reshape(-1,1),g[:,1].astype('float32').reshape(-1,1),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=9).reshape(len(g),-1)
  for k,path in files.get(j,[]):
   z=dict(np.load(path));ab='AB' if j==int(z['a']) else 'BA';ba='BA' if ab=='AB' else 'AB';flow=sample(z['warp_'+ab][0],grid);conf=sample(z['overlap_'+ab][0,:,:,0],grid).ravel();back=sample(z['warp_'+ba][0],(flow+1)*256-.5);cycle=np.linalg.norm((back+1)*256-(grid+.5),axis=1);v=(flow+1)*[720,540]-.5;B=c['poses'][k];kk=c['K'][k];q=(world-B[:3,3])@B[:3,:3];proj=q[:,:2]/np.maximum(q[:,2:],1e-8)*[kk[0,0],kk[1,1]]+kk[:2,2];ok=(conf>.8)&(cycle<1)&(q[:,2]>1)&(np.linalg.norm(proj-v,axis=1)<2)
   for a in np.flatnonzero(ok):observations[a].append((k,v[a]))
  num=0
  for a,obs in enumerate(observations):
   if len(obs)<4 or sum(names[k].startswith('left/') for k,_ in obs)<2 or not any(names[k].startswith('right/') for k,_ in obs):continue
   key=tuple(np.floor(world[a]/.2).astype(int))
   if key not in chosen or len(obs)>len(chosen[key][1]):chosen[key]=(world[a],obs);num+=1
  counts.append({'view':j,'retained_or_replaced':num});print('MULTITRACK',j,num,flush=True)
 rows=list(chosen.values());xyz=np.array([r[0] for r in rows]);offset=[0];vv=[];uv=[]
 for _,obs in rows:
  for k,u in obs:vv.append(k);uv.append(u)
  offset.append(len(vv))
 np.savez_compressed(DEST/'tracks.npz',xyz=xyz,offset=offset,views=vv,uv=uv,names=names);save(DEST/'track_report.json',{'points':len(rows),'observations':len(vv),'track_length_median':float(np.median(np.diff(offset))),'per_view':counts,'LiDAR_used':False});print('TOTAL',len(rows),len(vv),flush=True)
def fit(mode):
 dest=DEST/mode;dest.mkdir(exist_ok=True);rec=pycolmap.Reconstruction(PREV/'dense_bundle/sparse');base=pycolmap.Reconstruction(PREV/'selfcal_focal/sparse');allowed=set(base.points3D);removed=0
 for pid in list(rec.points3D):
  if pid not in allowed:rec.delete_point3D(pid);removed+=1
 original=pycolmap.Reconstruction(SRC/'sparse');test=heldout(original);before=validate(rec,test)
 if mode in ['factory','isotropic']:
  cal=np.load(ROOT/'data/extracted/01-26-15-41-24/calibration.npz');T=cal['T'].ravel()/1000
  for rig in rec.rigs.values():
   for sensor in rig.sensor_ids():
    if not rig.is_ref_sensor(sensor):rig.set_sensor_from_rig(sensor,pycolmap.Rigid3d(pycolmap.Rotation3d(cal['R']),T))
  for im in rec.images.values():
   K=cal['mtx_left' if im.name.startswith('left/') else 'mtx_right'];cam=rec.cameras[im.camera_id]
   if mode=='isotropic':cam.model=pycolmap.CameraModelId.SIMPLE_PINHOLE;cam.params=np.array([(K[0,0]+K[1,1])/2,K[0,2],K[1,2]])
   else:cam.params=np.array([K[0,0],K[1,1],K[0,2],K[1,2]])
 data=np.load(DEST/'tracks.npz');names=data['names'].tolist();ims={im.name:im for im in rec.images.values()};lens=np.diff(data['offset']);added=0
 for n,xyz in enumerate(data['xyz']):
  a,b=data['offset'][n:n+2];els=[]
  for k,u in zip(data['views'][a:b],data['uv'][a:b]):
   im=ims[names[k]];idx=len(im.points2D);im.points2D.append(pycolmap.Point2D(u));els.append(pycolmap.TrackElement(im.image_id,idx))
  rec.add_point3D(xyz,pycolmap.Track(els));added+=1
 cfg=pycolmap.BundleAdjustmentConfig()
 for im in rec.images.values():cfg.add_image(im.image_id)
 cfg.fix_gauge(pycolmap.BundleAdjustmentGauge.TWO_CAMS_FROM_WORLD);opts=pycolmap.BundleAdjustmentOptions();opts.refine_sensor_from_rig=mode=='shared';opts.refine_focal_length=mode in ['shared','isotropic'];opts.refine_principal_point=False;opts.refine_extra_params=False;opts.ceres.loss_function_type=pycolmap.LossFunctionType.SOFT_L1;opts.ceres.loss_function_scale=1;opts.ceres.solver_options.max_num_iterations=180;opts.ceres.solver_options.num_threads=2
 for _ in range(2):
  pycolmap.create_default_bundle_adjuster(opts,cfg,rec).solve();rec.update_point_3d_errors()
  for pid in [pid for pid,p in rec.points3D.items() if not np.isfinite(p.error) or p.error>3.5]:rec.delete_point3D(pid)
 ims={i.name:i for i in rec.images.values()};bs=[]
 for n,im in ims.items():
  right='right/'+n.split('/')[-1]
  if n.startswith('left/') and right in ims:bs.append(np.linalg.norm((ims[right].cam_from_world()*im.cam_from_world().inverse()).translation))
 metric=.1321332142413074/np.median(bs);rec.transform(pycolmap.Sim3d(metric,pycolmap.Rotation3d(),np.zeros(3)));(dest/'sparse').mkdir(exist_ok=True);rec.write(dest/'sparse');np.savez(dest/'cameras.npz',**cameras(rec));report={'mode':mode,'removed_independent2view_points':removed,'added_multiview_points':added,'median_track_length':float(np.median(lens)),'metric_rescale_from_RGB_stereo':metric,'RGB_track_diagnostic_before':before,'RGB_track_diagnostic_after':validate(rec,test),'LiDAR_used':False};save(dest/'report.json',report);print('BA_DONE',report,flush=True)
if __name__=='__main__':
 if sys.argv[1]=='tracks':build_tracks()
 else:fit(sys.argv[1])
