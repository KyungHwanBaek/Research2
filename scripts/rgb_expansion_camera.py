"""Metric stereo BA from long RGB tracks; no sensor data or PatchMatch."""
import argparse,time,hashlib,numpy as np,pycolmap
from rgb_expansion_common import ROOT,OUT,OLD_CAM,C,CAL,NAMES,save
from rgb_research_selfcal import cameras,validate
def fit(mode):
 rec=pycolmap.Reconstruction(str(OLD_CAM.parent/'sparse'));images={im.image_id:im for im in rec.images.values()};original=pycolmap.Reconstruction(str(ROOT/'experiments/student_hall_refinement_20261027/sfm_full/sparse'));sift_ids=set(original.points3D);selected=[];tests=[];counts={name:0 for name in NAMES};angles=[]
 for pid,p in rec.points3D.items():
  if pid not in sift_ids:continue
  obs=[images[e.image_id] for e in p.track.elements];times={int(x.name.split('/')[-1].split('.')[0]) for x in obs}
  if len(obs)<5 or len(times)<3 or p.error>2 or len({x.name.split('/')[0] for x in obs})<2:continue
  centers=np.array([im.projection_center() for im in obs]);rays=p.xyz-centers;rays/=np.linalg.norm(rays,axis=1)[:,None];angle=np.rad2deg(np.arccos(np.clip((rays@rays.T).min(),-1,1)))
  if angle<1:continue
  if int(hashlib.sha256(str(pid).encode()).hexdigest()[:8],16)%5==0:
   observations=[(images[e.image_id].name,images[e.image_id].points2D[e.point2D_idx].xy.copy()) for e in p.track.elements];observations.sort(key=lambda x:(int(x[0].split('/')[-1].split('.')[0]),x[0]));tests.append((pid,observations))
  else:
   selected.append(pid);angles.append(angle)
   for im in obs:counts[im.name]+=1
 before=validate(rec,tests);allowed=set(selected)
 for pid in list(rec.points3D):
  if pid not in allowed:rec.delete_point3D(pid)
 assert min(counts.values())>=20,min(counts.values())
 if mode in ['long_factory','factory_prior']:
  for im in rec.images.values():
   cam=rec.cameras[im.camera_id];K=CAL['mtx_left' if im.name.startswith('left/') else 'mtx_right'];cam.model=pycolmap.CameraModelId.PINHOLE;cam.params=np.array([K[0,0],K[1,1],K[0,2],K[1,2]])
 cfg=pycolmap.BundleAdjustmentConfig()
 for im in rec.images.values():cfg.add_image(im.image_id)
 first=next(im for im in rec.images.values() if im.name==NAMES[0]);cfg.set_constant_rig_from_world_pose(first.frame_id)
 opts=pycolmap.BundleAdjustmentOptions();opts.refine_sensor_from_rig=False;opts.refine_focal_length=mode=='long_focal';opts.refine_principal_point=False;opts.refine_extra_params=False;opts.ceres.solver_options.num_threads=3
 priors=[]
 if mode in ['long_prior','factory_prior']:
  by_name={im.name:im for im in rec.images.values()}
  for j,name in enumerate(NAMES):
   if not name.startswith('left/'):continue
   pr=pycolmap.PosePrior();pr.corr_data_id=by_name[name].data_id;pr.position=C['poses'][j,:3,3];pr.position_covariance=np.eye(3)*.3**2;pr.coordinate_system=pycolmap.PosePriorCoordinateSystem.CARTESIAN;priors.append(pr)
  prior_opts=pycolmap.PosePriorBundleAdjustmentOptions();prior_opts.ceres.prior_position_loss_function_type=pycolmap.LossFunctionType.CAUCHY;prior_opts.ceres.prior_position_loss_scale=2.
 iterations=[];start=time.time()
 for loss,scale,iters in [(pycolmap.LossFunctionType.HUBER,2.,80),(pycolmap.LossFunctionType.CAUCHY,.7,120)]:
  opts.ceres.loss_function_type=loss;opts.ceres.loss_function_scale=scale;opts.ceres.solver_options.max_num_iterations=iters;adjuster=pycolmap.create_pose_prior_bundle_adjuster(opts,prior_opts,cfg,priors,rec) if priors else pycolmap.create_default_bundle_adjuster(opts,cfg,rec);adjuster.solve();rec.update_point_3d_errors();bad=[pid for pid,p in rec.points3D.items() if not np.isfinite(p.error) or p.error>3];iterations.append({'loss':str(loss),'removed':len(bad)})
  for pid in bad:rec.delete_point3D(pid)
 cs=cameras(rec);bs=np.array([np.linalg.norm(cs['poses'][j+1,:3,3]-cs['poses'][j,:3,3]) for j in range(0,len(NAMES),2)]);metric_restore=float(np.linalg.norm(CAL['T'])/1000/np.median(bs));align=C['poses'][0,:3,:3]@cs['poses'][0,:3,:3].T;translation=C['poses'][0,:3,3]-metric_restore*align@cs['poses'][0,:3,3];rec.transform(pycolmap.Sim3d(metric_restore,pycolmap.Rotation3d(align),translation))
 dest=OUT/'cameras'/(mode+'_validated');dest.mkdir(parents=True,exist_ok=True);(dest/'sparse').mkdir(exist_ok=True);rec.write(str(dest/'sparse'));cs=cameras(rec);np.savez(dest/'cameras.npz',**cs);assert cs['names'].tolist()==NAMES
 baseline=np.array([np.linalg.norm(cs['poses'][j+1,:3,3]-cs['poses'][j,:3,3]) for j in range(0,len(NAMES),2)]);assert np.allclose(baseline,np.linalg.norm(CAL['T'])/1000,rtol=1e-5);after=validate(rec,tests);shifts=np.linalg.norm(cs['poses'][:,:3,3]-C['poses'][:,:3,3],axis=1)
 report={'mode':mode,'RGB_only':True,'PatchMatch_used':False,'selected_training_points':len(selected),'remaining_training_points':len(rec.points3D),'heldout_tracks':len(tests),'holdout_rule':'SHA256(pointID) mod5; prior ID-modulus splits were sparse because old BA had already removed those IDs. Initial poses historically estimated on scene, so internal validation only.','RGB_position_prior_sigma_m':.3 if priors else None,'restore_known_RGB_baseline_scale':metric_restore,'minimum_training_observations_per_view':min(counts.values()),'parallax_deg_median':float(np.median(angles)),'first_camera_fixed':NAMES[0],'baseline_median_m':float(np.median(baseline)),'focal_left':float(cs['K'][0,0,0]),'focal_right':float(cs['K'][1,0,0]),'camera_center_change_median_m':float(np.median(shifts)),'camera_center_change_max_m':float(shifts.max()),'RGB_heldout_before':before,'RGB_heldout_after':after,'iterations':iterations,'seconds':time.time()-start};save(dest/'report.json',report);print('BA_DONE',report,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['long_fixed','long_factory','long_focal','long_prior','factory_prior']);a=p.parse_args();fit(a.mode)
