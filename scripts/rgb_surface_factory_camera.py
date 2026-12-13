"""Full factory optical/rig calibration, RGB bundle constraints only."""
import argparse,hashlib,numpy as np,pycolmap
from rgb_surface_common import ROOT,OUT,OLD_CAM,C,CAL,NAMES,save
from rgb_research_selfcal import cameras,validate
def run(fixed=False,rigfree=False):
 rec=pycolmap.Reconstruction(str(OLD_CAM.parent/'sparse'));ims={im.image_id:im for im in rec.images.values()};tests=[]
 for pid,p in rec.points3D.items():
  if p.track.length()<4 or int(hashlib.sha256(str(pid).encode()).hexdigest()[:8],16)%5:continue
  obs=[(ims[e.image_id].name,ims[e.image_id].points2D[e.point2D_idx].xy.copy()) for e in p.track.elements];obs.sort(key=lambda x:(int(x[0].split('/')[-1].split('.')[0]),x[0]));tests.append((pid,obs))
 before=validate(rec,tests)
 for pid,_ in tests:rec.delete_point3D(pid)
 for im in rec.images.values():
  cam=rec.cameras[im.camera_id];k=CAL['mtx_left' if im.name.startswith('left/') else 'mtx_right'];cam.model=pycolmap.CameraModelId.PINHOLE;cam.params=np.array([k[0,0],k[1,1],k[0,2],k[1,2]])
 for rig in rec.rigs.values():
  for sensor in rig.non_ref_sensors:rig.set_sensor_from_rig(sensor,pycolmap.Rigid3d(pycolmap.Rotation3d(CAL['R']),CAL['T'].reshape(3)/1000))
 cfg=pycolmap.BundleAdjustmentConfig()
 for im in rec.images.values():cfg.add_image(im.image_id)
 first=next(im for im in rec.images.values() if im.name==NAMES[0])
 for im in rec.images.values():
  if fixed or im.frame_id==first.frame_id:cfg.set_constant_rig_from_world_pose(im.frame_id)
 if rigfree:cfg.fix_gauge(pycolmap.BundleAdjustmentGauge.TWO_CAMS_FROM_WORLD)
 opts=pycolmap.BundleAdjustmentOptions();opts.refine_sensor_from_rig=rigfree;opts.refine_focal_length=False;opts.refine_principal_point=False;opts.refine_extra_params=False;opts.ceres.solver_options.num_threads=3;opts.ceres.solver_options.max_num_iterations=100
 for scale in [2.,.8]:
  opts.ceres.loss_function_type=pycolmap.LossFunctionType.SOFT_L1;opts.ceres.loss_function_scale=scale;pycolmap.create_default_bundle_adjuster(opts,cfg,rec).solve();rec.update_point_3d_errors()
  for pid in [p.point3D_id if hasattr(p,'point3D_id') else pid for pid,p in rec.points3D.items() if not np.isfinite(p.error) or p.error>5]:rec.delete_point3D(pid)
 restore=1.
 if rigfree:
  tmp=cameras(rec);b=np.median(np.linalg.norm(tmp['poses'][1::2,:3,3]-tmp['poses'][::2,:3,3],axis=1));restore=float(np.linalg.norm(CAL['T'])/1000/b);R=C['poses'][0,:3,:3]@tmp['poses'][0,:3,:3].T;t=C['poses'][0,:3,3]-restore*R@tmp['poses'][0,:3,3];rec.transform(pycolmap.Sim3d(restore,pycolmap.Rotation3d(R),t))
 tag='factory_rigfree' if rigfree else ('factory_posefixed' if fixed else 'factory_fullBA');dest=OUT/'cameras'/tag;dest.mkdir(parents=True,exist_ok=True);(dest/'sparse').mkdir(exist_ok=True);rec.write(str(dest/'sparse'));cs=cameras(rec);assert cs['names'].tolist()==NAMES;np.savez(dest/'cameras.npz',**cs);baseline=np.linalg.norm(cs['poses'][1::2,:3,3]-cs['poses'][::2,:3,3],axis=1);assert np.allclose(baseline,np.linalg.norm(CAL['T'])/1000,rtol=1e-5);save(dest/'report.json',{'method':tag,'LiDAR_used':False,'PatchMatch_used':False,'factory_K_fixed':True,'factory_R_T_fixed':not rigfree,'known_baseline_restoration_scale':restore,'all_camera_poses_fixed':fixed,'RGB_internal_before':before,'RGB_internal_after':validate(rec,tests),'first_left_gauge_fixed':True,'camera_shift_median_m':float(np.median(np.linalg.norm(cs['poses'][::2,:3,3]-C['poses'][::2,:3,3],axis=1))),'heldout_tracks':len(tests),'training_points':len(rec.points3D),'baseline_m':float(np.median(baseline))});print('FACTORY_CAMERA',tag,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--fixed',action='store_true');p.add_argument('--rigfree',action='store_true');a=p.parse_args();run(a.fixed,a.rigfree)
