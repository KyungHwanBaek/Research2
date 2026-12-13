#!/usr/bin/env python3
"""Bundle-adjust the RGB stereo reconstruction with a fixed physical camera rig."""
from pathlib import Path
import json,sqlite3
import numpy as np
import pycolmap

root=Path(__file__).resolve().parents[1];out=root/'experiments/student_hall_rgb_20261124';folder=out/'sfm_rig';folder.mkdir(exist_ok=True)
source=root/'experiments/student_hall_refinement_20261027/sfm_full'
ref=np.load(out/'cameras.npz');names=ref['names'].tolist()
rec=pycolmap.Reconstruction(source/'sparse');rec.transform(pycolmap.Sim3d(float(ref['scale']),pycolmap.Rotation3d(),np.zeros(3)))
rigdata=np.load(out/'rgb_stereo_calibration.npz');R,T=rigdata['R'],rigdata['T'].reshape(3)
with sqlite3.connect('file:'+str(source/'database.db')+'?mode=ro',uri=True) as src:
 with sqlite3.connect(folder/'database.db') as dst:
  src.backup(dst)
  dst.execute("UPDATE images SET camera_id=1 WHERE name LIKE 'left/%'")
  dst.execute("UPDATE images SET camera_id=2 WHERE name LIKE 'right/%'")
text_model=folder/'normalized_sparse';text_model.mkdir(exist_ok=True);rec.write_text(text_model)
for extra in ['frames.txt','rigs.txt']:
 path=text_model/extra
 if path.exists():path.unlink()
path=text_model/'images.txt';lines=path.read_text().splitlines();updated=[]
for line in lines:
 fields=line.split()
 if len(fields)>=10 and fields[9].startswith(('left/','right/')):
  fields[8]='1' if fields[9].startswith('left/') else '2';line=' '.join(fields)
 updated.append(line)
path.write_text('\n'.join(updated)+'\n');rec=pycolmap.Reconstruction(text_model)
left=pycolmap.RigConfigCamera(ref_sensor=True,image_prefix='left/')
right=pycolmap.RigConfigCamera(ref_sensor=False,image_prefix='right/',cam_from_rig=pycolmap.Rigid3d(pycolmap.Rotation3d(R),T))
with pycolmap.Database.open(folder/'database.db') as db:pycolmap.apply_rig_config([pycolmap.RigConfig(cameras=[left,right])],db,rec)
config=pycolmap.BundleAdjustmentConfig()
for im in rec.images.values():config.add_image(im.image_id)
first=min(rec.images.values(),key=lambda im:im.name);config.set_constant_rig_from_world_pose(first.frame_id)
for rig in rec.rigs.values():
 for sensor in rig.non_ref_sensors:config.set_constant_sensor_from_rig_pose(sensor)
options=pycolmap.BundleAdjustmentOptions();options.refine_focal_length=False;options.refine_principal_point=False;options.refine_extra_params=False;options.refine_sensor_from_rig=False
options.ceres.loss_function_type=pycolmap.LossFunctionType.SOFT_L1;options.ceres.loss_function_scale=1.;options.ceres.solver_options.max_num_iterations=150;options.ceres.solver_options.num_threads=4
before=rec.compute_mean_reprojection_error();summary=pycolmap.create_default_bundle_adjuster(options,config,rec).solve();rec.update_point_3d_errors()
# A stereo constraint can make a small number of previously valid tracks
# degenerate. Remove RGB reprojection outliers before a second robust solve.
removed=[]
for solve in range(2):
 bad=[pid for pid,p in rec.points3D.items() if not np.isfinite(p.error) or p.error>4]
 removed.append(len(bad))
 for pid in bad:rec.delete_point3D(pid)
 if solve==0:
  pycolmap.create_default_bundle_adjuster(options,config,rec).solve();rec.update_point_3d_errors()
rec.write(folder)
byname={im.name:im for im in rec.images.values()};poses=[];ks=[]
for name in names:
 im=byname[name];E=np.eye(4);E[:3]=im.cam_from_world().matrix();poses.append(np.linalg.inv(E));ks.append(rec.cameras[im.camera_id].calibration_matrix())
np.savez(out/'cameras_rig.npz',names=names,poses=poses,K=ks,scale=1.)
report={'method':'Fixed RGB-calibrated stereo rig bundle adjustment','images':len(names),'physical_baseline_m':float(np.linalg.norm(T)),'mean_reprojection_before_px':float(before),'mean_reprojection_after_px':float(rec.compute_mean_reprojection_error()),'removed_bad_tracks':removed,'rig_calibration':'RGB-only epipolar fit; factory stereo baseline magnitude','source':'Original RGB-only SfM'}
(folder/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
