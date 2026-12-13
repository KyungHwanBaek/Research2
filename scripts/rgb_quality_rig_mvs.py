#!/usr/bin/env python3
"""Controlled learned-SfM experiment: same 90 photos, fixed stereo rig vs free poses."""
from pathlib import Path
import argparse,json,subprocess,time
import numpy as np
root=Path(__file__).resolve().parents[1];out=root/'experiments/student_hall_rgb_20261124';folder=out/'learned_rig_mvs'

def prepare():
 import pycolmap
 folder.mkdir(exist_ok=True)
 report=json.loads((out/'learned_sfm/sfm_report.json').read_text());candidate=max((m for m in report['all_components'] if m['mode']=='rig'),key=lambda m:m['student_hall_RGB_images'])
 rec=pycolmap.Reconstruction(root/candidate['path']);byname={im.name:im for im in rec.images.values()};names=sorted(byname,key=lambda n:(int(Path(n).stem),n));poses=[];intrinsics=[]
 assert set(names)==set(np.load(out/'cameras_learned.npz')['names'].tolist()),'Different photo sets; cannot call this a camera-constraint control'
 for name in names:
  im=byname[name];E=np.eye(4);E[:3]=im.cam_from_world().matrix();poses.append(np.linalg.inv(E));intrinsics.append(rec.cameras[im.camera_id].calibration_matrix())
 np.savez(out/'cameras_learned_rig.npz',names=names,poses=poses,K=intrinsics,scale=1.)
 (folder/'colmap/sparse').mkdir(exist_ok=True,parents=True);rec.write(folder/'colmap/sparse')
 if not (folder/'colmap/images').exists():(folder/'colmap/images').symlink_to(root/'experiments/student_hall_refinement_20261027/sfm_full/images',target_is_directory=True)
 (out/'camera_constraint_experiment.json').write_text(json.dumps({'hypothesis':'Known stereo baseline can improve metric geometry even when RGB reprojection error increases. Compare fixed rig and free poses with identical registered photos, intrinsics, MVS parameters.','registered_photos':len(names),'photo_sets_identical':True,'fixed_rig_reprojection_px':candidate['mean_reprojection_px'],'free_reprojection_px':report['selected']['mean_reprojection_px'],'LiDAR_accessed':False},indent=2))

def run():
 stages=[]
 def command(label,args):
  t=time.time()
  with (out/'logs'/f'learned_rig_{label}.log').open('w') as log:p=subprocess.run([str(x) for x in args],stdout=log,stderr=subprocess.STDOUT)
  stages.append({'stage':label,'exit_code':p.returncode,'seconds':time.time()-t,'command':[str(x) for x in args]});(folder/'run.json').write_text(json.dumps(stages,indent=2));print(label,p.returncode,flush=True)
  if p.returncode:raise RuntimeError(label)
 folder.mkdir(exist_ok=True)
 command('prepare',[root/'.venv/bin/python',Path(__file__).resolve(),'prepare'])
 b=root/'third_party/openmvs'
 command('import',[b/'InterfaceCOLMAP','-i',folder/'colmap','-o',folder/'scene.mvs','--image-folder',folder/'colmap/images','--max-threads','3'])
 command('dense',[b/'DensifyPointCloud','-i',folder/'scene.mvs','-o',folder/'scene_dense.mvs','-w',folder,'--resolution-level','0','--max-resolution','960','--min-resolution','640','--number-views','8','--number-views-fuse','2','--iters','4','--geometric-iters','2','--max-threads','3','--estimate-roi','0','--crop-to-roi','0','--tower-mode','0'])
 command('mesh',[b/'ReconstructMesh','-i',folder/'scene_dense.mvs','-o',folder/'scene_mesh.mvs','-w',folder,'--max-threads','3','--close-holes','10','--smooth','1','--free-space-support','1','--crop-to-roi','0'])
 command('refine',[b/'RefineMesh','-i',folder/'scene_dense.mvs','--mesh-file',folder/'scene_mesh.ply','-o',folder/'scene_refined.mvs','-w',folder,'--resolution-level','1','--min-resolution','640','--max-views','8','--decimate','1','--close-holes','10','--ensure-edge-size','0','--scales','2','--gradient-step','20.04','--max-threads','3','--archive-type','2'])
 import open3d as o3d
 from scipy.spatial import cKDTree
 mesh=o3d.io.read_triangle_mesh(str(folder/'scene_refined.ply'))
 if not mesh.has_vertex_colors():
  cloud=o3d.io.read_point_cloud(str(folder/'scene_dense.ply'));_,ids=cKDTree(np.asarray(cloud.points)).query(np.asarray(mesh.vertices),workers=3);mesh.vertex_colors=o3d.utility.Vector3dVector(np.asarray(cloud.colors)[ids])
 mesh.compute_vertex_normals();dest=out/'models/mvs_learned_rig';dest.mkdir(exist_ok=True)
 o3d.io.write_triangle_mesh(str(dest/'surface.ply'),mesh)
 (dest/'reconstruction.json').write_text(json.dumps({'method':'Learned SfM with fixed physical stereo rig → OpenMVS 960px','RGB_images_considered':96,'registered_RGB_images':90,'triangles':len(mesh.triangles),'native_scale':1.,'stages':stages},indent=2))
 del mesh
 command('preview',[root/'.venv-mesh312/bin/python','scripts/rgb_quality_deliver.py','preview','--method','mvs_learned_rig'])
 p=out/'pending_rgb_jobs.json';pending=json.loads(p.read_text());pending['learned_rig']=False;p.write_text(json.dumps(pending))

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','run']);args=parser.parse_args();globals()[args.stage]()
