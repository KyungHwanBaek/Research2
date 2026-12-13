"""Preserve VGGT's internally coherent camera/depth geometry as a control.

Only one similarity gauge per RGB window is aligned to RGB SfM camera poses.
No sensor points are read, fitted, or used for selection during construction.
"""
from pathlib import Path
import json,time
import numpy as np,open3d as o
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'experiments/rgb_major_recovery_20261124';SRC=BASE/'vggt_pred';CAM=ROOT/'experiments/rgb_research_20261124/dense_bundle/cameras.npz'
def run():
 design={'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'hypothesis':'Replacing predicted camera geometry with SfM cameras may break internally coherent VGGT depths. Preserve predicted K and relative poses, align each whole window to RGB camera centers and orientations, without LiDAR.','input':'All88 RGB in21 overlapping8-photo windows,518x392. OfficialVGGT1B.','fusion':'Confidence>=35percentile;1other internal depth-map support,10cm+3percent tolerance,6cm TSDF,trunc18cm.','evaluation_camera':'The same original RGB master trajectory, as independent-of-LiDAR coordinate reference. Window pose misalignment is part of reconstruction error; do not fit geometry against sensor.'};(SRC/'native_geometry_design.json').write_text(json.dumps(design,indent=2));volume=o.pipelines.integration.ScalableTSDFVolume(.06,.18,o.pipelines.integration.TSDFVolumeColorType.RGB8);counts=[]
 for path in sorted(SRC.glob('batch_*.npz')):
  z=np.load(path);depth=z['depth'];K=z['predicted_K'];poses=z['predicted_poses'].copy();target=z['poses'];scale=float(z['scale']);R=Rotation.from_matrix(target[:,:3,:3]@poses[:,:3,:3].transpose(0,2,1)).mean().as_matrix();center=poses[:,:3,3]*scale@R.T;shift=target[:,:3,3].mean(0)-center.mean(0);poses[:,:3,:3]=R[None]@poses[:,:3,:3];poses[:,:3,3]=center+shift;conf=z['confidence'];masks=(conf>=np.percentile(conf,35,axis=(1,2))[:,None,None])&(depth>1)&(depth<60);h,w=depth.shape[1:];yy,xx=np.indices((h,w))
  for j in range(len(depth)):
   d=depth[j];k=K[j];P=poses[j];world=np.c_[(xx.ravel()-k[0,2])/k[0,0]*d.ravel(),(yy.ravel()-k[1,2])/k[1,1]*d.ravel(),d.ravel()]@P[:3,:3].T+P[:3,3];support=np.zeros(len(world),int)
   for b in range(len(depth)):
    if b==j:continue
    q=(world-poses[b,:3,3])@poses[b,:3,:3];kk=K[b];uv=q[:,:2]/np.maximum(q[:,2:],1e-6)*[kk[0,0],kk[1,1]]+kk[:2,2];valid=(q[:,2]>1)&(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h);u=np.clip(np.rint(uv[:,0]).astype(int),0,w-1);v=np.clip(np.rint(uv[:,1]).astype(int),0,h-1);other=depth[b,v,u];support+=valid&masks[b,v,u]&(np.abs(q[:,2]-other)<(.1+.03*q[:,2]))
   keep=masks[j]&(support.reshape(h,w)>=1);dd=np.where(keep,d,0).astype('float32');rgbd=o.geometry.RGBDImage.create_from_color_and_depth(o.geometry.Image(z['rgb'][j].copy()),o.geometry.Image(dd),depth_scale=1,depth_trunc=60,convert_rgb_to_intensity=False);volume.integrate(rgbd,o.camera.PinholeCameraIntrinsic(w,h,k[0,0],k[1,1],k[0,2],k[1,2]),np.linalg.inv(P));counts.append({'batch':path.stem,'photo':int(z['ids'][j]),'pixels':int(keep.sum())})
  print('VGGT_NATIVE_WINDOW',path.stem,flush=True)
 mesh=volume.extract_triangle_mesh();mesh.compute_vertex_normals();dest=BASE/'models/vggt_predcamera';dest.mkdir(exist_ok=True);o.io.write_triangle_mesh(str(dest/'surface.ply'),mesh);(dest/'reconstruction.json').write_text(json.dumps({'method':'vggt_predcamera','camera':str(CAM),'triangles':len(mesh.triangles),'LiDAR_used':False,'design':design,'view_counts':counts},indent=2));print('NATIVE_DONE',len(mesh.triangles),flush=True)
if __name__=='__main__':run()
