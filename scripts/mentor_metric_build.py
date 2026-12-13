"""Observed-support filtering and matched TSDF, without hole completion."""
import argparse,gc,numpy as np,cv2,open3d as o
from scipy.spatial import cKDTree
from mentor_metric_common import ROOT,OUT,CAM,C,NAMES,save
def support():
 source=OUT/'depths/map_native_sim3';assert (source/'alignment.json').exists();data={int(p.stem):dict(np.load(p)) for p in source.glob('[0-9][0-9][0-9].npz')};folder=OUT/'depths/map_native_sim3_supported';folder.mkdir(exist_ok=True);rows=[]
 for j,z in data.items():
  if j%2:continue
  d=z['depth'];K=z['K'];P=z['pose'];h,w=d.shape;yy,xx=np.indices((h,w));rays=np.stack(((xx-K[0,2])/K[0,0],(yy-K[1,2])/K[1,1],np.ones((h,w))),-1);world=(rays*d[...,None])@P[:3,:3].T+P[:3,3];neighbors=sorted([n for n in data if n%2==0 and n!=j],key=lambda n:np.linalg.norm(data[n]['pose'][:3,3]-P[:3,3]))[:8];count=np.zeros(d.shape,'uint8')
  for n in neighbors:
   v=data[n];q=(world-v['pose'][:3,3])@v['pose'][:3,:3];k=v['K'];u=(q[:,:,0]/np.maximum(q[:,:,2],1e-8)*k[0,0]+k[0,2]).astype('float32');vv=(q[:,:,1]/np.maximum(q[:,:,2],1e-8)*k[1,1]+k[1,2]).astype('float32');hh,ww=v['depth'].shape;inside=(d>1)&(q[:,:,2]>1)&(u>=1)&(u<ww-2)&(vv>=1)&(vv<hh-2);other=cv2.remap(v['depth'],u,vv,cv2.INTER_LINEAR);valid=cv2.remap((v['depth']>0).astype('float32'),u,vv,cv2.INTER_LINEAR)>.99;count+=inside&valid&(np.abs(other-q[:,:,2])<.1+.02*q[:,:,2])
  keep=(d>1)&(count>=2);np.savez_compressed(folder/f'{j:03d}.npz',**{**z,'depth':np.where(keep,d,0).astype('float32'),'support':count});rows.append({'view':j,'input_pixels':int((d>0).sum()),'retained_pixels':int(keep.sum())});print('OBSERVED_SUPPORT',j,rows[-1]['retained_pixels'],flush=True)
 save(folder/'alignment.json',{'method':'Native all-camera Sim3 plus>=2 other timestamps within10cm+2% depth','LiDAR_used':False,'hole_filling':False,'rows':rows})
def images(case):
 if case.startswith('map_'):
  folder=OUT/'depths'/case;assert (folder/'alignment.json').exists()
  for p in sorted(folder.glob('[0-9][0-9][0-9].npz')):
   if int(p.stem)%2:continue
   z=dict(np.load(p));yield z
 else:
  checkpoint,quality=case.removeprefix('raft_').rsplit('_',1);folder=OUT/('raft_'+checkpoint);import json
  assert json.loads((folder/'inference.json').read_text())['complete']
  for p in sorted(folder.glob('[0-9][0-9][0-9].npz')):
   z=dict(np.load(p));valid=(z['depth']>0)&(z['lr_error']<(1.5 if quality=='standard' else .5))
   if quality=='strict':valid&=(z['photo_ncc']>.6)&(z['texture_variance']>9)
   z['depth']=np.where(valid,z['depth'],0).astype('float32');yield z
def build(case):
 dest=OUT/'models'/case;dest.mkdir(parents=True,exist_ok=True);volume=o.pipelines.integration.ScalableTSDFVolume(.06,.24,o.pipelines.integration.TSDFVolumeColorType.RGB8);points=[];views=0
 for z in images(case):
  d=z['depth'];K=z['K'];h,w=d.shape;rgbd=o.geometry.RGBDImage.create_from_color_and_depth(o.geometry.Image(z['rgb'].copy()),o.geometry.Image(d.copy()),depth_scale=1,depth_trunc=45,convert_rgb_to_intensity=False);volume.integrate(rgbd,o.camera.PinholeCameraIntrinsic(w,h,K[0,0],K[1,1],K[0,2],K[1,2]),np.linalg.inv(z['pose']));yy,xx=np.indices(d.shape);y,x=np.where((d>1)&(yy%3==0)&(xx%3==0));depth=d[y,x];q=np.c_[(x-K[0,2])/K[0,0]*depth,(y-K[1,2])/K[1,1]*depth,depth];points.append(q@z['pose'][:3,:3].T+z['pose'][:3,3]);views+=1
 assert views==44;mesh=volume.extract_triangle_mesh();del volume;gc.collect();before=len(mesh.triangles)
 if before:
  cloud=o.geometry.PointCloud(o.utility.Vector3dVector(np.concatenate(points))).voxel_down_sample(.05);tree=cKDTree(np.asarray(cloud.points));verts=np.asarray(mesh.vertices);tri=np.asarray(mesh.triangles);centers=verts[tri].mean(1);dist,_=tree.query(centers,workers=3);mesh.remove_triangles_by_mask(dist>.12);mesh.remove_unreferenced_vertices();mesh.remove_degenerate_triangles();mesh.compute_vertex_normals()
 assert len(mesh.triangles)>0;assert o.io.write_triangle_mesh(str(dest/'surface.ply'),mesh);save(dest/'construction.json',{'method':case,'camera':str(CAM),'LiDAR_used':False,'PatchMatch_used':False,'DensifyPointCloud_used':False,'explicit_hole_completion':False,'left_depth_views':44,'voxel_m':.06,'TSDF_truncation_m':.24,'face_support_distance_max_m':.12,'triangles_before_observation_pruning':before,'triangles':len(mesh.triangles),'pipeline_note':'Accuracy-first partial surface, gaps retained. New candidates use same fusion/support settings; previous best uses its own completed pipeline and is a separate reference.'});print('BUILT',case,len(mesh.triangles),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('case');a=p.parse_args();support() if a.case=='support' else build(a.case)
