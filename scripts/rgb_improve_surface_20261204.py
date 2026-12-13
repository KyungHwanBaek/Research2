"""Geometric/photo consistency, metric surface fusion, and graph-cut construction.
No PatchMatch / DensifyPointCloud / LiDAR access in this file.
"""
import json,time,argparse,struct,subprocess,gc
import numpy as np,cv2,open3d as o
from pathlib import Path
from rgb_improve_20261204 import ROOT,OUT,CAM,C,NAMES,save
cv2.setNumThreads(3)
def load(tag):return {int(p.stem):dict(np.load(p)) for p in sorted((OUT/'depths'/tag).glob('[0-9][0-9][0-9].npz'))}
def consistency(tag,photo=False):
 data=load(tag);dest=OUT/'depths'/(tag+('_photo' if photo else '_geo'));dest.mkdir(parents=True,exist_ok=True);rows=[]
 for j,z in data.items():
  d=z['depth'];h,w=d.shape;k=z['K'];P=z['pose'];yy,xx=np.indices(d.shape);rays=np.stack(((xx-k[0,2])/k[0,0],(yy-k[1,2])/k[1,1],np.ones_like(d)),-1);world=(rays*d[...,None])@P[:3,:3].T+P[:3,3];valid=d>0;neighbors=[v for v in data if v%2==0 and v//2!=j//2];neighbors=sorted(neighbors,key=lambda v:np.linalg.norm(data[v]['pose'][:3,3]-P[:3,3]))[:8]
  g=cv2.cvtColor(z['rgb'],cv2.COLOR_RGB2GRAY).astype('float32');mu=cv2.boxFilter(g,-1,(7,7));var=np.maximum(cv2.boxFilter(g*g,-1,(7,7))-mu*mu,0);support=np.zeros(d.shape,'uint8');conflict=np.zeros(d.shape,'uint8');weighted=d.copy();weight=np.ones_like(d)
  for neighbor in neighbors:
   other=data[neighbor];Q=(world-other['pose'][:3,3])@other['pose'][:3,:3];K=other['K'];u=(Q[:,:,0]/np.maximum(Q[:,:,2],1e-6)*K[0,0]+K[0,2]).astype('float32');v=(Q[:,:,1]/np.maximum(Q[:,:,2],1e-6)*K[1,1]+K[1,2]).astype('float32');hh,ww=other['depth'].shape;inside=(Q[:,:,2]>1)&(u>=4)&(u<ww-5)&(v>=4)&(v<hh-5)&valid;sample=cv2.remap(other['depth'],u,v,cv2.INTER_LINEAR);samplevalid=cv2.remap((other['depth']>0).astype('float32'),u,v,cv2.INTER_LINEAR)>.99;tol=.05+.01*Q[:,:,2];agree=inside&samplevalid&(np.abs(sample-Q[:,:,2])<tol);conflict+=inside&samplevalid&(Q[:,:,2]<sample-2*tol)
   # The independent image check rejects repeating/incorrect geometry consensus.
   if photo:
    othergray=cv2.cvtColor(other['rgb'],cv2.COLOR_RGB2GRAY).astype('float32');warped=cv2.remap(othergray,u,v,cv2.INTER_LINEAR);m2=cv2.boxFilter(warped,-1,(7,7));v2=np.maximum(cv2.boxFilter(warped*warped,-1,(7,7))-m2*m2,0);cov=cv2.boxFilter(g*warped,-1,(7,7))-mu*m2;ncc=cov/np.maximum(np.sqrt(var*v2),1e-4);agree&=(ncc>.65)&(var>6.25)&(v2>6.25)
   qother=np.stack(((u-K[0,2])/K[0,0]*sample,(v-K[1,2])/K[1,1]*sample,sample),-1);world2=qother@other['pose'][:3,:3].T+other['pose'][:3,3];back=(world2-P[:3,3])@P[:3,:3];bu=back[:,:,0]/np.maximum(back[:,:,2],1e-6)*k[0,0]+k[0,2];bv=back[:,:,1]/np.maximum(back[:,:,2],1e-6)*k[1,1]+k[1,2];agree&=((bu-xx)**2+(bv-yy)**2<2.25);support+=agree;weighted+=np.where(agree,back[:,:,2],0);weight+=agree
  keep=valid&(support>=2)&(conflict<=1);refined=np.where(keep,weighted/weight,0).astype('float32');np.savez_compressed(dest/f'{j:03d}.npz',**{**z,'depth':refined,'support':support});rows.append({'view':j,'input_pixels':int(valid.sum()),'kept_pixels':int(keep.sum()),'neighbors':neighbors});print('CONSISTENCY',tag,photo,j,rows[-1]['kept_pixels'],flush=True)
 save(dest/'report.json',{'photo':photo,'other_temporal_views':2,'tolerance_m':'.05+.01*z','roundtrip_pixels':1.5,'max_front_conflicts':1,'rows':rows});return dest.name
def fuse(tag,trunc=.24,voxel=.06,left_only=False):
 dest=OUT/'models'/f'{tag}_t{int(trunc*100):02d}'
 if left_only:dest=dest.with_name(dest.name+'_left44')
 dest.mkdir(parents=True,exist_ok=True)
 if (dest/'reconstruction.json').exists():return
 vol=o.pipelines.integration.ScalableTSDFVolume(voxel,trunc,o.pipelines.integration.TSDFVolumeColorType.RGB8);count=0
 for p in sorted((OUT/'depths'/tag).glob('[0-9][0-9][0-9].npz')):
  j=int(p.stem)
  if left_only and j%2:continue
  z=np.load(p);d=z['depth'];h,w=d.shape;k=z['K'];rgbd=o.geometry.RGBDImage.create_from_color_and_depth(o.geometry.Image(z['rgb'].copy()),o.geometry.Image(d.copy()),depth_scale=1,depth_trunc=45,convert_rgb_to_intensity=False);vol.integrate(rgbd,o.camera.PinholeCameraIntrinsic(w,h,k[0,0],k[1,1],k[0,2],k[1,2]),np.linalg.inv(z['pose']));count+=1
 mesh=vol.extract_triangle_mesh();mesh.remove_degenerate_triangles();mesh.remove_unreferenced_vertices();mesh.compute_vertex_normals();o.io.write_triangle_mesh(str(dest/'surface.ply'),mesh);save(dest/'reconstruction.json',{'method':dest.name,'camera':str(CAM),'views':count,'depth_source':tag,'voxel_m':voxel,'truncation_m':trunc,'triangles':len(mesh.triangles),'LiDAR_used':False,'PatchMatch_used':False});print('FUSED',dest.name,len(mesh.triangles),flush=True)
def weighted(tag,trunc=.48):
 dest=OUT/'models'/f'{tag}_weighted_t{int(trunc*100)}';dest.mkdir(parents=True,exist_ok=True);vol=o.pipelines.integration.ScalableTSDFVolume(.06,trunc,o.pipelines.integration.TSDFVolumeColorType.RGB8)
 for path in sorted((OUT/'depths'/tag).glob('[0-9][0-9][0-9].npz')):
  z=np.load(path);d=z['depth'];K=z['K'];h,w=d.shape;measured=z['measured'] if 'measured' in z else np.zeros(d.shape,bool);masks=[d>0,(d>0)&(d<12),(d>0)&(d<6),(d>0)&(d<6),measured& (d>0),measured&(d>0)&(d<12),measured&(d>0)&(d<6)];intrinsic=o.camera.PinholeCameraIntrinsic(w,h,K[0,0],K[1,1],K[0,2],K[1,2]);color=o.geometry.Image(z['rgb'].copy())
  for mask in masks:
   dd=np.where(mask,d,0).astype('float32');rgbd=o.geometry.RGBDImage.create_from_color_and_depth(color,o.geometry.Image(dd),depth_scale=1,depth_trunc=45,convert_rgb_to_intensity=False);vol.integrate(rgbd,intrinsic,np.linalg.inv(z['pose']))
 mesh=vol.extract_triangle_mesh();mesh.remove_degenerate_triangles();mesh.remove_unreferenced_vertices();mesh.compute_vertex_normals();o.io.write_triangle_mesh(str(dest/'surface.ply'),mesh);save(dest/'reconstruction.json',{'method':dest.name,'camera':str(CAM),'depth_source':tag,'voxel_m':.06,'truncation_m':trunc,'triangles':len(mesh.triangles),'weighting':'all1,near12 extra1,near6 extra2,measured extra1,measured-near12 extra1,measured-near6 extra1; no LiDAR','LiDAR_used':False,'PatchMatch_used':False});print('WEIGHTED',dest.name,len(mesh.triangles),flush=True)
def view_order():
 result={}
 with (CAM.parent/'sparse/images.bin').open('rb') as f:
  for j in range(struct.unpack('<Q',f.read(8))[0]):
   f.read(64);name=bytearray()
   while True:
    a=f.read(1)
    if a==b'\0':break
    name+=a
   count=struct.unpack('<Q',f.read(8))[0];f.seek(count*24,1);result[name.decode()]=j
 return result
def graph(tag,support_min=2):
 data=load(tag);order=view_order();folder=OUT/'graph'/tag;folder.mkdir(parents=True,exist_ok=True);records=[];occupied=set();rows=[]
 for j,z in data.items():
  d=z['depth'];yy,xx=np.indices(d.shape);valid=(d>1)&(xx%2==0)&(yy%2==0);y,x=np.where(valid);depth=d[y,x];K=z['K'];P=z['pose'];world=np.c_[(x-K[0,2])/K[0,0]*depth,(y-K[1,2])/K[1,1]*depth,depth]@P[:3,:3].T+P[:3,3];neighbors=sorted([k for k in data if k%2==0 and k//2!=j//2],key=lambda k:np.linalg.norm(data[k]['pose'][:3,3]-P[:3,3]))[:8];supports=np.zeros((len(x),len(neighbors)),bool)
  for ni,k in enumerate(neighbors):
   v=data[k];q=(world-v['pose'][:3,3])@v['pose'][:3,:3];kk=v['K'];uv=q[:,:2]/np.maximum(q[:,2:],1e-6)*[kk[0,0],kk[1,1]]+kk[:2,2];hh,ww=v['depth'].shape;inside=(q[:,2]>1)&(uv[:,0]>=0)&(uv[:,0]<ww-1)&(uv[:,1]>=0)&(uv[:,1]<hh-1);idx=np.rint(uv).astype('int64');sample=v['depth'][np.clip(idx[:,1],0,hh-1),np.clip(idx[:,0],0,ww-1)];supports[:,ni]=inside&(sample>0)&(np.abs(sample-q[:,2])<.06+.012*q[:,2])
  kept=0
  for a in np.flatnonzero(supports.sum(1)>=support_min):
   key=tuple(np.floor(world[a]/.06).astype(int))
   if key in occupied:continue
   occupied.add(key);views=sorted([order[NAMES[j]]]+[order[NAMES[neighbors[k]]] for k in np.flatnonzero(supports[a])]);normal=P[:3,3]-world[a];normal/=np.linalg.norm(normal);rgb=z['rgb'][y[a],x[a]];records.append(struct.pack('<fffBBBfffB',*world[a],*rgb,*normal,len(views))+np.array(views,dtype='<u4').tobytes()+struct.pack('<B',len(views))+np.ones(len(views),dtype='<f4').tobytes());kept+=1
  rows.append({'view':j,'points':kept});print('GRAPH_POINTS',tag,j,kept,flush=True)
 points=folder/'points.ply';header=f'ply\nformat binary_little_endian 1.0\nelement vertex {len(records)}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nproperty float nx\nproperty float ny\nproperty float nz\nproperty list uchar uint view_indices\nproperty list uchar float view_weights\nend_header\n'
 with points.open('wb') as f:
  f.write(header.encode())
  for r in records:f.write(r)
 del records;gc.collect();scene=ROOT/'experiments/rgb_major_recovery_20261124/isotropic_geometry/dense_graphcut/scene.mvs';b=ROOT/'third_party/openmvs';dest=OUT/'models'/(tag+'_graph'+('_s1' if support_min==1 else ''));dest.mkdir(parents=True,exist_ok=True)
 commands=[('mesh',[b/'ReconstructMesh','-i',scene,'-p',points,'-o',folder/'mesh.mvs','-w',folder,'--max-threads','3','--close-holes','10','--smooth','1','--free-space-support','1','--crop-to-roi','0']),('refine',[b/'RefineMesh','-i',scene,'--mesh-file',folder/'mesh.ply','-o',folder/'refined.mvs','-w',folder,'--max-threads','3','--resolution-level','1','--min-resolution','640','--max-views','8','--decimate','1','--close-holes','10','--ensure-edge-size','0','--scales','2','--gradient-step','10.02','--archive-type','2'])]
 for stage,args in commands:
  with (folder/f'{stage}.log').open('w') as log:r=subprocess.run([str(x) for x in args],stdout=log,stderr=subprocess.STDOUT)
  assert r.returncode==0,(stage,r.returncode)
 mesh=o.io.read_triangle_mesh(str(folder/'refined.ply'));mesh.compute_vertex_normals();o.io.write_triangle_mesh(str(dest/'surface.ply'),mesh);save(dest/'reconstruction.json',{'method':dest.name,'camera':str(CAM),'depth_source':tag,'RGB_views':88,'points':len(occupied),'triangles':len(mesh.triangles),'LiDAR_used':False,'PatchMatch_used':False,'commands':[[str(x) for x in args] for _,args in commands]});print('GRAPH_DONE',dest.name,len(mesh.triangles),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['consistency','fuse','graph','weighted']);p.add_argument('--tag',required=True);p.add_argument('--photo',action='store_true');p.add_argument('--trunc',type=float,default=.24);p.add_argument('--left-only',action='store_true');p.add_argument('--support',type=int,default=2);a=p.parse_args()
 if a.stage=='consistency':consistency(a.tag,a.photo)
 elif a.stage=='fuse':fuse(a.tag,a.trunc,left_only=a.left_only)
 elif a.stage=='weighted':weighted(a.tag,a.trunc)
 else:graph(a.tag,a.support)
