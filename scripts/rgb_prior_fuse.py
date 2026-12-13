"""Surface construction from public depth priors; target LiDAR intentionally absent."""
import sys,cv2,numpy as np,open3d as o
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from rgb_prior_common import *
def anchors():
 import pycolmap
 rec=pycolmap.Reconstruction(CAM.parent/'sparse');c=np.load(CAM);images={im.name:im for im in rec.images.values()}
 for j,n in enumerate(c['names']):
  uv=[];dep=[];ids=[]
  for p in images[n].points2D:
   if not p.has_point3D():continue
   q=rec.points3D[p.point3D_id]
   if q.error>2 or len(q.track.elements)<3:continue
   z=((q.xyz-c['poses'][j,:3,3])@c['poses'][j,:3,:3])[2]
   if 1<z<60:uv.append(p.xy);dep.append(z);ids.append(p.point3D_id)
  target=BASE/'anchors'/f'{j:03d}.npz';target.parent.mkdir(exist_ok=True);np.savez_compressed(target,uv=np.array(uv).reshape(-1,2),depth=dep,ids=ids)
 print('ANCHORS_COMPLETE',len(c['names']),flush=True)
def prepare(source):
 c=np.load(CAM);data={};folder=BASE/source;diagnostics=[];grid=(512,384)
 for p in sorted(folder.glob('batch_*.npz')):
  z=np.load(p)
  for k,j in enumerate(z['ids']):data.setdefault(int(j),[]).append(z['depth'][k])
 assert len(data)==88,(source,len(data))
 for j,items in data.items():
  dep=cv2.resize(np.median(np.array(items),axis=0),grid,interpolation=cv2.INTER_AREA);K=c['K'][j].copy();K[0]*=grid[0]/1440;K[1]*=grid[1]/1080;rgb=cv2.resize(cv2.imread(str(IMAGES/c['names'][j]))[:,:,::-1],grid);a=np.load(BASE/'anchors'/f'{j:03d}.npz');uv=a['uv']*np.array(grid)/[1440,1080];sample=cv2.remap(dep,uv[:,0].astype('float32').reshape(-1,1),uv[:,1].astype('float32').reshape(-1,1),cv2.INTER_LINEAR).ravel();target=a['depth'];train=(a['ids']%5!=0)&(sample>1)&(sample<80);test=(a['ids']%5==0)&(sample>1)&(sample<80);coef=[1.,0.]
  if train.sum()>=30:
   fit=least_squares(lambda v:(v[0]/sample[train]+v[1]-1/target[train])*target[train],coef,bounds=([.2,-.15],[5,.15]),loss='soft_l1',f_scale=.1);coef=fit.x
  corrected=1/np.maximum(coef[0]/np.maximum(dep,1e-4)+coef[1],1e-4);diagnostics.append({'view':j,'fit_points':int(train.sum()),'test_points':int(test.sum()),'coefficients':list(coef),'test_relative_raw':float(np.median(np.abs(sample[test]-target[test])/target[test])) if test.any() else None,'test_relative_corrected':float(np.median(np.abs(1/(coef[0]/sample[test]+coef[1])-target[test])/target[test])) if test.any() else None})
  for mode,d in [('raw',dep),('anchor',corrected)]:
   out=folder/mode;out.mkdir(exist_ok=True);np.savez_compressed(out/f'{j:03d}.npz',depth=d.astype('float32'),K=K,pose=c['poses'][j],rgb=rgb)
 save(folder/'RGB_anchor_diagnostic.json',{'points':'RGB-only SfM tracks,80%fit20%internal diagnostic, not independent camera test','per_view':diagnostics})
 print('PRIOR_DEPTHS_PREPARED',source,len(data),flush=True)
def fuse(source,mode='anchor',setting='strict'):
 config={'strict':(2,.10,.03,.06,.18),'loose':(1,.20,.08,.06,.24)}[setting];minsupport,abstol,reltol,voxel,trunc=config;name=source+'_'+mode+'_'+setting;folder=BASE/source/mode;data={int(p.stem):dict(np.load(p)) for p in folder.glob('*.npz')};vol=o.pipelines.integration.ScalableTSDFVolume(voxel,trunc,o.pipelines.integration.TSDFVolumeColorType.RGB8);counts=[]
 for j,z in sorted(data.items()):
  d,K,P=z['depth'],z['K'],z['pose'];h,w=d.shape;y,x=np.indices(d.shape);valid=np.isfinite(d)&(d>1)&(d<60);world=np.c_[(x.ravel()-K[0,2])/K[0,0]*d.ravel(),(y.ravel()-K[1,2])/K[1,1]*d.ravel(),d.ravel()]@P[:3,:3].T+P[:3,3];near=sorted([k for k in data if k!=j],key=lambda k:np.linalg.norm(data[k]['pose'][:3,3]-P[:3,3]))[:10];support=np.zeros(len(world),int);temporal=np.zeros(len(world),bool)
  for k in near:
   v=data[k];q=(world-v['pose'][:3,3])@v['pose'][:3,:3];kk=v['K'];uv=q[:,:2]/np.maximum(q[:,2:],1e-6)*[kk[0,0],kk[1,1]]+kk[:2,2];inside=(q[:,2]>1)&(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h);u=np.clip(np.rint(uv[:,0]).astype(int),0,w-1);vv=np.clip(np.rint(uv[:,1]).astype(int),0,h-1);other=v['depth'][vv,u];good=inside&(other>1)&(other<60)&(np.abs(q[:,2]-other)<abstol+reltol*q[:,2]);support+=good
   if j//2!=k//2:temporal|=good
  keep=valid&(support.reshape(h,w)>=minsupport)&temporal.reshape(h,w);out=BASE/name/'depth';out.mkdir(parents=True,exist_ok=True);dd=np.where(keep,d,0).astype('float32');np.savez_compressed(out/f'{j:03d}.npz',depth=dd,K=K,pose=P,rgb=z['rgb']);rgbd=o.geometry.RGBDImage.create_from_color_and_depth(o.geometry.Image(z['rgb'].copy()),o.geometry.Image(dd),depth_scale=1,depth_trunc=60,convert_rgb_to_intensity=False);vol.integrate(rgbd,o.camera.PinholeCameraIntrinsic(w,h,K[0,0],K[1,1],K[0,2],K[1,2]),np.linalg.inv(P));counts.append({'view':j,'kept':int(keep.sum())})
 mesh=vol.extract_triangle_mesh();mesh.remove_degenerate_triangles();mesh.remove_unreferenced_vertices();mesh.compute_vertex_normals();pc=vol.extract_point_cloud();dest=BASE/'models'/name;dest.mkdir(exist_ok=True);assert len(mesh.triangles)>0;o.io.write_triangle_mesh(str(dest/'surface.ply'),mesh);o.io.write_point_cloud(str(BASE/name/'dense.ply'),pc);save(dest/'reconstruction.json',{'method':name,'camera':str(CAM),'triangles':len(mesh.triangles),'source':source,'depth_mode':mode,'fusion_parameters':dict(support=minsupport,absolute_m=abstol,relative=reltol,voxel_m=voxel,trunc_m=trunc),'require_other_capture':True,'per_view':counts,'LiDAR_used':False});print('PRIOR_FUSED',name,len(mesh.triangles),flush=True)
def graft(source):
 import rgb_mvs_complement as m
 m.BASE=BASE;m.BASEM=PREVIOUS/'models/isotropic_rgb_graphcut/surface.ply';m.graft(source);p=BASE/'models'/(source+'_graft')/'reconstruction.json';r=json.loads(p.read_text());r['camera']=str(CAM);r['baseline']='C26 isotropic RGB';save(p,r)
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
