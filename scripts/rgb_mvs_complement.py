"""Combine independent RGB MVS depths with learned multi-ray RGB structure."""
from pathlib import Path
import json,sys,time,struct,subprocess
import numpy as np,cv2,open3d as o
from scipy.spatial import cKDTree
from rgb_quality_geometry import read_dmap
from rgb_followup_variables import view_order

ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'experiments/rgb_major_recovery_20261124';PREV=ROOT/'experiments/rgb_research_20261124';SRC=ROOT/'experiments/student_hall_refinement_20261027/sfm_full/images';B=ROOT/'third_party/openmvs';BASEM=ROOT/'experiments/rgb_followup_20261124/models/support1/surface.ply';BASEP=ROOT/'experiments/rgb_followup_20261124/points_s1_v0.06.ply'
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2))
def graft(source):
 """Only add new MVS triangles supported throughout by its RGB MVS points."""
 case=source+'_graft';folder=BASE/'models'/case;folder.mkdir(exist_ok=True);base=o.io.read_triangle_mesh(str(BASEM));m=o.io.read_triangle_mesh(str(BASE/'models'/source/'surface.ply'));pc=o.io.read_point_cloud(str(BASE/source/'dense.ply'));v=np.asarray(m.vertices);t=np.asarray(m.triangles);scene=o.t.geometry.RaycastingScene(nthreads=2);scene.add_triangles(o.t.geometry.TriangleMesh.from_legacy(base));tree=cKDTree(np.asarray(pc.points));keep=[]
 for start in range(0,len(t),50000):
  inds=np.arange(start,min(start+50000,len(t)));q=v[t[inds]];edge=np.maximum.reduce([np.linalg.norm(q[:,a]-q[:,b],axis=1) for a,b in [(0,1),(1,2),(2,0)]]);center=q.mean(1);distance=scene.compute_distance(o.core.Tensor(center.astype('float32')),nthreads=2).numpy();ok=(edge<=.8)&(distance>.12);ii=inds[ok];q=q[ok]
  if not len(ii):continue
  samples=np.concatenate([q,(q[:,0:1]+q[:,1:2])/2,(q[:,1:2]+q[:,2:3])/2,(q[:,2:3]+q[:,0:1])/2,q.mean(1,keepdims=True)],1);dist,_=tree.query(samples.reshape(-1,3),workers=2);keep.extend(ii[(dist.reshape(-1,7)<=.2).all(1)].tolist())
 patch=o.geometry.TriangleMesh(o.utility.Vector3dVector(v),o.utility.Vector3iVector(t[keep]));patch.vertex_colors=m.vertex_colors;patch.remove_unreferenced_vertices();result=base+patch;result.compute_vertex_normals();o.io.write_triangle_mesh(str(folder/'surface.ply'),result);save(folder/'reconstruction.json',{'method':case,'camera':str(PREV/'dense_bundle/cameras.npz'),'source':source,'triangles':len(result.triangles),'added_triangles':len(keep),'support':'All7 triangle samples<=20cm from fresh RGB MVS fused points;maxedge80cm;centroid>12cm from baseline. Unmodified original mesh elsewhere.','LiDAR_used':False});print('MVS_GRAFT',case,len(keep),flush=True)
def joint(source):
 case=source+'_joint';folder=BASE/case;folder.mkdir(exist_ok=True);dest=BASE/'models'/case;dest.mkdir(exist_ok=True);cv2.setNumThreads(2);order=view_order();c=np.load(PREV/'dense_bundle/cameras.npz');names=c['names'].tolist();data={}
 for path in sorted((BASE/source).glob('depth*.dmap')):
  name,d,confidence,K,P=read_dmap(path);name='/'.join(Path(name).parts[-2:]);j=names.index(name);data[j]={'depth':d,'K':K,'pose':P,'name':name}
 assert len(data)==88,(source,len(data))
 cloud=o.io.read_point_cloud(str(BASEP));oldpoints=np.asarray(cloud.points);occupied=set(map(tuple,np.floor(oldpoints/.06).astype(int)));records=[];counts=[]
 for j,z in sorted(data.items()):
  if not z['name'].startswith('left/'):continue
  d,K,P=z['depth'],z['K'],z['pose'];yy,xx=np.indices(d.shape);step=2 if d.shape[1]<=960 else 3;ok=(d>1)&(d<60)&(yy%step==0)&(xx%step==0);y,x=np.where(ok);dd=d[ok];world=np.c_[(x-K[0,2])/K[0,0]*dd,(y-K[1,2])/K[1,1]*dd,dd]@P[:3,:3].T+P[:3,3];neigh=sorted([k for k in data if k!=j],key=lambda k:np.linalg.norm(data[k]['pose'][:3,3]-P[:3,3]))[:10];support=np.zeros((len(world),len(neigh)),bool)
  for ki,k in enumerate(neigh):
   v=data[k];q=(world-v['pose'][:3,3])@v['pose'][:3,:3];kk=v['K'];uv=q[:,:2]/np.maximum(q[:,2:],1e-6)*[kk[0,0],kk[1,1]]+kk[:2,2];h,w=v['depth'].shape;inside=(q[:,2]>1)&(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h);u=np.clip(np.rint(uv[:,0]).astype(int),0,w-1);vv=np.clip(np.rint(uv[:,1]).astype(int),0,h-1);other=v['depth'][vv,u];support[:,ki]=inside&(other>0)&(np.abs(q[:,2]-other)<(.1+.03*q[:,2]))
  im=cv2.resize(cv2.imread(str(SRC/z['name'])),(d.shape[1],d.shape[0]));different=np.array([Path(names[k]).name!=Path(names[j]).name for k in neigh]);valid=(support.sum(1)>=2)&support[:,different].any(1);kept=0
  for a in np.flatnonzero(valid):
   key=tuple(np.floor(world[a]/.06).astype(int))
   if key in occupied:continue
   occupied.add(key);views=sorted([order[names[j]]]+[order[names[neigh[k]]] for k in np.flatnonzero(support[a])]);normal=P[:3,3]-world[a];normal/=np.linalg.norm(normal);rgb=im[y[a],x[a],::-1];records.append(struct.pack('<fffBBBfffB',*world[a],*rgb,*normal,len(views))+np.array(views,dtype='<u4').tobytes()+struct.pack('<B',len(views))+np.ones(len(views),dtype='<f4').tobytes());kept+=1
  counts.append({'view':j,'added':kept});print('MVS_UNION_POINTS',source,j,kept,flush=True)
 with BASEP.open('rb') as f:
  header=[]
  while True:
   line=f.readline();header.append(line)
   if line.strip()==b'end_header':break
  payload=f.read()
 total=len(oldpoints)+len(records);header=[f'element vertex {total}\n'.encode() if s.startswith(b'element vertex ') else s for s in header]
 with (folder/'points.ply').open('wb') as f:
  f.write(b''.join(header));f.write(payload)
  for record in records:f.write(record)
 added=len(records);del records,occupied,data,cloud,payload;stages=[]
 def command(label,args,target):
  if target.exists():return
  start=time.time()
  with (BASE/'logs'/f'{case}_{label}.log').open('w') as f:r=subprocess.run(list(map(str,args)),stdout=f,stderr=subprocess.STDOUT)
  stages.append({'stage':label,'exit':r.returncode,'seconds':time.time()-start,'command':list(map(str,args))});save(folder/'commands.json',stages);print('UNION_STAGE',case,label,r.returncode,flush=True);assert r.returncode==0
 scene=BASE/source/'scene.mvs';command('mesh',[B/'ReconstructMesh','-i',scene,'-p',folder/'points.ply','-o',folder/'mesh.mvs','-w',folder,'--max-threads','2','--close-holes','10','--smooth','1','--free-space-support','1','--crop-to-roi','0'],folder/'mesh.ply');command('refine',[B/'RefineMesh','-i',scene,'--mesh-file',folder/'mesh.ply','-o',folder/'refined.mvs','-w',folder,'--max-threads','2','--resolution-level','1','--min-resolution','640','--max-views','8','--decimate','1','--close-holes','10','--ensure-edge-size','0','--scales','2','--gradient-step','10.02','--archive-type','2'],folder/'refined.ply');m=o.io.read_triangle_mesh(str(folder/'refined.ply'));pc=o.io.read_point_cloud(str(folder/'points.ply'));_,idx=cKDTree(np.asarray(pc.points)).query(np.asarray(m.vertices),workers=2);m.vertex_colors=o.utility.Vector3dVector(np.asarray(pc.colors)[idx]);m.compute_vertex_normals();o.io.write_triangle_mesh(str(dest/'surface.ply'),m);save(dest/'reconstruction.json',{'method':case,'camera':str(PREV/'dense_bundle/cameras.npz'),'source':source,'points':total,'added_points':added,'triangles':len(m.triangles),'LiDAR_used':False,'per_view':counts,'stages':stages});print('UNION_DONE',case,total,flush=True)
if __name__=='__main__':
 source,mode=sys.argv[1:];design=BASE/'complement_design.json'
 if not design.exists():save(design,{'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'source':'Fresh dense960 and dense_native RGB MVS, same RGB dense BA coordinate system.','graft':'Preserve baseline. New native mesh triangles only if7samples<=20cm from its fused RGB points,maxedge80cm,center>12cm away from old surface.','joint':'Union old multi-ray points with fresh MVS depth points supported by2 other depth maps including another timestamp. 6cm voxel,10 nearest cameras,depth agreement10cm+3percent,visibility graph cut andRGB refinement.','LiDAR_used':False,'status':'Exploratory scene. No sensor-derived per-point filtering or fitting.'})
 globals()[mode](source)
