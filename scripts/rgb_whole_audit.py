from pathlib import Path
import sys,json,time,hashlib
import numpy as np,open3d as o,cv2
from scipy.spatial import cKDTree
from PIL import Image,ImageDraw,ImageFont
import rgb_gap_roi_20261124 as g
from rgb_quality_deliver import render,write_glb
ROOT=g.ROOT;OUT=ROOT/'experiments/rgb_whole_20261124';DEL=ROOT/'outputs/rgb_consolidated_20261124';AS=DEL/'assets'
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2))
def init():
 for p in [OUT,OUT/'models',OUT/'logs',AS]:p.mkdir(parents=True,exist_ok=True)
 p=OUT/'design.json'
 if not p.exists():save(p,{'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'scope':'All44 registered left RGB views,88 total photos; not only stairs or planter ROI. All historical sensor scores exposed; exploratory development.','methods':['baseline','global_visibility','supported_global','tsdf35'],'inputs':'RGB only. Existing multi-ray correspondences and cameras; no LiDAR point/pose/scale fitting.','audit':'For each RGB depth-supported pixel, inspect model first depth. Missing hit or model >0.5m behind RGB depth flags a candidate; not survey ground truth. Depth-unknown pixels are unknown, not automatically physical holes.','construction':'Global visibility augmentation requires2 original RGB correspondences. Supported graft all7 samples<=25cm from RGB points,maxedge0.8m,>12cm from base. TSDF voxel6cm,trunc35cm.','evaluation':'Freeze all geometry first, old same-view FoV protocol plus all-direction per-ROI evaluation separately. No retuning from LiDAR.'})
def audit():
 init();c=np.load(g.CAMERA);names=c['names'].tolist();mesh=o.io.read_triangle_mesh(str(g.BASE_MESH));s=o.t.geometry.RaycastingScene(nthreads=3);s.add_triangles(o.t.geometry.TriangleMesh.from_legacy(mesh));rows=[]
 for path in sorted((g.PREV/'ray_depth_dense/multi').glob('*.npz')):
  j=int(path.stem);z=dict(np.load(path));d,K,P=z['depth'],z['K'],z['pose'];h,w=d.shape;y,x=np.indices(d.shape);dirs=np.stack(((x-K[0,2])/K[0,0],(y-K[1,2])/K[1,1],np.ones_like(x)),-1)@P[:3,:3].T;r=np.concatenate([np.broadcast_to(P[:3,3],dirs.shape),dirs],-1).astype('float32');pred=s.cast_rays(o.core.Tensor(r),nthreads=3)['t_hit'].numpy();known=d>1;missing=known&(~np.isfinite(pred));behind=known&np.isfinite(pred)&(pred>d+.5);mask=(missing|behind).astype('uint8');n,lab,stats,_=cv2.connectedComponentsWithStats(mask,8);blobs=[{'pixels':int(a[4]),'box':a[:4].tolist()} for a in stats[1:] if a[4]>=16];im=cv2.resize(cv2.imread(str(g.IMAGES/names[j])),(512,384));rgb=cv2.resize(mask,(512,384),interpolation=cv2.INTER_NEAREST).astype(bool);im[rgb]=(im[rgb]*.3+np.array([25,40,245])*.7).astype('uint8');cv2.imwrite(str(AS/f'audit_{int(Path(names[j]).stem):02d}.jpg'),im);rows.append({'frame':int(Path(names[j]).stem),'known_depth_pixels':int(known.sum()),'missing_hit':int(missing.sum()),'behind_depth':int(behind.sum()),'flag_percent_of_supported':float(mask.sum()/max(1,known.sum())*100),'blobs':blobs})
 save(OUT/'whole_audit.json',rows);print('AUDIT',len(rows),'views',sum(r['missing_hit'] for r in rows),'missing supported pixels',flush=True)
 # Uniform samples cover the trajectory; worst cases are additionally recorded.
 chosen=list(dict.fromkeys([rows[k]['frame'] for k in np.linspace(0,len(rows)-1,8).astype(int)]+[r['frame'] for r in sorted(rows,key=lambda a:a['flag_percent_of_supported'],reverse=True)[:4]]));font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',22);can=Image.new('RGB',(1536,mathceil(len(chosen)/3)*420),'white');dr=ImageDraw.Draw(can)
 for k,f in enumerate(chosen):can.paste(Image.open(AS/f'audit_{f:02d}.jpg'),((k%3)*512,(k//3)*420+32));dr.text(((k%3)*512+8,(k//3)*420+2),f'RGB {f}',font=font,fill='black')
 can.save(AS/'whole_audit_atlas.jpg',quality=92);save(OUT/'atlas_frames.json',chosen)
def mathceil(x):return int(np.ceil(x))
def global_visibility():
 init();g.OUT=OUT;g.inside=lambda p,core=False:np.isfinite(p).all(1);g.reconstruct('raw_visibility');p=OUT/'models/raw_visibility';p.rename(OUT/'models/global_visibility')
def tsdf():
 init();v=o.pipelines.integration.ScalableTSDFVolume(.06,.35,o.pipelines.integration.TSDFVolumeColorType.RGB8)
 for p in sorted((g.PREV/'ray_depth_dense/multi').glob('*.npz')):
  z=np.load(p);h,w=z['depth'].shape;K=z['K'];rgbd=o.geometry.RGBDImage.create_from_color_and_depth(o.geometry.Image(z['rgb'].copy()),o.geometry.Image(z['depth'].copy()),depth_scale=1,depth_trunc=60,convert_rgb_to_intensity=False);v.integrate(rgbd,o.camera.PinholeCameraIntrinsic(w,h,K[0,0],K[1,1],K[0,2],K[1,2]),np.linalg.inv(z['pose']))
 m=v.extract_triangle_mesh();m.compute_vertex_normals();p=OUT/'models/tsdf35';p.mkdir(exist_ok=True);o.io.write_triangle_mesh(str(p/'surface.ply'),m);save(p/'reconstruction.json',{'triangles':len(m.triangles),'camera':str(g.CAMERA),'LiDAR_used':False,'voxel':.06,'trunc':.35});print('TSDF',len(m.triangles),flush=True)
def supported():
 init();base=o.io.read_triangle_mesh(str(g.BASE_MESH));m=o.io.read_triangle_mesh(str(OUT/'models/global_visibility/surface.ply'));v=np.asarray(m.vertices);t=np.asarray(m.triangles);vv=v[t];center=vv.mean(1);edge=np.maximum.reduce([np.linalg.norm(vv[:,a]-vv[:,b],axis=1) for a,b in [(0,1),(1,2),(2,0)]]);ids=np.where(edge<=.8)[0];scene=o.t.geometry.RaycastingScene(nthreads=3);scene.add_triangles(o.t.geometry.TriangleMesh.from_legacy(base));dist=scene.compute_distance(o.core.Tensor(center[ids].astype('float32')),nthreads=3).numpy();ids=ids[dist>.12];pc=o.io.read_point_cloud(str(OUT/'raw_visibility_points.ply'));tree=cKDTree(np.asarray(pc.points));q=vv[ids];samples=np.concatenate([q,(q[:,0:1]+q[:,1:2])/2,(q[:,1:2]+q[:,2:3])/2,(q[:,2:3]+q[:,0:1])/2,q.mean(1,keepdims=True)],1);d,_=tree.query(samples.reshape(-1,3),workers=3);ids=ids[(d.reshape(-1,7)<=.25).all(1)];patch=o.geometry.TriangleMesh(o.utility.Vector3dVector(v),o.utility.Vector3iVector(t[ids]));patch.vertex_colors=m.vertex_colors;patch.remove_unreferenced_vertices();result=base+patch;result.compute_vertex_normals();p=OUT/'models/supported_global';p.mkdir(exist_ok=True);o.io.write_triangle_mesh(str(p/'surface.ply'),result);save(p/'reconstruction.json',{'triangles':len(result.triangles),'added_triangles':len(patch.triangles),'camera':str(g.CAMERA),'LiDAR_used':False});print('GRAFT',len(patch.triangles),flush=True)
def freeze():
 rows=[{'method':'baseline','mesh':str(g.BASE_MESH),'sha256':g.sha(g.BASE_MESH)}]
 for n in ['global_visibility','supported_global','tsdf35']:
  p=OUT/'models'/n/'surface.ply';rows.append({'method':n,'mesh':str(p),'sha256':g.sha(p)})
 assert not (OUT/'frozen.json').exists();save(OUT/'frozen.json',{'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'models':rows,'camera_sha256':g.sha(g.CAMERA),'design_sha256':g.sha(OUT/'design.json')})
def evaluate():
 import rgb_quality_evaluate as ev
 f=json.loads((OUT/'frozen.json').read_text());assert f['camera_sha256']==g.sha(g.CAMERA);ev.OUT=g.PREV;ev.RAW=ROOT/'data/extracted/01-26-15-41-24';c=dict(np.load(g.CAMERA));cal=np.load(ev.RAW/'calibration.npz');c['K']=np.array([cal['mtx_left' if n.startswith('left/') else 'mtx_right'] for n in c['names']]);refs=ev.reference(c);summ=[];names=c['names'].tolist()
 for r in f['models']:
  assert g.sha(r['mesh'])==r['sha256'];m=o.io.read_triangle_mesh(r['mesh']);s=o.t.geometry.RaycastingScene(nthreads=3);s.add_triangles(o.t.geometry.TriangleMesh.from_legacy(m));errs=[];hits=[];frames=[]
  for ref in refs:
   t=s.cast_rays(o.core.Tensor(ref['rays']),nthreads=3)['t_hit'].numpy();hit=np.isfinite(t);errs.append(np.where(hit,np.abs(t-ref['distance']),np.inf));hits.append(hit);frames.append(np.full(len(hit),ref['frame']))
  e,h,fr=map(np.concatenate,[errs,hits,frames]);row={'method':r['method'],'all_views':ev.metrics(e,h),'student_hall':ev.metrics(e[fr>=20],h[fr>=20])}
  amiss=abehind=aknown=0
  for path in sorted((g.PREV/'ray_depth_dense/multi').glob('*.npz')):
   z=dict(np.load(path));dep,K,P=z['depth'],z['K'],z['pose'];yy,xx=np.indices(dep.shape);dd=np.stack(((xx-K[0,2])/K[0,0],(yy-K[1,2])/K[1,1],np.ones_like(xx)),-1)@P[:3,:3].T;rr=np.concatenate((np.broadcast_to(P[:3,3],dd.shape),dd),-1).astype('float32');pred=s.cast_rays(o.core.Tensor(rr),nthreads=3)['t_hit'].numpy();known=dep>1;aknown+=int(known.sum());amiss+=int((known&~np.isfinite(pred)).sum());abehind+=int((known&np.isfinite(pred)&(pred>dep+.5)).sum())
  row['RGB_depth_audit']={'known':aknown,'missing':amiss,'behind50cm':abehind}
  points=np.load(ROOT/'experiments/rgb_gap_roi_20261124/evaluation_omni/reference_points_evaluation_only.npz')['world'];ar=json.loads((ROOT/'experiments/rgb_gap_roi_20261124/evaluation/raw_return_audit.json').read_text());E=np.load(ev.RAW/'cam2lidar.npy').copy();E[:3,3]/=1000;E[3]=[0,0,0,1];L=np.linalg.inv(E);start=0;rr=[];rd=[]
  for a in ar['per_frame']:
   n=a['core_all_directions']
   if not n:continue
   j=names.index(f"left/{a['frame']:06d}.png");origin=(c['poses'][j]@L)[:3,3];delta=points[start:start+n]-origin;distance=np.linalg.norm(delta,axis=1);rr.append(np.c_[np.broadcast_to(origin,delta.shape),delta/distance[:,None]]);rd.append(distance);start+=n
  assert start==len(points);rr=np.concatenate(rr).astype('float32');rd=np.concatenate(rd);tt=s.cast_rays(o.core.Tensor(rr),nthreads=3)['t_hit'].numpy();hh=np.isfinite(tt);row['gap_omni']=ev.metrics(np.where(hh,np.abs(tt-rd),np.inf),hh)
  summ.append(row);save(OUT/'summary.json',summ);print(row,flush=True)
  for frame in [10,26,34,42]:
   j=names.index(f'left/{frame:06d}.png');im,_=render(m,c['poses'][j],c['K'][j],gray=True);Image.fromarray(im).save(AS/f'{r["method"]}_{frame}.jpg',quality=94)
  write_glb(m,DEL/f'{r["method"]}.glb')
if __name__=='__main__':globals()[sys.argv[1]]()
