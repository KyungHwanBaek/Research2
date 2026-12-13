"""RGB-boundary plane hypotheses verified by multi-view image patches."""
from pathlib import Path
import json,sys,time
import numpy as np,open3d as o,cv2
from scipy.ndimage import binary_fill_holes
from scipy.spatial import cKDTree
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'experiments/rgb_major_recovery_20261124';OUT=BASE/'photo_planes';DEL=ROOT/'outputs/rgb_complete_research_20261124';PREV=ROOT/'experiments/rgb_research_20261124';SRC=ROOT/'experiments/student_hall_refinement_20261027/sfm_full/images';BASEM=ROOT/'experiments/rgb_followup_20261124/models/support1/surface.ply'
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2))
def run():
 OUT.mkdir(exist_ok=True);cv2.setNumThreads(2);o.utility.random.seed(20261124);basis=np.load(ROOT/'experiments/rgb_gap_roi_20261124/RGB_axes.npz');A,C=basis['axes'],basis['origin'];cloud=o.io.read_point_cloud(str(ROOT/'experiments/rgb_followup_20261124/points_s1_v0.06.ply'));points=np.asarray(cloud.points);local=(points-C)@A;mesh=o.io.read_triangle_mesh(str(BASEM));scene=o.t.geometry.RaycastingScene(nthreads=2);scene.add_triangles(o.t.geometry.TriangleMesh.from_legacy(mesh));c=np.load(PREV/'dense_bundle/cameras.npz');ids=[j for j,n in enumerate(c['names']) if n.startswith('left/')];photos=[cv2.imread(str(SRC/str(c['names'][j])),0).astype('float32') for j in ids];Ps=c['poses'][ids];Ks=c['K'][ids]
 save(OUT/'design.json',{'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'hypothesis':'Texture-poor but planar missing floor may be recovered with boundary-RGB plane hypothesis and multi-view NCC, without arbitrary hole capping.','geometry_inputs':'RGB-only points and cameras; no LiDAR.','ROI':'Projected internal mesh voids >0.5m2 in local hall x[-16,12],z[0,80]. Floors constrained to local height[-6,6], normal within~26deg of up.','plane':'RANSAC0.12m,at least30 inliers within1.5m boundary context; grid20cm.','photo':'5x5 plane-aware patch spans16cm; existing mesh occlusion tolerance25cm. Strict NCC>.7 in3 views and std>4; relaxed NCC>.55 in2 views and std>2. NCC is internal photo evidence not ground-truth accuracy.'})
 w,h=420,1200;yy,xx=np.indices((h,w));q=np.stack((-16+(xx+.5)*28/w,np.full((h,w),20),80-(yy+.5)*80/h),-1);orig=q@A.T+C;dirs=np.broadcast_to(-A[:,1],orig.shape);tt=scene.cast_rays(o.core.Tensor(np.concatenate((orig,dirs),-1).astype('float32')),nthreads=2)['t_hit'].numpy();valid=np.isfinite(tt)&(tt<26);mask=(binary_fill_holes(valid)&~valid).astype('uint8');num,lab,stats,_=cv2.connectedComponentsWithStats(mask,8);regions=[(i,a) for i,a in enumerate(stats[1:],1) if a[4]*28*80/(w*h)>.5];reports=[];patches={'plane_strict':[],'plane_relaxed':[]}
 offsets=np.array([[u,v] for v in np.linspace(-.08,.08,5) for u in np.linspace(-.08,.08,5)])
 for rid,st in regions:
  x,y,ww,hh,area=st;x0,x1=-16+x*28/w,-16+(x+ww)*28/w;z0,z1=80-(y+hh)*80/h,80-y*80/h;sel=(local[:,0]>=x0-1.5)&(local[:,0]<=x1+1.5)&(local[:,2]>=z0-1.5)&(local[:,2]<=z1+1.5)&(local[:,1]>=-6)&(local[:,1]<=6);p=local[sel];row={'region':rid,'local_box_xz':[x0,x1,z0,z1],'boundary_points':len(p),'status':'no_plane'}
  if len(p)<30:reports.append(row);continue
  if len(p)>15000:p=p[np.random.default_rng(rid).choice(len(p),15000,False)]
  pc=o.geometry.PointCloud(o.utility.Vector3dVector(p));plane=None
  for attempt in range(5):
   if len(pc.points)<30:break
   coeff,inl=pc.segment_plane(distance_threshold=.12,ransac_n=3,num_iterations=600,probability=.999)
   if abs(coeff[1])/np.linalg.norm(coeff[:3])>.9 and len(inl)>=30:plane=np.array(coeff);break
   pc=pc.select_by_index(inl,invert=True)
  if plane is None:reports.append(row);continue
  xs=np.arange(x0,x1+.001,.2);zs=np.arange(z0,z1+.001,.2);gx,gz=np.meshgrid(xs,zs);gy=-(plane[0]*gx+plane[2]*gz+plane[3])/plane[1];grid=np.stack((gx,gy,gz),-1);flat=grid.reshape(-1,3);px=np.clip(((flat[:,0]+16)/28*w).astype(int),0,w-1);py=np.clip(((80-flat[:,2])/80*h).astype(int),0,h-1);target=(lab[py,px]==rid)&(flat[:,1]>=-6)&(flat[:,1]<=6);N=len(flat)
  samples=np.repeat(flat[:,None,:],25,axis=1);samples[:,:,0]+=offsets[None,:,0];samples[:,:,2]+=offsets[None,:,1];samples[:,:,1]=-(plane[0]*samples[:,:,0]+plane[2]*samples[:,:,2]+plane[3])/plane[1];world=samples@A.T+C;centers=flat@A.T+C;features=[];stds=[];visibility=[];ranges=[]
  for photo,P,K in zip(photos,Ps,Ks):
   cam=(world-P[:3,3])@P[:3,:3];uv=cam[:,:,:2]/np.maximum(cam[:,:,2:],1e-6)*[K[0,0],K[1,1]]+K[:2,2];inside=(cam[:,:,2]>1).all(1)&(uv[:,:,0].min(1)>1)&(uv[:,:,0].max(1)<1438)&(uv[:,:,1].min(1)>1)&(uv[:,:,1].max(1)<1078);delta=centers-P[:3,3];distance=np.linalg.norm(delta,axis=1);rays=np.c_[np.broadcast_to(P[:3,3],delta.shape),delta/np.maximum(distance[:,None],1e-9)].astype('float32');hit=scene.cast_rays(o.core.Tensor(rays),nthreads=2)['t_hit'].numpy();visible=inside&(~np.isfinite(hit)|(hit>=distance-.25));values=cv2.remap(photo,uv[:,:,0].astype('float32'),uv[:,:,1].astype('float32'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0);values-=values.mean(1,keepdims=True);std=values.std(1);norm=np.linalg.norm(values,axis=1);features.append(values/np.maximum(norm[:,None],1e-5));stds.append(std);visibility.append(visible);ranges.append(distance)
  features=np.array(features);stds=np.array(stds);visibility=np.array(visibility);ranges=np.array(ranges)
  row.update(status='photo_tested',plane=plane.tolist(),plane_inliers=len(inl),grid_points=int(target.sum()))
  for case,threshold,minviews,minstd in [('plane_strict',.7,3,4),('plane_relaxed',.55,2,2)]:
   good=visibility&(stds>=minstd);ref=np.argmin(np.where(good,ranges,np.inf),axis=0);reference=features[ref,np.arange(N)];ncc=(features*reference[None]).sum(2);support=(good&(ncc>=threshold)).sum(0);accepted=target&(support>=minviews);ok=accepted.reshape(len(zs),len(xs));faces=[]
   for iz in range(len(zs)-1):
    for ix in range(len(xs)-1):
     if ok[iz:iz+2,ix:ix+2].all():a=iz*len(xs)+ix;faces.extend([[a,a+1,a+len(xs)],[a+1,a+len(xs)+1,a+len(xs)]])
   vertices=centers;tri=o.geometry.TriangleMesh(o.utility.Vector3dVector(vertices),o.utility.Vector3iVector(np.array(faces,dtype='int32').reshape(-1,3)));tri.vertex_colors=o.utility.Vector3dVector(np.full_like(vertices,.48));tri.remove_unreferenced_vertices();patches[case].append(tri);row[case]={'accepted_grid_points':int(accepted.sum()),'triangles':len(faces)}
  reports.append(row);save(OUT/'region_results.json',reports);print('PLANE',row,flush=True)
 for case,parts in patches.items():
  result=o.geometry.TriangleMesh(mesh);added=0
  for part in parts:result+=part;added+=len(part.triangles)
  result.compute_vertex_normals();dest=BASE/'models'/case;dest.mkdir(exist_ok=True);o.io.write_triangle_mesh(str(dest/'surface.ply'),result);save(dest/'reconstruction.json',{'method':case,'camera':str(PREV/'dense_bundle/cameras.npz'),'triangles':len(result.triangles),'added_triangles':added,'LiDAR_used':False,'plane_reports':reports});print('PLANE_MODEL',case,added,flush=True)
 save(OUT/'region_results.json',reports)
if __name__=='__main__':run()
