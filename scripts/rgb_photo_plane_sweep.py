"""Search RGB plane heights in projected voids rather than cap holes by fiat.

Only RGB cameras/images/points and the RGB mesh are used. The reported score
is photometric evidence, never a geometric ground-truth score.
"""
from pathlib import Path
import json,time
import numpy as np,cv2,open3d as o
from scipy.ndimage import binary_fill_holes

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'experiments/rgb_major_recovery_20261124'
OUT=BASE/'photo_sweep'
SRC=ROOT/'experiments/student_hall_refinement_20261027/sfm_full/images'
CAM=ROOT/'experiments/rgb_research_20261124/dense_bundle/cameras.npz'
MESH=ROOT/'experiments/rgb_followup_20261124/models/support1/surface.ply'
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2))
def run():
 OUT.mkdir(exist_ok=True);cv2.setNumThreads(2)
 save(OUT/'design.json',{'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'inputs':'RGB only. Three floor-like boundary plane hypotheses from previous RGB void audit.','search':'At each20cm grid point search31 plane offsets from-1.5m to1.5m;5x5 plane patches spanning32cm. Reference fixed using closest unoccluded nominal photo. Other cameras must be>=0.5m away and>=1deg ray separation.','strict':'Top2 other NCC mean>=0.8 and margin over non-neighboring height>=0.05;minstd3.','relaxed':'Top2 other NCC mean>=0.7 and margin>=0.03;minstd3.','faces':'All4 grid corners must pass;neighbor height jump<=0.25m. Existing mesh used only for visibility. No arbitrary caps.','LiDAR_used':False})
 a=np.load(ROOT/'experiments/rgb_gap_roi_20261124/RGB_axes.npz');A,C=a['axes'],a['origin'];c=np.load(CAM);ids=[j for j,n in enumerate(c['names']) if n.startswith('left/')];P,K=c['poses'][ids],c['K'][ids];photos=[cv2.imread(str(SRC/str(c['names'][j])),0).astype('float32') for j in ids]
 mesh=o.io.read_triangle_mesh(str(MESH));scene=o.t.geometry.RaycastingScene(nthreads=2);scene.add_triangles(o.t.geometry.TriangleMesh.from_legacy(mesh))
 h,w=1200,420;yy,xx=np.indices((h,w));local=np.stack((-16+(xx+.5)*28/w,np.full((h,w),20),80-(yy+.5)*80/h),-1);world=local@A.T+C;dirs=np.broadcast_to(-A[:,1],world.shape);hit=scene.cast_rays(o.core.Tensor(np.concatenate((world,dirs),-1).astype('float32')),nthreads=2)['t_hit'].numpy();valid=np.isfinite(hit)&(hit<26);_,lab,_,_=cv2.connectedComponentsWithStats((binary_fill_holes(valid)&~valid).astype('uint8'),8)
 reports=json.loads((BASE/'photo_planes/region_results.json').read_text());offsets=np.array([[x,z] for z in np.linspace(-.16,.16,5) for x in np.linspace(-.16,.16,5)]);heights=np.linspace(-1.5,1.5,31);parts={'sweep_strict':[],'sweep_relaxed':[]};summary=[]
 for row in reports:
  if row['status']!='photo_tested':continue
  rid=row['region'];x0,x1,z0,z1=row['local_box_xz'];plane=np.array(row['plane']);xs=np.arange(x0,x1+.001,.2);zs=np.arange(z0,z1+.001,.2);gx,gz=np.meshgrid(xs,zs);gy=-(plane[0]*gx+plane[2]*gz+plane[3])/plane[1];grid=np.stack((gx,gy,gz),-1);flat=grid.reshape(-1,3);N=len(flat);px=np.clip(((flat[:,0]+16)/28*w).astype(int),0,w-1);py=np.clip(((80-flat[:,2])/80*h).astype(int),0,h-1);target=lab[py,px]==rid
  def evidence(delta,reference=None):
   centers=flat.copy();centers[:,1]+=delta;samples=np.repeat(centers[:,None],25,axis=1);samples[:,:,0]+=offsets[None,:,0];samples[:,:,2]+=offsets[None,:,1];samples[:,:,1]-=(plane[0]*offsets[None,:,0]+plane[2]*offsets[None,:,1])/plane[1];samples=samples@A.T+C;centers=centers@A.T+C;feat=[];vv=[];ranges=[]
   for im,p,k in zip(photos,P,K):
    q=(samples-p[:3,3])@p[:3,:3];uv=q[:,:,:2]/np.maximum(q[:,:,2:],1e-6)*[k[0,0],k[1,1]]+k[:2,2];inside=(q[:,:,2]>1).all(1)&(uv[:,:,0].min(1)>1)&(uv[:,:,0].max(1)<1438)&(uv[:,:,1].min(1)>1)&(uv[:,:,1].max(1)<1078);v=centers-p[:3,3];d=np.linalg.norm(v,axis=1);r=np.c_[np.broadcast_to(p[:3,3],v.shape),v/np.maximum(d[:,None],1e-8)].astype('float32');t=scene.cast_rays(o.core.Tensor(r),nthreads=2)['t_hit'].numpy();values=cv2.remap(im,uv[:,:,0].astype('float32'),uv[:,:,1].astype('float32'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT);values-=values.mean(1,keepdims=True);std=values.std(1);feat.append(values/np.maximum(np.linalg.norm(values,axis=1)[:,None],1e-6));vv.append(inside&(std>=3)&(~np.isfinite(t)|(t>=d-.25)));ranges.append(d)
   feat,vv,ranges=np.array(feat),np.array(vv),np.array(ranges)
   if reference is None:return np.argmin(np.where(vv,ranges,np.inf),axis=0),vv.sum(0)
   ref=feat[reference,np.arange(N)];ncc=(feat*ref[None]).sum(2);refok=vv[reference,np.arange(N)];orig=P[reference,:3,3];base=np.linalg.norm(P[:,None,:3,3]-orig[None],axis=2);d=centers[None]-P[:,None,:3,3];r=centers-orig;cos=np.sum(d*r[None],2)/np.maximum(np.linalg.norm(d,axis=2)*np.linalg.norm(r,axis=1)[None],1e-8);vv&=(base>=.5)&(cos<np.cos(np.deg2rad(1)))&refok[None];cost=np.where(vv,ncc,-2);top=np.sort(cost,axis=0)[-2:];score=top.mean(0);score[(top[0]<-1)]=-2;return score,refok
  reference,visible=evidence(0);scores=[]
  for delta in heights:
   sc,_=evidence(delta,reference);scores.append(sc)
  scores=np.array(scores);best=np.argmax(scores,axis=0);value=scores[best,np.arange(N)];nonlocal_height=np.abs(heights[:,None]-heights[best][None])>.25;runner=np.max(np.where(nonlocal_height,scores,-2),axis=0);margin=value-runner;vertices=flat.copy();vertices[:,1]+=heights[best];vertices=vertices@A.T+C;rr={'region':rid,'target_grid_points':int(target.sum()),'nominal_visible2plus':int((target&(visible>=2)).sum()),'maximum_score':float(value[target].max()),'score_pass_07':int((target&(value>=.7)).sum())}
  for name,threshold,uniqueness in [('sweep_strict',.8,.05),('sweep_relaxed',.7,.03)]:
   accepted=target&(value>=threshold)&(margin>=uniqueness);ok=accepted.reshape(len(zs),len(xs));hh=heights[best].reshape(ok.shape);faces=[]
   for iz in range(len(zs)-1):
    for ix in range(len(xs)-1):
     if ok[iz:iz+2,ix:ix+2].all() and np.ptp(hh[iz:iz+2,ix:ix+2])<=.25:
      a=iz*len(xs)+ix;faces.extend([[a,a+1,a+len(xs)],[a+1,a+len(xs)+1,a+len(xs)]])
   patch=o.geometry.TriangleMesh(o.utility.Vector3dVector(vertices),o.utility.Vector3iVector(np.array(faces,dtype='int32').reshape(-1,3)));patch.vertex_colors=o.utility.Vector3dVector(np.full_like(vertices,.48));patch.remove_unreferenced_vertices();parts[name].append(patch);rr[name]={'accepted_points':int(accepted.sum()),'triangles':len(faces)}
  np.savez_compressed(OUT/f'region{rid}.npz',grid=flat,target=target,height=heights[best],score=value,margin=margin,reference=reference);summary.append(rr);save(OUT/'results.json',summary);print('SWEEP',rr,flush=True)
 for name,patches in parts.items():
  result=o.geometry.TriangleMesh(mesh);added=0
  for patch in patches:result+=patch;added+=len(patch.triangles)
  result.compute_vertex_normals();dest=BASE/'models'/name;dest.mkdir(exist_ok=True);o.io.write_triangle_mesh(str(dest/'surface.ply'),result);save(dest/'reconstruction.json',{'method':name,'camera':str(CAM),'triangles':len(result.triangles),'added_triangles':added,'LiDAR_used':False,'reports':summary})
if __name__=='__main__':run()
