"""Audit every large projected interior void, then separately check sensor rays.

Projected coverage is a property of a mesh and does not establish true geometry.
The masks are defined from RGB geometry before opening the sensor reference.
"""
from pathlib import Path
import sys,json,time
import numpy as np,open3d as o,cv2,h5py
from scipy.ndimage import binary_fill_holes
import rgb_gap_roi_20261124 as g
from rgb_quality_evaluate import metrics
ROOT=g.ROOT;BASE=ROOT/'experiments/rgb_major_recovery_20261124';OUT=BASE/'global_void_check';MESH=g.BASE_MESH;CAM=g.CAMERA
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2))
def components(valid,area_per_pixel):
 n,lab,stats,_=cv2.connectedComponentsWithStats((binary_fill_holes(valid)&~valid).astype('uint8'),8);keep=[i for i,s in enumerate(stats[1:],1) if s[4]*area_per_pixel>=.5];new=np.zeros_like(lab);rows=[]
 for j,i in enumerate(keep,1):new[lab==i]=j;rows.append({'region':j,'pixels':int(stats[i,4]),'area_m2':float(stats[i,4]*area_per_pixel),'pixel_box':stats[i,:4].tolist()})
 return new,rows
def prepare():
 OUT.mkdir(exist_ok=True);pc=o.io.read_point_cloud(str(ROOT/'experiments/rgb_followup_20261124/points_s1_v0.06.ply'));a=np.load(ROOT/'experiments/rgb_gap_roi_20261124/RGB_axes.npz');A,C=a['axes'],a['origin'];local=(np.asarray(pc.points)-C)@A;low=np.floor(np.percentile(local[:,[0,2]],.5,axis=0)*10)/10-.2;high=np.ceil(np.percentile(local[:,[0,2]],99.5,axis=0)*10)/10+.2;step=.1;xs=np.arange(low[0]+step/2,high[0],step);zs=np.arange(high[1]-step/2,low[1],-step);x,z=np.meshgrid(xs,zs);m=o.io.read_triangle_mesh(str(MESH));scene=o.t.geometry.RaycastingScene(nthreads=2);scene.add_triangles(o.t.geometry.TriangleMesh.from_legacy(m));arrays={'axes':A,'origin':C,'xs':xs,'zs':zs};reports=[]
 for height in [6,20]:
  q=np.stack((x,np.full_like(x,height),z),-1);world=q@A.T+C;direction=np.broadcast_to(-A[:,1],world.shape);r=np.concatenate((world,direction),-1).astype('float32');t=scene.cast_rays(o.core.Tensor(r),nthreads=2)['t_hit'].numpy();valid=np.isfinite(t)&(t<=height+6);lab,rows=components(valid,step*step);arrays['valid'+str(height)]=valid;arrays['label'+str(height)]=lab
  for row in rows:
   ix,iy,w,h=row['pixel_box'];row['local_box_xz']=[float(xs[ix]-.05),float(xs[ix+w-1]+.05),float(zs[iy+h-1]-.05),float(zs[iy]+.05)]
  reports.append({'height':height,'regions':rows});print('GLOBAL_VOID_MASK',height,len(rows),flush=True)
 np.savez_compressed(OUT/'RGB_masks.npz',**arrays);save(OUT/'design.json',{'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'basis':'RGB line-derived up,origin andrun; originalRGB point0.5..99.5percentile footprint plus20cm border.','grid_m':step,'bounds_xz':[low.tolist(),high.tolist()],'heights_m':[6,20],'bottom_height_m':-6,'large_void_threshold_m2':.5,'selection':'All bounded empty components in baseline top projection. These can include physically open spaces or unobserved surfaces; not automatically real missing floors.','evaluation_ROIs':'Every20m-layer component, identical raw returns selected once using RGB master poses. All-direction3..35m sensor rays;no camera FoV restriction. Non-overlapping component labels.','display_alignment':'Rigid camera26 RGB-to-RGB alignment only. No LiDAR registration or fitting. Coverage here is diagnostic,not true reconstruction rate.','LiDAR_read_in_prepare':False,'baseline_mesh_sha256':g.sha(MESH),'regions':reports})
def references():
 path=OUT/'sensor_reference.npz'
 if path.exists():return dict(np.load(path))
 z=np.load(OUT/'RGB_masks.npz');A,C=z['axes'],z['origin'];xs,zs=z['xs'],z['zs'];lab=z['label20'];raw=ROOT/'data/extracted/01-26-15-41-24';frames=sorted(p for p in raw.iterdir() if (p/'rgb/left_distorted.png').exists());c=np.load(CAM);E=np.load(raw/'cam2lidar.npy').copy();E[:3,3]/=1000;E[3]=[0,0,0,1];L=np.linalg.inv(E);xx=[];dd=[];ff=[];rr=[]
 with h5py.File(raw/'storage.hdf5','r') as h:
  for j,n in enumerate(c['names']):
   if not n.startswith('left/'):continue
   f=int(Path(n).stem);x=h['frame'][frames[f].name]['lidar/points'][:].reshape(-1,3);distance=np.linalg.norm(x,axis=1);valid=np.isfinite(x).all(1)&(distance>=3)&(distance<=35);x,distance=x[valid],distance[valid];P=c['poses'][j]@L;world=x@P[:3,:3].T+P[:3,3];local=(world-C)@A;ix=np.floor((local[:,0]-(xs[0]-.05))/.1).astype(int);iz=np.floor(((zs[0]+.05)-local[:,2])/.1).astype(int);inside=(ix>=0)&(ix<len(xs))&(iz>=0)&(iz<len(zs))&(local[:,1]>=-6)&(local[:,1]<=20);rid=np.zeros(len(x),int);rid[inside]=lab[iz[inside],ix[inside]];keep=rid>0
   if keep.any():xx.append(x[keep]);dd.append(distance[keep]);ff.append(np.full(keep.sum(),f));rr.append(rid[keep])
 if not xx:r={'raw':np.zeros((0,3)),'distance':np.zeros(0),'frame':np.zeros(0,int),'region':np.zeros(0,int),'L2C':L}
 else:r={'raw':np.concatenate(xx),'distance':np.concatenate(dd),'frame':np.concatenate(ff),'region':np.concatenate(rr),'L2C':L}
 np.savez_compressed(path,**r);save(OUT/'reference_counts.json',{'total':len(r['raw']),'regions':{str(i):int((r['region']==i).sum()) for i in np.unique(lab) if i},'definition':'Same all-direction raw returns for each model. No points added to reconstruction.'});print('GLOBAL_VOID_REFERENCE',len(r['raw']),flush=True);return r
def evaluate(case):
 record=json.loads((BASE/'frozen_cases'/f'{case}.json').read_text());assert g.sha(record['mesh'])==record['sha256'] and g.sha(record['camera'])==record['camera_sha256'];c=np.load(record['camera']);master=np.load(CAM);j=c['names'].tolist().index('left/000026.png');k=master['names'].tolist().index('left/000026.png');T=master['poses'][k]@np.linalg.inv(c['poses'][j]);mesh=o.io.read_triangle_mesh(record['mesh']);mesh.transform(T);scene=o.t.geometry.RaycastingScene(nthreads=2);scene.add_triangles(o.t.geometry.TriangleMesh.from_legacy(mesh));z=np.load(OUT/'RGB_masks.npz');A,C=z['axes'],z['origin'];x,zz=np.meshgrid(z['xs'],z['zs']);projection=[]
 for height in [6,20]:
  local=np.stack((x,np.full_like(x,height),zz),-1);world=local@A.T+C;dirs=np.broadcast_to(-A[:,1],world.shape);r=np.concatenate((world,dirs),-1).astype('float32');t=scene.cast_rays(o.core.Tensor(r),nthreads=2)['t_hit'].numpy();valid=np.isfinite(t)&(t<=height+6);lab=z['label'+str(height)];rows=[]
  for rid in np.unique(lab):
   if not rid:continue
   sel=lab==rid;rows.append({'region':int(rid),'baseline_void_area_m2':float(sel.sum()*.01),'newly_represented_area_m2':float((sel&valid).sum()*.01),'still_empty_area_m2':float((sel&~valid).sum()*.01)})
  newlab,newrows=components(valid,.01);projection.append({'height':height,'baseline_regions':rows,'new_large_void_count':len(newrows),'new_large_void_area_m2':sum(r['area_m2'] for r in newrows)})
 # Only read the withheld sensor after geometry/camera hashes have been checked.
 ref=references();errors=[];hits=[];regions=[]
 for frame in np.unique(ref['frame']):
  use=ref['frame']==frame;j=c['names'].tolist().index(f'left/{frame:06d}.png');P=T@c['poses'][j]@ref['L2C'];d=ref['distance'][use];dirs=ref['raw'][use]/d[:,None]@P[:3,:3].T;rays=np.c_[np.broadcast_to(P[:3,3],dirs.shape),dirs].astype('float32');t=scene.cast_rays(o.core.Tensor(rays),nthreads=2)['t_hit'].numpy();hit=np.isfinite(t);errors.append(np.where(hit,np.abs(t-d),np.inf));hits.append(hit);regions.append(ref['region'][use])
 sensor=[]
 if errors:
  e,h,rid=map(np.concatenate,[errors,hits,regions])
  for i in np.unique(z['label20']):
   if not i:continue
   use=rid==i;sensor.append({'region':int(i),**(metrics(e[use],h[use]) if use.any() else {'returns':0})})
 out=OUT/'results';out.mkdir(exist_ok=True);save(out/f'{case}.json',{'method':case,'projection':projection,'sensor_regions':sensor,'RGB_camera26_rigid_alignment':T.tolist(),'mesh_sha256':record['sha256'],'warning':'Projected filling does not establish accuracy. Sensor support can be absent or partial; same raw returns,each models own RGB poses.'});print('VOID_AUDITED',case,flush=True)
if __name__=='__main__':
 if sys.argv[1]=='prepare':prepare()
 else:evaluate(sys.argv[1])
