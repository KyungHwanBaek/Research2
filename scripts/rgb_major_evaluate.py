"""Freeze completed cases and evaluate the same raw returns in each RGB gauge."""
from pathlib import Path
import json,sys,time,hashlib,gc
import numpy as np,open3d as o,h5py
import rgb_gap_roi_20261124 as g
import rgb_quality_evaluate as ev
from rgb_quality_deliver import render,write_glb
from PIL import Image
ROOT=g.ROOT;OUT=ROOT/'experiments/rgb_major_recovery_20261124';DEL=ROOT/'outputs/rgb_complete_research_20261124'
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2))
def references():
 dest=OUT/'omni_reference.npz'
 if dest.exists():return dict(np.load(dest))
 raw=ROOT/'data/extracted/01-26-15-41-24';fs=sorted(p for p in raw.iterdir() if (p/'rgb/left_distorted.png').exists());c=np.load(g.CAMERA);E=np.load(raw/'cam2lidar.npy').copy();E[:3,3]/=1000;E[3]=[0,0,0,1];L=np.linalg.inv(E);xs=[];ds=[];frames=[]
 with h5py.File(raw/'storage.hdf5','r') as h:
  for j,n in enumerate(c['names'].tolist()):
   if not n.startswith('left/'):continue
   f=int(Path(n).stem);x=h['frame'][fs[f].name]['lidar/points'][:].reshape(-1,3);d=np.linalg.norm(x,axis=1);valid=np.isfinite(x).all(1)&(d>=3)&(d<=35);x,d=x[valid],d[valid];LP=c['poses'][j]@L;world=x@LP[:3,:3].T+LP[:3,3];keep=g.inside(world,True)
   if keep.any():xs.append(x[keep]);ds.append(d[keep]);frames.append(np.full(keep.sum(),f))
 r={'raw':np.concatenate(xs),'distance':np.concatenate(ds),'frame':np.concatenate(frames),'L2C':L};assert len(r['raw'])==3717;np.savez_compressed(dest,**r);return r

def run(case):
 info=json.loads((OUT/'models'/case/'reconstruction.json').read_text());path=OUT/'models'/case/'surface.ply';camera=Path(info['camera']);record={'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'mesh':str(path),'sha256':g.sha(path),'camera':str(camera),'camera_sha256':g.sha(camera),'method':case};(OUT/'frozen_cases').mkdir(exist_ok=True);f=OUT/'frozen_cases'/f'{case}.json'
 if f.exists():
  old=json.loads(f.read_text());assert old['sha256']==record['sha256'] and old['camera_sha256']==record['camera_sha256']
 else:save(f,record)
 dest=OUT/'evaluation';dest.mkdir(exist_ok=True)
 if (dest/f'{case}.json').exists():
  glb=DEL/f'{case}.glb'
  if glb.exists() and glb.stat().st_size>20:
   import struct
   with glb.open('rb') as binary:header=binary.read(12)
   if struct.unpack('<4sII',header)==(b'glTF',2,glb.stat().st_size):print('ALREADY_EVALUATED',case);return
  c=np.load(camera);m=o.io.read_triangle_mesh(str(path));names=c['names'].tolist()
  for frame in [0,24,26,34,42,46]:
   name=f'left/{frame:06d}.png'
   if name in names:
    j=names.index(name);im,_=render(m,c['poses'][j],c['K'][j],gray=True);Image.fromarray(im).save(DEL/'assets'/f'{case}_{frame}.jpg',quality=95)
  write_glb(m,glb);print('EXPORT_RESUMED',case);return
 c=dict(np.load(camera));names=c['names'].tolist();actualK=c['K'].copy();cal=np.load(ROOT/'data/extracted/01-26-15-41-24/calibration.npz');cp=dict(c);cp['K']=np.array([cal['mtx_left' if n.startswith('left/') else 'mtx_right'] for n in names]);ev.OUT=g.PREV;ev.RAW=ROOT/'data/extracted/01-26-15-41-24';refs=ev.reference(cp);mesh=o.io.read_triangle_mesh(str(path));scene=o.t.geometry.RaycastingScene(nthreads=2);scene.add_triangles(o.t.geometry.TriangleMesh.from_legacy(mesh));ee=[];hh=[];ff=[];per=[]
 for r in refs:
  t=scene.cast_rays(o.core.Tensor(r['rays']),nthreads=2)['t_hit'].numpy();hit=np.isfinite(t);error=np.where(hit,np.abs(t-r['distance']),np.inf);ee.append(error);hh.append(hit);ff.append(np.full(len(hit),r['frame']));per.append({'frame':r['frame'],**ev.metrics(error,hit)})
 e,h,fr=map(np.concatenate,[ee,hh,ff]);assert len(e)==203269 and int((fr>=20).sum())==112408;result={'method':case,'all_views':ev.metrics(e,h),'student_hall':ev.metrics(e[fr>=20],h[fr>=20]),'per_frame':per,'source_geometry':info};np.savez_compressed(dest/f'{case}_all_errors.npz',error=e,hit=h,frame=fr)
 r=references();rr=[]
 for frame in np.unique(r['frame']):
  j=names.index(f'left/{frame:06d}.png');LP=c['poses'][j]@r['L2C'];ids=r['frame']==frame;dirs=r['raw'][ids]/r['distance'][ids,None]@LP[:3,:3].T;rr.append(np.c_[np.broadcast_to(LP[:3,3],dirs.shape),dirs])
 rays=np.concatenate(rr).astype('float32');distance=np.concatenate([r['distance'][r['frame']==frame] for frame in np.unique(r['frame'])]);t=scene.cast_rays(o.core.Tensor(rays),nthreads=2)['t_hit'].numpy();hit=np.isfinite(t);err=np.where(hit,np.abs(t-distance),np.inf);result['gap_omni']=ev.metrics(err,hit);result['gap_false_front_percent']=float(np.mean(hit&(t<distance-.5))*100);np.savez_compressed(dest/f'{case}_gap_errors.npz',error=err,hit=hit)
 master=np.load(g.CAMERA);comparable=all(n in names and np.allclose(c['poses'][names.index(n)],p) for n,p in zip(master['names'],master['poses']));result['same_master_cameras']=comparable
 if comparable:
  missing=behind=knowncount=0
  for p in (g.PREV/'ray_depth_dense/multi').glob('*.npz'):
   z=np.load(p);d,K,P=z['depth'],z['K'],z['pose'];yy,xx=np.indices(d.shape);dirs=np.stack(((xx-K[0,2])/K[0,0],(yy-K[1,2])/K[1,1],np.ones_like(xx)),-1)@P[:3,:3].T;rays=np.concatenate((np.broadcast_to(P[:3,3],dirs.shape),dirs),-1).astype('float32');t=scene.cast_rays(o.core.Tensor(rays),nthreads=2)['t_hit'].numpy();known=d>1;knowncount+=int(known.sum());missing+=int((known&~np.isfinite(t)).sum());behind+=int((known&np.isfinite(t)&(t>d+.5)).sum())
  result['RGB_depth_audit']={'known':knowncount,'missing':missing,'behind50cm':behind}
 save(dest/f'{case}.json',result);print(json.dumps({k:v for k,v in result.items() if k!='source_geometry'}),flush=True)
 for f in [0,24,26,34,42,46]:
  name=f'left/{f:06d}.png'
  if name not in names:continue
  j=names.index(name);im,_=render(mesh,c['poses'][j],actualK[j],gray=True);Image.fromarray(im).save(DEL/'assets'/f'{case}_{f}.jpg',quality=95)
 write_glb(mesh,DEL/f'{case}.glb');print('EXPORTED',case,flush=True)
if __name__=='__main__':run(sys.argv[1])
