"""Frozen same-return sensor evaluation, never used in construction."""
import argparse,json,gc,time,numpy as np,open3d as o
from rgb_expansion_common import ROOT,OUT,PREV,C,NAMES,save,sha
from rgb_improve_eval_20261204 import metrics
def evaluate(cases,batch):
 dest=OUT/'evaluation'/batch;dest.mkdir(parents=True,exist_ok=True);records=[]
 for name in cases:
  base=OUT/'models'/name;meta=json.loads((base/'reconstruction.json').read_text());cam=ROOT.__class__(meta['camera']);records.append({'method':name,'mesh':str(base/'surface.ply'),'mesh_sha256':sha(base/'surface.ply'),'camera':str(cam),'camera_sha256':sha(cam)})
 save(dest/'frozen.json',{'records':records,'frozen_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'LiDAR_fitting':False,'development_scene':True})
 ref=dict(np.load(PREV/'evaluation/reference.npz'));f=ref['frame'];r=ref['distance'];results={}
 for rec in records:
  assert sha(ROOT.__class__(rec['mesh']))==rec['mesh_sha256'];cam=np.load(rec['camera']);rays=ref['rays'].copy()
  if not np.allclose(cam['poses'],C['poses']):
   for frame in np.unique(f):
    keep=f==frame;j=NAMES.index(f'left/{frame:06d}.png');P=cam['poses'][j]@ref['L2C'];rays[keep,:3]=P[:3,3];rays[keep,3:]=(ref['raw'][keep]/r[keep,None])@P[:3,:3].T
  mesh=o.io.read_triangle_mesh(rec['mesh']);scene=o.t.geometry.RaycastingScene(nthreads=3);scene.add_triangles(o.t.geometry.TriangleMesh.from_legacy(mesh));pred=scene.cast_rays(o.core.Tensor(rays),nthreads=3)['t_hit'].numpy();error=np.abs(pred-r);result={'all':metrics(error),'near':metrics(error[r<10]),'far':metrics(error[r>=10]),'student_hall':metrics(error[f>=20]),'false_front30_percent':float((pred<r-.3).mean()*100)};results[rec['method']]=result;np.savez_compressed(dest/(rec['method']+'_errors.npz'),error=error,pred=pred,frame=f);save(dest/'results.json',results);print('EVALUATED',rec['method'],result['all'],flush=True);del mesh,scene;gc.collect()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--cases',nargs='+',required=True);p.add_argument('--batch',required=True);a=p.parse_args();evaluate(a.cases,a.batch)
