"""Sensor-only evaluator, separated from RGB construction. No fitting to LiDAR."""
import argparse,json,time,hashlib,gc
import numpy as np,open3d as o
from rgb_improve_20261204 import ROOT,OUT,OLD,C,CAM,NAMES,save
from metric_calibration_evaluate_20261204 import CASES
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for a in iter(lambda:f.read(1048576),b''):h.update(a)
 return h.hexdigest()
def references():
 cached=OUT/'evaluation/reference.npz'
 if cached.exists():return dict(np.load(cached))
 import h5py
 rawfolder=ROOT/'data/extracted/01-26-15-41-24';frames=sorted(p for p in rawfolder.iterdir() if (p/'rgb/left_distorted.png').exists());cal=np.load(rawfolder/'calibration.npz');E=np.load(rawfolder/'cam2lidar.npy').copy();E[:3,3]/=1000;E[3]=[0,0,0,1];L=np.linalg.inv(E);rrs=[];rays=[];ff=[];raws=[]
 with h5py.File(rawfolder/'storage.hdf5','r') as h:
  for name in NAMES:
   if not name.startswith('left/'):continue
   f=int(ROOT.__class__(name).stem);j=NAMES.index(name);raw=h['frame'][frames[f].name]['lidar/points'][:].reshape(-1,3);rr=np.linalg.norm(raw,axis=1);q=raw@L[:3,:3].T+L[:3,3];K=cal['mtx_left'];uv=q[:,:2]/np.maximum(q[:,2:],1e-9)*[K[0,0],K[1,1]]+K[:2,2];good=np.isfinite(raw).all(1)&(rr>=3)&(rr<=35)&(q[:,2]>1)&(uv[:,0]>=0)&(uv[:,0]<1440)&(uv[:,1]>=0)&(uv[:,1]<1080);raw,rr,q,uv=raw[good],rr[good],q[good],uv[good];pix=np.floor(uv).astype(int);order=np.argsort(q[:,2]);_,ii=np.unique(pix[order,1]*1440+pix[order,0],return_index=True);ii=order[ii];raw,rr,q=raw[ii],rr[ii],q[ii];common=np.ones(len(q),bool)
   for case in CASES:
    z=np.load(OLD/case/f'{f:03d}.npz');v=q@z['Rrect'].T;k=z['input_K'] if 'input_K' in z else z['K'];uv=v[:,:2]/np.maximum(v[:,2:],1e-9)*[k[0,0],k[1,1]]+k[:2,2];height,width=z['depth'].shape;common&=(v[:,2]>1)&(uv[:,0]>=0)&(uv[:,0]<width-1)&(uv[:,1]>=0)&(uv[:,1]<height-1)
   raw,rr=raw[common],rr[common];pose=C['poses'][j]@L;d=(raw/rr[:,None])@pose[:3,:3].T;rays.append(np.c_[np.broadcast_to(pose[:3,3],d.shape),d].astype('float32'));rrs.append(rr);ff.append(np.full(len(rr),f,'int16'));raws.append(raw)
 data={'rays':np.concatenate(rays),'distance':np.concatenate(rrs),'frame':np.concatenate(ff),'raw':np.concatenate(raws),'L2C':L};assert len(data['distance'])==155754;cached.parent.mkdir(exist_ok=True);np.savez_compressed(cached,**data);return data
def metrics(error):
 hit=np.isfinite(error);miss=1-hit.mean();return {'returns':len(error),'clipped_MAE_cm':float(np.minimum(error,1).mean()*100),'hit_percent':float(hit.mean()*100),'within10_percent':float((error<=.1).mean()*100),'within20_percent':float((error<=.2).mean()*100),'missing_penalty_cm':float(miss*100),'hit_error_component_cm':float(np.where(hit,np.minimum(error,1),0).mean()*100),'hit_only_median_cm':float(np.median(error[hit])*100) if hit.any() else None}
def evaluate(batch,cases):
 folder=OUT/'evaluation'/batch;folder.mkdir(parents=True,exist_ok=True);records=[]
 for c in cases:
  path=OUT/'models'/c/'surface.ply';info=OUT/'models'/c/'reconstruction.json';assert path.exists() and info.exists();records.append({'method':c,'mesh':str(path),'mesh_sha256':sha(path),'record_sha256':sha(info)})
 baseline=ROOT/'experiments/rgb_major_recovery_20261124/models/isotropic_rgb_graphcut/surface.ply';records.append({'method':'previous_RGB_mesh','mesh':str(baseline),'mesh_sha256':sha(baseline)})
 freeze={'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'camera_sha256':sha(CAM),'design_sha256':sha(OUT/'design.json'),'records':records,'LiDAR_fitting':False,'same_development_scene':True};save(folder/'frozen.json',freeze)
 ref=references();results={}
 for record in records:
  path=ROOT.__class__(record['mesh']);assert sha(path)==record['mesh_sha256'];mesh=o.io.read_triangle_mesh(str(path));scene=o.t.geometry.RaycastingScene(nthreads=3);scene.add_triangles(o.t.geometry.TriangleMesh.from_legacy(mesh));pred=scene.cast_rays(o.core.Tensor(ref['rays']),nthreads=3)['t_hit'].numpy();error=np.abs(pred-ref['distance']);f=ref['frame'];r=ref['distance'];result={'all':metrics(error),'student_hall':metrics(error[f>=20]),'near':metrics(error[r<10]),'far':metrics(error[r>=10]),'false_front30_percent':float((pred<ref['distance']-.3).mean()*100),'per_frame':[{'frame':int(v),**metrics(error[f==v])} for v in np.unique(f)]};results[record['method']]=result;np.savez_compressed(folder/f'{record["method"]}_errors.npz',error=error,pred=pred,frame=f);save(folder/'results.json',results);print('EVALUATED',record['method'],result['all'],flush=True);del mesh,scene;gc.collect()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--batch',required=True);p.add_argument('--cases',nargs='+',required=True);a=p.parse_args();evaluate(a.batch,a.cases)
