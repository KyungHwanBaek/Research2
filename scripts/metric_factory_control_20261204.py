"""Follow-up control: factory K in both RGB SfM and learned reconstruction.
Designed after inspecting first-run scores. Not a blind test. No PatchMatch.
"""
import argparse,json,numpy as np
import metric_calibration_20261204 as m
from metric_calibration_evaluate_20261204 import CASES,stats
MAIN=m.OUT
def configure():
 m.OUT=m.ROOT/'experiments/metric_calibration_factory_20261204';m.OUT.mkdir(exist_ok=True)
 m.CAM=m.ROOT/'experiments/rgb_major_recovery_20261124/multitrack/factory/cameras.npz';m.C=dict(np.load(m.CAM));m.NAMES=m.C['names'].tolist()
def setup():
 configure();m.setup();x=json.loads((m.OUT/'protocol.json').read_text());x['cases']=['raft_factory','map_intrinsics_pose'];x['follow_up']='Exploratory control after initial scores. Factory intrinsics also fixed during RGB SfM. No LiDAR correction or parameter optimization. RAFT depth reused unchanged; MapAnything repeated with consistent RGB pose input.';m.save(m.OUT/'protocol.json',x)
 for path in sorted((MAIN/'raft_factory').glob('[0-9][0-9][0-9].npz')):
  z=dict(np.load(path));f=int(z['frame']);j=m.NAMES.index(f'left/{f:06d}.png');p=m.C['poses'][j].copy();p[:3,:3]=p[:3,:3]@z['Rrect'].T;z['pose']=p;dest=m.OUT/'raft_factory';dest.mkdir(exist_ok=True);np.savez_compressed(dest/path.name,**z)
 print('CONTROL_SETUP',flush=True)
def infer():configure();m.map_run('map_intrinsics_pose')
def fuse():
 configure()
 for case in ['raft_factory','map_intrinsics_pose']:m.fuse(case)
def evaluate():
 import h5py,open3d as o
 configure();paths={c:m.OUT/'models'/c/'surface.ply' for c in ['raft_factory','map_intrinsics_pose']};m.save(m.OUT/'frozen_inputs.json',{'camera_sha256':m.sha(m.CAM),'meshes':{c:m.sha(p) for c,p in paths.items()},'protocol_sha256':m.sha(m.OUT/'protocol.json'),'same_current_scene_development_evaluation':True})
 E=np.load(m.RAW/'cam2lidar.npy').copy();E[:3,3]/=1000;E[3]=[0,0,0,1];L=np.linalg.inv(E);refs=[];frames=[];de={c:[] for c in paths}
 with h5py.File(m.RAW/'storage.hdf5','r') as h:
  for name in m.NAMES:
   if not name.startswith('left/'):continue
   f=int(m.Path(name).stem);raw=h['frame'][m.FRAMES[f].name]['lidar/points'][:].reshape(-1,3);rr=np.linalg.norm(raw,axis=1);q=raw@L[:3,:3].T+L[:3,3];K=m.CAL['mtx_left'];uv=q[:,:2]/np.maximum(q[:,2:],1e-9)*[K[0,0],K[1,1]]+K[:2,2];good=np.isfinite(raw).all(1)&(rr>=3)&(rr<=35)&(q[:,2]>1)&(uv[:,0]>=0)&(uv[:,0]<1440)&(uv[:,1]>=0)&(uv[:,1]<1080);raw,rr,q,uv=raw[good],rr[good],q[good],uv[good];pix=np.floor(uv).astype(int);order=np.argsort(q[:,2]);_,ii=np.unique(pix[order,1]*1440+pix[order,0],return_index=True);ii=order[ii];raw,rr,q=raw[ii],rr[ii],q[ii];common=np.ones(len(q),bool)
   # Exactly reproduce the first run's calibrated image footprint intersection.
   for c in CASES:
    z=np.load(MAIN/c/f'{f:03d}.npz');v=q@z['Rrect'].T;k=z['input_K'] if 'input_K' in z else z['K'];uv=v[:,:2]/np.maximum(v[:,2:],1e-9)*[k[0,0],k[1,1]]+k[:2,2];hh,ww=z['depth'].shape;common&=(v[:,2]>1)&(uv[:,0]>=0)&(uv[:,0]<ww-1)&(uv[:,1]>=0)&(uv[:,1]<hh-1)
   raw,rr,q=raw[common],rr[common],q[common];j=m.NAMES.index(name);P=m.C['poses'][j]@L;directions=(raw/rr[:,None])@P[:3,:3].T;rays=np.column_stack((np.broadcast_to(P[:3,3],directions.shape),directions)).astype('float32');refs.append((f,rays,rr));frames.append(np.full(len(rr),f))
   for c in paths:
    z=np.load(m.OUT/c/f'{f:03d}.npz');v=q@z['Rrect'].T;k=z['input_K'] if 'input_K' in z else z['K'];uv=v[:,:2]/v[:,2:]*[k[0,0],k[1,1]]+k[:2,2];idx=np.floor(uv).astype(int);d=z['depth'][idx[:,1],idx[:,0]];de[c].append(np.where(d>0,np.abs(d-v[:,2]),np.inf))
 frames=np.concatenate(frames);assert len(frames)==155754;report={}
 for c,path in paths.items():
  scene=o.t.geometry.RaycastingScene(nthreads=3);scene.add_triangles(o.t.geometry.TriangleMesh.from_legacy(o.io.read_triangle_mesh(str(path))));es=[]
  for f,rays,rr in refs:es.append(np.abs(scene.cast_rays(o.core.Tensor(rays),nthreads=3)['t_hit'].numpy()-rr))
  error=np.concatenate(es);report[c]={'mesh_all':stats(error),'student_hall':stats(error[frames>=20]),'single_view_depth':stats(np.concatenate(de[c]))};del scene
 m.save(m.OUT/'evaluation/summary.json',{'results':report,'reference':'Same 155754 raw LiDAR returns as initial run. Each reconstruction uses its own RGB-only camera gauge; no LiDAR alignment. No tuning to these scores. Exploratory control, same scene.'});print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['setup','infer','fuse','evaluate']);a=p.parse_args();globals()[a.stage]()
