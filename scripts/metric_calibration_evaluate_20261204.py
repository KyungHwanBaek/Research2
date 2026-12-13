"""Frozen-geometry evaluation. LiDAR access exists only in this evaluator.
Depth and mesh scores use identical raw returns for all four candidates.
"""
import json,time,argparse
import numpy as np
import metric_calibration_20261204 as m
CASES=['raft_factory','raft_rgb_calibrated','map_intrinsics','map_intrinsics_pose','map_intrinsics_stereo_scale','map_intrinsics_pose_stereo_scale','map_rgb_anchors']
def freeze():
 records=[]
 for case in CASES:
  paths=sorted((m.OUT/case).glob('[0-9][0-9][0-9].npz'));assert len(paths)==44,(case,len(paths))
  mesh=m.OUT/'models'/case/'surface.ply';assert mesh.exists()
  records.append({'case':case,'mesh_sha256':m.sha(mesh),'depths':{p.name:m.sha(p) for p in paths}})
 baseline=m.ROOT/'experiments/rgb_major_recovery_20261124/models/isotropic_rgb_graphcut/surface.ply'
 m.save(m.OUT/'frozen_inputs.json',{'time_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'camera_sha256':m.sha(m.CAM),'protocol_sha256':m.sha(m.OUT/'protocol.json'),'models':records,'baseline_mesh':str(baseline),'baseline_sha256':m.sha(baseline),'evaluation':'Common raw returns; 3..35m range; nearest return per factory left RGB pixel; intersection of calibrated image footprints. 1m clipped error, missing=1m. No LiDAR alignment or fitting. No blind-scene claim.'})
 print('FROZEN',len(records),flush=True)
def stats(error):
 hit=np.isfinite(error)
 return {'returns':len(error),'clipped_MAE_cm':float(np.minimum(error,1).mean()*100),'hit_coverage_percent':float(hit.mean()*100),'within_10cm_percent':float((error<=.1).mean()*100),'within_20cm_percent':float((error<=.2).mean()*100),'hit_only_median_cm':float(np.median(error[hit])*100) if hit.any() else None}
def evaluate():
 import h5py,open3d as o
 frozen=json.loads((m.OUT/'frozen_inputs.json').read_text());assert frozen['camera_sha256']==m.sha(m.CAM);assert frozen['protocol_sha256']==m.sha(m.OUT/'protocol.json')
 paths={}
 for row in frozen['models']:
  case=row['case'];assert row['mesh_sha256']==m.sha(m.OUT/'models'/case/'surface.ply')
  for n,digest in row['depths'].items():assert digest==m.sha(m.OUT/case/n)
  paths[case]=m.OUT/'models'/case/'surface.ply'
 baseline=m.Path(frozen['baseline_mesh']);assert m.sha(baseline)==frozen['baseline_sha256']
 paths['previous_RGB_mesh']=baseline
 E=np.load(m.RAW/'cam2lidar.npy').copy();E[:3,3]/=1000;E[3]=[0,0,0,1];L=np.linalg.inv(E)
 mesh_errors={c:[] for c in paths};depth_errors={c:[] for c in CASES};frames=[];distances=[];per=[];references=[]
 with h5py.File(m.RAW/'storage.hdf5','r') as h:
  for name in m.NAMES:
   if not name.startswith('left/'):continue
   f=int(m.Path(name).stem);j=m.NAMES.index(name);raw=h['frame'][m.FRAMES[f].name]['lidar/points'][:].reshape(-1,3);rr=np.linalg.norm(raw,axis=1);q=raw@L[:3,:3].T+L[:3,3];K=m.CAL['mtx_left'];uv=q[:,:2]/np.maximum(q[:,2:],1e-9)*[K[0,0],K[1,1]]+K[:2,2]
   good=np.isfinite(raw).all(1)&(rr>=3)&(rr<=35)&(q[:,2]>1)&(uv[:,0]>=0)&(uv[:,0]<1440)&(uv[:,1]>=0)&(uv[:,1]<1080)
   raw,rr,q,uv=raw[good],rr[good],q[good],uv[good]
   pix=np.floor(uv).astype(int);order=np.argsort(q[:,2]);_,ii=np.unique(pix[order,1]*1440+pix[order,0],return_index=True);ii=order[ii];raw,rr,q=raw[ii],rr[ii],q[ii]
   samples={};common=np.ones(len(q),bool)
   for case in CASES:
    z=np.load(m.OUT/case/f'{f:03d}.npz');v=q@z['Rrect'].T;k=z['input_K'] if 'input_K' in z else z['K'];uv=v[:,:2]/np.maximum(v[:,2:],1e-9)*[k[0,0],k[1,1]]+k[:2,2];height,width=z['depth'].shape
    good=(v[:,2]>1)&(uv[:,0]>=0)&(uv[:,0]<width-1)&(uv[:,1]>=0)&(uv[:,1]<height-1);common &= good;samples[case]=(z,v,uv)
   raw,rr=raw[common],rr[common];pose=m.C['poses'][j]@L;dirs=(raw/rr[:,None])@pose[:3,:3].T;rays=np.column_stack((np.broadcast_to(pose[:3,3],dirs.shape),dirs)).astype('float32');frame_report={'frame':f,'returns':len(rr),'depth':{},'mesh':{}}
   for case,(z,v,uv) in samples.items():
    ix=np.floor(uv[common]).astype(int);pred=z['depth'][ix[:,1],ix[:,0]];error=np.where(pred>0,np.abs(pred-v[common,2]),np.inf);depth_errors[case].append(error);frame_report['depth'][case]=stats(error)
   references.append({'frame':f,'rays':rays,'range':rr,'raw':raw})
   frames.append(np.full(len(rr),f));distances.append(rr);per.append(frame_report)
 for case,path in paths.items():
  scene=o.t.geometry.RaycastingScene(nthreads=3);legacy=o.io.read_triangle_mesh(str(path));scene.add_triangles(o.t.geometry.TriangleMesh.from_legacy(legacy));del legacy
  for i,row in enumerate(references):
   pred=scene.cast_rays(o.core.Tensor(row['rays']),nthreads=3)['t_hit'].numpy();err=np.abs(pred-row['range']);mesh_errors[case].append(err);per[i]['mesh'][case]=stats(err)
  del scene
  import gc;gc.collect();print('EVALUATED',case,stats(np.concatenate(mesh_errors[case])),flush=True)
 for i,row in enumerate(references):
  if row['frame'] in [0,24,26,34,42]:
   f=row['frame'];m.save(m.OUT/'evaluation'/f'frame_{f:03d}.json',per[i]);np.savez_compressed(m.OUT/'evaluation'/f'frame_{f:03d}_arrays.npz',raw=row['raw'],ranges=row['range'],**{c:mesh_errors[c][i] for c in paths})
 f=np.concatenate(frames);r=np.concatenate(distances);report={'protocol':frozen['evaluation'],'mesh':{},'single_view_depth':{},'per_frame':per,'warnings':['Single-view depth is optical-axis error; mesh is LiDAR ray-range error. Do not compare these two measures numerically.','MapAnything K and poses are soft-conditioned outputs; calibrated input K is used to locate each measured point in the input photo. Mesh evaluation includes camera prediction errors.','LiDAR extrinsic/timestamp uncertainty and RGB trajectory error remain; this is sensor agreement, not surveyed ground truth.','Previously developed scene; independent new-scene testing remains future work.','All TSDF outputs use only the 44 left depth images; MapAnything inference uses all 88 left/right images.']}
 for key,source in [('mesh',mesh_errors),('single_view_depth',depth_errors)]:
  for c,es in source.items():
   e=np.concatenate(es);report[key][c]={'all':stats(e),'student_hall_frames20plus':stats(e[f>=20]),'near_3to10m':stats(e[r<10]),'far_10to35m':stats(e[r>=10])}
 m.save(m.OUT/'evaluation/common_summary.json',report);print(json.dumps({k:v for k,v in report.items() if k in ['mesh','single_view_depth']},indent=2),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['freeze','evaluate']);a=p.parse_args();globals()[a.stage]()
