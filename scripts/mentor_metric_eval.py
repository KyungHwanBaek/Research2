"""Sensor-only evaluator. Absolute accuracy and coverage are separate."""
import argparse,json,time,gc,numpy as np,cv2,open3d as o
from mentor_metric_common import ROOT,OUT,PRIOR,BASE_RECORD,CAM,C,NAMES,CAL,save,sha
from mentor_metric_build import images
def stats(pred,truth,range_):
 hit=np.isfinite(pred)&(pred>0);e=np.where(hit,np.abs(pred-truth),np.inf);valid=e[hit];signed=(pred-truth)[hit];n=len(e)
 return {'returns':n,'valid_returns':int(hit.sum()),'coverage_percent':float(hit.mean()*100) if n else 0,'MAE_valid_uncapped_cm':float(valid.mean()*100) if len(valid) else None,'RMSE_valid_uncapped_cm':float(np.sqrt(np.mean(valid**2))*100) if len(valid) else None,'median_valid_uncapped_cm':float(np.median(valid)*100) if len(valid) else None,'signed_median_bias_cm':float(np.median(signed)*100) if len(valid) else None,'median_predicted_over_measured':float(np.median(pred[hit]/truth[hit])) if hit.any() else None,'within20_all_percent':float((e<=.2).mean()*100) if n else 0,'within20_valid_percent':float((valid<=.2).mean()*100) if len(valid) else None,'clipped1m_missing1m_cm':float(np.minimum(e,1).mean()*100) if n else None}
def sample(case,ref,lr_limit=None):
 q=ref['raw']@ref['L2C'][:3,:3].T+ref['L2C'][:3,3];f=ref['frame'];pred=np.full(len(f),np.nan);gt=np.full(len(f),np.nan)
 for z in images(case):
  frame=int(z['frame']) if 'frame' in z else int(ROOT.__class__(NAMES[int(z['view'])]).stem);choose=f==frame;v=q[choose]@z.get('Rrect',np.eye(3)).T;K=z['K'];uv=v[:,:2]/np.maximum(v[:,2:],1e-9)*[K[0,0],K[1,1]]+K[:2,2];h,w=z['depth'].shape;inside=(v[:,2]>1)&(uv[:,0]>=0)&(uv[:,0]<w-1)&(uv[:,1]>=0)&(uv[:,1]<h-1);idx=np.rint(uv).astype(int);xx=np.clip(idx[:,0],0,w-1);yy=np.clip(idx[:,1],0,h-1);d=z['depth'][yy,xx];valid=inside&(d>0)
  if lr_limit is not None:valid&=z['lr_error'][yy,xx]<lr_limit
  pred[choose]=np.where(valid,d,np.nan);gt[choose]=v[:,2]
 assert np.isfinite(gt).all();return pred,gt
def evaluate(cases,batch):
 dest=OUT/'evaluation'/batch;dest.mkdir(parents=True,exist_ok=True);records=[]
 for case in cases:
  model=OUT/'models'/case;assert (model/'construction.json').exists();record={'case':case,'mesh':str(model/'surface.ply'),'mesh_sha256':sha(model/'surface.ply'),'construction_sha256':sha(model/'construction.json')}
  folder=OUT/('raft_'+case.removeprefix('raft_').rsplit('_',1)[0]) if case.startswith('raft_') else OUT/'depths'/case;record['depth_sha256']={str(p):sha(p) for p in sorted(folder.glob('[0-9][0-9][0-9].npz'))};records.append(record)
 baseline=json.loads(BASE_RECORD.read_text());path=ROOT.__class__(baseline['selected_mesh']);assert sha(path)==baseline['selected_mesh_sha256'];save(dest/'frozen.json',{'records':records,'baseline':str(path),'baseline_sha256':sha(path),'camera_sha256':sha(CAM),'protocol_sha256':sha(OUT/'protocol.json'),'time_UTC':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'sensor_access_after_freeze':True,'LiDAR_fitting':False})
 ref=dict(np.load(PRIOR/'evaluation/reference.npz'));assert len(ref['distance'])==155754;r=ref['distance'];frames=ref['frame'];groups={'all':np.ones(len(r),bool),'near3to10m':r<10,'far10to35m':r>=10,'student_hall':frames>=20};results={};curves={}
 for record in records+[{'case':'previous_best_pipeline','mesh':str(path),'mesh_sha256':sha(path)}]:
  case=record['case'];assert sha(ROOT.__class__(record['mesh']))==record['mesh_sha256'];value={}
  if case!='previous_best_pipeline':
   pd,gt=sample(case,ref);value['single_view_depth_z']={name:stats(pd[m],gt[m],r[m]) for name,m in groups.items()};np.savez_compressed(dest/(case+'_depth_errors.npz'),pred=pd,truth=gt,error=np.abs(pd-gt),frame=frames)
   if case.startswith('raft_') and case.endswith('_standard'):
    rows=[]
    for threshold in [.25,.5,1.,1.5]:
     x,y=sample(case,ref,threshold);rows.append({'LR_threshold_px':threshold,**stats(x,y,r)})
    curves[case]=rows
  mesh=o.io.read_triangle_mesh(record['mesh']);scene=o.t.geometry.RaycastingScene(nthreads=3);scene.add_triangles(o.t.geometry.TriangleMesh.from_legacy(mesh));pred=scene.cast_rays(o.core.Tensor(ref['rays']),nthreads=3)['t_hit'].numpy();value['mesh_ray_range']={name:stats(pred[m],r[m],r[m]) for name,m in groups.items()};np.savez_compressed(dest/(case+'_mesh_errors.npz'),pred=pred,truth=r,error=np.abs(pred-r),frame=frames);results[case]=value;save(dest/'results.json',results);save(dest/'accuracy_coverage.json',curves);print('METRIC_EVAL',case,'depth',value.get('single_view_depth_z',{}).get('all'),'mesh',value['mesh_ray_range']['all'],flush=True);del mesh,scene;gc.collect()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--cases',nargs='+',required=True);p.add_argument('--batch',required=True);a=p.parse_args();evaluate(a.cases,a.batch)
