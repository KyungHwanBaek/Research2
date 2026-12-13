"""Freeze all predicted patches, then assess with evaluation-only sensor rays."""
import json,gc,argparse,numpy as np,open3d as o
from rgb_hole_revisit_common import ROOT,OUT,CAM,BASE,save,sha
from mentor_metric_eval import stats
CASES=['harmonic','biharmonic','screened','rgb_guarded']
def run(cases=CASES,batch='evaluation'):
    dest=OUT/batch;dest.mkdir(exist_ok=True);records=[]
    for case in cases:
        folder=OUT/'models'/case
        records.append({'case':case,'patch':str(folder/'patch.ply'),'patch_sha256':sha(folder/'patch.ply'),'construction_sha256':sha(folder/'construction.json')})
    save(dest/'frozen.json',{'camera_sha256':sha(CAM),'baseline':str(BASE),'baseline_sha256':sha(BASE),'records':records,'protocol_sha256':sha(OUT/'protocol.json'),'chart_audit_sha256':sha(OUT/'chart_audit.npz'),'prediction_sha256':sha(OUT/'completed_charts.npz'),'RGB_internal_validation_sha256':sha(OUT/'RGB_hide_recover.json'),'sensor_read_after_geometry_freeze':True,'all_earlier_development_scores_known':True,'PatchMatch_executed':False})
    # This is the first sensor-reference access in the new geometry pipeline.
    ref=np.load(ROOT/'experiments/rgb_improve_20261204/evaluation/reference.npz');rays=ref['rays'];truth=ref['distance'];world=rays[:,:3]+rays[:,3:]*truth[:,None];chart=np.load(OUT/'RGB_chart.npz');p=(world-chart['origin'])@chart['axes'];a=np.load(OUT/'chart_audit.npz');xs,zs,res=a['xs'],a['zs'],float(a['res']);x=np.rint((p[:,0]-xs[0])/res).astype(int);z=np.rint((p[:,2]-zs[0])/res).astype(int);inside=(x>=0)&(x<len(xs))&(z>=0)&(z<len(zs))&(p[:,1]>-6)&(p[:,1]<10);ix=np.clip(x,0,len(xs)-1);iz=np.clip(z,0,len(zs)-1);region=a['labels'][iz,ix];in_void=inside&a['void'][iz,ix];groups={'all':np.ones(len(truth),bool),'original_void_projection':in_void}
    audit=json.loads((OUT/'audit.json').read_text())['regions']
    for row in audit[:12]:
        mask=in_void&(region==row['region'])
        if mask.sum()>=15:groups['region_'+str(row['region'])]=mask
    mesh=o.io.read_triangle_mesh(str(BASE));tensor=o.t.geometry.TriangleMesh.from_legacy(mesh);del mesh;gc.collect();out={};baseline=None
    for case in ['baseline']+cases:
        scene=o.t.geometry.RaycastingScene(nthreads=3);scene.add_triangles(tensor)
        if case!='baseline':
            patch=o.io.read_triangle_mesh(str(OUT/'models'/case/'patch.ply'));scene.add_triangles(o.t.geometry.TriangleMesh.from_legacy(patch));del patch
        pred=scene.cast_rays(o.core.Tensor(rays),nthreads=3)['t_hit'].numpy();rows={name:stats(pred[mask],truth[mask],truth[mask]) for name,mask in groups.items()};error=np.where(np.isfinite(pred),np.abs(pred-truth),np.inf)
        if baseline is None:baseline=error
        rows['paired_change']={'newly_within20cm':int(((error<=.2)&(baseline>.2)).sum()),'newly_outside20cm':int(((error>.2)&(baseline<=.2)).sum()),'added_first_intersections':int((~np.isfinite(baseline)&np.isfinite(error)).sum()),'changed_return_count':int((np.abs(np.minimum(error,1)-np.minimum(baseline,1))>1e-6).sum())}
        out[case]=rows;np.savez_compressed(dest/(case+'_errors.npz'),pred=pred,truth=truth,error=error,frame=ref['frame'],inside_void=in_void,region=region);save(dest/'results.json',out);print('HOLE_EVAL',case,rows,flush=True);del scene;gc.collect()
    save(dest/'groups.json',{'definition':'RGB mesh-derived bounded top-down gaps. A raw return belongs to a void group if its world XYZ projects into the predeclared gap mask and its height lies in the original RGB chart range. No ROI picked using sensor errors.','sizes':{k:int(v.sum()) for k,v in groups.items()}})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cases',nargs='+',default=CASES);p.add_argument('--batch',default='evaluation');a=p.parse_args();run(a.cases,a.batch)
