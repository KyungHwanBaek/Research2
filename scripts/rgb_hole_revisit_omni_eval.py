"""Score frozen inferred surfaces on raw returns outside the camera FoV too."""
import json,gc,argparse,numpy as np,open3d as o
from rgb_hole_revisit_common import OUT,BASE,CAM,save,sha
from mentor_metric_eval import stats
def run(cases=None,batch='evaluation_omni'):
    if cases is None:cases=['harmonic','biharmonic','screened','rgb_guarded','rgb_preserved']
    dest=OUT/batch;dest.mkdir(exist_ok=True);records=[]
    for case in cases:
        p=OUT/'models'/case/'patch.ply';records.append({'case':case,'patch':str(p),'sha256':sha(p)})
    save(dest/'frozen.json',{'baseline':str(BASE),'baseline_sha256':sha(BASE),'camera_sha256':sha(CAM),'records':records,'reference_sha256':sha(OUT/'evaluation/void_all_direction_returns.npz'),'note':'Additional diagnostic after the first FoV development scores were known. Shapes unchanged; no sensor-based surface tuning. ROI is still the original RGB-derived void mask.'})
    ref=np.load(OUT/'evaluation/void_all_direction_returns.npz');truth=ref['distance'];groups={'all_predeclared_voids':np.ones(len(truth),bool),'inside_camera_FoV':ref['RGB_FoV'],'outside_camera_FoV':~ref['RGB_FoV']}
    for rid in [347,301,609,1081,860,323,442]:groups['RGB_region_'+str(rid)]=ref['region']==rid
    mesh=o.io.read_triangle_mesh(str(BASE));tensor=o.t.geometry.TriangleMesh.from_legacy(mesh);del mesh;gc.collect();results={}
    for case in ['baseline']+cases:
        scene=o.t.geometry.RaycastingScene(nthreads=3);scene.add_triangles(tensor)
        if case!='baseline':
            patch=o.io.read_triangle_mesh(str(OUT/'models'/case/'patch.ply'));scene.add_triangles(o.t.geometry.TriangleMesh.from_legacy(patch));del patch
        pred=scene.cast_rays(o.core.Tensor(ref['rays']),nthreads=3)['t_hit'].numpy();results[case]={k:stats(pred[m],truth[m],truth[m]) for k,m in groups.items()};np.savez_compressed(dest/(case+'_errors.npz'),pred=pred,truth=truth,error=np.abs(pred-truth),region=ref['region'],frame=ref['frame'],RGB_FoV=ref['RGB_FoV']);save(dest/'results.json',results);print('OMNI_VOID',case,{k:{'n':v['returns'],'score':v['clipped1m_missing1m_cm'],'median':v['median_valid_uncapped_cm'],'mean':v['MAE_valid_uncapped_cm'],'within20':v['within20_all_percent']} for k,v in results[case].items()},flush=True);del scene;gc.collect()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cases',nargs='+');p.add_argument('--batch',default='evaluation_omni');a=p.parse_args();run(a.cases,a.batch)
