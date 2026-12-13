"""Same observed TSDF as previous controls, with separate sensor-only evaluation."""
import argparse,json,numpy as np
from rgb_conditioned_common import OUT,ROOT,save
CASES=['response_global','response_gp','response_gp_confident','response_gp_masked','response_gp_masked_large','map_sparse','map_dense','map_original_hard','map_dense_hard','best_mesh_response_gp','best_mesh_map_dense']
COMBINED=['map_sparse_gp','map_sparse_gp_hard','best_mesh_map_sparse_gp_allviews']
def images(case):
    folder=OUT/'depths'/case;assert (folder/'alignment.json').exists()
    for p in sorted(folder.glob('[0-9][0-9][0-9].npz')):
        if int(p.stem)%2==0:yield dict(np.load(p))
def build(case):
    import mentor_metric_build as b
    b.OUT=OUT;b.images=images;b.build(case)
def control():
    previous=ROOT/'experiments/mentor_metric_followup_20261207';case='map_native_sim3_control'
    for parent in ['depths','models']:
        target=OUT/parent/case;target.parent.mkdir(exist_ok=True)
        if not target.exists():target.symlink_to(previous/parent/'map_native_sim3',target_is_directory=True)
def evaluate():
    control()
    import mentor_metric_eval as e
    e.OUT=OUT;e.images=images;e.evaluate(CASES+['map_native_sim3_control'],'all_conditions')
    # Sensor-derived region memberships are created only AFTER outputs freeze.
    from rgb_conditioned_response import in_blocks
    ref=dict(np.load(ROOT/'experiments/rgb_improve_20261204/evaluation/reference.npz'));world=ref['rays'][:,:3]+ref['rays'][:,3:]*ref['distance'][:,None];mask=in_blocks(world);folder=OUT/'evaluation/all_conditions';results=json.loads((folder/'results.json').read_text());rows={}
    for case in results:
        value={}
        for suffix,stage in [('depth','single_view_depth_z'),('mesh','mesh_ray_range')]:
            p=folder/(case+'_'+suffix+'_errors.npz')
            if not p.exists():continue
            z=np.load(p);value[stage]=e.stats(z['pred'][mask],z['truth'][mask],ref['distance'][mask])
        rows[case]=value
    save(folder/'simulated_hole_results.json',{'definition':'RGB-defined3D footprints; response_gp_masked excluded RGB depth anchors in these footprints across ALL images. RGB images and historical RGB camera poses remain available. Other methods did not exclude these anchors and are controls, not equivalent masked-input competitors. LiDAR used only for scoring.','reference_count':int(mask.sum()),'regions':json.loads((OUT/'spatial_mask.json').read_text()),'results':rows});print('CONDITIONED_EVALUATION_FINISHED',int(mask.sum()),flush=True)
    mask=in_blocks(world,1.4);rows={}
    for case in results:
        value={}
        for suffix,stage in [('depth','single_view_depth_z'),('mesh','mesh_ray_range')]:
            p=folder/(case+'_'+suffix+'_errors.npz')
            if p.exists():
                z=np.load(p);value[stage]=e.stats(z['pred'][mask],z['truth'][mask],ref['distance'][mask])
        rows[case]=value
    save(folder/'simulated_large_hole_results.json',{'definition':'Same RGB-derived centers with2.8m footprints. Only response_gp_masked_large withheld ALL RGB anchors in this full region. Others are controls, not equivalent masked-input methods. RGB photos/known camera trajectory retained.','reference_count':int(mask.sum()),'results':rows})
    noninput=np.zeros(len(world),bool);q=ref['raw']@ref['L2C'][:3,:3].T+ref['L2C'][:3,3]
    from rgb_conditioned_common import NAMES
    for j,n in enumerate(NAMES):
        if not n.startswith('left/'):continue
        z=np.load(OUT/'conditioning_inputs/dense'/f'{j:03d}.npz');K=z['K'];pick=ref['frame']==int(ROOT.__class__(n).stem);v=q[pick];uv=v[:,:2]/np.maximum(v[:,2:],1e-8)*[K[0,0],K[1,1]]+K[:2,2];h,w=z['depth'].shape;inside=(uv[:,0]>=0)&(uv[:,0]<w-1)&(uv[:,1]>=0)&(uv[:,1]<h-1);xy=np.rint(uv).astype(int);xy[:,0]=np.clip(xy[:,0],0,w-1);xy[:,1]=np.clip(xy[:,1],0,h-1);noninput[pick]=inside&(z['depth'][xy[:,1],xy[:,0]]==0)
    rows={}
    for case in ['map_native_sim3_control','map_sparse','map_dense','map_original_hard','map_dense_hard']:
        z=np.load(folder/(case+'_depth_errors.npz'));rows[case]=e.stats(z['pred'][noninput],z['truth'][noninput],ref['distance'][noninput])
    save(folder/'noninjected_pixel_results.json',{'reference_count':int(noninput.sum()),'definition':'Reference pixels where the dense RGB depth input was ZERO, same set for all methods. Tests influence beyond exact copied depth pixels; nearby context, RGB observations and known camera poses remain available.','results':rows})
def evaluate_combined():
    import mentor_metric_eval as e
    from rgb_conditioned_common import sha
    dest=OUT/'evaluation/combined_sparse_gp';dest.mkdir(parents=True,exist_ok=True);save(dest/'supplement_frozen.json',{'plan_sha256':sha(OUT/'supplemental_combination_plan.json'),'note':'Combination selected after first-batch sensor evaluation; fixed RGB-only settings, not a blind test.'});e.OUT=OUT;e.images=images;e.evaluate(COMBINED,'combined_sparse_gp')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['build','evaluate','evaluate_combined']);p.add_argument('--case',choices=CASES+COMBINED);a=p.parse_args();build(a.case) if a.stage=='build' else (evaluate_combined() if a.stage=='evaluate_combined' else evaluate())
