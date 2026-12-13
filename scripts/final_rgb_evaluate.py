"""Last batch sensor-only assessment, after geometry/metadata freeze."""
import json,numpy as np
from final_rgb_common import OUT,ROOT,SRC,CAM,save,sha
CASES=['control88','new88_t40','new88_t80','new88_t120','supported88','local_mask_small','local_mask_large','graph_rgb','graph_rgb_photo','poisson20','poisson45','graft_verified']
def images(case):
    folder=OUT/'depths'/case
    for p in sorted(folder.glob('[0-9][0-9][0-9].npz')):
        if int(p.stem)%2==0:yield dict(np.load(p))
def run():
    import mentor_metric_eval as e
    e.OUT=OUT;e.images=images;e.evaluate(CASES,'final')
    from rgb_conditioned_response import in_blocks
    ref=np.load(ROOT/'experiments/rgb_improve_20261204/evaluation/reference.npz');world=ref['rays'][:,:3]+ref['rays'][:,3:]*ref['distance'][:,None];folder=OUT/'evaluation/final';regions={}
    for name,half,cases in [('small',.7,['local_mask_small']),('large',1.4,['local_mask_large'])]:
        mask=in_blocks(world,half);rows={}
        for case in cases:
            z=np.load(folder/(case+'_depth_errors.npz'));rows[case]=e.stats(z['pred'][mask],z['truth'][mask],ref['distance'][mask])
        p=ROOT/'experiments/rgb_conditioned_completion_20261207/evaluation/all_conditions/map_native_sim3_control_depth_errors.npz';z=np.load(p);rows['unmodified_prior']=e.stats(z['pred'][mask],z['truth'][mask],ref['distance'][mask]);regions[name]={'reference_count':int(mask.sum()),'results':rows}
    save(folder/'masked_local_results.json',regions)
    r=json.loads((folder/'results.json').read_text());base=r['previous_best_pipeline']['mesh_ray_range']['all'];order=sorted(r,key=lambda x:r[x]['mesh_ray_range']['all']['clipped1m_missing1m_cm']);save(OUT/'final_selection.json',{'lowest_capped_score':order[0],'ranking':order,'previous_score':base,'results':{k:v['mesh_ray_range']['all'] for k,v in r.items()},'same_scene_development':True,'no_further_work_promised':True});print('FINAL_EVALUATION_COMPLETE',order,flush=True)
if __name__=='__main__':run()
