"""Final coherent RGB merge: preserve the most precise measured depth pixels.

The old selected model used precise384 RGB correspondences. The first final
batch used an older measurement cache. Match the old measurement set before
deciding whether the new neural prior can improve the finished surface.
"""
import json, numpy as np
from final_rgb_common import ROOT, OUT, SRC, save, sha

def run():
    plan={'method':'high-resolution RGB measurements retained exactly; new sparse-conditioned GP prior only where measured mask is false',
          'measured_source':'experiments/rgb_surface_recovery_20261204/depths/precise384',
          'prior_source':str(SRC/'depths/map_sparse_gp'),
          'voxel_m':.06,'truncation_m':1.,'views':88,
          'edge_preservation_strength':.5,
          'selection':'Configuration fixed before this supplementary batch evaluation. Earlier same-scene development scores are known.',
          'LiDAR_fitting':False,'PatchMatch_used':False}
    save(OUT/'highres_plan.json',plan)
    source=ROOT/'experiments/rgb_surface_recovery_20261204/depths/precise384'
    target=OUT/'depths/highres_newprior';target.mkdir(parents=True,exist_ok=True)
    rows=[]
    for p in sorted(source.glob('[0-9][0-9][0-9].npz')):
        a=dict(np.load(p)); b=dict(np.load(SRC/'depths/map_sparse_gp'/p.name))
        assert np.allclose(a['K'],b['K']) and np.allclose(a['pose'],b['pose'])
        measured=a['measured'].astype(bool)&(a['depth']>1)
        depth=np.where(measured,a['depth'],b['depth']).astype('float32')
        np.savez_compressed(target/p.name,**{**a,'depth':depth,'measured':measured})
        rows.append({'view':p.stem,'measured_pixels':int(measured.sum())})
    save(target/'alignment.json',{**plan,'rows':rows})
    # Reuse the matched fusion implementation, changing only the measured mask
    # to the more precise RGB correspondences carried by this dataset.
    code=(ROOT/'scripts/final_rgb_fusion.py').read_text()
    code=code.replace("known=measured(j);valid=d>1", "known=z['measured'].astype(bool);valid=d>1")
    ns={'__name__':'highres_fusion'};exec(compile(code,'highres_fusion','exec'),ns)
    ns['build']('highres_newprior',1.)
    # Apply exactly the previous selected model's RGB edge-preservation rule.
    cache=OUT/'edge_cache/highres_source';cache.mkdir(parents=True,exist_ok=True)
    (cache/'surface.ply').symlink_to(OUT/'models/highres_newprior/surface.ply')
    edge=(ROOT/'scripts/rgb_improve_structure_20261204.py').read_text()
    edge=edge.replace("prior=OUT/'models/rgb_measured_plus_map_weighted_t80/surface.ply'", "prior=OUT/'models/highres_newprior/surface.ply'")
    edge=edge.replace("OUT/'models/weighted_compact'", "OUT/'edge_cache/highres_source'")
    edge=edge.replace('for strength in [.5,1.]:','for strength in [.5]:')
    edge=edge.replace("f'RGB_structure_preserved_{int(strength*100)}'", "'highres_newprior_edge'")
    en={'__name__':'highres_edges'};exec(compile(edge,'highres_edges','exec'),en);en['OUT']=OUT;en['run']()
    d=OUT/'models/highres_newprior_edge'
    meta=json.loads((d/'reconstruction.json').read_text());meta['plan_sha256']=sha(OUT/'highres_plan.json')
    save(d/'construction.json',meta)
    (OUT/'depths/highres_newprior_edge').symlink_to(target,target_is_directory=True)
    print('HIGHRES_COMPLETE',flush=True)

if __name__=='__main__':run()
