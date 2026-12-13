"""Preserve measured RGB corner geometry on the high-resolution-match result.
Region selected by RGB point density/curvature, never by sensor evaluation ROI.
"""
import argparse
from rgb_surface_common import ROOT,OUT,save
def run(full=False):
 if full:
  source=OUT/'models/precise384_standard_t100_v60/surface.ply';cache=OUT/'edge_cache/full_source';cache.mkdir(parents=True,exist_ok=True)
  if not (cache/'surface.ply').exists():(cache/'surface.ply').symlink_to(source,target_is_directory=False)
  code=(ROOT/'scripts/rgb_improve_structure_20261204.py').read_text();code=code.replace("prior=OUT/'models/rgb_measured_plus_map_weighted_t80/surface.ply'","prior=BASE_PRIOR").replace("OUT/'models/weighted_compact'","OUT/'edge_cache/full_source'").replace('for strength in [.5,1.]:','for strength in [.5]:').replace("f'RGB_structure_preserved_{int(strength*100)}'","f'precise_full_edge_{int(strength*100)}'");ns={'__name__':'full_RGB_edge_preservation'};exec(compile(code,'full_RGB_edge_preservation','exec'),ns);ns['OUT']=OUT;ns['BASE_PRIOR']=source;ns['run']();return
 code=(ROOT/'scripts/rgb_improve_structure_20261204.py').read_text();marker="prior=OUT/'models/rgb_measured_plus_map_weighted_t80/surface.ply'";assert marker in code;code=code.replace(marker,"prior=BASE_PRIOR").replace("OUT/'models/weighted_compact'","OUT/'models/precise_compact'").replace('1500000','3000000').replace("'method':'weighted_compact'","'method':'precise_compact'").replace("f'RGB_structure_preserved_{int(strength*100)}'","f'precise_edge_preserved_{int(strength*100)}'");ns={'__name__':'precision_RGB_edge_preservation'};exec(compile(code,'precision_RGB_edge_preservation','exec'),ns);ns['OUT']=OUT;ns['BASE_PRIOR']=OUT/'models/precise384_standard/surface.ply';ns['run']();save(OUT/'edge_preservation.json',{'LiDAR_used':False,'PatchMatch_used':False,'stair_template':False,'source':'High-resolution RGB correspondence result','edge_target':'Existing photo-only graph-cut surface, only near dense high-curvature RGB point neighborhoods. Original RGB point coordinates/camera scale unchanged.','compact_triangles':3000000})
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--full',action='store_true');run(p.parse_args().full)
