"""Depth-conditioned inference without post-hoc scale fitting: control case."""
import numpy as np,warnings,argparse
from rgb_surface_common import OUT,SOURCE,save
def run(strict=False):
 source=OUT/('RGB_depth_strict' if strict else 'RGB_depth_conditioned');prefix='RGB_strict' if strict else 'RGB_cue';assert (source/'report.json').exists();data={}
 for path in sorted(source.glob('batch_*.npz')):
  z=np.load(path)
  for a,j in enumerate(z['ids']):data.setdefault(int(j),[]).append((z['depth'][a],z['K'][a]))
 assert len(data)==88;folders={t:OUT/'depths'/t.replace('RGB_cue',prefix) for t in ['RGB_cue_raw','RGB_cue_soft','RGB_cue_free']}
 for folder in folders.values():folder.mkdir(parents=True,exist_ok=True)
 rows=[]
 for j,values in data.items():
  base=dict(np.load(SOURCE/f'{j:03d}.npz'));assert all(np.allclose(v[1],base['K'],atol=.01) for v in values),'Preprocessing changed intrinsics';ds=np.array([v[0] for v in values]);ds=np.where(ds>0,ds,np.nan)
  with warnings.catch_warnings():warnings.simplefilter('ignore');depth=np.nanmedian(ds,axis=0)
  fallback=~np.isfinite(depth)|(depth<=1)|(depth>=45);depth[fallback]=base['depth'][fallback];known=base['measured'];hard=depth.copy();hard[known]=base['depth'][known];soft=depth.copy();safe=known&~fallback&(np.abs(depth-base['depth'])<.15+.03*base['depth']);soft[known]=base['depth'][known];soft[safe]=.5*depth[safe]+.5*base['depth'][safe]
  for tag,d,mask in [('RGB_cue_raw',hard,known),('RGB_cue_soft',soft,known),('RGB_cue_free',depth,known&fallback)]:np.savez_compressed(folders[tag]/f'{j:03d}.npz',**{**base,'depth':d.astype('float32'),'measured':mask})
  rows.append({'view':j,'fallback_pixels':int(fallback.sum()),'softened_measured_pixels':int(safe.sum())})
 for tag,folder in folders.items():save(folder/'report.json',{'method':folder.name,'LiDAR_used':False,'PatchMatch_used':False,'posthoc_depth_scale_fit':False,'network_depth_input':'RGB multi-ray measured pixels only','network_depth_minimum_RGB_support':5 if strict else 3,'measured_RGB_depth_fixed':tag=='RGB_cue_raw','measured_mask_semantics':'Original measured locations; values50% blended with RGB-conditioned prediction if consistent' if tag=='RGB_cue_soft' else ('Only fallback pixels retain measured status; all valid neural outputs kept' if tag=='RGB_cue_free' else 'Raw measured RGB depths fixed'),'rows':rows})
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--strict',action='store_true');run(p.parse_args().strict)
