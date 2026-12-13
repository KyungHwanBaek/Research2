"""Ablation: same exact RGB depth observations, with/without neural conditioning."""
import numpy as np
from rgb_conditioned_common import OUT,NATIVE,save
def run():
    for name,source in [('map_original_hard',NATIVE),('map_dense_hard',OUT/'depths/map_dense')]:
        dest=OUT/'depths'/name;dest.mkdir(parents=True,exist_ok=True);rows=[]
        for j in range(88):
            z=dict(np.load(source/f'{j:03d}.npz'));a=np.load(OUT/'conditioning_inputs/dense'/f'{j:03d}.npz');assert np.allclose(z['K'],a['K']);d=z['depth'].copy();keep=a['depth']>1;d[keep]=a['depth'][keep];np.savez_compressed(dest/f'{j:03d}.npz',**{**z,'depth':d});rows.append({'view':j,'hard_RGB_pixels':int(keep.sum())})
        save(dest/'alignment.json',{'method':name,'RGB_views':88,'complete':True,'LiDAR_used':False,'ablation':'Same RGB measurements imposed exactly; original model vs RGB-depth-conditioned model elsewhere. Not an independent data split.','rows':rows})
    print('HARD_RGB_ABLATION_COMPLETE',flush=True)
if __name__=='__main__':run()
