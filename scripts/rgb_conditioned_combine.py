"""Second development batch: combine two promising RGB-only components."""
import numpy as np
import rgb_conditioned_response as response
from rgb_conditioned_common import OUT,save
def run():
    response.NATIVE=OUT/'depths/map_sparse';rows=[]
    for j in range(88):
        z,g,p,c,sd,r=response.prepare(j);rows.append(r)
        for name,hard in [('map_sparse_gp',False),('map_sparse_gp_hard',True)]:
            d=p.copy()
            if hard:
                a=np.load(OUT/'conditioning_inputs/dense'/f'{j:03d}.npz');assert np.allclose(z['K'],a['K']);keep=a['depth']>1;d[keep]=a['depth'][keep]
            folder=OUT/'depths'/name;folder.mkdir(parents=True,exist_ok=True);np.savez_compressed(folder/f'{j:03d}.npz',**{**z,'depth':d,'GP_log_std':sd})
    for name in ['map_sparse_gp','map_sparse_gp_hard']:save(OUT/'depths'/name/'alignment.json',{'method':name,'complete':True,'RGB_views':88,'LiDAR_used':False,'records':rows,'development_note':'Combination selected after first-batch sensor evaluation, not an independent blind test. Same response/GP parameters; no fitting to sensor values.'})
    print('COMBINED_RGB_COMPONENTS',flush=True)
if __name__=='__main__':run()
