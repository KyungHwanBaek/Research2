#!/usr/bin/env python3
"""Evaluation-only audit: distinguish raw-return absence from FoV/range filtering."""
import json
from pathlib import Path
import h5py,numpy as np
import rgb_gap_roi_20261124 as g


def run():
    frozen=json.loads((g.OUT/'frozen_models.json').read_text())
    assert g.sha(g.CAMERA)==frozen['camera_sha256']
    for m in frozen['models']:assert g.sha(m['mesh'])==m['sha256']
    raw=g.ROOT/'data/extracted/01-26-15-41-24';frames=sorted(p for p in raw.iterdir() if (p/'rgb/left_distorted.png').exists());c=np.load(g.CAMERA);cal=np.load(raw/'calibration.npz');E=np.load(raw/'cam2lidar.npy').copy();E[:3,3]/=1000;E[3]=[0,0,0,1];L2C=np.linalg.inv(E);rows=[]
    with h5py.File(raw/'storage.hdf5','r') as h5:
        for j,name in enumerate(c['names'].tolist()):
            if not name.startswith('left/'):continue
            f=int(Path(name).stem);x=h5['frame'][frames[f].name]['lidar/points'][:].reshape(-1,3);finite=np.isfinite(x).all(1);x=x[finite];distance=np.linalg.norm(x,axis=1);x=x[distance>0];distance=distance[distance>0];cam=x@L2C[:3,:3].T+L2C[:3,3];P=c['poses'][j];world=cam@P[:3,:3].T+P[:3,3];core=g.inside(world,True);context=g.inside(world);K=cal['mtx_left'];uv=cam[:,:2]/np.maximum(cam[:,2:],1e-8)*[K[0,0],K[1,1]]+K[:2,2];fov=(cam[:,2]>1)&(uv[:,0]>=0)&(uv[:,0]<1440)&(uv[:,1]>=0)&(uv[:,1]<1080);rg=(distance>=3)&(distance<=35)
            rows.append({'frame':f,'raw_positive_finite_returns':len(x),'core_all_directions':int(core.sum()),'core_range3_35':int((core&rg).sum()),'core_range3_35_RGB_FoV':int((core&rg&fov).sum()),'context_all_directions':int(context.sum()),'context_range3_35':int((context&rg).sum()),'context_range3_35_RGB_FoV':int((context&rg&fov).sum())})
    keys=[k for k in rows[0] if k!='frame'];totals={k:sum(r[k] for r in rows) for k in keys};out={'scope':'Evaluation only; all LiDAR directions in each RGB-registered left capture, no surface changes or sensor fitting. Bounds are defined in RGB-estimated metric coordinates; not a surveyed region.','source_timestamps':len(frames),'registered_timestamps_audited':len(rows),'not_audited_due_no_RGB_pose':sorted(set(range(len(frames)))-{r['frame'] for r in rows}),'totals':totals,'per_frame':rows};g.save(g.OUT/'evaluation/raw_return_audit.json',out);print(json.dumps(out,indent=2)[:2000])


if __name__=='__main__':run()
