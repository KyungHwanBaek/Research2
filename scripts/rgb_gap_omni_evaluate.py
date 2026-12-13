#!/usr/bin/env python3
"""Evaluate fixed gap candidates using side/back LiDAR rays as well as RGB FoV."""
from pathlib import Path
import json,time
import numpy as np,open3d as o,h5py
from PIL import Image,ImageDraw
import rgb_gap_roi_20261124 as g
from rgb_quality_evaluate import metrics


def run():
    frozen=json.loads((g.OUT/'frozen_models.json').read_text());guard=json.loads((g.OUT/'frozen_supported_patch.json').read_text());records=frozen['models']+[guard]
    for r in records:assert g.sha(r['mesh'])==r['sha256']
    assert g.sha(g.CAMERA)==frozen['camera_sha256']==guard['camera_sha256']
    dest=g.OUT/'evaluation_omni';dest.mkdir(exist_ok=True);protocol={'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        'reason':'Initial RGB-FoV ROI evaluation contained0 core returns. Raw audit found3717 side/back returns. Add identical all-direction ROI evaluation without altering existing models.',
        'reference':'All positive finite raw per-capture LiDAR returns3..35m in the fixed RGB-derived ROI; no RGB FoV restriction and no projected-pixel deduplication.',
        'metric':'First intersection on emitted LiDAR ray, missing penalty1m, error clipped1m; camera poses/extrinsic not fitted to LiDAR.',
        'independence_limit':'Development scene, already exposed global sensor scores; RGB-estimated poses used to place both camera models and reference rays. No independent survey trajectory.',
        'models':records,'ROI_core':json.loads((g.OUT/'design.json').read_text())['ROI_core_local_xyz_m']}
    target=dest/'protocol.json'
    if target.exists():assert json.loads(target.read_text())['models']==records
    else:g.save(target,protocol)
    raw=g.ROOT/'data/extracted/01-26-15-41-24';frames=sorted(p for p in raw.iterdir() if (p/'rgb/left_distorted.png').exists());c=np.load(g.CAMERA);E=np.load(raw/'cam2lidar.npy').copy();E[:3,3]/=1000;E[3]=[0,0,0,1];L2C=np.linalg.inv(E);refs=[]
    with h5py.File(raw/'storage.hdf5','r') as h5:
        for j,n in enumerate(c['names'].tolist()):
            if not n.startswith('left/'):continue
            frame=int(Path(n).stem);x=h5['frame'][frames[frame].name]['lidar/points'][:].reshape(-1,3);d=np.linalg.norm(x,axis=1);valid=np.isfinite(x).all(1)&(d>=3)&(d<=35);x,d=x[valid],d[valid];P=c['poses'][j];laser=P@L2C;world=x@laser[:3,:3].T+laser[:3,3];keep=g.inside(world)
            if not keep.any():continue
            x,d,world=x[keep],d[keep],world[keep];directions=x/d[:,None]@laser[:3,:3].T;rays=np.c_[np.broadcast_to(laser[:3,3],directions.shape),directions].astype('float32');refs.append({'frame':frame,'rays':rays,'distance':d,'world':world,'core':g.inside(world,True)})
    points=np.concatenate([r['world'][r['core']] for r in refs]);A,C=g.axes();local=(points-C)@A;bins=np.floor((local[:,[0,2]]-[-11.5,25])/.1).astype(int);occupied=len(np.unique(bins,axis=0));Ncells=45*90
    pointinfo={'core_returns':len(points),'core_unique_10cm_horizontal_cells':occupied,'core_10cm_horizontal_cells':Ncells,'core_reference_footprint_percent':occupied/Ncells*100,'frames_with_core_returns':[r['frame'] for r in refs if r['core'].any()]};g.save(dest/'reference_coverage.json',pointinfo);np.savez_compressed(dest/'reference_points_evaluation_only.npz',world=points,local=local)
    im=Image.new('RGB',(360,720),(19,26,24));dr=ImageDraw.Draw(im)
    for x,y,z in local:
        u=(x+11.5)/4.5*360;v=(34-z)/9*720;dr.ellipse((u-1,v-1,u+1,v+1),fill=(255,211,100))
    im.save(g.DELIVERY/'assets/omni_reference_top.png')
    results=[]
    for rec in records:
        assert g.sha(rec['mesh'])==rec['sha256'];mesh=o.io.read_triangle_mesh(rec['mesh']);scene=o.t.geometry.RaycastingScene(nthreads=3);scene.add_triangles(o.t.geometry.TriangleMesh.from_legacy(mesh));ee=[];hh=[];cc=[];ff=[];front=[];per=[]
        for r in refs:
            pred=scene.cast_rays(o.core.Tensor(r['rays']),nthreads=3)['t_hit'].numpy();hit=np.isfinite(pred);e=np.where(hit,np.abs(pred-r['distance']),np.inf);ee.append(e);hh.append(hit);cc.append(r['core']);ff.append(np.full(len(e),r['frame']));front.append(hit&(pred<r['distance']-.5))
            if r['core'].any():per.append({'frame':r['frame'],**metrics(e[r['core']],hit[r['core']])})
        e,h,co,f,fr=map(np.concatenate,[ee,hh,cc,ff,front]);result={'method':rec['method'],'ROI_core':metrics(e[co],h[co]),'ROI_context':metrics(e,h),'ROI_false_front_50cm_percent':float(fr[co].mean()*100),'per_frame':per};results.append(result);g.save(dest/(rec['method']+'.json'),result);g.save(dest/'summary.json',results);print(json.dumps({'method':rec['method'],**result['ROI_core'],'false_front_50cm_percent':result['ROI_false_front_50cm_percent']}),flush=True)
    print('REFERENCE',pointinfo,flush=True)


if __name__=='__main__':run()
