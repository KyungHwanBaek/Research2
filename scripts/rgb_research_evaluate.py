#!/usr/bin/env python3
"""Freeze geometry, then evaluate sensor consistency without feedback to fitting."""
import argparse,json,time
from pathlib import Path
import numpy as np,open3d as o3d
from rgb_research_common import ROOT,OLD,OUT,initialize,save,sha
import rgb_quality_evaluate as previous

def freeze(holdout=False):
    base=OUT/'holdout' if holdout else OUT;target=base/'frozen_models.json';assert not target.exists(),'Frozen evaluation must not be overwritten'
    expected={'mvs_baseline','roma_multi','roma_stereo','roma_wide'} if holdout else {'mvs_baseline','previous_best','selfcal_focal','roma_stereo','roma_wide','roma_multi','roma_multi_selfcal','stair_prior','stair_structural','roma_multi_denseBA','roma_denseBA_graphcut'}
    actual={p.parent.name for p in (base/'models').glob('*/surface.ply')};assert expected<=actual,('unfinished',expected-actual)
    records=[];common=None
    for path in sorted((base/'models').glob('*/surface.ply')):
        info=json.loads((path.parent/'reconstruction.json').read_text());camera=Path(info['camera'])
        records.append({'method':path.parent.name,'mesh':str(path),'sha256':sha(path),'camera':str(camera),'camera_sha256':sha(camera)})
        frames={int(Path(n).stem) for n in np.load(camera)['names'].tolist() if n.startswith('left/')}
        common=frames if common is None else common&frames
    protocol={'evaluation_common_frames':sorted(common),'scene':'01-26-15-36-18' if holdout else '01-26-15-41-24','distance':'first intersection on raw emitted LiDAR ray','range_m':[3,35],'missing_penalty_m':1,'clip_m':1,
        'FOV_and_RGB_ROI_intrinsics':'Fixed factory RGB K for all candidates, including focal-refined pose models. Identical reference returns across methods.',
        'alignment':'factory camera-to-LiDAR extrinsic; RGB estimated poses; no LiDAR pose, ICP or scale fitting',
        'interpretation':'Separate scene, no sensor feedback to method/parameter selection in this round' if holdout else 'Exploratory original-scene sensor consistency; scores from round1 previously seen',
        'design_sha256':sha(OUT/'preregistered_design.json')}
    save(base/'evaluation_protocol.json',protocol);save(target,{'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'models':records,'protocol_sha256':sha(base/'evaluation_protocol.json')})
    print('FROZEN',holdout,len(records),flush=True)

def evaluate(holdout=False):
    base=OUT/'holdout' if holdout else OUT;frozen=json.loads((base/'frozen_models.json').read_text());protocol=json.loads((base/'evaluation_protocol.json').read_text());assert sha(base/'evaluation_protocol.json')==frozen['protocol_sha256']
    previous.OUT=base;previous.RAW=ROOT/'data/extracted'/protocol['scene']
    # The legacy reader consumes this tiny compatibility file, but the actual
    # immutable protocol is hashed above and checked before every evaluation.
    save(base/'protocol.json',{'evaluation_common_frames':protocol['evaluation_common_frames']})
    dest=base/'evaluation';dest.mkdir(exist_ok=True);refs={};summary=[]
    for record in frozen['models']:
        path=Path(record['mesh']);camera=Path(record['camera']);assert sha(path)==record['sha256'] and sha(camera)==record['camera_sha256']
        cp=dict(np.load(camera));names=cp['names'].tolist();rawcal=np.load(previous.RAW/'calibration.npz')
        cp['K']=np.array([rawcal['mtx_left' if n.startswith('left/') else 'mtx_right'] for n in names])
        if str(camera) not in refs:refs[str(camera)]=previous.reference(cp)
        mesh=o3d.io.read_triangle_mesh(str(path));scene=o3d.t.geometry.RaycastingScene(nthreads=3);scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
        rows=[];errors=[];hits=[];frames=[];stairs=[]
        for row in refs[str(camera)]:
            pred=scene.cast_rays(o3d.core.Tensor(row['rays']),nthreads=3)['t_hit'].numpy();hit=np.isfinite(pred);error=np.where(hit,np.abs(pred-row['distance']),np.inf)
            errors.append(error);hits.append(hit);frames.append(np.full(len(hit),row['frame']));stairs.append(row['stair']);rows.append({'frame':row['frame'],**previous.metrics(error,hit)})
        e=np.concatenate(errors);h=np.concatenate(hits);f=np.concatenate(frames);s=np.concatenate(stairs)
        result={'method':record['method'],'all_views':previous.metrics(e,h),'per_frame':rows,'mesh_sha256':record['sha256']}
        if not holdout:result.update(student_hall=previous.metrics(e[f>=20],h[f>=20]),stair_ROI=previous.metrics(e[s],h[s]))
        save(dest/(record['method']+'.json'),result);summary.append(result);save(dest/'summary.json',summary)
        print(json.dumps({'method':record['method'],'metrics':result['all_views' if holdout else 'student_hall']}),flush=True)
        del mesh,scene

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['freeze','evaluate']);p.add_argument('--holdout',action='store_true');a=p.parse_args();globals()[a.stage](a.holdout)
