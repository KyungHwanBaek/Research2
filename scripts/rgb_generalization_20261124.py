#!/usr/bin/env python3
"""Transfer fixed RGB methods to another sequence, then evaluate withheld LiDAR.

Keeps task-local snapshots of the actual pipeline sources and all stage logs.
The reconstruction entry points never open storage.hdf5 or cam2lidar.npy.
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/rgb_generalization_20261124'
DELIVERY = ROOT / 'outputs/rgb_generalization_20261124'
RAW = ROOT / 'data/extracted/01-26-15-34-37'
PIPE = OUT / 'pipeline'
PY = {'sfm': ROOT/'.venv/bin/python', 'mesh': ROOT/'.venv-mesh312/bin/python',
      'metal': ROOT/'.venv-gs-refine/bin/python'}


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2))


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda: f.read(1048576), b''): h.update(part)
    return h.hexdigest()


def initialize():
    for p in [OUT, PIPE, OUT/'logs', OUT/'models', DELIVERY]: p.mkdir(parents=True, exist_ok=True)
    if (OUT/'design.json').exists(): return
    design = {
        'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'scene': RAW.name,
        'question': 'Do shared stereo dense-track BA and RGB visibility graph cut transfer beyond the development student-hall scene?',
        'selection': 'Bright outdoor road scene selected using RGB previews and available RGB capture count, without reading this sequence LiDAR in this round.',
        'historical_limit': 'Other sequences may have appeared in older exploratory work; this is a new method-transfer test with no scene sensor feedback in this round, not a claim that the scene was never previously viewed.',
        'inputs': 'All 26 stereo captures, 52 RGB photos; factory RGB intrinsics, lens distortion and known stereo baseline. No NIR or LiDAR input to SfM, BA, matching, depths or surfaces.',
        'candidates': ['mvs_baseline', 'mvs_denseba', 'graphcut_s2', 'graphcut_s1'],
        'fixed_parameters': {
            'RoMa': 'Official v2 2.0.1 fast512 bidirectional; same-time stereo and left +1,+2,+4 captures',
            'BA': 'Shared stereo R/T and focal, robust SOFT_L1; <=250 dense tracks per pair; <=2px reprojection and >0.5deg angle',
            'multi_ray': '384 square, overlap>0.5, cycle<1.5 at 512px, angle>0.2deg, reprojection<3 native px, at least 2 other rays',
            'graphcut': '6cm point voxel, nearest 8 left depth maps, depth tolerance 0.1+0.03*z, free-space support1, hole boundary threshold10, photo-refine gradient10.02',
            'support_ablation': [2, 1],
            'MVS': 'max960px,min640px,8 views,fuse2,4 PatchMatch iterations,2 geometric iterations; baseline and dense-BA identical settings'
        },
        'policy': 'Freeze every candidate mesh, cameras, pipeline source and protocol hashes before opening this sequence storage.hdf5 or cam2lidar.npy. Do not retune or replace a candidate based on test LiDAR.',
        'evaluation': 'All common registered left frames, raw LiDAR first-ray intersection, 3..35m, identical factory RGB FoV, error clip and missing penalty 1m. No ICP, scale or extrinsic fitting.',
        'failure_policy': 'Retain failed branches and RGB diagnostics. A failure is an outcome, not grounds to replace the test sequence.'
    }
    save(OUT/'design.json', design)


def snapshot():
    initialize()
    assert not (OUT/'frozen_models.json').exists(), 'No source rewriting after freeze'
    common = (ROOT/'scripts/rgb_research_common.py').read_text()
    common = common.replace('ROOT=Path(__file__).resolve().parents[1]', f'ROOT=Path({str(ROOT)!r})')
    start = common.index('OLD=ROOT/')
    end = common.index('BASELINE=', start)
    common = common[:start] + f'OUT=Path({str(OUT)!r})\nOLD=OUT\nIMAGES=OUT/"images"\nDELIVERY=Path({str(DELIVERY)!r})\n' + common[end:]
    a = common.index('def initialize():'); b = common.index('\ndef save(', a)
    common = common[:a] + 'def initialize():\n    for p in [OUT,OUT/"logs",OUT/"models",DELIVERY]:p.mkdir(parents=True,exist_ok=True)\n' + common[b:]
    (PIPE/'rgb_research_common.py').write_text(common)
    for name in ['holdout', 'selfcal', 'dense', 'dense_ba', 'triangulate', 'graphcut', 'mvs']:
        text = (ROOT/f'scripts/rgb_research_{name}.py').read_text()
        if name == 'holdout':
            text = text.replace('01-26-15-36-18', RAW.name).replace("folder=OUT/'holdout'", 'folder=OUT')
        elif name == 'selfcal':
            text = text.replace("SOURCE=ROOT/'experiments/student_hall_refinement_20261027/sfm_full'", "SOURCE=OUT/'source'")
            text = text.replace('01-26-15-41-24', RAW.name)
        elif name == 'dense_ba':
            text = text.replace('Exploratory original scene, no tuning against new-test LiDAR.', 'Fixed transferred method; new sequence sensor remains withheld.')
        elif name == 'graphcut':
            text = text.replace('def run():', 'def run(support=2):')
            text = text.replace("folder=OUT/'dense_graphcut'", "folder=OUT/('dense_graphcut_s'+str(support))")
            text = text.replace('supported.sum(1)>=2', 'supported.sum(1)>=support')
            text = text.replace("dest=OUT/'models/roma_denseBA_graphcut'", "dest=OUT/'models'/('graphcut_s'+str(support))")
            text = text.replace("'scope':'Exploratory original scene, not a repeat of the separate-scene final test'", "'support':support,'voxel_m':.06,'scope':'Fixed parameter transfer to new scene; no test LiDAR feedback'")
            text = text.replace("if __name__=='__main__':run()", "if __name__=='__main__':\n    import sys\n    run(int(sys.argv[1]) if len(sys.argv)>1 else 2)")
        elif name == 'mvs':
            text = text.replace("base=OUT/'holdout' if mode=='holdout' else OUT;images=base/'images' if mode=='holdout' else IMAGES", 'base=OUT;images=IMAGES')
            text = text.replace("name='mvs_baseline' if mode=='holdout' else 'selfcal_'+mode", "name='mvs_'+mode")
            text = text.replace("base/'metric_sparse' if mode=='holdout' else OUT/name/'sparse'", "base/'metric_sparse' if mode=='baseline' else OUT/'dense_bundle/sparse'")
            text = text.replace("base/'cameras.npz' if mode=='holdout' else OUT/name/'cameras.npz'", "base/'cameras.npz' if mode=='baseline' else OUT/'dense_bundle/cameras.npz'")
        (PIPE/f'rgb_research_{name}.py').write_text(text)
    for name in ['rgb_quality_evaluate.py']:
        (PIPE/name).write_text((ROOT/'scripts'/name).read_text())
    cache = OUT/'torch_cache'
    if not cache.exists(): cache.symlink_to(ROOT/'experiments/rgb_research_20261124/torch_cache', target_is_directory=True)
    save(OUT/'source_snapshot.json', {p.name:sha(p) for p in sorted(PIPE.glob('*.py'))})


def command(label, env, script, *args):
    log = OUT/'logs'/f'{label}.log'
    cmd = [str(PY[env]), str(script), *map(str, args)]
    started = time.time()
    print('START', label, flush=True)
    with log.open('w') as f: p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT)
    rec = {'stage':label, 'command':cmd, 'exit':p.returncode, 'seconds':time.time()-started,
           'ended_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'log':str(log)}
    save(OUT/f'stage_{label}.json', rec)
    print('END', label, p.returncode, round(rec['seconds'],1), flush=True)
    if p.returncode: raise RuntimeError(f'{label} failed; inspect {log}')


def prepare_links():
    source = OUT/'source'; source.mkdir(exist_ok=True)
    for n, p in [('sparse', OUT/'metric_sparse'), ('database.db', OUT/'database.db')]:
        if not (source/n).exists(): (source/n).symlink_to(p, target_is_directory=p.is_dir())


def reconstruct():
    snapshot()
    command('prepare', 'sfm', PIPE/'rgb_research_holdout.py')
    prepare_links()
    # CPU baseline MVS and Metal dense correspondence do not depend on each other.
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        baseline = pool.submit(command, 'mvs_baseline', 'mesh', PIPE/'rgb_research_mvs.py', '--mode', 'baseline')
        dense = pool.submit(command, 'dense_matches', 'metal', PIPE/'rgb_research_dense.py', 'infer')
        command('selfcal', 'sfm', PIPE/'rgb_research_selfcal.py', 'focal')
        dense.result()
        command('dense_ba', 'sfm', PIPE/'rgb_research_dense_ba.py')
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as inner:
            calibrated = inner.submit(command, 'mvs_denseba', 'mesh', PIPE/'rgb_research_mvs.py', '--mode', 'denseba')
            command('triangulate', 'mesh', PIPE/'rgb_research_triangulate.py', 'generate', '--camera', 'dense')
            for support in [2, 1]: command(f'graphcut_s{support}', 'mesh', PIPE/'rgb_research_graphcut.py', support)
            calibrated.result()
        baseline.result()
    command('freeze', 'mesh', Path(__file__), 'freeze')


def freeze():
    import numpy as np
    target = OUT/'frozen_models.json'; assert not target.exists()
    expected = set(json.loads((OUT/'design.json').read_text())['candidates'])
    actual = {p.parent.name for p in (OUT/'models').glob('*/surface.ply')}
    assert actual == expected, (actual, expected)
    records=[]; common=None
    for path in sorted((OUT/'models').glob('*/surface.ply')):
        info=json.loads((path.parent/'reconstruction.json').read_text()); camera=Path(info['camera'])
        records.append({'method':path.parent.name,'mesh':str(path),'sha256':sha(path),'camera':str(camera),'camera_sha256':sha(camera)})
        frames={int(Path(n).stem) for n in np.load(camera)['names'].tolist() if n.startswith('left/')}
        common=frames if common is None else common&frames
    protocol={'scene':RAW.name,'evaluation_common_frames':sorted(common),'range_m':[3,35],
              'missing_penalty_m':1,'error_clip_m':1,'distance':'Raw LiDAR ray first mesh hit',
              'FOV':'Same fixed factory RGB K, no sensor pose/ICP/scale fitting','design_sha256':sha(OUT/'design.json')}
    save(OUT/'protocol.json',protocol)
    save(target, {'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'models':records,
                  'protocol_sha256':sha(OUT/'protocol.json'), 'pipeline_sha256':{p.name:sha(p) for p in PIPE.glob('*.py')},
                  'driver_sha256':sha(Path(__file__))})
    print('FROZEN', len(records), len(common), flush=True)


def evaluate():
    import numpy as np
    import open3d as o3d
    sys.path.insert(0,str(PIPE))
    import rgb_quality_evaluate as ev
    frozen=json.loads((OUT/'frozen_models.json').read_text()); assert sha(OUT/'protocol.json')==frozen['protocol_sha256']
    assert sha(OUT/'design.json')==json.loads((OUT/'protocol.json').read_text())['design_sha256']
    for n,h in frozen['pipeline_sha256'].items(): assert sha(PIPE/n)==h
    ev.OUT=OUT; ev.RAW=RAW; ev.STAIR_BOXES={}
    dest=OUT/'evaluation'; dest.mkdir(exist_ok=True); rows=[]; refs={}
    for rec in frozen['models']:
        p=Path(rec['mesh']); cam=Path(rec['camera']); assert sha(p)==rec['sha256'] and sha(cam)==rec['camera_sha256']
        c=dict(np.load(cam)); cal=np.load(RAW/'calibration.npz')
        c['K']=np.array([cal['mtx_left' if n.startswith('left/') else 'mtx_right'] for n in c['names']])
        if str(cam) not in refs: refs[str(cam)]=ev.reference(c)
        mesh=o3d.io.read_triangle_mesh(str(p)); scene=o3d.t.geometry.RaycastingScene(nthreads=3)
        scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh)); errors=[]; hits=[]; per=[]
        for r in refs[str(cam)]:
            pred=scene.cast_rays(o3d.core.Tensor(r['rays']),nthreads=3)['t_hit'].numpy(); hit=np.isfinite(pred)
            er=np.where(hit,np.abs(pred-r['distance']),np.inf); errors.append(er);hits.append(hit)
            per.append({'frame':r['frame'],**ev.metrics(er,hit)})
            np.savez_compressed(dest/f'{rec["method"]}_frame{r["frame"]:02d}.npz',uv=r['uv'],error=er,hit=hit,reference_range=r['distance'],predicted_range=pred)
        result={'method':rec['method'],'all_views':ev.metrics(np.concatenate(errors),np.concatenate(hits)), 'per_frame':per}
        save(dest/f'{rec["method"]}.json',result); rows.append(result); save(dest/'summary.json',rows)
        print(json.dumps(result['all_views']|{'method':rec['method']}),flush=True)
    save(dest/'sensor_access_record.json',{'completed_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'frozen_utc':frozen['utc'],'retuning_after_evaluation':False})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['reconstruct','freeze','evaluate']);args=p.parse_args()
    globals()[args.stage]()
