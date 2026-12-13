#!/usr/bin/env python3
"""RGB-only registration diagnostics prompted by a fragmented initial SfM.

These pose trials do not replace the four fixed transfer candidates. Selection
uses RGB registration and physical-rig sanity checks before sensor evaluation.
"""
from pathlib import Path
import json,sqlite3,subprocess,time
import numpy as np
import pycolmap
from rgb_research_selfcal import cameras

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'experiments/rgb_generalization_20261124'
OUT=BASE/'registration_trials'


def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2))


def run():
    OUT.mkdir(exist_ok=True)
    design=OUT/'design.json'
    if not design.exists():
        save(design,{'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
            'trigger':'Only 24/52 RGB registered in largest initial SfM component; high adjacent SIFT counts except capture13..14. No new-scene LiDAR read.',
            'trials':{'free_angle2':{'fixed_rig':False,'init_angle':2},'rig_angle2':{'fixed_rig':True,'init_angle':2},'rig_angle05':{'fixed_rig':True,'init_angle':.5}},
            'controls':'Same original 52 RGB, calibration, SIFT features and verified matches; vary initialization angle and factory stereo rig constraint only.',
            'interpretation':'Registration fraction and RGB reprojection are diagnostics, not surface accuracy. Do not stitch disconnected models arbitrarily.',
            'selection':'Most RGB images in one physically plausible component; reprojection and stereo baseline checks. No LiDAR used.'})
    cal=np.load(ROOT/'data/extracted/01-26-15-34-37/calibration.npz');T=cal['T'].ravel()/1000;physical=np.linalg.norm(T);summary=[]
    for name,cfg in json.loads(design.read_text())['trials'].items():
        folder=OUT/name;folder.mkdir(exist_ok=True);sparse=folder/'sparse';sparse.mkdir(exist_ok=True)
        if (folder/'report.json').exists():summary.append(json.loads((folder/'report.json').read_text()));continue
        db=folder/'database.db'
        with sqlite3.connect('file:'+str(BASE/'database.db')+'?mode=ro',uri=True) as src:
            with sqlite3.connect(db) as dst:src.backup(dst)
        if cfg['fixed_rig']:
            config=[pycolmap.RigConfig(cameras=[pycolmap.RigConfigCamera(ref_sensor=True,image_prefix='left/'),
                pycolmap.RigConfigCamera(ref_sensor=False,image_prefix='right/',cam_from_rig=pycolmap.Rigid3d(pycolmap.Rotation3d(cal['R']),T))])]
            with pycolmap.Database.open(db) as database:pycolmap.apply_rig_config(config,database)
        command=['colmap','mapper','--database_path',str(db),'--image_path',str(BASE/'images'),'--output_path',str(sparse),
                 '--Mapper.num_threads','2','--Mapper.ba_refine_focal_length','0','--Mapper.ba_refine_principal_point','0',
                 '--Mapper.ba_refine_extra_params','0','--Mapper.ba_refine_sensor_from_rig','0',
                 '--Mapper.init_min_tri_angle',str(cfg['init_angle']),'--Mapper.init_min_num_inliers','50']
        started=time.time()
        with (folder/'mapper.log').open('w') as log:p=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
        rows=[]
        for path in sorted(sparse.iterdir()):
            if not (path/'cameras.bin').exists():continue
            rec=pycolmap.Reconstruction(path);ims={im.name:im for im in rec.images.values()};bs=[]
            for n,im in ims.items():
                rn='right/'+n.split('/')[-1]
                if n.startswith('left/') and rn in ims:bs.append(np.linalg.norm((ims[rn].cam_from_world()*im.cam_from_world().inverse()).translation))
            rows.append({'path':str(path),'registered':rec.num_reg_images(),'points':rec.num_points3D(),'RGB_reprojection_px':float(rec.compute_mean_reprojection_error()),
                         'baseline_p90_p10':float(np.percentile(bs,90)/np.percentile(bs,10)) if bs else None,
                         'baseline_median_before_rescale':float(np.median(bs)) if bs else None,
                         'names':sorted(ims),'complete_stereo_pairs':len(bs)})
        best=max(rows,key=lambda r:r['registered']) if rows else None
        report={'trial':name,'config':cfg,'command':command,'exit':p.returncode,'seconds':time.time()-started,'components':rows,'selected':best,'LiDAR_read':False}
        if best:
            rec=pycolmap.Reconstruction(best['path']);rec.transform(pycolmap.Sim3d(physical/best['baseline_median_before_rescale'],pycolmap.Rotation3d(),np.zeros(3)))
            metric=folder/'metric_sparse';metric.mkdir(exist_ok=True);rec.write(metric);np.savez(folder/'cameras.npz',**cameras(rec))
        save(folder/'report.json',report);summary.append(report);save(OUT/'summary.json',summary)
        print('RGB_REGISTRATION',name, None if best is None else {k:best[k] for k in ['registered','complete_stereo_pairs','RGB_reprojection_px','baseline_p90_p10']},flush=True)


if __name__=='__main__':run()
