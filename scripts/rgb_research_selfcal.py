#!/usr/bin/env python3
"""H1: shared stereo extrinsics and RGB poses/points jointly optimized.

Hold out complete feature tracks before calibration, and validate by triangulating
each held-out track without its last observation. No sensor depths are imported.
"""
import argparse, json, sqlite3
from pathlib import Path
import numpy as np
import pycolmap
from scipy.spatial.transform import Rotation
from rgb_research_common import ROOT,OLD,OUT,BASELINE,initialize,save

SOURCE=ROOT/'experiments/student_hall_refinement_20261027/sfm_full'

def cameras(rec):
    names=sorted((i.name for i in rec.images.values()),key=lambda n:(int(Path(n).stem),n))
    ims={i.name:i for i in rec.images.values()};poses=[];Ks=[]
    for n in names:
        im=ims[n];E=np.eye(4);E[:3]=im.cam_from_world().matrix()
        poses.append(np.linalg.inv(E));Ks.append(rec.cameras[im.camera_id].calibration_matrix())
    return dict(names=np.array(names),poses=np.array(poses),K=np.array(Ks),scale=1.)

def heldout(rec):
    rows=[]
    for pid,p in rec.points3D.items():
        if pid%10 or len(p.track.elements)<4 or p.error>2:continue
        obs=[]
        for el in p.track.elements:
            im=rec.images[el.image_id]
            obs.append((im.name,im.points2D[el.point2D_idx].xy.copy()))
        obs.sort(key=lambda x:(int(Path(x[0]).stem),x[0]))
        rows.append((pid,obs))
    return rows

def validate(rec,tracks):
    c=cameras(rec);by={n:j for j,n in enumerate(c['names'])};errs=[];valid=0
    for _,obs in tracks:
        if not all(n in by for n,_ in obs):continue
        train=obs[:-1];A=[]
        for n,uv in train:
            j=by[n];E=np.linalg.inv(c['poses'][j]);P=c['K'][j]@E[:3]
            A.extend([uv[0]*P[2]-P[0],uv[1]*P[2]-P[1]])
        _,_,vt=np.linalg.svd(np.array(A));x=vt[-1];x=x[:3]/x[3]
        n,uv=obs[-1];j=by[n];q=(x-c['poses'][j,:3,3])@c['poses'][j,:3,:3]
        if q[2]<=0:continue
        pred=(c['K'][j]@q)[:2]/q[2];errs.append(float(np.linalg.norm(pred-uv)));valid+=1
    return {'tracks':valid,'median_px':float(np.median(errs)),'p90_px':float(np.percentile(errs,90)),
            'mean_clipped20_px':float(np.mean(np.minimum(errs,20))),'fraction_below2px':float(np.mean(np.array(errs)<2))}

def build(mode):
    initialize();dest=OUT/('selfcal_'+mode);dest.mkdir(exist_ok=True)
    if (dest/'report.json').exists():return json.loads((dest/'report.json').read_text())
    rec=pycolmap.Reconstruction(SOURCE/'sparse')
    rec.transform(pycolmap.Sim3d(float(np.load(OLD/'cameras.npz')['scale']),pycolmap.Rotation3d(),np.zeros(3)))
    tracks=heldout(rec);before=validate(rec,tracks)
    for pid,_ in tracks:rec.delete_point3D(pid)
    with sqlite3.connect('file:'+str(SOURCE/'database.db')+'?mode=ro',uri=True) as src:
        with sqlite3.connect(dest/'database.db') as dst:
            src.backup(dst);dst.execute("UPDATE images SET camera_id=1 WHERE name LIKE 'left/%'");dst.execute("UPDATE images SET camera_id=2 WHERE name LIKE 'right/%'")
    norm=dest/'normalized';norm.mkdir(exist_ok=True);rec.write_text(norm)
    for extra in ['frames.txt','rigs.txt']:
        if (norm/extra).exists():(norm/extra).unlink()
    lines=[]
    for line in (norm/'images.txt').read_text().splitlines():
        fields=line.split()
        if len(fields)>=10 and fields[9].startswith(('left/','right/')):
            fields[8]='1' if fields[9].startswith('left/') else '2';line=' '.join(fields)
        lines.append(line)
    (norm/'images.txt').write_text('\n'.join(lines)+'\n');rec=pycolmap.Reconstruction(norm)
    cal=np.load(ROOT/'data/extracted/01-26-15-41-24/calibration.npz');R=cal['R'];T=cal['T'].ravel();T=T/(1000 if np.linalg.norm(T)>1 else 1)
    configs=[pycolmap.RigConfig(cameras=[pycolmap.RigConfigCamera(ref_sensor=True,image_prefix='left/'),
        pycolmap.RigConfigCamera(ref_sensor=False,image_prefix='right/',cam_from_rig=pycolmap.Rigid3d(pycolmap.Rotation3d(R),T))])]
    with pycolmap.Database.open(dest/'database.db') as db:pycolmap.apply_rig_config(configs,db,rec)
    cfg=pycolmap.BundleAdjustmentConfig()
    for im in rec.images.values():cfg.add_image(im.image_id)
    cfg.fix_gauge(pycolmap.BundleAdjustmentGauge.TWO_CAMS_FROM_WORLD)
    opts=pycolmap.BundleAdjustmentOptions();opts.refine_sensor_from_rig=mode!='fixed';opts.refine_focal_length=mode=='focal';opts.refine_principal_point=False;opts.refine_extra_params=False
    opts.ceres.loss_function_type=pycolmap.LossFunctionType.SOFT_L1;opts.ceres.loss_function_scale=1.
    opts.ceres.solver_options.max_num_iterations=180;opts.ceres.solver_options.num_threads=3
    badcounts=[]
    for iteration in range(3):
        pycolmap.create_default_bundle_adjuster(opts,cfg,rec).solve();rec.update_point_3d_errors()
        bad=[pid for pid,p in rec.points3D.items() if not np.isfinite(p.error) or p.error>4]
        badcounts.append(len(bad))
        for pid in bad:rec.delete_point3D(pid)
    # Stereo norm is the known metric scale. This is RGB hardware calibration,
    # not fitting an estimated model against sensor depths.
    cs=cameras(rec);idx={n:j for j,n in enumerate(cs['names'])};bs=[];rots=[];translations=[]
    ims={im.name:im for im in rec.images.values()}
    for n in cs['names']:
        rn='right/'+n.split('/')[-1]
        if not n.startswith('left/') or rn not in idx:continue
        rel=ims[rn].cam_from_world()*ims[n].cam_from_world().inverse()
        bs.append(np.linalg.norm(rel.translation));rots.append(rel.rotation.matrix());translations.append(rel.translation)
    recovered=float(np.median(bs));scale=BASELINE/recovered
    rec.transform(pycolmap.Sim3d(scale,pycolmap.Rotation3d(),np.zeros(3)))
    cs=cameras(rec);np.savez(dest/'cameras.npz',**cs);(dest/'sparse').mkdir(exist_ok=True);rec.write(dest/'sparse')
    dr=float(np.degrees(Rotation.from_matrix(rots[0]@R.T).magnitude()))
    report={'mode':mode,'train_tracks':len(rec.points3D),'heldout':validate(rec,tracks),'original_heldout':before,
        'train_reprojection_px':float(rec.compute_mean_reprojection_error()),'removed_outlier_tracks':badcounts,
        'estimated_baseline_before_metric_scale':recovered,'metric_scale':scale,'stereo_rotation_change_deg':dr,
        'shared_R':rots[0].tolist(),'shared_T_m':(np.array(translations[0])*scale).tolist(),
        'focal':cs['K'][::2,0,0].tolist(),'LiDAR_used':False,
        'acceptance':bool(.02<recovered<.5 and dr<2 and np.isfinite(cs['poses']).all() and np.all((cs['K'][:,0,0]>1000)&(cs['K'][:,0,0]<2400)))}
    save(dest/'report.json',report);print(json.dumps(report),flush=True);return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['fixed','shared','focal','all']);a=p.parse_args()
    if a.mode=='all':
        results=[build(m) for m in ['fixed','shared','focal']]
        accepted=[r for r in results if r['acceptance']]
        best=min(accepted,key=lambda r:r['heldout']['median_px'])
        save(OUT/'selfcal_selection.json',{'rule':'RGB held-out track median reprojection, after rig plausibility gate','selected':best['mode'],'results':results})
    else:build(a.mode)
