#!/usr/bin/env python3
"""Follow-up hypothesis: optimize the trajectory with long-baseline dense tracks.

This branch is exploratory on the original scene only. The already evaluated
separate scene is not reused as a new blind test or used to choose settings.
"""
import json
from pathlib import Path
import cv2,numpy as np,pycolmap
from rgb_research_common import ROOT,OLD,OUT,BASELINE,initialize,save
from rgb_research_selfcal import cameras,heldout,validate,SOURCE

def run():
    initialize();folder=OUT/'dense_bundle';folder.mkdir(exist_ok=True)
    save(folder/'hypothesis.json',{'hypothesis':'Dense long-baseline correspondence may constrain trajectory drift that sparse-only shared-rig BA leaves unresolved.','scope':'Exploratory original scene, no tuning against new-test LiDAR.','design':'At most 250 cycle-consistent high-overlap observations per pair, >=0.5deg triangulation; combine with original SIFT tracks; robust shared-rig/focal BA; original held-out SIFT tracks remain excluded.','LiDAR_input':False})
    rec=pycolmap.Reconstruction(OUT/'selfcal_focal/sparse');c=cameras(rec);names=c['names'].tolist();ims={im.name:im for im in rec.images.values()}
    original=pycolmap.Reconstruction(SOURCE/'sparse');tracks=heldout(original);before=validate(rec,tracks)
    rng=np.random.default_rng(20261124);added=0;pairrows=[]
    for path in sorted((OUT/'dense_matches').glob('*.npz')):
        z=np.load(path);a,b=int(z['a']),int(z['b']);A,B=c['poses'][a],c['poses'][b];ka,kb=c['K'][a],c['K'][b]
        yy,xx=np.mgrid[8:504:8,8:504:8];flow=z['warp_AB'][0,yy,xx].astype('float32');conf=z['overlap_AB'][0,yy,xx,0].astype('float32');u=(np.c_[xx.ravel(),yy.ravel()]+.5)*[1440/512,1080/512]-.5;v=(flow.reshape(-1,2)+1)*[720,540]-.5
        m=(flow+1)*256-.5;back=cv2.remap(z['warp_BA'][0].astype('float32'),m[:,:,0],m[:,:,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=9).reshape(-1,2)
        cycle=np.linalg.norm(back*256+256-(np.c_[xx.ravel(),yy.ravel()]+.5),axis=1)
        ea=np.linalg.inv(A)[:3];eb=np.linalg.inv(B)[:3];h=cv2.triangulatePoints(ka@ea,kb@eb,u.T,v.T).T;xyz=h[:,:3]/h[:,3:]
        qa=(xyz-A[:3,3])@A[:3,:3];qb=(xyz-B[:3,3])@B[:3,:3];pa=qa[:,:2]/np.maximum(qa[:,2:],1e-8)*[ka[0,0],ka[1,1]]+ka[:2,2];pb=qb[:,:2]/np.maximum(qb[:,2:],1e-8)*[kb[0,0],kb[1,1]]+kb[:2,2]
        ra=xyz-A[:3,3];rb=xyz-B[:3,3];cos=np.sum(ra*rb,axis=1)/(np.linalg.norm(ra,axis=1)*np.linalg.norm(rb,axis=1));angle=np.degrees(np.arccos(np.clip(cos,-1,1)))
        good=(conf.ravel()>.8)&(cycle<1.25)&(angle>.5)&(qa[:,2]>1)&(qa[:,2]<60)&(qb[:,2]>1)&(np.linalg.norm(pa-u,axis=1)<2)&(np.linalg.norm(pb-v,axis=1)<2)
        ids=np.where(good)[0]
        if len(ids)>250:ids=rng.choice(ids,250,replace=False)
        ia,ib=ims[names[a]],ims[names[b]]
        for k in ids:
            na,nb=len(ia.points2D),len(ib.points2D);ia.points2D.append(pycolmap.Point2D(u[k]));ib.points2D.append(pycolmap.Point2D(v[k]));track=pycolmap.Track([pycolmap.TrackElement(ia.image_id,na),pycolmap.TrackElement(ib.image_id,nb)]);rec.add_point3D(xyz[k],track)
        added+=len(ids);pairrows.append({'a':a,'b':b,'points':len(ids)})
    cfg=pycolmap.BundleAdjustmentConfig()
    for im in rec.images.values():cfg.add_image(im.image_id)
    cfg.fix_gauge(pycolmap.BundleAdjustmentGauge.TWO_CAMS_FROM_WORLD)
    opts=pycolmap.BundleAdjustmentOptions();opts.refine_sensor_from_rig=True;opts.refine_focal_length=True;opts.refine_principal_point=False;opts.refine_extra_params=False;opts.ceres.loss_function_type=pycolmap.LossFunctionType.SOFT_L1;opts.ceres.loss_function_scale=1;opts.ceres.solver_options.max_num_iterations=150;opts.ceres.solver_options.num_threads=3
    for _ in range(2):
        pycolmap.create_default_bundle_adjuster(opts,cfg,rec).solve();rec.update_point_3d_errors()
        for pid in [pid for pid,p in rec.points3D.items() if not np.isfinite(p.error) or p.error>4]:rec.delete_point3D(pid)
    ims={im.name:im for im in rec.images.values()};bs=[]
    for n,im in ims.items():
        rn='right/'+n.split('/')[-1]
        if n.startswith('left/') and rn in ims:bs.append(np.linalg.norm((ims[rn].cam_from_world()*im.cam_from_world().inverse()).translation))
    scale=BASELINE/np.median(bs);rec.transform(pycolmap.Sim3d(scale,pycolmap.Rotation3d(),np.zeros(3)));np.savez(folder/'cameras.npz',**cameras(rec));(folder/'sparse').mkdir(exist_ok=True);rec.write(folder/'sparse')
    save(folder/'report.json',{'added_dense_two_view_tracks':added,'pairs':pairrows,'heldout_RGB_before':before,'heldout_RGB_after':validate(rec,tracks),'scale':scale,'training_reprojection_px':float(rec.compute_mean_reprojection_error()),'LiDAR_used':False})
    print('DENSE_BA',added,before,validate(rec,tracks),flush=True)

if __name__=='__main__':run()
