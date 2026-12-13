#!/usr/bin/env python3
"""Prepare a separate RGB scene without reading its LiDAR storage."""
import json,subprocess,time
from pathlib import Path
import cv2,numpy as np,pycolmap
from rgb_research_common import ROOT,OUT,initialize,save,BASELINE

def run():
    initialize();raw=ROOT/'data/extracted/01-26-15-36-18';folder=OUT/'holdout';folder.mkdir(exist_ok=True)
    cal=np.load(raw/'calibration.npz');frames=sorted(p for p in raw.iterdir() if (p/'rgb/left_distorted.png').is_file())
    images=folder/'images'
    for eye in ['left','right']:
        (images/eye).mkdir(parents=True,exist_ok=True)
        for f,frame in enumerate(frames):
            target=images/eye/f'{f:06d}.png'
            if target.exists():continue
            im=cv2.imread(str(frame/'rgb'/f'{eye}_distorted.png'));cv2.imwrite(str(target),cv2.undistort(im,cal['mtx_'+eye],cal['dist_'+eye]))
    dbpath=folder/'database.db'
    if not dbpath.exists():
        with pycolmap.Database.open(dbpath) as db:
            for cid,eye in enumerate(['left','right'],1):
                K=cal['mtx_'+eye];db.write_camera(pycolmap.Camera(camera_id=cid,model='PINHOLE',width=1440,height=1080,params=[K[0,0],K[1,1],K[0,2],K[1,2]]),use_camera_id=True)
                for f in range(len(frames)):db.write_image(pycolmap.Image(name=f'{eye}/{f:06d}.png',camera_id=cid))
            pycolmap.apply_rig_config([pycolmap.RigConfig(cameras=[pycolmap.RigConfigCamera(ref_sensor=True,image_prefix=eye+'/')]) for eye in ['left','right']],db)
    stages=[]
    def command(label,args):
        t=time.time()
        with (OUT/'logs'/f'holdout_{label}.log').open('w') as log:p=subprocess.run([str(x) for x in args],stdout=log,stderr=subprocess.STDOUT)
        stages.append({'stage':label,'command':[str(x) for x in args],'exit':p.returncode,'seconds':time.time()-t});save(folder/'commands.json',stages)
        print('HOLDOUT',label,p.returncode,round(time.time()-t,1),flush=True);assert p.returncode==0
    if not (folder/'feature_complete.json').exists():
        command('features',['colmap','feature_extractor','--database_path',dbpath,'--image_path',images,'--FeatureExtraction.use_gpu','0','--FeatureExtraction.num_threads','2','--SiftExtraction.max_num_features','7000'])
        command('matches',['colmap','exhaustive_matcher','--database_path',dbpath,'--FeatureMatching.use_gpu','0','--FeatureMatching.num_threads','2'])
        save(folder/'feature_complete.json',{'RGB_images':len(frames)*2,'LiDAR_opened':False})
    sparse=folder/'sparse';sparse.mkdir(exist_ok=True)
    if not (folder/'cameras.npz').exists():
        command('mapper',['colmap','mapper','--database_path',dbpath,'--image_path',images,'--output_path',sparse,'--Mapper.num_threads','2','--Mapper.ba_refine_focal_length','0','--Mapper.ba_refine_principal_point','0','--Mapper.ba_refine_extra_params','0','--Mapper.init_min_tri_angle','6','--Mapper.init_min_num_inliers','50'])
        models=[]
        for path in sparse.iterdir():
            if not (path/'cameras.bin').exists():continue
            r=pycolmap.Reconstruction(path);models.append((r.num_reg_images(),path))
        assert models,'No RGB SfM component for holdout scene'
        _,selected=max(models);r=pycolmap.Reconstruction(selected);ims={im.name:im for im in r.images.values()};baselines=[]
        for name,im in ims.items():
            rn='right/'+name.split('/')[-1]
            if name.startswith('left/') and rn in ims:baselines.append(np.linalg.norm((ims[rn].cam_from_world()*im.cam_from_world().inverse()).translation))
        scale=BASELINE/np.median(baselines);r.transform(pycolmap.Sim3d(scale,pycolmap.Rotation3d(),np.zeros(3)))
        names=sorted(ims,key=lambda n:(int(Path(n).stem),n));poses=[];ks=[]
        for name in names:
            im=r.images[ims[name].image_id];E=np.eye(4);E[:3]=im.cam_from_world().matrix();poses.append(np.linalg.inv(E));ks.append(r.cameras[im.camera_id].calibration_matrix())
        np.savez(folder/'cameras.npz',names=names,poses=poses,K=ks,scale=1.)
        metric=folder/'metric_sparse';metric.mkdir(exist_ok=True);r.write(metric)
        save(folder/'RGB_registration.json',{'sequence':raw.name,'selected_sparse':str(selected),'registered':len(names),'source_RGB':len(frames)*2,'scale_from_RGB_stereo':scale,'baseline_p90_p10':float(np.percentile(baselines,90)/np.percentile(baselines,10)),'reprojection_px':float(r.compute_mean_reprojection_error()),'LiDAR_opened':False})

if __name__=='__main__':run()
