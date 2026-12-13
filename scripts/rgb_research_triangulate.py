#!/usr/bin/env python3
"""Uncertainty-aware ray intersection from RGB correspondences (H2).

Unlike independently predicted depth maps, each candidate depth must explain
explicit pixel correspondences, reverse cycles and multiple camera rays.
"""
import argparse,json
from pathlib import Path
import cv2,numpy as np,open3d as o3d
from rgb_research_common import ROOT,OLD,OUT,IMAGES,initialize,save

def ray(uv,K,P):
    d=np.column_stack(((uv[:,0]-K[0,2])/K[0,0],(uv[:,1]-K[1,2])/K[1,1],np.ones(len(uv))))@P[:3,:3].T
    return d/np.linalg.norm(d,axis=1)[:,None]

def camera_file(camera,folder,holdout):
    return folder/'cameras.npz' if holdout else (OLD/'cameras.npz' if camera=='original' else OUT/('dense_bundle' if camera=='dense' else 'selfcal_focal')/'cameras.npz')

def generate(camera='original',holdout=False):
    initialize();folder=OUT/'holdout' if holdout else OUT
    c=np.load(camera_file(camera,folder,holdout))
    images=folder/'images' if holdout else IMAGES;names=c['names'].tolist();lookup={n:j for j,n in enumerate(names)}
    pairfiles=list((folder/'dense_matches').glob('*.npz'));assert pairfiles
    dest=folder/('ray_depth_'+camera);dest.mkdir(exist_ok=True);report=[]
    size=384;yy,xx=np.indices((size,size));uv=np.column_stack(((xx.ravel()+.5)*1440/size-.5,(yy.ravel()+.5)*1080/size-.5));N=len(uv)
    for j,name in enumerate(names):
        if not name.startswith('left/'):continue
        candidates=[];P=c['poses'][j];K=c['K'][j];dA=ray(uv,K,P)
        for path in pairfiles:
            za,zb=map(int,path.stem.split('_'))
            if j not in (za,zb):continue
            z=np.load(path);k=zb if j==za else za;direction='AB' if j==za else 'BA';rev='BA' if j==za else 'AB'
            raw=z['warp_'+direction][0].astype('float32');flow=cv2.resize(raw,(size,size),interpolation=cv2.INTER_LINEAR).reshape(-1,2)
            overlap=cv2.resize(z['overlap_'+direction][0,:,:,0].astype('float32'),(size,size)).ravel()
            # RoMa normalized coordinates refer to pixel centers.
            other=(flow+1)*[720,540]-.5
            mapxy=(flow.reshape(size,size,2)+1)*256-.5
            reverse=cv2.remap(z['warp_'+rev][0].astype('float32'),mapxy[:,:,0].astype('float32'),mapxy[:,:,1].astype('float32'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=9).reshape(-1,2)
            reference=(uv+.5)/[720,540]-1;cycle=np.linalg.norm((reverse-reference)*256,axis=1)
            dB=ray(other,c['K'][k],c['poses'][k]);delta=c['poses'][k,:3,3]-P[:3,3];cos=np.sum(dA*dB,axis=1);den=1-cos*cos
            da=dA@delta;db=dB@delta;s=(da-cos*db)/np.maximum(den,1e-10);t=cos*s-db
            xyz=(P[:3,3]+s[:,None]*dA+c['poses'][k,:3,3]+t[:,None]*dB)/2
            q=(xyz-P[:3,3])@P[:3,:3];bq=(xyz-c['poses'][k,:3,3])@c['poses'][k,:3,:3]
            p1=q[:,:2]/np.maximum(q[:,2:],1e-6)*[K[0,0],K[1,1]]+K[:2,2]
            kk=c['K'][k];p2=bq[:,:2]/np.maximum(bq[:,2:],1e-6)*[kk[0,0],kk[1,1]]+kk[:2,2]
            error=np.maximum(np.linalg.norm(p1-uv,axis=1),np.linalg.norm(p2-other,axis=1))
            sigma=np.maximum(s,0)/(np.sqrt(np.maximum(den,1e-10))*np.mean([K[0,0],kk[0,0]]))*1.5
            good=(overlap>.5)&(cycle<1.5)&(den>np.sin(np.deg2rad(.2))**2)&(error<3)&(q[:,2]>1)&(q[:,2]<60)&(bq[:,2]>1)&(s>0)&(t>0)&(sigma<3)
            candidates.append(dict(k=k,kind=str(z['kind']),depth=np.where(good,q[:,2],0),sigma=sigma,ray=dB,uv=other,valid=good,overlap=overlap))
        if not candidates:continue
        Ds=np.array([d['depth'] for d in candidates]);S=np.array([d['sigma'] for d in candidates]);valid=Ds>0
        # A highest-parallax hypothesis seeds a robust consensus. Small-baseline
        # stereo cannot overrule several agreeing wide-baseline observations.
        seed=np.argmin(np.where(valid,S,np.inf),axis=0);seeddepth=Ds[seed,np.arange(N)]
        seednoise=S[seed,np.arange(N)];agree=valid&(np.abs(Ds-seeddepth[None])<(.08+2*np.sqrt(S*S+seednoise[None]**2)))
        support=agree.sum(0);weights=np.where(agree,1/np.maximum(S,.02)**2,0);fused=(Ds*weights).sum(0)/np.maximum(weights.sum(0),1e-10)
        # Refit all ray intersections with binary consensus weights. Estimated
        # depth uncertainty guides the seed/consensus above, not a claim of a
        # learned or empirically calibrated posterior covariance.
        I=np.eye(3);outer=dA[:,:,None]*dA[:,None,:];M=(I-outer).copy();rhs=M@P[:3,3]
        for row,a in enumerate(candidates):
            dd=a['ray'];mat=I-dd[:,:,None]*dd[:,None,:];w=agree[row].astype('float64')
            M+=w[:,None,None]*mat;rhs+=w[:,None]*(mat@c['poses'][a['k'],:3,3])
        M+=np.eye(3)*1e-10;xyz=np.linalg.solve(M,rhs[...,None])[...,0]
        q=(xyz-P[:3,3])@P[:3,:3];refit=q[:,2]
        match_error=np.zeros(N);count=np.zeros(N)
        for row,a in enumerate(candidates):
            k=a['k'];qk=(xyz-c['poses'][k,:3,3])@c['poses'][k,:3,:3];kk=c['K'][k];pred=qk[:,:2]/np.maximum(qk[:,2:],1e-6)*[kk[0,0],kk[1,1]]+kk[:2,2]
            er=np.linalg.norm(pred-a['uv'],axis=1);match_error+=np.where(agree[row],np.minimum(er,100),0);count+=agree[row]
        match_error/=np.maximum(count,1)
        multigood=(support>=2)&(match_error<3)&(refit>1)&(refit<60)&(np.abs(refit-fused)<.1+.03*fused)
        stereo=np.zeros(N)
        for a in candidates:
            if a['kind']=='stereo':stereo=a['depth']
        kd=K.copy();kd[0]*=size/1440;kd[1]*=size/1080
        rgb=cv2.resize(cv2.imread(str(images/name))[:,:,::-1],(size,size),interpolation=cv2.INTER_AREA)
        for mode,depth in [('stereo',stereo),('wide',seeddepth),('multi',np.where(multigood,refit,0))]:
            sub=dest/mode;sub.mkdir(exist_ok=True)
            np.savez_compressed(sub/f'{j:03d}.npz',depth=depth.reshape(size,size).astype('float32'),confidence=support.reshape(size,size),rgb=rgb,K=kd,pose=P)
        report.append({'view':j,'name':name,'neighbors':len(candidates),'stereo_pixels':int((stereo>0).sum()),'wide_pixels':int((seeddepth>0).sum()),'multi_pixels':int(multigood.sum()),'multi_median_sigma_m':float(np.median(1/np.sqrt(weights.sum(0)[multigood]))) if multigood.any() else None,'multi_RGB_reprojection_px':float(np.median(match_error[multigood])) if multigood.any() else None})
        print('TRIANGULATE',camera,j,report[-1],flush=True)
    save(dest/'report.json',{'parameters':{'overlap_min':.5,'cycle_max_512px':1.5,'triangulation_angle_min_deg':.2,'reprojection_max_native_px':3,'multi_support_min_other_views':2,'pixel_noise_assumption':1.5},'views':report,'LiDAR_used':False})

def fuse(mode='multi',camera='original',holdout=False):
    folder=OUT/'holdout' if holdout else OUT;data=folder/('ray_depth_'+camera)/mode
    name='roma_'+mode+('_denseBA' if camera=='dense' else ('_selfcal' if camera!='original' else ''));dest=folder/'models'/name;dest.mkdir(parents=True,exist_ok=True)
    vol=o3d.pipelines.integration.ScalableTSDFVolume(.05,.20,o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
    for path in sorted(data.glob('*.npz')):
        z=np.load(path);K=z['K'];h,w=z['depth'].shape
        rgbd=o3d.geometry.RGBDImage.create_from_color_and_depth(o3d.geometry.Image(z['rgb'].copy()),o3d.geometry.Image(z['depth'].copy()),depth_scale=1,depth_trunc=60,convert_rgb_to_intensity=False)
        vol.integrate(rgbd,o3d.camera.PinholeCameraIntrinsic(w,h,K[0,0],K[1,1],K[0,2],K[1,2]),np.linalg.inv(z['pose']))
    mesh=vol.extract_triangle_mesh();mesh.remove_degenerate_triangles();mesh.remove_unreferenced_vertices();mesh.compute_vertex_normals()
    assert len(mesh.triangles)>0,name;o3d.io.write_triangle_mesh(str(dest/'surface.ply'),mesh)
    save(dest/'reconstruction.json',{'method':name,'triangles':len(mesh.triangles),'voxel_m':.05,'RGB_depth_folder':str(data),'camera':str(camera_file(camera,folder,holdout)),'LiDAR_used':False})
    print('FUSED',name,len(mesh.triangles),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['generate','fuse']);p.add_argument('--camera',default='original');p.add_argument('--mode',default='multi');p.add_argument('--holdout',action='store_true');a=p.parse_args()
    if a.stage=='generate':generate(a.camera,a.holdout)
    else:fuse(a.mode,a.camera,a.holdout)
