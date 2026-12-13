#!/usr/bin/env python3
"""Fuse RGB depth predictions, with optional SfM anchor and cross-view refinement."""
from pathlib import Path
import argparse
import json
import struct
import time

import cv2
import numpy as np
import open3d as o3d
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/student_hall_rgb_20261124'
OLD=ROOT/'experiments/student_hall_imageonly_20261106'
IMAGES=ROOT/'experiments/student_hall_refinement_20261027/sfm_full/images'


def save_json(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2))


def read_dmap(path):
    with path.open('rb') as f:
        header=struct.unpack('<HBBIIIIff',f.read(28))
        magic,kind,_,image_width,image_height,width,height,_,_=header
        assert magic==int.from_bytes(b'DR','little')
        length=struct.unpack('<H',f.read(2))[0]
        name=f.read(length).decode()
        count=struct.unpack('<I',f.read(4))[0]
        f.read(count*4)
        K=np.frombuffer(f.read(72),'<f8').reshape(3,3).copy()
        R=np.frombuffer(f.read(72),'<f8').reshape(3,3).copy()
        C=np.frombuffer(f.read(24),'<f8').copy()
        depth=np.frombuffer(f.read(width*height*4),'<f4').reshape(height,width).copy()
        if kind&2:
            f.seek(width*height*12,1)
        confidence=np.ones_like(depth)
        if kind&4:
            confidence=np.frombuffer(f.read(width*height*4),'<f4').reshape(height,width).copy()
    pose=np.eye(4);pose[:3,:3]=R.T;pose[:3,3]=C
    K[0]*=width/image_width;K[1]*=height/image_height
    return name,depth,confidence,K,pose


def aggregate(method):
    folder=OUT/method.removesuffix('_knownK')
    data={}
    files=sorted(folder.glob('batch_*.npz'))+sorted(folder.glob('view_*.npz'))
    assert files,method
    for path in files:
        z=dict(np.load(path))
        if method.startswith('map') and 'target_poses' in z:
            source=z['poses'];target=z['target_poses']
            rotation=Rotation.from_matrix(target[:,:3,:3]@source[:,:3,:3].transpose(0,2,1)).mean().as_matrix()
            a=source[:,:3,3]@rotation.T;b=target[:,:3,3]
            aa=a-a.mean(0);bb=b-b.mean(0)
            scale=float(np.sum(aa*bb)/max(np.sum(aa*aa),1e-12))
            assert scale>0
            z['depth']=z['depth']*scale
            z['poses']=target
        for k,j in enumerate(z['ids']):
            key=int(j)
            mask=z['mask'][k] if 'mask' in z else np.ones_like(z['depth'][k],bool)
            data.setdefault(key,[]).append({'depth':z['depth'][k], 'confidence':z['confidence'][k],
                                           'mask':mask,'rgb':z['rgb'][k], 'K':z['K'][k],
                                           'pose':z['poses'][k]})
    expected=len(np.load(OUT/'cameras_learned_rig.npz')['names']) if method=='da3_learned_rig' else (len(np.load(OUT/'cameras_learned.npz')['names']) if method=='da3_learned_sfm' else (44 if method.startswith('raft') else 88))
    assert len(data)==expected, f'{method}: incomplete input coverage {len(data)} / {expected}'
    dest=OUT/method/'views';dest.mkdir(parents=True,exist_ok=True)
    reference=np.load(OUT/'cameras.npz')
    for j,rows in data.items():
        # Overlapping windows yield multiple predictions for the same physical view.
        depths=np.stack([r['depth'] for r in rows])
        depth=np.median(depths,axis=0)
        disagreement=np.median(np.abs(depths-depth),axis=0)/np.maximum(depth,1)
        confidence=np.median([r['confidence'] for r in rows],axis=0)
        valid=np.logical_and.reduce([r['mask']>0 for r in rows])
        valid &= np.isfinite(depth)&(depth>1)&(depth<45)&(disagreement<.08)
        confidence=np.maximum(confidence-1,0) if method.startswith('da3') else confidence
        K=rows[0]['K'].copy()
        if method.endswith('_knownK'):
            h,w=depth.shape;K=reference['K'][j].copy();K[0]*=w/1440;K[1]*=h/1080
        np.savez_compressed(dest/f'{j:03d}.npz',depth=np.where(valid,depth,0).astype('float32'),
                            confidence=confidence.astype('float32'),rgb=rows[0]['rgb'],
                            K=K,pose=rows[0]['pose'])
    save_json(folder/'aggregate.json',{'input_views':len(data),'overlap_rule':'Median depth; discard relative window disagreement above 8 percent'})
    return dest


def extract_mvs():
    folder=OUT/'mvs_depth';folder.mkdir(exist_ok=True)
    ref=np.load(OUT/'cameras.npz');names=ref['names'].tolist();scale=float(ref['scale'])
    rows=[]
    for path in sorted((OLD/'mvs_full88').glob('depth*.dmap')):
        name,depth,confidence,K,pose=read_dmap(path)
        short='/'.join(Path(name).parts[-2:]);j=names.index(short)
        depth*=scale;pose[:3,3]*=scale
        h,w=depth.shape
        rgb=cv2.resize(cv2.imread(str(IMAGES/short))[:,:,::-1],(w,h),interpolation=cv2.INTER_AREA)
        # Calibrated camera positions must agree with independent RGB reference.
        center_error=float(np.linalg.norm(pose[:3,3]-ref['poses'][j,:3,3]))
        assert center_error<.01,(j,center_error)
        np.savez_compressed(folder/f'{j:03d}.npz',depth=depth,confidence=confidence,rgb=rgb,K=K,pose=pose)
        rows.append({'view':j,'name':short,'valid':int((depth>0).sum())})
    save_json(folder/'manifest.json',rows)
    print('MVS_DEPTHS',len(rows),flush=True)


def anchor_refine():
    anchors=np.load(OUT/'rgb_sparse_anchors.npz')['observations']
    folder=OUT/'da3/anchored';folder.mkdir(exist_ok=True)
    rows=[]
    for path in sorted((OUT/'da3/views').glob('*.npz')):
        j=int(path.stem);z=dict(np.load(path));d=z['depth'];h,w=d.shape
        a=anchors[anchors[:,0]==j]
        uv=a[:,1:3]*[w/1440,h/1080]
        ui=np.rint(uv).astype(int)
        valid=(ui[:,0]>=0)&(ui[:,0]<w)&(ui[:,1]>=0)&(ui[:,1]<h)
        a,uv,ui=a[valid],uv[valid],ui[valid]
        predicted=d[ui[:,1],ui[:,0]];keep=(predicted>0)&(a[:,3]>1)
        a,uv,ui,predicted=a[keep],uv[keep],ui[keep],predicted[keep]
        if len(a)<30:
            np.savez_compressed(folder/path.name,**z)
            continue
        # Robust inverse-depth calibration from RGB SfM tracks, never sensor depth.
        source=1/predicted;target=1/a[:,3]
        fit=least_squares(lambda p:p[0]*source+p[1]-target,[1.,0.],loss='soft_l1',f_scale=.005,
                          bounds=([.3,-.2],[3.,.2]))
        corrected=1/np.maximum(fit.x[0]/np.maximum(d,.1)+fit.x[1],.01)
        ratio=np.log(a[:,3]/np.maximum(corrected[ui[:,1],ui[:,0]],.1))
        good=np.abs(ratio)<.25
        uv,ui,ratio=uv[good],ui[good],ratio[good]
        if len(uv)>=8:
            yy,xx=np.indices(d.shape);pixels=np.column_stack((xx.ravel(),yy.ravel()))
            distances,indices=cKDTree(uv).query(pixels,k=min(8,len(uv)),workers=4)
            rgb=z['rgb'].astype('float32')/255
            anchor_color=rgb[ui[:,1],ui[:,0]]
            colors=rgb.reshape(-1,3)
            delta=np.linalg.norm(colors[:,None]-anchor_color[indices],axis=2)
            weights=np.exp(-distances/35-(delta/.18)**2)
            weights[distances>80]=0
            residual=np.sum(weights*ratio[indices],axis=1)/np.maximum(weights.sum(1),1e-8)
            corrected*=np.exp(residual.reshape(h,w))
        corrected=np.where((d>0)&(corrected>1)&(corrected<45),corrected,0).astype('float32')
        np.savez_compressed(folder/path.name,**{**z,'depth':corrected})
        rows.append({'view':j,'RGB_anchors':len(a),'inverse_depth_scale':float(fit.x[0]),
                     'inverse_depth_shift':float(fit.x[1])})
        print('ANCHOR',j,len(a),fit.x.tolist(),flush=True)
    save_json(folder/'report.json',{'method':'Project experiment: robust inverse-depth SfM calibration and RGB-guided local residual propagation','views':rows})


def load_views(folder):
    return {int(p.stem):dict(np.load(p)) for p in sorted(folder.glob('*.npz')) if p.stem.isdigit()}


def consistency(data,minimum_support=1):
    filtered={};report=[]
    ids=list(data)
    for j,z in data.items():
        d=z['depth'];h,w=d.shape;K=z['K'];pose=z['pose']
        yy,xx=np.indices(d.shape)
        valid=np.isfinite(d)&(d>1)&(d<45)
        confidence=z['confidence'];cut=np.percentile(confidence[valid],10) if valid.any() else 0
        valid &= confidence>=cut
        y,x=np.where(valid);depth=d[y,x]
        xyz=np.column_stack(((x-K[0,2])/K[0,0]*depth,(y-K[1,2])/K[1,1]*depth,depth))
        world=xyz@pose[:3,:3].T+pose[:3,3]
        neighbors=[k for k in ids if k!=j and np.linalg.norm(data[k]['pose'][:3,3]-pose[:3,3])<10]
        neighbors=sorted(neighbors,key=lambda k:np.linalg.norm(data[k]['pose'][:3,3]-pose[:3,3]))[:8]
        support=np.zeros(len(x),np.int16);conflict=np.zeros(len(x),np.int16)
        for k in neighbors:
            other=data[k];p=other['pose'];q=(world-p[:3,3])@p[:3,:3];kk=other['K'];dd=other['depth'];hh,ww=dd.shape
            u=q[:,0]/np.maximum(q[:,2],.01)*kk[0,0]+kk[0,2]
            v=q[:,1]/np.maximum(q[:,2],.01)*kk[1,1]+kk[1,2]
            inside=(q[:,2]>1)&(u>=0)&(u<ww-1)&(v>=0)&(v<hh-1)
            ui=np.clip(np.rint(u).astype(int),0,ww-1)
            vi=np.clip(np.rint(v).astype(int),0,hh-1)
            sample=dd[vi,ui]
            visible=inside&(sample>0)
            tol=.08+.025*q[:,2]
            support+=visible&(np.abs(q[:,2]-sample)<tol)
            conflict+=visible&(q[:,2]<sample-2*tol)
        keep=(support>=minimum_support)&(conflict<=1)
        result=np.zeros_like(d);result[y[keep],x[keep]]=depth[keep]
        filtered[j]={**z,'depth':result}
        report.append({'view':j,'raw_valid':len(x),'kept':int(keep.sum()),'neighbors':neighbors})
        print('CONSISTENCY',j,len(x),int(keep.sum()),flush=True)
    return filtered,report


def fuse(method,folder,minimum_support=1,voxel=.06):
    start=time.time();data=load_views(folder)
    filtered,checks=consistency(data,minimum_support)
    dest=OUT/'models'/method;dest.mkdir(parents=True,exist_ok=True)
    vol=o3d.pipelines.integration.ScalableTSDFVolume(voxel,voxel*4,o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
    for j,z in filtered.items():
        h,w=z['depth'].shape;K=z['K']
        rgbd=o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(z['rgb'].copy()),o3d.geometry.Image(z['depth'].astype('float32')),
            depth_scale=1,depth_trunc=45,convert_rgb_to_intensity=False)
        intrinsic=o3d.camera.PinholeCameraIntrinsic(w,h,K[0,0],K[1,1],K[0,2],K[1,2])
        vol.integrate(rgbd,intrinsic,np.linalg.inv(z['pose']))
    mesh=vol.extract_triangle_mesh();mesh.remove_degenerate_triangles();mesh.remove_unreferenced_vertices()
    if len(mesh.triangles):
        clusters,counts,_=mesh.cluster_connected_triangles()
        mesh.remove_triangles_by_mask(np.asarray(counts)[np.asarray(clusters)]<60)
        mesh.remove_unreferenced_vertices();mesh.compute_vertex_normals()
    assert len(mesh.triangles)>0,method
    o3d.io.write_triangle_mesh(str(dest/'surface.ply'),mesh)
    save_json(dest/'reconstruction.json',{'method':method,'source':str(folder.relative_to(ROOT)),
                                        'views':len(data),'vertices':len(mesh.vertices),'triangles':len(mesh.triangles),
                                        'voxel_m':voxel,'seconds':time.time()-start,'consistency':checks})
    print('FUSED',method,len(mesh.triangles),round(time.time()-start,1),flush=True)


def complement(detail=False):
    # Keep photogrammetric depths when available. Add neural depths only with
    # independent image-view support and agreement with photogrammetry nearby.
    classical=load_views(OUT/'mvs_depth');neural=load_views(OUT/'da3/anchored')
    verified,checks=consistency(neural,2)
    method='rgb_complement_detail' if detail else 'rgb_complement'
    folder=OUT/method;folder.mkdir(exist_ok=True);rows=[]
    for j,z in classical.items():
        if j not in verified:
            continue
        n=verified[j]
        h,w=z['depth'].shape if detail else n['depth'].shape
        md=cv2.resize(z['depth'],(w,h),interpolation=cv2.INTER_NEAREST)
        nd=cv2.resize(n['depth'],(w,h),interpolation=cv2.INTER_NEAREST)
        good=(nd>0)&((md==0)|(np.abs(nd-md)<(.10+.025*md)))
        # The complement retains only observed, cross-view-consistent predictions.
        use_neural=(md==0)&good
        depth=md.copy();depth[use_neural]=nd[use_neural]
        close=(md>0)&good
        if not detail:
            depth[close]=.85*md[close]+.15*nd[close]
        rgb=z['rgb'] if detail else n['rgb']
        K=z['K'] if detail else n['K']
        np.savez_compressed(folder/f'{j:03d}.npz',depth=depth,confidence=np.ones_like(depth),
                            rgb=rgb,K=K,pose=n['pose'])
        rows.append({'view':j,'MVS_pixels':int((md>0).sum()),'added_RGB_neural_pixels':int(use_neural.sum())})
    save_json(folder/'report.json',{'views':rows,'neural_consistency':checks})
    del classical,neural,verified
    fuse(method,folder,1,.04 if detail else .06)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['aggregate','extract_mvs','anchor','fuse','complement','complement_detail'])
    parser.add_argument('--method',default='da3');parser.add_argument('--support',type=int,default=1);parser.add_argument('--voxel',type=float,default=.06)
    args=parser.parse_args()
    if args.stage=='aggregate':aggregate(args.method)
    elif args.stage=='extract_mvs':extract_mvs()
    elif args.stage=='anchor':anchor_refine()
    elif args.stage in ['complement','complement_detail']:complement(args.stage=='complement_detail')
    else:
        folders={'da3_learned_sfm':OUT/'da3_learned_sfm/views','mvs_tsdf':OUT/'mvs_depth','map_knownK':OUT/'map_knownK/views','map_research_knownK':OUT/'map_research_knownK/views','da3_rig':OUT/'da3_rig/views','da3_detail':OUT/'da3_detail/views','da3':OUT/'da3/views','da3_sfm':OUT/'da3/anchored','map':OUT/'map/views','map_research':OUT/'map_research/views','raft':OUT/'raft/views','raft_calibrated':OUT/'raft_calibrated/views'}
        if args.method=='da3_learned_rig':folders[args.method]=OUT/'da3_learned_rig/views'
        fuse(args.method,folders[args.method],args.support,args.voxel)
