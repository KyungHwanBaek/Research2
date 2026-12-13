"""88-view matched TSDF and measured/consensus depth support, no sensor input."""
import argparse,gc,json,numpy as np,cv2,open3d as o
from final_rgb_common import OUT,SRC,OLD,C,NAMES,CAM,save
def folder(case):return OUT/'depths'/case
def link(case,source):
    p=folder(case);p.parent.mkdir(parents=True,exist_ok=True)
    if not p.exists():p.symlink_to(source,target_is_directory=True)
def source(case):
    if case=='control88':return SRC/'depths/map_original_hard'
    if case.startswith('new88'):return SRC/'depths/map_sparse_gp_hard'
    return folder(case)
def measured(j):return np.load(SRC/'conditioning_inputs/dense'/f'{j:03d}.npz')['depth']>1
def support():
    paths=sorted((SRC/'depths/map_sparse_gp_hard').glob('[0-9][0-9][0-9].npz'));data={int(p.stem):dict(np.load(p)) for p in paths};dest=folder('supported88');dest.mkdir(parents=True,exist_ok=True);rows=[]
    for j,z in data.items():
        d=z['depth'];h,w=d.shape;yy,xx=np.indices(d.shape);K=z['K'];P=z['pose'];world=np.stack(((xx-K[0,2])/K[0,0],(yy-K[1,2])/K[1,1],np.ones(d.shape)),-1)*d[...,None];world=world@P[:3,:3].T+P[:3,3];neighbors=sorted([k for k in data if k%2==0 and k//2!=j//2],key=lambda k:np.linalg.norm(data[k]['pose'][:3,3]-P[:3,3]))[:8];count=np.zeros(d.shape,'uint8')
        for k in neighbors:
            a=data[k];q=(world-a['pose'][:3,3])@a['pose'][:3,:3];kk=a['K'];x=(q[:,:,0]/np.maximum(q[:,:,2],1e-6)*kk[0,0]+kk[0,2]).astype('float32');y=(q[:,:,1]/np.maximum(q[:,:,2],1e-6)*kk[1,1]+kk[1,2]).astype('float32');dd=cv2.remap(a['depth'],x,y,cv2.INTER_LINEAR);valid=cv2.remap((a['depth']>1).astype('float32'),x,y,cv2.INTER_LINEAR)>.99;count+=valid&(d>1)&(q[:,:,2]>1)&(np.abs(dd-q[:,:,2])<.15+.02*q[:,:,2])
        known=measured(j);keep=(d>1)&(known|(count>=2));np.savez_compressed(dest/f'{j:03d}.npz',**{**z,'depth':np.where(keep,d,0).astype('float32'),'support':count});rows.append({'view':j,'retained':int(keep.sum()),'known':int(known.sum())})
    save(dest/'alignment.json',{'method':'RGB observations retained; predicted depth requires2 other left capture timestamps among nearest8','RGB_views':88,'LiDAR_used':False,'rows':rows});print('CONSENSUS_DEPTHS_COMPLETE',flush=True)
def build(case,trunc=.8):
    src=source(case)
    if not folder(case).exists():link(case,src)
    paths=sorted(src.glob('[0-9][0-9][0-9].npz'));assert len(paths)==88;dest=OUT/'models'/case;dest.mkdir(parents=True,exist_ok=True);volume=o.pipelines.integration.ScalableTSDFVolume(.06,trunc,o.pipelines.integration.TSDFVolumeColorType.RGB8)
    for p in paths:
        j=int(p.stem);z=np.load(p);d=z['depth'];known=measured(j);valid=d>1;near12=valid&(d<12);near6=valid&(d<6);masks=[valid,near12,near6,near6,known&valid,known&near12,known&near6];K=z['K'];h,w=d.shape;intr=o.camera.PinholeCameraIntrinsic(w,h,K[0,0],K[1,1],K[0,2],K[1,2]);color=o.geometry.Image(z['rgb'].copy())
        for mask in masks:
            rgbd=o.geometry.RGBDImage.create_from_color_and_depth(color,o.geometry.Image(np.where(mask,d,0).astype('float32')),depth_scale=1,depth_trunc=45,convert_rgb_to_intensity=False);volume.integrate(rgbd,intr,np.linalg.inv(z['pose']))
    mesh=volume.extract_triangle_mesh();del volume;gc.collect();mesh.remove_degenerate_triangles();mesh.remove_unreferenced_vertices();mesh.compute_vertex_normals();assert o.io.write_triangle_mesh(str(dest/'surface.ply'),mesh);save(dest/'construction.json',{'method':case,'source':str(src),'RGB_views':88,'truncation_m':trunc,'voxel_m':.06,'weighting':'all1,near12+1,near6+2,RGBmeasured+1,RGBmeasuredNear12+1,RGBmeasuredNear6+1; same previous finished fusion policy','post_face_trimming':False,'triangles':len(mesh.triangles),'camera':str(CAM),'LiDAR_used':False,'PatchMatch_used':False});print('FINAL_FUSED',case,len(mesh.triangles),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('case');p.add_argument('--trunc',type=float,default=.8);a=p.parse_args();support() if a.case=='support' else build(a.case,a.trunc)
