"""Confidence-separated TSDF integration. RGB-only, no sensor access."""
import argparse,numpy as np,open3d as o
from rgb_surface_common import OUT,SOURCE,OLD_CAM,save
def run(tag,policy='standard',trunc=.8,voxel=.06,camera=OLD_CAM):
 source=SOURCE if tag=='baseline' else OUT/'depths'/tag
 if tag!='baseline':assert (source/'report.json').exists(),'Depth construction incomplete'
 files=sorted(source.glob('[0-9][0-9][0-9].npz'));assert len(files)==88,len(files);suffix=f'_t{int(trunc*100)}_v{int(voxel*1000)}' if trunc!=.8 or voxel!=.06 else '';dest=OUT/'models'/(tag+'_'+policy+suffix);dest.mkdir(parents=True,exist_ok=True);vol=o.pipelines.integration.ScalableTSDFVolume(voxel,trunc,o.pipelines.integration.TSDFVolumeColorType.RGB8)
 for p in files:
  z=np.load(p);d=z['depth'];known=z['measured'];valid=d>0;near12=valid&(d<12);near6=valid&(d<6);masks=[valid,near12,near6,near6,known&valid,known&near12,known&near6]
  if policy=='strong_rgb':masks+=[known&valid]*3+[known&near12]*3
  if policy=='consensus_rgb':
   reliable=known&valid&(z['RGB_support']>=3);masks+=[reliable]*3+[reliable&near12]*3
  K=z['K'];h,w=d.shape;intr=o.camera.PinholeCameraIntrinsic(w,h,K[0,0],K[1,1],K[0,2],K[1,2]);color=o.geometry.Image(z['rgb'].copy())
  for mask in masks:
   rgbd=o.geometry.RGBDImage.create_from_color_and_depth(color,o.geometry.Image(np.where(mask,d,0).astype('float32')),depth_scale=1,depth_trunc=45,convert_rgb_to_intensity=False);vol.integrate(rgbd,intr,np.linalg.inv(z['pose']))
 mesh=vol.extract_triangle_mesh();mesh.remove_degenerate_triangles();mesh.remove_unreferenced_vertices();mesh.compute_vertex_normals();o.io.write_triangle_mesh(str(dest/'surface.ply'),mesh);save(dest/'reconstruction.json',{'method':dest.name,'camera':str(camera),'source':str(source),'RGB_views':88,'LiDAR_used':False,'PatchMatch_used':False,'policy':policy,'voxel_m':voxel,'truncation_m':trunc,'triangles':len(mesh.triangles),'standard_masks':'all1,near12+1,near6+2,RGBknown+1,RGBknown_near12+1,RGBknown_near6+1','additional_masks':'strong_rgb:RGBknown+3,RGBknown_near12+3; consensus_rgb:only>=3 temporal supports receive these extra weights'});print('SURFACE_FUSED',dest.name,len(mesh.triangles),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('tag');p.add_argument('--policy',default='standard');p.add_argument('--trunc',type=float,default=.8);p.add_argument('--voxel',type=float,default=.06);p.add_argument('--camera',default=str(OLD_CAM));a=p.parse_args();run(a.tag,a.policy,a.trunc,a.voxel,a.camera)
