"""Reject prior-completion faces that contradict RGB correspondence free space."""
import sys,time
import numpy as np,open3d as o
from rgb_prior_common import *
def run(source):
 name=source+'_free_space';dest=BASE/'models'/name;dest.mkdir(exist_ok=True)
 if (dest/'reconstruction.json').exists():return
 baseline=o.io.read_triangle_mesh(str(PREVIOUS/'models/isotropic_rgb_graphcut/surface.ply'));nbase=len(baseline.triangles);m=o.io.read_triangle_mesh(str(BASE/'models'/source/'surface.ply'));v=np.asarray(m.vertices);tris=np.asarray(m.triangles);assert np.array_equal(np.asarray(baseline.triangles),tris[:nbase]);data=[dict(np.load(p)) for p in sorted((PREVIOUS/'isotropic_geometry/ray_depth_factory/multi').glob('*.npz'))];keep=np.ones(len(tris),bool);badcounts=[];unknown=0;t=time.time()
 for start in range(nbase,len(tris),10000):
  ids=np.arange(start,min(start+10000,len(tris)));q=v[tris[ids]];samples=np.concatenate([q,q.mean(1,keepdims=True)],1).reshape(-1,3);conflicts=np.zeros((len(ids),4),int);observed=np.zeros((len(ids),4),int)
  for z in data:
   P,K=z['pose'],z['K'];cam=(samples-P[:3,3])@P[:3,:3];uv=cam[:,:2]/np.maximum(cam[:,2:],1e-6)*[K[0,0],K[1,1]]+K[:2,2];h,w=z['depth'].shape;inside=(cam[:,2]>1)&(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h);u=np.clip(np.rint(uv[:,0]).astype(int),0,w-1);vv=np.clip(np.rint(uv[:,1]).astype(int),0,h-1);d=z['depth'][vv,u];obs=inside&(d>1);conflict=obs&(cam[:,2]<d-(.20+.02*d));conflicts+=conflict.reshape(-1,4);observed+=obs.reshape(-1,4)
  reject=(conflicts>=2).any(1);keep[ids]=~reject;badcounts.extend(conflicts.max(1).tolist());unknown+=int((observed.max(1)==0).sum())
 m.remove_triangles_by_mask(~keep);m.remove_unreferenced_vertices();m.compute_vertex_normals();o.io.write_triangle_mesh(str(dest/'surface.ply'),m);save(dest/'reconstruction.json',{'method':name,'camera':str(CAM),'source':source,'triangles':len(m.triangles),'base_triangles_unchanged':nbase,'prior_patch_before':len(tris)-nbase,'prior_patch_after':int(keep[nbase:].sum()),'removed_for_RGB_free_space':int((~keep).sum()),'no_RGB_depth_available':unknown,'rule':'Preserve every C26 face. Reject new prior faces when any vertex or centroid is >20cm+2%depth in front of known RGB multi-ray depth in at least2distinct left captures. No target depth.','seconds':time.time()-t,'LiDAR_used':False});print('FREE_SPACE_FILTERED',name,int((~keep).sum()),flush=True)
if __name__=='__main__':run(sys.argv[1])
