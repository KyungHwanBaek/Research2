"""Explicit completion hypotheses from RGB scaffold and public learned depth normals."""
import sys,time
import numpy as np,open3d as o
from scipy.spatial import cKDTree
from rgb_prior_common import *
def run(source='rgb',trim='supported'):
 name='poisson_'+source+'_'+trim;folder=BASE/name;folder.mkdir(exist_ok=True);dest=BASE/'models'/name;dest.mkdir(exist_ok=True)
 pc=o.io.read_point_cloud(str(PREVIOUS/'isotropic_geometry/points_s1_v0.06.ply'));pc=pc.voxel_down_sample(.10)
 if source!='rgb':
  other=o.io.read_point_cloud(str(BASE/source/'dense.ply'));other=other.voxel_down_sample(.10);pc+=other
 pc.remove_non_finite_points()
 if not pc.has_normals():pc.estimate_normals(o.geometry.KDTreeSearchParamHybrid(radius=.40,max_nn=30))
 pc.normalize_normals();t=time.time();m,d=o.geometry.TriangleMesh.create_from_point_cloud_poisson(pc,depth=9,scale=1.03,linear_fit=False,n_threads=3);d=np.asarray(d);remove=d<np.quantile(d,.01);m.remove_vertices_by_mask(remove);v=np.asarray(m.vertices);tri=np.asarray(m.triangles);tree=cKDTree(np.asarray(pc.points));keep=[]
 for start in range(0,len(tri),50000):
  ids=np.arange(start,min(start+50000,len(tri)));q=v[tri[ids]];samples=np.concatenate([q,q.mean(1,keepdims=True)],1);dist,_=tree.query(samples.reshape(-1,3),workers=2);support=dist.reshape(-1,4).max(1);edges=np.maximum.reduce([np.linalg.norm(q[:,a]-q[:,b],axis=1) for a,b in [(0,1),(1,2),(2,0)]]);threshold=.30 if trim=='supported' else 1.0;keep.extend(ids[(support<threshold)&(edges<1.5)].tolist())
 m.remove_triangles_by_mask(~np.isin(np.arange(len(tri)),keep));m.remove_unreferenced_vertices();assert len(m.triangles)>0
 _,idx=tree.query(np.asarray(m.vertices),workers=2);m.vertex_colors=o.utility.Vector3dVector(np.asarray(pc.colors)[idx]);m.compute_vertex_normals();o.io.write_triangle_mesh(str(dest/'surface.ply'),m);o.io.write_point_cloud(str(folder/'dense.ply'),pc);save(dest/'reconstruction.json',{'method':name,'camera':str(CAM),'triangles':len(m.triangles),'points':len(pc.points),'Poisson_depth':9,'density_quantile_trim':.01,'support_max_distance_m':.30 if trim=='supported' else 1.,'max_edge_m':1.5,'source':source,'seconds':time.time()-t,'LiDAR_used':False,'interpretation':'Completion hypothesis inferred from RGB and public learned prior, not measured ground truth. No arbitrary assertion of accuracy.'});print('POISSON_COMPLETE',name,len(m.triangles),flush=True)
if __name__=='__main__':run(*sys.argv[1:])
