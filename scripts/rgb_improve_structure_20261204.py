"""Preserve measured RGB structure where a fused prior smooths sharp geometry.
Region selection uses RGB point-cloud curvature and density, never LiDAR ROIs.
"""
import numpy as np,open3d as o
from scipy.spatial import cKDTree
from rgb_improve_20261204 import ROOT,OUT,CAM,save
def run():
 prior=OUT/'models/rgb_measured_plus_map_weighted_t80/surface.ply';original=ROOT/'experiments/rgb_major_recovery_20261124/models/isotropic_rgb_graphcut/surface.ply';pointfile=ROOT/'experiments/rgb_major_recovery_20261124/isotropic_geometry/points_s1_v0.06.ply';pc=o.io.read_point_cloud(str(pointfile)).voxel_down_sample(.1);points=np.asarray(pc.points);tree=cKDTree(points);curvature=np.zeros(len(points));density=np.zeros(len(points))
 for start in range(0,len(points),10000):
  stop=min(start+10000,len(points));distance,index=tree.query(points[start:stop],k=16,workers=3);q=points[index];q=q-q.mean(1,keepdims=True);cov=np.einsum('nki,nkj->nij',q,q)/16;e=np.linalg.eigvalsh(cov);curvature[start:stop]=e[:,0]/np.maximum(e.sum(1),1e-8);density[start:stop]=distance[:,-1]
 print('RGB_CURVATURE',len(points),np.percentile(curvature,[25,50,75,90]),flush=True)
 compact=OUT/'models/weighted_compact';compact.mkdir(parents=True,exist_ok=True)
 if (compact/'surface.ply').exists():m=o.io.read_triangle_mesh(str(compact/'surface.ply'))
 else:
  m=o.io.read_triangle_mesh(str(prior));m=m.simplify_quadric_decimation(1500000);m.compute_vertex_normals();o.io.write_triangle_mesh(str(compact/'surface.ply'),m);save(compact/'reconstruction.json',{'method':'weighted_compact','camera':str(CAM),'source':str(prior),'triangles':len(m.triangles),'LiDAR_used':False,'PatchMatch_used':False})
 v=np.asarray(m.vertices);dist,idx=tree.query(v,k=1,workers=3);curv=curvature[idx];gate=(density[idx]<.4)&(dist<.2);weight=np.clip((curv-.025)/.075,0,1)*gate*np.maximum(0,1-(dist/.2)**2);base=o.io.read_triangle_mesh(str(original));scene=o.t.geometry.RaycastingScene(nthreads=3);scene.add_triangles(o.t.geometry.TriangleMesh.from_legacy(base));target=scene.compute_closest_points(o.core.Tensor(v.astype('float32')),nthreads=3)['points'].numpy();gap=np.linalg.norm(target-v,axis=1);weight*=np.maximum(0,1-(gap/.35)**2)
 for strength in [.5,1.]:
  result=o.geometry.TriangleMesh(m);result.vertices=o.utility.Vector3dVector(v+(strength*weight)[:,None]*(target-v));result.remove_degenerate_triangles();result.compute_vertex_normals();dest=OUT/'models'/f'RGB_structure_preserved_{int(strength*100)}';dest.mkdir(parents=True,exist_ok=True);o.io.write_triangle_mesh(str(dest/'surface.ply'),result);save(dest/'reconstruction.json',{'method':dest.name,'camera':str(CAM),'prior':str(prior),'compact_source':str(compact/'surface.ply'),'RGB_scaffold':str(original),'strength':strength,'changed_vertices':int((weight>.01).sum()),'RGB_structure_criterion':'16-neighbor PCA curvature at10cm sampled points; dense neighborhood radius<0.4m,near RGB point<0.2m,near RGB scaffold<0.35m. Weight curvature0.025..0.1, preserve actual RGB geometry; no inserted stair template.','triangles':len(result.triangles),'LiDAR_used':False,'PatchMatch_used':False});print('STRUCTURE_PRESERVED',strength,int((weight>.01).sum()),flush=True)
if __name__=='__main__':run()
