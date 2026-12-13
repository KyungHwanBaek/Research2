"""Fit mesh to local measured RGB planes; smooth displacement, no templates."""
import numpy as np,open3d as o
from scipy.spatial import cKDTree
from scipy import sparse
from rgb_surface_common import OUT,PREV,OLD_CAM,save
from rgb_surface_propagate import cloud
def run():
 OUT.mkdir(parents=True,exist_ok=True);world=np.concatenate([cloud(j,4)[0] for j in range(0,88,2)]);pc=o.geometry.PointCloud(o.utility.Vector3dVector(world));pc=pc.voxel_down_sample(.06);xyz=np.asarray(pc.points);tree=cKDTree(xyz);source=PREV/'models/weighted_compact/surface.ply';m=o.io.read_triangle_mesh(str(source));m.compute_vertex_normals();v=np.asarray(m.vertices).copy();norm=np.asarray(m.vertex_normals);delta=np.zeros_like(v);weights=np.zeros(len(v))
 for start in range(0,len(v),20000):
  stop=min(start+20000,len(v));dist,idx=tree.query(v[start:stop],k=16,workers=3);q=xyz[idx];center=q.mean(1);centered=q-center[:,None];cov=np.einsum('nki,nkj->nij',centered,centered)/16;e,U=np.linalg.eigh(cov);normal=U[:,:,0];flat=e[:,0]/np.maximum(e.sum(1),1e-9);offset=np.sum((center-v[start:stop])*normal,axis=1);gate=(dist[:,0]<.25)&(dist[:,-1]<.45)&(flat<.025)&(e[:,1]>1e-5)&(np.abs(np.sum(normal*norm[start:stop],axis=1))>.7)&(np.abs(offset)<.25);weight=np.maximum(0,1-(dist[:,0]/.25)**2)*np.clip(1-flat/.025,0,1)*gate;weights[start:stop]=weight;delta[start:stop]=normal*offset[:,None]
  print('PLANE_TARGETS',stop,len(v),flush=True)
 # Solve screened smooth displacement by Jacobi iterations on mesh adjacency.
 tri=np.asarray(m.triangles);edges=np.vstack([tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]]);edges=np.vstack([edges,edges[:,::-1]]);A=sparse.coo_matrix((np.ones(len(edges)),(edges[:,0],edges[:,1])),shape=(len(v),len(v))).tocsr();A.data[:]=1;degree=np.asarray(A.sum(1)).ravel();target=weights[:,None]*delta;d=target.copy();regularity=.15
 for _ in range(24):d=(target+regularity*(A@d))/(weights[:,None]+regularity*degree[:,None]+.05)
 for strength in [.5,1.,1.5]:
  model=o.geometry.TriangleMesh(m);model.vertices=o.utility.Vector3dVector(v+strength*d);model.remove_degenerate_triangles();model.compute_vertex_normals();tag=f'RGB_plane_constraint_{int(strength*100)}';dest=OUT/'models'/tag;dest.mkdir(parents=True,exist_ok=True);o.io.write_triangle_mesh(str(dest/'surface.ply'),model);save(dest/'reconstruction.json',{'method':tag,'camera':str(OLD_CAM),'source':str(source),'LiDAR_used':False,'PatchMatch_used':False,'RGB_cloud_points':len(xyz),'RGB_support_min':4,'local_plane_neighbors':16,'planarity_max':.025,'point_distance_max_m':.25,'normal_alignment_min':.7,'deformation_strength':strength,'screened_displacement_regularization':regularity,'triangles':len(model.triangles),'constrained_vertices':int((weights>0).sum()),'mean_motion_m':float(np.linalg.norm(strength*d,axis=1).mean()),'max_motion_m':float(np.linalg.norm(strength*d,axis=1).max())});print('DEFORMED',tag,flush=True)
if __name__=='__main__':run()
