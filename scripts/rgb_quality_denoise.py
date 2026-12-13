#!/usr/bin/env python3
"""RGB mesh cleanup controls: Taubin and topology/normal-aware denoising."""
from pathlib import Path
import json,time
import numpy as np,open3d as o3d
from scipy.sparse import coo_matrix,csr_matrix
root=Path(__file__).resolve().parents[1];out=root/'experiments/student_hall_rgb_20261124'
source=out/'models/mvs_baseline/surface.ply'
for method in ['mvs_taubin','mvs_bilateral']:
 start=time.time();mesh=o3d.io.read_triangle_mesh(str(source));initial=np.asarray(mesh.vertices).copy()
 if method=='mvs_taubin':
  mesh=mesh.filter_smooth_taubin(number_of_iterations=5,lambda_filter=.5,mu=-.53,filter_scope=o3d.geometry.FilterScope.Vertex)
  parameters={'iterations':5,'lambda':.5,'mu':-.53,'filter_scope':'vertices only'}
 else:
  triangles=np.asarray(mesh.triangles);edges=np.concatenate([triangles[:,[0,1]],triangles[:,[1,2]],triangles[:,[2,0]]])
  adjacency=coo_matrix((np.ones(len(edges)*2,dtype='float32'),(np.r_[edges[:,0],edges[:,1]],np.r_[edges[:,1],edges[:,0]])),shape=(len(initial),len(initial))).tocsr();adjacency.data[:]=1
  a=adjacency.tocoo();rows=a.row;cols=a.col;del a,edges,adjacency
  boundary=np.zeros(len(initial),bool);bad=np.asarray(mesh.get_non_manifold_edges(allow_boundary_edges=False))
  if bad.size:boundary[np.unique(bad)]=True
  for iteration in range(3):
   mesh.compute_vertex_normals();normal=np.asarray(mesh.vertex_normals);p=np.asarray(mesh.vertices)
   distance=np.linalg.norm(p[rows]-p[cols],axis=1)
   dot=np.einsum('ij,ij->i',normal[rows],normal[cols])
   weight=np.exp(-(distance/.08)**2-((1-dot)/.10)**2)
   weight[(dot<np.cos(np.radians(30)))|(distance>.20)]=0
   W=csr_matrix((weight,(rows,cols)),shape=(len(p),len(p)))
   total=np.asarray(W.sum(1)).ravel();mean=(W@p)/np.maximum(total[:,None],1e-12)
   scalar=np.einsum('ij,ij->i',mean-p,normal);scalar[(total==0)|boundary]=0
   move=np.clip(scalar,-.015,.015)[:,None]*normal
   mesh.vertices=o3d.utility.Vector3dVector(p+move)
   print('BILATERAL',iteration,float(np.median(np.linalg.norm(move,axis=1))),flush=True)
  parameters={'iterations':3,'existing_mesh_edges_only':True,'normal_angle_limit_deg':30,'spatial_scale_m':.08,'neighbor_distance_max_m':.20,'max_normal_displacement_per_iteration_m':.015,'boundary_vertices_frozen':True}
 mesh.compute_vertex_normals();dest=out/'models'/method;dest.mkdir(exist_ok=True)
 o3d.io.write_triangle_mesh(str(dest/'surface.ply'),mesh)
 movement=np.linalg.norm(np.asarray(mesh.vertices)-initial,axis=1)
 report={'method':method,'source':'RGB-only baseline OpenMVS mesh','parameters':parameters,'triangles':len(mesh.triangles),'vertex_displacement_m_percentiles':np.percentile(movement,[50,90,99,100]).tolist(),'seconds':time.time()-start,'hole_faces_added':0,'LiDAR_used':False}
 (dest/'reconstruction.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
