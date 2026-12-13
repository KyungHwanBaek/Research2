#!/usr/bin/env python3
"""Screened Poisson control from RGB MVS points, without target sensor data."""
from pathlib import Path
import json,time
import numpy as np,open3d as o3d
from scipy.spatial import cKDTree
root=Path(__file__).resolve().parents[1];out=root/'experiments/student_hall_rgb_20261124';start=time.time()
z=np.load(out/'cameras.npz');j=z['names'].tolist().index('left/000026.png');P=z['poses'][j];scale=float(z['scale'])
cloud=o3d.io.read_point_cloud(str(root/'experiments/student_hall_imageonly_20261106/mvs_full88/scene_dense.ply'))
cloud.points=o3d.utility.Vector3dVector(np.asarray(cloud.points)*scale);q=(np.asarray(cloud.points)-P[:3,3])@P[:3,:3]
good=(np.abs(q[:,0])<35)&(q[:,1]>-40)&(q[:,1]<15)&(q[:,2]>1)&(q[:,2]<100)
cloud=cloud.select_by_index(np.flatnonzero(good)).voxel_down_sample(.05)
normal=np.asarray(cloud.normals);valid=np.isfinite(normal).all(1)&(np.linalg.norm(normal,axis=1)>1e-6)
cloud=cloud.select_by_index(np.flatnonzero(valid))
cloud,_=cloud.remove_statistical_outlier(nb_neighbors=20,std_ratio=2.)
cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=.25,max_nn=32))
cloud.orient_normals_consistent_tangent_plane(24)
normal=np.asarray(cloud.normals)
if np.median(np.einsum('ij,ij->i',normal,P[:3,3]-np.asarray(cloud.points)))<0:
 cloud.normals=o3d.utility.Vector3dVector(-normal)
cloud.normalize_normals();print('RGB_POINTS',len(cloud.points),flush=True)
mesh,density=o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(cloud,depth=10,scale=1.05,linear_fit=True,n_threads=4)
mesh.remove_vertices_by_mask(np.asarray(density)<np.percentile(density,2));mesh.remove_unreferenced_vertices()
tree=cKDTree(np.asarray(cloud.points));triangles=np.asarray(mesh.triangles);centers=np.asarray(mesh.vertices)[triangles].mean(1);distance,_=tree.query(centers,workers=3)
mesh.remove_triangles_by_mask(distance>.20);mesh.remove_unreferenced_vertices()
clusters,counts,_=mesh.cluster_connected_triangles();mesh.remove_triangles_by_mask(np.asarray(counts)[np.asarray(clusters)]<100);mesh.remove_unreferenced_vertices()
_,idx=tree.query(np.asarray(mesh.vertices),workers=3);mesh.vertex_colors=o3d.utility.Vector3dVector(np.asarray(cloud.colors)[idx]);mesh.compute_vertex_normals()
dest=out/'models/mvs_rgb_poisson';dest.mkdir(exist_ok=True);o3d.io.write_triangle_mesh(str(dest/'surface.ply'),mesh)
report={'method':'RGB OpenMVS points → screened Poisson','source_RGB_images':88,'point_count_after_RGB_region_crop_and_voxel':len(cloud.points),'point_voxel_m':.05,'depth':10,'linear_fit':True,'normal_preprocessing':'statistical outlier removal; 25cm PCA normals; globally consistent tangent orientation k24','numerical_fallback':'depth 11 and un-oriented depth 10 failed iso-surface extraction; normals re-estimated and oriented consistently for final retry','density_trim_percentile':2,'max_triangle_center_distance_from_RGB_points_m':.20,'camera26_ROI_m':{'x':[-35,35],'y':[-40,15],'z':[1,100]},'triangles':len(mesh.triangles),'seconds':time.time()-start,'LiDAR_used':False}
(dest/'reconstruction.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
