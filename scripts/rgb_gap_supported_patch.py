#!/usr/bin/env python3
"""Add only RGB-supported short triangles; retain baseline outside new patches."""
from pathlib import Path
import json,time
import numpy as np,open3d as o
from scipy.spatial import cKDTree
import rgb_gap_roi_20261124 as g


def run():
    folder=g.OUT/'models/supported_patch';folder.mkdir(exist_ok=True)
    design={'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
            'trigger':'RGB-only top view showed large filled areas far from any accepted RGB point, after 3 augmentation variants. No omnidirectional ROI accuracy scores inspected.',
            'rule':'Preserve baseline mesh. Add triangles from crop_multi only if all vertices lie in the context box, max edge<=0.8m, all 7 samples (vertices, edge midpoints,centroid) within0.25m of accepted RGB points, and centroid>0.12m from original surface. No inferred plane or arbitrary hole capping.',
            'LiDAR_input':False,'scope':'Exploratory original scene; not a new independent test.'}
    g.save(g.OUT/'supported_patch_design.json',design)
    base=o.io.read_triangle_mesh(str(g.BASE_MESH));candidate=o.io.read_triangle_mesh(str(g.OUT/'models/crop_multi/surface.ply'));v=np.asarray(candidate.vertices);tr=np.asarray(candidate.triangles);vv=v[tr];center=vv.mean(1)
    edge=np.maximum.reduce([np.linalg.norm(vv[:,0]-vv[:,1],axis=1),np.linalg.norm(vv[:,1]-vv[:,2],axis=1),np.linalg.norm(vv[:,2]-vv[:,0],axis=1)])
    keep=g.inside(vv.reshape(-1,3)).reshape(-1,3).all(1)&(edge<=.8);ids=np.flatnonzero(keep);xyz=vv[ids];samples=np.concatenate([xyz,(xyz[:,0:1]+xyz[:,1:2])/2,(xyz[:,1:2]+xyz[:,2:3])/2,(xyz[:,2:3]+xyz[:,0:1])/2,xyz.mean(1,keepdims=True)],axis=1)
    cloud=o.io.read_point_cloud(str(g.BASE_POINTS));points=np.r_[np.asarray(cloud.points),np.load(g.OUT/'crop_multi_additions.npz')['points']];distance,_=cKDTree(points).query(samples.reshape(-1,3),workers=3);supported=(distance.reshape(len(ids),7)<=.25).all(1)
    scene=o.t.geometry.RaycastingScene(nthreads=3);scene.add_triangles(o.t.geometry.TriangleMesh.from_legacy(base));dist=scene.compute_distance(o.core.Tensor(center[ids].astype('float32')),nthreads=3).numpy();ids=ids[supported&(dist>.12)]
    patch=o.geometry.TriangleMesh(o.utility.Vector3dVector(v),o.utility.Vector3iVector(tr[ids]));patch.vertex_colors=candidate.vertex_colors;patch.remove_unreferenced_vertices();added=len(patch.triangles);mesh=base+patch;mesh.compute_vertex_normals();path=folder/'surface.ply';o.io.write_triangle_mesh(str(path),mesh)
    g.save(folder/'reconstruction.json',{'method':'supported_patch','camera':str(g.CAMERA),'added_triangles':added,'added_vertices':len(patch.vertices),'triangles':len(mesh.triangles),'RGB_points':len(points),'LiDAR_used':False,'design':design})
    g.save(g.OUT/'frozen_supported_patch.json',{'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'method':'supported_patch','mesh':str(path),'sha256':g.sha(path),'camera_sha256':g.sha(g.CAMERA),'design_sha256':g.sha(g.OUT/'supported_patch_design.json'),'script_sha256':g.sha(Path(__file__))});print('SUPPORTED_PATCH',added,'triangles',len(patch.vertices),'vertices',flush=True)


if __name__=='__main__':run()
