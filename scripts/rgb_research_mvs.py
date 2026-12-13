#!/usr/bin/env python3
"""Run a fully logged CPU MVS pipeline with a new RGB camera reconstruction."""
import argparse,json,subprocess,time
from pathlib import Path
from rgb_research_common import ROOT,OUT,IMAGES,initialize,save

def run(mode='focal'):
    initialize();base=OUT/'holdout' if mode=='holdout' else OUT;images=base/'images' if mode=='holdout' else IMAGES
    name='mvs_baseline' if mode=='holdout' else 'selfcal_'+mode;folder=base/(name+'_mvs');folder.mkdir(exist_ok=True)
    colmap=folder/'colmap';colmap.mkdir(exist_ok=True)
    if not (colmap/'sparse').exists():(colmap/'sparse').symlink_to(base/'metric_sparse' if mode=='holdout' else OUT/name/'sparse',target_is_directory=True)
    if not (colmap/'images').exists():(colmap/'images').symlink_to(images,target_is_directory=True)
    binary=ROOT/'third_party/openmvs';stages=[]
    commands=[('import',[binary/'InterfaceCOLMAP','-i',colmap,'-o',folder/'scene.mvs','--image-folder',images,'--max-threads','3'],folder/'scene.mvs'),
        ('depth',[binary/'DensifyPointCloud','-i',folder/'scene.mvs','-o',folder/'scene_dense.mvs','-w',folder,'--resolution-level','0','--max-resolution','960','--min-resolution','640','--number-views','8','--number-views-fuse','2','--iters','4','--geometric-iters','2','--max-threads','3','--estimate-roi','0','--crop-to-roi','0','--tower-mode','0'],folder/'scene_dense.mvs'),
        ('mesh',[binary/'ReconstructMesh','-i',folder/'scene_dense.mvs','-o',folder/'scene_mesh.mvs','-w',folder,'--max-threads','3','--close-holes','10','--smooth','1','--free-space-support','1','--crop-to-roi','0'],folder/'scene_mesh.ply'),
        ('refine',[binary/'RefineMesh','-i',folder/'scene_dense.mvs','--mesh-file',folder/'scene_mesh.ply','-o',folder/'scene_refined.mvs','-w',folder,'--resolution-level','1','--min-resolution','640','--max-views','8','--decimate','1','--close-holes','10','--ensure-edge-size','0','--scales','2','--gradient-step','20.04','--max-threads','3','--archive-type','2'],folder/'scene_refined.ply')]
    for label,args,target in commands:
        if target.exists():continue
        t=time.time()
        with (OUT/'logs'/f'{mode}_{name}_mvs_{label}.log').open('w') as log:p=subprocess.run([str(a) for a in args],stdout=log,stderr=subprocess.STDOUT)
        stages.append(dict(stage=label,command=[str(a) for a in args],exit=p.returncode,seconds=time.time()-t));save(folder/'run.json',stages)
        print(name,label,p.returncode,round(time.time()-t,1),flush=True)
        assert p.returncode==0 and target.exists(),label
    import numpy as np,open3d as o3d
    from scipy.spatial import cKDTree
    mesh=o3d.io.read_triangle_mesh(str(folder/'scene_refined.ply'))
    if not mesh.has_vertex_colors():
        cloud=o3d.io.read_point_cloud(str(folder/'scene_dense.ply'));_,ids=cKDTree(np.asarray(cloud.points)).query(np.asarray(mesh.vertices),workers=3);mesh.vertex_colors=o3d.utility.Vector3dVector(np.asarray(cloud.colors)[ids])
    mesh.compute_vertex_normals();dest=base/'models'/name;dest.mkdir(parents=True,exist_ok=True)
    o3d.io.write_triangle_mesh(str(dest/'surface.ply'),mesh)
    save(dest/'reconstruction.json',{'method':name,'triangles':len(mesh.triangles),'camera':str(base/'cameras.npz' if mode=='holdout' else OUT/name/'cameras.npz'),'stages':stages,'LiDAR_used':False})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',default='focal');a=p.parse_args();run(a.mode)
