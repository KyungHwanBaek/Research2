#!/usr/bin/env python3
"""Post-freeze diagnosis: local RGB depth vs the fused mesh, same camera-Z metric.

This is exploratory evaluation, not a source of reconstruction parameters.
The primary metric remains the emitted-LiDAR-ray test in evaluate.py.
"""
import json
import cv2,numpy as np,open3d as o3d
from rgb_research_common import ROOT,OLD,OUT,save,sha
import rgb_quality_evaluate as previous

def run():
    frozen=json.loads((OUT/'frozen_models.json').read_text());assert frozen['models']
    previous.OUT=OUT;previous.RAW=ROOT/'data/extracted/01-26-15-41-24';c=np.load(OLD/'cameras.npz');obs=previous.reference(c);summary=[]
    for method,depthfolder in [('mvs_baseline',OLD/'mvs_depth'),('roma_stereo',OUT/'ray_depth_original/stereo'),('roma_multi',OUT/'ray_depth_original/multi')]:
        path=OUT/'models'/method/'surface.ply';rec=next(x for x in frozen['models'] if x['method']==method);assert sha(path)==rec['sha256']
        scene=o3d.t.geometry.RaycastingScene(nthreads=3);mesh=o3d.io.read_triangle_mesh(str(path));scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh));localerrs=[];fusederrs=[];rows=[]
        for row in obs:
            if not 20<=row['frame']<=45:continue
            j=row['view'];P=c['poses'][j];K=c['K'][j];uv=row['uv'];world=row['rays'][:,:3]+row['rays'][:,3:]*row['distance'][:,None];truth=((world-P[:3,3])@P[:3,:3])[:,2]
            z=np.load(depthfolder/f'{j:03d}.npz');h,w=z['depth'].shape;sample=cv2.remap(z['depth'],(uv[:,0]*w/1440).astype('float32').reshape(-1,1),(uv[:,1]*h/1080).astype('float32').reshape(-1,1),cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT,borderValue=0).ravel()
            rays=np.c_[np.broadcast_to(P[:3,3],(len(uv),3)),np.c_[(uv[:,0]-K[0,2])/K[0,0],(uv[:,1]-K[1,2])/K[1,1],np.ones(len(uv))]@P[:3,:3].T].astype('float32');pred=scene.cast_rays(o3d.core.Tensor(rays),nthreads=3)['t_hit'].numpy()
            local=np.where(sample>0,np.abs(sample-truth),np.inf);fused=np.where(np.isfinite(pred),np.abs(pred-truth),np.inf);localerrs.append(local);fusederrs.append(fused)
            rows.append({'frame':row['frame'],'local_depth_clipped_MAE_m':float(np.mean(np.minimum(local,1))),'fused_camera_depth_clipped_MAE_m':float(np.mean(np.minimum(fused,1)))})
        local=np.concatenate(localerrs);fused=np.concatenate(fusederrs)
        summary.append({'method':method,'local_depth_clipped_MAE_m':float(np.mean(np.minimum(local,1))),'local_coverage_percent':float(100*np.mean(np.isfinite(local))),'fused_depth_clipped_MAE_m':float(np.mean(np.minimum(fused,1))),'fused_coverage_percent':float(100*np.mean(np.isfinite(fused))),'per_frame':rows})
        del scene,mesh
    save(OUT/'evaluation/local_depth_vs_fusion.json',{'metric':'Post-hoc camera-Z depth consistency at projected sensor returns; not primary emitted-ray distance, no parameter/model updates after this diagnostic','results':summary});print(json.dumps(summary),flush=True)

if __name__=='__main__':run()
