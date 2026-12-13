"""Restrict inferred patches to actual RGB-view missing first intersections.

The initial completion batch is already development-evaluated. This subsequent
rule is computed only from RGB camera rays and preserves visible old geometry.
"""
import numpy as np,open3d as o
from rgb_hole_revisit_common import OUT,BASE,C,CAM,NAMES,PRECISE,save,sha
def run():
    save(OUT/'supplemental_preservation.json',{'context':'After initial same-scene development evaluation, strengthen RGB-only visibility preservation. No claim of blind model selection.','rule':'Test7 samples per triangle in all44 left RGB cameras. Reject any triangle that comes>3cm in front of an existing first mesh intersection. Require triangle center to be a no-hit pixel in>=2 cameras. Existing occluded points are not contradictions.','LiDAR_fitting':False})
    base=o.io.read_triangle_mesh(str(BASE));scene=o.t.geometry.RaycastingScene(nthreads=3);scene.add_triangles(o.t.geometry.TriangleMesh.from_legacy(base));patch=o.io.read_triangle_mesh(str(OUT/'models/screened/patch.ply'));v=np.asarray(patch.vertices);tri=np.asarray(patch.triangles);vv=v[tri];samples=np.concatenate([vv,(vv[:,0:1]+vv[:,1:2])/2,(vv[:,1:2]+vv[:,2:3])/2,(vv[:,0:1]+vv[:,2:3])/2,vv.mean(1,keepdims=True)],1);blocked=np.zeros(len(tri),bool);missing=np.zeros(len(tri),'uint8')
    for j,name in enumerate(NAMES):
        if not name.startswith('left/'):continue
        z=np.load(PRECISE/f'{j:03d}.npz');P=z['pose'];K=z['K'];q=(samples-P[:3,3])@P[:3,:3];uv=q[:,:,:2]/np.maximum(q[:,:,2:],1e-8)*[K[0,0],K[1,1]]+K[:2,2];h,w=z['depth'].shape;inside=(q[:,:,2]>1)&(q[:,:,2]<45)&(uv[:,:,0]>=1)&(uv[:,:,0]<w-2)&(uv[:,:,1]>=1)&(uv[:,:,1]<h-2);delta=samples-P[:3,3];distance=np.linalg.norm(delta,axis=-1);rr=np.concatenate([np.broadcast_to(P[:3,3],delta.shape),delta/np.maximum(distance[:,:,None],1e-8)],-1).astype('float32');hit=scene.cast_rays(o.core.Tensor(rr),nthreads=3)['t_hit'].numpy();blocked|=(inside&np.isfinite(hit)&(distance<hit-.03)).any(1);missing+=inside[:,-1]&~np.isfinite(hit[:,-1])
    keep=~blocked&(missing>=2);patch.remove_triangles_by_mask(~keep);patch.remove_unreferenced_vertices();patch.compute_vertex_normals();dest=OUT/'models/rgb_preserved';dest.mkdir(exist_ok=True);o.io.write_triangle_mesh(str(dest/'patch.ply'),patch);save(dest/'construction.json',{'method':'rgb_preserved','camera':str(CAM),'baseline':str(BASE),'baseline_sha256':sha(BASE),'patch_triangles':len(patch.triangles),'patch_vertices':len(patch.vertices),'source':'screened','plan_sha256':sha(OUT/'supplemental_preservation.json'),'LiDAR_used':False,'PatchMatch_used':False,'blocked_triangles':int(blocked.sum()),'centers_missing_in_2_views':int((missing>=2).sum())});print('RGB_FIRST_HIT_PRESERVED',len(patch.triangles),'blocked',int(blocked.sum()),flush=True)
if __name__=='__main__':run()
