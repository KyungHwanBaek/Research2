"""Region-wise choice between existing surface and new depth, RGB evidence only."""
import argparse,json,gc,warnings
import numpy as np,cv2,open3d as o
from scipy.spatial import cKDTree
from final_rgb_common import OUT,SRC,OLD,C,NAMES,CAM,BASE_RECORD,save,sha
from rgb_conditioned_common import test_ids
def depths():
    rec=json.loads(BASE_RECORD.read_text());assert sha(rec['selected_mesh'])==rec['selected_mesh_sha256'];mesh=o.io.read_triangle_mesh(rec['selected_mesh']);scene=o.t.geometry.RaycastingScene(nthreads=3);scene.add_triangles(o.t.geometry.TriangleMesh.from_legacy(mesh));rows=[];dest=OUT/'depths/selector88';dest.mkdir(parents=True,exist_ok=True);control=OUT/'depths/rendered88';control.mkdir(exist_ok=True)
    for j in range(88):
        z=dict(np.load(SRC/'depths/map_sparse_gp'/f'{j:03d}.npz'));K=z['K'];P=z['pose'];h,w=z['depth'].shape;rays=o.t.geometry.RaycastingScene.create_rays_pinhole(o.core.Tensor(K),o.core.Tensor(np.linalg.inv(P)),w,h);hit=scene.cast_rays(rays,nthreads=3)['t_hit'].numpy();axis=rays.numpy()[:,:,3:]@P[:3,2];old=hit*axis;old=np.where(np.isfinite(old)&(old>1)&(old<45),old,0).astype('float32');a=np.load(OLD/'anchors'/f'{j:03d}.npz');uv=cv2.perspectiveTransform(a['uv'].astype('float32')[:,None],K@np.linalg.inv(C['K'][j]))[:,0];ix=np.rint(uv).astype(int);okay=(ix[:,0]>=1)&(ix[:,0]<w-2)&(ix[:,1]>=1)&(ix[:,1]<h-2)&test_ids(a['point_id']);ix=ix[okay];gt=a['depth'][okay];pa=old[ix[:,1],ix[:,0]];pb=z['depth'][ix[:,1],ix[:,0]];valid=(pa>1)&(pb>1);uv=uv[okay][valid];gain=np.abs(pa[valid]-gt[valid])-np.abs(pb[valid]-gt[valid]);old_error=np.abs(pa[valid]-gt[valid]);yy,xx=np.indices((h,w));take=np.zeros((h,w),bool)
        if len(uv)>20:
            tree=cKDTree(uv);dist,idx=tree.query(np.c_[xx.ravel(),yy.ravel()],k=min(12,len(uv)),workers=2);near=dist<45
            with warnings.catch_warnings():
                warnings.simplefilter('ignore');improve=np.nanmedian(np.where(near,gain[idx],np.nan),axis=1);error=np.nanmedian(np.where(near,old_error[idx],np.nan),axis=1)
            take=((near.sum(1)>=6)&(improve>.10)&(error>.20)).reshape(h,w)
        take&=(z['depth']>1)&((old==0)|(np.abs(old-z['depth'])<1.0));depth=np.where(take,z['depth'],old).astype('float32');np.savez_compressed(dest/f'{j:03d}.npz',**{**z,'depth':depth,'selected_new':take});np.savez_compressed(control/f'{j:03d}.npz',**{**z,'depth':old});rows.append({'view':j,'selected_new_pixels':int(take.sum()),'RGB_holdout_comparison_anchors':len(uv)})
    for folder in [dest,control]:save(folder/'alignment.json',{'method':folder.name,'RGB_views':88,'LiDAR_used':False,'criterion':'Use new prediction only where>=6 nearby held-out SfM anchors show median advantage>10cm and baseline error>20cm. Compare un-injected pointID20% using sparse-conditioned GP; known historical cameras still shared. This is development selection, not a blind test.','rows':rows})
    print('RGB_SELECTOR_DEPTHS',sum(r['selected_new_pixels'] for r in rows),flush=True)
def hybrid():
    rec=json.loads(BASE_RECORD.read_text());base=o.io.read_triangle_mesh(rec['selected_mesh']);new=o.io.read_triangle_mesh(str(OUT/'models/new88_t120/surface.ply'));selection={j:dict(np.load(OUT/'depths/selector88'/f'{j:03d}.npz')) for j in range(0,88,2)}
    def classify(mesh,replacing):
        v=np.asarray(mesh.vertices);t=np.asarray(mesh.triangles);result=np.zeros(len(t),bool)
        for s in range(0,len(t),160000):
            centers=v[t[s:s+160000]].mean(1);supported=np.zeros(len(centers),'uint8')
            for j,z in selection.items():
                P=z['pose'];K=z['K'];q=(centers-P[:3,3])@P[:3,:3];uv=q[:,:2]/np.maximum(q[:,2:],1e-6)*[K[0,0],K[1,1]]+K[:2,2];h,w=z['depth'].shape;good=(q[:,2]>1)&(uv[:,0]>=1)&(uv[:,0]<w-2)&(uv[:,1]>=1)&(uv[:,1]<h-2);ix=np.rint(uv).astype(int);ix[:,0]=np.clip(ix[:,0],0,w-1);ix[:,1]=np.clip(ix[:,1],0,h-1);depth=z['depth'][ix[:,1],ix[:,0]];good&=z['selected_new'][ix[:,1],ix[:,0]]&(depth>1)
                if replacing:good&=np.abs(depth-q[:,2])>.2+.01*q[:,2]
                else:good&=np.abs(depth-q[:,2])<.15+.02*q[:,2]
                supported+=good
            result[s:s+len(centers)]=supported>=3
        return result
    remove=classify(base,True);add=classify(new,False);base.remove_triangles_by_mask(remove);base.remove_unreferenced_vertices();new.remove_triangles_by_mask(~add);new.remove_unreferenced_vertices();result=base+new;result.compute_vertex_normals();dest=OUT/'models/selector_hybrid';dest.mkdir(exist_ok=True);o.io.write_triangle_mesh(str(dest/'surface.ply'),result);save(dest/'construction.json',{'method':'selector_hybrid','camera':str(CAM),'LiDAR_used':False,'PatchMatch_used':False,'removed_baseline_triangles':int(remove.sum()),'added_new_triangles':int(add.sum()),'triangles':len(result.triangles),'selection':'Only RGB-SfM-validated replacement regions, >=3 camera timestamps; raw selected pixels alone are not proof of ground-truth correctness.'});link=OUT/'depths/selector_hybrid'
    if not link.exists():link.symlink_to(OUT/'depths/selector88',target_is_directory=True)
    print('SELECTOR_HYBRID',int(remove.sum()),int(add.sum()),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hybrid',action='store_true');a=p.parse_args();hybrid() if a.hybrid else depths()
