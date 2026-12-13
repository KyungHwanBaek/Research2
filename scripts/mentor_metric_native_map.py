"""Native MapAnything point/pose alignment to RGB metric cameras only."""
import numpy as np
from scipy.spatial.transform import Rotation
from mentor_metric_common import OUT,PRIOR,C,NAMES,save
def align(pred,target,mode):
 if mode=='first':return 1.,target[0,:3,:3]@pred[0,:3,:3].T,target[0,:3,3]-(target[0,:3,:3]@pred[0,:3,:3].T)@pred[0,:3,3]
 R=Rotation.from_matrix(target[:,:3,:3]@pred[:,:3,:3].transpose(0,2,1)).mean().as_matrix();x=pred[:,:3,3]@R.T;y=target[:,:3,3];weight=np.ones(len(x));scale=1.
 for _ in range(8):
  a=np.average(x,axis=0,weights=weight);b=np.average(y,axis=0,weights=weight);xx=x-a;yy=y-b
  if mode=='sim3':scale=float(np.sum(weight[:,None]*xx*yy)/max(np.sum(weight[:,None]*xx*xx),1e-9));assert .3<scale<3
  t=b-scale*a;res=np.linalg.norm(scale*x+t-y,axis=1);weight=np.minimum(1,.15/np.maximum(res,1e-8))
 return scale,R,t
def scatter(points,colors,K,P,shape):
 q=(points-P[:3,3])@P[:3,:3];h,w=shape;uv=q[:,:2]/np.maximum(q[:,2:],1e-9)*[K[0,0],K[1,1]]+K[:2,2];ok=np.isfinite(q).all(1)&(q[:,2]>1)&(q[:,2]<45)&(uv[:,0]>=0)&(uv[:,0]<w-1)&(uv[:,1]>=0)&(uv[:,1]<h-1);q,uv,colors=q[ok],uv[ok],colors[ok];idx=np.rint(uv).astype(int);order=np.argsort(q[:,2]);_,ii=np.unique(idx[order,1]*w+idx[order,0],return_index=True);ii=order[ii];d=np.zeros(shape,'float32');rgb=np.zeros((*shape,3),'uint8');d[idx[ii,1],idx[ii,0]]=q[ii,2];rgb[idx[ii,1],idx[ii,0]]=colors[ii];return d,rgb
def run():
 paths=sorted((PRIOR/'map12').glob('batch_*.npz'));assert len(paths)==14
 for mode in ['first','rigid','sim3']:
  folder=OUT/'depths'/('map_native_'+mode);folder.mkdir(parents=True,exist_ok=True);data={};rows=[]
  for path in paths:
   z=np.load(path);ids=z['ids'];pred=z['predicted_pose'];target=C['poses'][ids];s,R,t=align(pred,target,mode);centers=s*(pred[:,:3,3]@R.T)+t;row={'batch':path.name,'uniform_scale':s,'RGB_camera_center_RMSE_m':float(np.sqrt(np.mean(np.sum((centers-target[:,:3,3])**2,axis=1)))),'rigid_rotation_determinant':float(np.linalg.det(R))};rows.append(row)
   for a,j in enumerate(ids):
    mask=(z['depth'][a]>1)&(z['depth'][a]<45);native=z['raw_points_cam'][a][mask];world=native@pred[a,:3,:3].T+pred[a,:3,3];world=s*(world@R.T)+t;d,rgb=scatter(world,z['rgb'][a][mask],z['K'][a],C['poses'][j],mask.shape);data.setdefault(int(j),[]).append((d,rgb,z['K'][a]))
   print('MAP_NATIVE',mode,path.stem,round(s,5),round(row['RGB_camera_center_RMSE_m'],3),flush=True)
  for j,items in data.items():
   ds=np.array([v[0] for v in items]);valid=ds>0
   import warnings
   with warnings.catch_warnings():warnings.simplefilter('ignore');d=np.nanmedian(np.where(valid,ds,np.nan),axis=0)
   d=np.nan_to_num(d,nan=0).astype('float32');chosen=np.argmin(np.where(valid,np.abs(ds-d),np.inf),axis=0);rgbs=np.array([v[1] for v in items]);rgb=np.take_along_axis(rgbs,chosen[None,:,:,None],axis=0)[0];np.savez_compressed(folder/f'{j:03d}.npz',depth=d,rgb=rgb,K=items[0][2],pose=C['poses'][j],view=j)
  assert len(data)==88;save(folder/'alignment.json',{'mode':mode,'uniform_batch_transform':True,'native_3D_rays_preserved_until_rasterization':True,'no_per_view_pose_replacement_before_transform':True,'rasterization':'z-buffer nearest pixel in calibrated RGB camera, then median across overlapping batches; not lossless point-cloud meshing','LiDAR_used':False,'PatchMatch_used':False,'RGB_views':88,'rows':rows})
if __name__=='__main__':run()
