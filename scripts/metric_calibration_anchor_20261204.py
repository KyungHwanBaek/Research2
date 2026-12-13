"""RGB-only calibration of MapAnything depth prior, fixed before LiDAR access."""
import numpy as np,pycolmap
from scipy.optimize import least_squares
import metric_calibration_20261204 as m
def run():
 rec=pycolmap.Reconstruction(str(m.CAM.parent/'sparse'));images={im.name:im for im in rec.images.values()};dest=m.OUT/'map_rgb_anchors';dest.mkdir(exist_ok=True);rows=[]
 for path in sorted((m.OUT/'map_intrinsics_pose').glob('[0-9][0-9][0-9].npz')):
  z=np.load(path);f=int(z['frame']);name=f'left/{f:06d}.png';j=m.NAMES.index(name);P=m.C['poses'][j];im=images[name];points=[]
  for obs in im.points2D:
   if not obs.has_point3D():continue
   point=rec.points3D[obs.point3D_id]
   if point.error<=2 and point.track.length()>=3:points.append(point.xyz)
  xyz=np.array(points);q=(xyz-P[:3,3])@P[:3,:3];k=z['input_K'];d=z['depth'];h,w=d.shape;uv=q[:,:2]/np.maximum(q[:,2:],1e-9)*[k[0,0],k[1,1]]+k[:2,2];ok=(q[:,2]>1)&(q[:,2]<45)&(uv[:,0]>=1)&(uv[:,0]<w-1)&(uv[:,1]>=1)&(uv[:,1]<h-1);q,uv=q[ok],uv[ok];idx=np.floor(uv).astype(int);pd=d[idx[:,1],idx[:,0]];ok=pd>0;pd,gt=pd[ok],q[ok,2];assert len(gt)>=30,(f,len(gt))
  # Deterministic interleaved held-out anchors; RGB internal check only.
  test=np.arange(len(gt))%5==0;train=~test;x=1/pd;y=1/gt;normalizer=np.median(y[train])
  fit=least_squares(lambda ab:(ab[0]*x[train]+ab[1]-y[train])/normalizer,[1,0],bounds=([.05,-.1],[20,.1]),loss='soft_l1',f_scale=.1);a,b=fit.x;inv=a/np.maximum(d,1e-6)+b;corrected=1/np.maximum(inv,1e-6);valid=(d>0)&(inv>0)&(corrected>=1)&(corrected<=45);corrected=np.where(valid,corrected,0).astype('float32')
  before=np.median(np.abs(pd[test]-gt[test])/gt[test]);after=np.median(np.abs(1/np.maximum(a*x[test]+b,1e-6)-gt[test])/gt[test])
  np.savez_compressed(dest/path.name,depth=corrected,K=k,input_K=k,pose=P,rgb=z['rgb'],Rrect=np.eye(3),frame=f)
  rows.append({'frame':f,'anchors':len(gt),'inverse_depth_scale':float(a),'inverse_depth_shift':float(b),'heldout_relative_error_before':float(before),'heldout_relative_error_after':float(after)})
 assert len(rows)==44;m.save(dest/'anchor_calibration.json',{'method':'Per-image robust affine inverse-depth calibration to RGB-only SfM anchors. Reconstruct on factory-calibrated input rays and fixed RGB poses. No target LiDAR. 80/20 anchors internal check is not independent geometry truth.','LiDAR_used':False,'frames':rows});print('ANCHORS',np.median([r['heldout_relative_error_before'] for r in rows]),np.median([r['heldout_relative_error_after'] for r in rows]),flush=True)
if __name__=='__main__':run()
