"""Reprojection-optimal depth along the actual reference pixel ray.
Original ray-distance LS can move a 3D point off the reference ray before only
its z is stored. Here the optimized point always lies on that exact pixel ray.
No camera fitting, sensor data, PatchMatch or new correspondence search.
"""
import numpy as np
from rgb_surface_common import ROOT,OUT,PREV,RAYS,OLD_CAM,C,NAMES,save
REPORTS=[]
def refine(j,z,uv,K,P,c,candidates,agree):
 ray=np.c_[(uv[:,0]-K[0,2])/K[0,0],(uv[:,1]-K[1,2])/K[1,1],np.ones(len(z))]@P[:3,:3].T;parts=[]
 for i,a in enumerate(candidates):
  k=a['k'];Pk=c['poses'][k];kk=c['K'][k];direction=ray@Pk[:3,:3];offset=(P[:3,3]-Pk[:3,3])@Pk[:3,:3];parts.append((direction,offset,kk,a['uv'],agree[i],np.clip(a['overlap'],.5,1)))
 def objective(depth):
  total=np.zeros(len(depth));n=np.zeros(len(depth))
  for A,b,k,obs,mask,conf in parts:
   q=A*depth[:,None]+b;pred=q[:,:2]/np.maximum(q[:,2:],1e-9)*[k[0,0],k[1,1]]+k[:2,2];e=np.linalg.norm(pred-obs,axis=1);rho=np.where(e<1.5,.5*e*e,1.5*(e-.75));good=mask&(q[:,2]>1);total+=np.where(good,rho*conf,0);n+=good*conf
  return total/np.maximum(n,1e-8)
 original=z.copy();before=objective(original);z=np.clip(z,1,60)
 for _ in range(8):
  H=np.zeros(len(z));g=np.zeros(len(z))
  for A,b,k,obs,mask,conf in parts:
   q=A*z[:,None]+b;iz=1/np.maximum(q[:,2],1e-8);pred=q[:,:2]*iz[:,None]*[k[0,0],k[1,1]]+k[:2,2];res=pred-obs;derivative=(A[:,:2]*q[:,2:]-q[:,:2]*A[:,2:])*iz[:,None]**2*[k[0,0],k[1,1]];error=np.linalg.norm(res,axis=1);wt=np.minimum(1,1.5/np.maximum(error,1e-8))*conf*mask*(q[:,2]>1);H+=wt*np.sum(derivative*derivative,axis=1);g+=wt*np.sum(derivative*res,axis=1)
  step=-g/np.maximum(H*1.01,1e-8);step=np.clip(step,-.08*z,.08*z);z=np.clip(z+step,1,60)
 after=objective(z);good=(after<before-.001)&(np.abs(z-original)<.1+.05*np.maximum(original,1));result=np.where(good,z,original);sel=good&(original>1)&(original<60);REPORTS.append({'view':j,'improved_points':int(sel.sum()),'median_abs_depth_change_cm':float(np.median(np.abs(result[sel]-original[sel]))*100) if sel.any() else 0,'median_robust_pixel_cost_before':float(np.median(before[sel])) if sel.any() else None,'median_robust_pixel_cost_after':float(np.median(after[sel])) if sel.any() else None});print('REPROJECTION_REFINE',j,REPORTS[-1],flush=True);return result
def run():
 work=OUT/'reprojection';work.mkdir(parents=True,exist_ok=True);link=work/'dense_matches'
 if not link.exists():link.symlink_to(ROOT/'experiments/rgb_research_20261124/dense_matches',target_is_directory=True)
 code=(ROOT/'scripts/rgb_research_triangulate.py').read_text();marker='        match_error=np.zeros(N);count=np.zeros(N)';assert code.count(marker)==1;code=code.replace(marker,'        refit=ray_depth_refine(j,refit,uv,K,P,c,candidates,agree)\n        xyz=P[:3,3]+refit[:,None]*np.c_[(uv[:,0]-K[0,2])/K[0,0],(uv[:,1]-K[1,2])/K[1,1],np.ones(N)]@P[:3,:3].T\n'+marker);ns={'__name__':'rgb_fixed_ray_triangulation','ray_depth_refine':refine};exec(compile(code,'rgb_fixed_ray_triangulation','exec'),ns);ns['OUT']=work;ns['initialize']=lambda:None;ns['camera_file']=lambda *args:OLD_CAM;ns['generate']('dense')
 # Preserve the old measured RGB coverage if an updated pixel fails the same
 # geometric acceptance gates. Updated points carry the old support minimum.
 for path in (work/'ray_depth_dense/multi').glob('[0-9][0-9][0-9].npz'):
  z=dict(np.load(path));old=np.load(RAYS/path.name);ok=(z['depth']>0)&(old['depth']>0);z['depth']=np.where(ok,z['depth'],old['depth']);z['confidence']=np.where(ok,z['confidence'],old['confidence']);np.savez_compressed(path,**z)
 source=work/'depths/new12_local';source.parent.mkdir(parents=True,exist_ok=True)
 if not source.exists():source.symlink_to(PREV/'depths/new12_local',target_is_directory=True)
 code=(ROOT/'scripts/rgb_improve_guided_20261204.py').read_text().replace("ro=ROOT/'experiments/rgb_major_recovery_20261124/isotropic_geometry/ray_depth_factory/multi'","ro=OUT/'ray_depth_dense/multi'");ns={'__name__':'guided_reprojection'};exec(compile(code,'guided_reprojection','exec'),ns);ns['OUT']=work;ns['run']();target=OUT/'depths/reprojection_rgb';target.parent.mkdir(parents=True,exist_ok=True)
 if not target.exists():target.symlink_to(work/'depths/rgb_measured_plus_map',target_is_directory=True)
 save(work/'refinement_report.json',{'method':'1D Huber reprojection minimization along fixed source pixel ray. Known RGB camera poses fixed. No camera optimization or target sensor input.','LiDAR_used':False,'PatchMatch_used':False,'rows':REPORTS})
if __name__=='__main__':run()
