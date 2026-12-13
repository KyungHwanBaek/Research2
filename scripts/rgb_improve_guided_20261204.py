"""Condition a neural depth prior on dense, multi-view RGB measurements.
The geometric RGB observations override the prior only where actually available.
"""
import numpy as np,cv2
from scipy.spatial import cKDTree
from rgb_improve_20261204 import ROOT,OUT,C,NAMES,save
def run():
 source=OUT/'depths/new12_local';ro=ROOT/'experiments/rgb_major_recovery_20261124/isotropic_geometry/ray_depth_factory/multi';folders={t:OUT/'depths'/t for t in ['map_rgb_guided','rgb_measured_plus_map','rgb_measured_only']}
 for p in folders.values():p.mkdir(parents=True,exist_ok=True)
 reports=[]
 for path in sorted(source.glob('[0-9][0-9][0-9].npz')):
  z=dict(np.load(path));j=int(path.stem);left=j-j%2;a=np.load(ro/f'{left:03d}.npz');dep=a['depth'];yy,xx=np.indices(dep.shape);valid=(dep>1)&(a['confidence']>=3);y,x=np.where(valid);d=dep[valid];uv=np.c_[(x+.5)*1440/384-.5,(y+.5)*1080/384-.5];k=C['K'][left];q=np.c_[(uv[:,0]-k[0,2])/k[0,0]*d,(uv[:,1]-k[1,2])/k[1,1]*d,d];P=C['poses'][left];world=q@P[:3,:3].T+P[:3,3];target=(world-z['pose'][:3,3])@z['pose'][:3,:3];K=z['K'];u=target[:,:2]/np.maximum(target[:,2:],1e-6)*[K[0,0],K[1,1]]+K[:2,2];h,w=z['depth'].shape;keep=(target[:,2]>1)&(target[:,2]<45)&(u[:,0]>=1)&(u[:,0]<w-2)&(u[:,1]>=1)&(u[:,1]<h-2);u,target=u[keep],target[keep];idx=np.rint(u).astype(int);order=np.argsort(target[:,2]);_,ix=np.unique(idx[order,1]*w+idx[order,0],return_index=True);ix=order[ix];u,gt,idx=u[ix],target[ix,2],idx[ix]
  measured=np.zeros((h,w),'float32');measured[idx[:,1],idx[:,0]]=gt
  # Downsample only the correction anchors; retain every measured depth pixel.
  choose=np.arange(len(gt))%3==0;uu,gg,ii=u[choose],gt[choose],idx[choose];pd=z['depth'][ii[:,1],ii[:,0]];good=pd>0;uu,gg,ii,pd=uu[good],gg[good],ii[good],pd[good];residual=np.clip(np.log(gg/pd),-.5,.5);tree=cKDTree(uu);gridy,gridx=np.indices((h,w));pixels=np.c_[gridx.ravel(),gridy.ravel()];dist,ix=tree.query(pixels,k=min(8,len(uu)),workers=3);colors=z['rgb'].astype('float32')/255;anchor_rgb=colors[ii[:,1],ii[:,0]];delta=np.linalg.norm(colors.reshape(-1,3)[:,None]-anchor_rgb[ix],axis=2);weights=np.exp(-dist/30-(delta/.15)**2);weights[dist>80]=0;field=(weights*residual[ix]).sum(1)/np.maximum(weights.sum(1),1e-8);corrected=z['depth']*np.exp(np.clip(field.reshape(h,w),-.4,.4));corrected=np.where((z['depth']>0)&(corrected>1)&(corrected<45),corrected,0).astype('float32')
  combined=corrected.copy();known=measured>0;combined[known]=measured[known]
  for tag,d in [('map_rgb_guided',corrected),('rgb_measured_plus_map',combined),('rgb_measured_only',measured)]:np.savez_compressed(folders[tag]/path.name,**{**z,'depth':d,'measured':known})
  reports.append({'view':j,'dense_RGB_pixels':int(known.sum()),'prior_pixels':int((corrected>0).sum()),'dense_RGB_confidence_min_views':3,'correction_anchor_count':len(gg)});print('GUIDED',j,reports[-1],flush=True)
 for folder in folders.values():save(folder/'report.json',{'method':'RGB multi-ray geometry anchors, RGB-guided local log-depth residual, trusted measured pixels override neural prior only where present.','LiDAR_used':False,'PatchMatch_used':False,'rows':reports})
if __name__=='__main__':run()
