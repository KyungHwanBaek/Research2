"""Measured RGB guided FoundationStereo; calibrated geometry, no LiDAR input."""
import argparse,numpy as np,cv2
from scipy.spatial import cKDTree
from rgb_expansion_common import ROOT,OUT,PREV,C,NAMES,save
def scatter(world,z,depth_limit=45):
 q=(world-z['pose'][:3,3])@z['pose'][:3,:3];K=z['K'];uv=q[:,:2]/np.maximum(q[:,2:],1e-8)*[K[0,0],K[1,1]]+K[:2,2];h,w=z['depth'].shape;keep=(q[:,2]>1)&(q[:,2]<depth_limit)&np.isfinite(q).all(1)&(uv[:,0]>=1)&(uv[:,0]<w-2)&(uv[:,1]>=1)&(uv[:,1]<h-2);uv,q=uv[keep],q[keep];idx=np.rint(uv).astype(int);order=np.argsort(q[:,2]);_,ii=np.unique(idx[order,1]*w+idx[order,0],return_index=True);ii=order[ii];dep=np.zeros((h,w),'float32');dep[idx[ii,1],idx[ii,0]]=q[ii,2];return dep
def cloud(z,mask=None):
 d=z['depth'];y,x=np.where((d>1) if mask is None else (mask&(d>1)));K=z['K'];q=np.c_[(x-K[0,2])/K[0,0]*d[y,x],(y-K[1,2])/K[1,1]*d[y,x],d[y,x]];return q@z['pose'][:3,:3].T+z['pose'][:3,3]
def run(hires=False):
 prefix='foundation960' if hires else 'foundation';folders={t:OUT/'depths'/t.replace('foundation',prefix) for t in ['foundation_raw','foundation_guided','foundation_map_near12','foundation_map_near20']}
 for p in folders.values():p.mkdir(parents=True,exist_ok=True)
 paths=sorted((OUT/'foundation_raw_640').glob('[0-9][0-9][0-9].npz'));assert len(paths)==44,len(paths);rows=[];bytime={}
 if hires:
  selected=OUT/'foundation_raw_960';assert len(list(selected.glob('[0-9][0-9][0-9].npz')))==8;paths=[selected/p.name if (selected/p.name).exists() else p for p in paths]
 for p in paths:
  a=dict(np.load(p));j=int(a['view']);z={k:a[k] for k in ['depth','rgb','K','pose','view']};d=z['depth'];h,w=d.shape
  raw={**z,'measured':np.zeros(d.shape,bool)};np.savez_compressed(folders['foundation_raw']/f'{j:03d}.npz',**raw)
  base=dict(np.load(PREV/'depths/rgb_measured_plus_map'/f'{j:03d}.npz'));measured=scatter(cloud(base,base['measured']),z);y,x=np.where((measured>0)&(d>0));take=np.arange(len(y))%3==0;y,x=y[take],x[take];uv=np.c_[x,y];res=np.clip(np.log(measured[y,x]/d[y,x]),-.5,.5);tree=cKDTree(uv);yy,xx=np.indices(d.shape);pixels=np.c_[xx.ravel(),yy.ravel()];dist,ix=tree.query(pixels,k=min(8,len(uv)),workers=3);color=z['rgb'].astype('float32')/255;delta=np.linalg.norm(color.reshape(-1,3)[:,None]-color[y,x][ix],axis=2);wt=np.exp(-dist/40-(delta/.2)**2);wt[dist>100]=0;field=(wt*res[ix]).sum(1)/np.maximum(wt.sum(1),1e-9);corrected=d*np.exp(np.clip(field.reshape(h,w),-.4,.4));corrected=np.where((d>0)&(corrected>1)&(corrected<45),corrected,0).astype('float32');corrected[measured>0]=measured[measured>0];z['depth']=corrected;z['measured']=measured>0;np.savez_compressed(folders['foundation_guided']/f'{j:03d}.npz',**z);bytime[j//2]=z;rows.append({'view':j,'raw_pixels':int((d>0).sum()),'RGB_measurement_pixels':int((measured>0).sum()),'correction_anchors':len(x)});print('FOUNDATION_GUIDED',j,flush=True)
 for p in sorted((PREV/'depths/rgb_measured_plus_map').glob('[0-9][0-9][0-9].npz')):
  base=dict(np.load(p));j=int(p.stem);other=bytime[j//2]
  for limit in [12,20]:
   stereo=scatter(cloud(other,(other['depth']<limit)&~other['measured']),base);replace=(stereo>0)&~base['measured'];depth=base['depth'].copy();depth[replace]=stereo[replace];np.savez_compressed(folders[f'foundation_map_near{limit}']/p.name,**{**base,'depth':depth,'foundation_replacement':replace})
 for tag,folder in folders.items():save(folder/'report.json',{'method':tag,'foundation_left_RGB_pairs':44,'network_width':'960 for8 preselected captures,640 for36' if hires else 640,'RGB_only':True,'LiDAR_used':False,'PatchMatch_used':False,'dense_RGB_positions_preserved':True,'near_blend':'Replace only unmeasured prior pixels with guided stereo; retain original prior elsewhere. Right-camera replacements projected from actual left stereo geometry, not extra independent predictions.','rows':rows})
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--hires',action='store_true');run(p.parse_args().hires)
