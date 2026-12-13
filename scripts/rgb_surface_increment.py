"""Upgrade only RGB-supported parts of the existing best depth field.
Retain every old estimate outside reliable new high-resolution RGB measurements.
"""
import numpy as np
from scipy.spatial import cKDTree
from rgb_surface_common import OUT,SOURCE,save
def run():
 refined=OUT/'depths/precise512_reliable';assert (refined/'report.json').exists();folders={t:OUT/'depths'/t for t in ['reliable_increment','reliable_increment_field']}
 for f in folders.values():f.mkdir(parents=True,exist_ok=True)
 rows=[]
 for p in sorted(SOURCE.glob('[0-9][0-9][0-9].npz')):
  base=dict(np.load(p));new=np.load(refined/p.name);assert np.allclose(base['K'],new['K']) and np.allclose(base['pose'],new['pose']);d=base['depth'];mask=new['measured']&(new['depth']>1);hard=d.copy();hard[mask]=new['depth'][mask];soft=d.copy();y,x=np.where(mask&(d>1));take=np.arange(len(y))%3==0;y,x=y[take],x[take]
  if len(x)>=90:
   residual=np.clip(np.log(new['depth'][y,x]/d[y,x]),-.25,.25);tree=cKDTree(np.c_[x,y]);h,w=d.shape;yy,xx=np.indices((h,w));dist,ix=tree.query(np.c_[xx.ravel(),yy.ravel()],k=8,workers=3);color=base['rgb'].astype('float32')/255;delta=np.linalg.norm(color.reshape(-1,3)[:,None]-color[y,x][ix],axis=2);weight=np.exp(-dist/25-(delta/.15)**2);weight[dist>60]=0;field=(weight*residual[ix]).sum(1)/np.maximum(weight.sum(1),1e-8);corrected=d*np.exp(np.clip(field.reshape(h,w),-.15,.15));unmeasured=(d>1)&~base['measured'];soft[unmeasured]=corrected[unmeasured]
  soft[mask]=new['depth'][mask];measured=base['measured']|mask
  for tag,depth in [('reliable_increment',hard),('reliable_increment_field',soft)]:np.savez_compressed(folders[tag]/p.name,**{**base,'depth':depth.astype('float32'),'measured':measured,'new_RGB_measurement':mask})
  rows.append({'view':int(p.stem),'reliable_new_RGB_pixels':int(mask.sum()),'new_pixels_outside_old_measured':int((mask&~base['measured']).sum()),'residual_field_anchors':len(x)});print('INCREMENT',int(p.stem),int(mask.sum()),flush=True)
 for f in folders.values():save(f/'report.json',{'method':f.name,'LiDAR_used':False,'PatchMatch_used':False,'description':'Old best preserved outside new high-resolution RGB facts. New facts require>=4 views,1.5px max reprojection,0.75px assumed pixel noise. Optional localized RGB-color-weighted residual field changes only old neural pixels. No stair template.','rows':rows})
if __name__=='__main__':run()
