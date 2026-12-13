"""Select among fixed learned depth hypotheses using RGB photo-consistency.
Not PatchMatch: no random plane proposals, depth search or hypothesis propagation.
"""
import numpy as np,cv2
from rgb_surface_common import OUT,SOURCE,save
def run():
 tags=['context24','context24_tone'];assert all((OUT/'depths'/t/'report.json').exists() for t in tags);base={int(p.stem):dict(np.load(p)) for p in sorted(SOURCE.glob('[0-9][0-9][0-9].npz'))};sources=[base]+[{int(p.stem):dict(np.load(p)) for p in sorted((OUT/'depths'/tag).glob('[0-9][0-9][0-9].npz'))} for tag in tags];dest=OUT/'depths/RGB_selected_context';dest.mkdir(parents=True,exist_ok=True);meanfolder=OUT/'depths/context_average';meanfolder.mkdir(parents=True,exist_ok=True);gray={j:cv2.cvtColor(z['rgb'],cv2.COLOR_RGB2GRAY).astype('float32') for j,z in base.items()};reports=[];cv2.setNumThreads(3)
 for j,z in base.items():
  P=z['pose'];K=z['K'];h,w=z['depth'].shape;yy,xx=np.indices((h,w));rays=np.stack(((xx-K[0,2])/K[0,0],(yy-K[1,2])/K[1,1],np.ones((h,w))),-1);g=gray[j];mu=cv2.boxFilter(g,-1,(9,9));var=np.maximum(cv2.boxFilter(g*g,-1,(9,9))-mu*mu,0);neighbors=sorted([n for n in base if n%2==0 and n//2!=j//2],key=lambda n:np.linalg.norm(base[n]['pose'][:3,3]-P[:3,3]))[:6];costs=[];supports=[]
  for src in sources:
   d=src[j]['depth'];world=(rays*d[...,None])@P[:3,:3].T+P[:3,3];terms=[]
   for n in neighbors:
    other=base[n];q=(world-other['pose'][:3,3])@other['pose'][:3,:3];k=other['K'];u=(q[:,:,0]/np.maximum(q[:,:,2],1e-8)*k[0,0]+k[0,2]).astype('float32');v=(q[:,:,1]/np.maximum(q[:,:,2],1e-8)*k[1,1]+k[1,2]).astype('float32');hh,ww=other['depth'].shape;inside=(d>1)&(q[:,:,2]>1)&(u>=5)&(u<ww-6)&(v>=5)&(v<hh-6);warp=cv2.remap(gray[n],u,v,cv2.INTER_LINEAR);m=cv2.boxFilter(warp,-1,(9,9));vr=np.maximum(cv2.boxFilter(warp*warp,-1,(9,9))-m*m,0);cov=cv2.boxFilter(g*warp,-1,(9,9))-mu*m;ncc=np.clip(cov/np.maximum(np.sqrt(vr*var),1e-4),-1,1);sample=cv2.remap(other['depth'],u,v,cv2.INTER_NEAREST);known=cv2.remap(other['measured'].astype('float32'),u,v,cv2.INTER_NEAREST)>.5;occluded=known&(sample>1)&(q[:,:,2]>sample+.2+.02*sample);good=inside&~occluded&(var>9)&(vr>9);terms.append(np.where(good,1-ncc,np.nan))
   terms=np.array(terms);support=np.isfinite(terms).sum(0)
   import warnings
   with warnings.catch_warnings():warnings.simplefilter('ignore');cost=np.nanmedian(terms,axis=0)
   cost=np.where(support>=2,np.nan_to_num(cost,nan=2),2);costs.append(cost);supports.append(support)
  costs=np.array(costs);labels=np.argmin(costs,axis=0).astype('uint8');best=np.take_along_axis(costs,labels[None],axis=0)[0];worth=(costs[0]-best>.05)&(costs[0]<1.5)&~z['measured'];labels[~worth]=0
  # Remove isolated tiny model-choice islands without averaging actual depths.
  for label in [1,2]:
   mask=(labels==label).astype('uint8');count,components,stats,_=cv2.connectedComponentsWithStats(mask,8);small=np.where(stats[:,cv2.CC_STAT_AREA]<16)[0];small=small[small!=0];labels[np.isin(components,small)]=0
  depths=np.array([src[j]['depth'] for src in sources]);chosen=np.take_along_axis(depths,labels[None],axis=0)[0];orig=z['depth'];sane=(chosen>1)&(np.abs(chosen-orig)<.3+.06*np.maximum(orig,1));chosen=np.where(sane,chosen,orig).astype('float32');chosen[z['measured']]=orig[z['measured']];np.savez_compressed(dest/f'{j:03d}.npz',**{**z,'depth':chosen,'model_choice':labels});averaged=np.nanmedian(np.where(depths>0,depths,np.nan),axis=0);averaged=np.where(np.isfinite(averaged),averaged,orig).astype('float32');averaged[z['measured']]=orig[z['measured']];np.savez_compressed(meanfolder/f'{j:03d}.npz',**{**z,'depth':averaged});reports.append({'view':j,'new_context_pixels':int(((labels>0)&sane).sum()),'original_pixels':int((labels==0).sum()),'neighbors':neighbors});print('RGB_SELECT',j,reports[-1]['new_context_pixels'],flush=True)
 for folder in [dest,meanfolder]:save(folder/'report.json',{'method':folder.name,'source_hypotheses':['original12','context24','context24_tone'],'LiDAR_used':False,'PatchMatch_used':False,'RGB_measured_positions_fixed':True,'rows':reports})
if __name__=='__main__':run()
