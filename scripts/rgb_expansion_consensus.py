"""Soft cross-view depth correction rather than deleting inconsistent geometry.
Freeze RGB-measured pixels; update neural-only depth by robust view consensus.
"""
import argparse,numpy as np,cv2
from rgb_expansion_common import ROOT,OUT,PREV,C,NAMES,save
cv2.setNumThreads(3)
def run(photo=False):
 source=PREV/'depths/rgb_measured_plus_map';data={int(p.stem):dict(np.load(p)) for p in sorted(source.glob('[0-9][0-9][0-9].npz'))};tag='photo_consensus' if photo else 'depth_consensus';reports=[]
 for iteration in [1,2]:
  folder=OUT/'depths'/f'{tag}{iteration}';folder.mkdir(parents=True,exist_ok=True);updated={}
  for j,z in data.items():
   d=z['depth'];h,w=d.shape;k=z['K'];P=z['pose'];yy,xx=np.indices(d.shape);rays=np.stack(((xx-k[0,2])/k[0,0],(yy-k[1,2])/k[1,1],np.ones_like(d)),-1);world=(rays*d[...,None])@P[:3,:3].T+P[:3,3];valid=d>0;gray=cv2.cvtColor(z['rgb'],cv2.COLOR_RGB2GRAY).astype('float32');mean=cv2.boxFilter(gray,-1,(7,7));variance=np.maximum(cv2.boxFilter(gray*gray,-1,(7,7))-mean*mean,0);estimates=[d];weights=[np.where(z['measured'],4.,1.).astype('float32')];support=np.zeros(d.shape,'uint8');neighbors=sorted([v for v in data if v%2==0 and v//2!=j//2],key=lambda v:np.linalg.norm(data[v]['pose'][:3,3]-P[:3,3]))[:8]
   for n in neighbors:
    v=data[n];q=(world-v['pose'][:3,3])@v['pose'][:3,:3];K=v['K'];u=(q[:,:,0]/np.maximum(q[:,:,2],1e-6)*K[0,0]+K[0,2]).astype('float32');vv=(q[:,:,1]/np.maximum(q[:,:,2],1e-6)*K[1,1]+K[1,2]).astype('float32');hh,ww=v['depth'].shape;inside=valid&(q[:,:,2]>1)&(u>=4)&(u<ww-5)&(vv>=4)&(vv<hh-5);sample=cv2.remap(v['depth'],u,vv,cv2.INTER_LINEAR);okay=cv2.remap((v['depth']>0).astype('float32'),u,vv,cv2.INTER_LINEAR)>.99;agree=inside&okay&(np.abs(sample-q[:,:,2])<.2+.06*q[:,:,2]);pother=np.stack(((u-K[0,2])/K[0,0]*sample,(vv-K[1,2])/K[1,1]*sample,sample),-1);world2=pother@v['pose'][:3,:3].T+v['pose'][:3,3];back=(world2-P[:3,3])@P[:3,:3];bu=back[:,:,0]/np.maximum(back[:,:,2],1e-6)*k[0,0]+k[0,2];bv=back[:,:,1]/np.maximum(back[:,:,2],1e-6)*k[1,1]+k[1,2];agree&=((bu-xx)**2+(bv-yy)**2<9)
    if photo:
     g=cv2.cvtColor(v['rgb'],cv2.COLOR_RGB2GRAY).astype('float32');warp=cv2.remap(g,u,vv,cv2.INTER_LINEAR);m=cv2.boxFilter(warp,-1,(7,7));var=np.maximum(cv2.boxFilter(warp*warp,-1,(7,7))-m*m,0);cov=cv2.boxFilter(gray*warp,-1,(7,7))-mean*m;ncc=cov/np.maximum(np.sqrt(variance*var),1e-5);agree&=(ncc>.65)&(variance>6.25)&(var>6.25)
    measured=cv2.remap(v['measured'].astype('float32'),u,vv,cv2.INTER_NEAREST)>.5;weight=np.where(measured,4.,1.)/(1+((back[:,:,2]-d)/np.maximum(.05+.02*d,.05))**2);weight=np.where(agree,weight,0).astype('float32');estimates.append(back[:,:,2].astype('float32'));weights.append(weight);support+=agree
   ds=np.array(estimates);ws=np.array(weights);order=np.argsort(ds,axis=0);sorted_d=np.take_along_axis(ds,order,axis=0);sorted_w=np.take_along_axis(ws,order,axis=0);cs=np.cumsum(sorted_w,axis=0);mid=np.argmax(cs>=cs[-1:]*.5,axis=0);target=np.take_along_axis(sorted_d,mid[None],axis=0)[0];adjust=(support>=2)&~z['measured']&valid;target=np.clip(target,.9*d,1.1*d);result=np.where(adjust,.3*d+.7*target,d).astype('float32');updated[j]={**z,'depth':result};np.savez_compressed(folder/f'{j:03d}.npz',**updated[j]);changed=np.abs(result-d)>1e-3;reports.append({'iteration':iteration,'view':j,'changed_pixels':int(changed.sum()),'mean_abs_change_m':float(np.abs(result-d)[changed].mean()) if changed.any() else 0});print('CONSENSUS',photo,iteration,j,reports[-1]['changed_pixels'],flush=True)
  save(folder/'report.json',{'method':'Weighted median across up to8 other timestamps; freeze measured RGB pixels, update neural pixels with>=2 supports. No rejection of original valid depths.','photo_check':photo,'iteration':iteration,'LiDAR':False,'PatchMatch':False,'rows':[r for r in reports if r['iteration']==iteration]});data=updated
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--photo',action='store_true');a=p.parse_args();run(a.photo)
