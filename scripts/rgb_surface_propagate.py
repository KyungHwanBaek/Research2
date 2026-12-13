"""Cross-timestamp propagation of measured RGB points, no sensor input."""
import numpy as np,cv2
from scipy.spatial import cKDTree
from rgb_surface_common import ROOT,OUT,SOURCE,RAYS,C,NAMES,save,design
cv2.setNumThreads(3)
def cloud(j,minconf=3):
 a=np.load(RAYS/f'{j:03d}.npz');dep=a['depth'];y,x=np.where((dep>1)&(dep<40)&(a['confidence']>=minconf));d=dep[y,x];u=(x+.5)*1440/384-.5;v=(y+.5)*1080/384-.5;K=C['K'][j];q=np.c_[(u-K[0,2])/K[0,0]*d,(v-K[1,2])/K[1,1]*d,d];P=C['poses'][j];return q@P[:3,:3].T+P[:3,3],a['rgb'][y,x],a['confidence'][y,x]
def run():
 design();data={j:cloud(j) for j in range(0,88,2)};reports=[];tags=['propagated_rgb','propagated_rgb_soft']
 for tag in tags:(OUT/'depths'/tag).mkdir(parents=True,exist_ok=True)
 for path in sorted(SOURCE.glob('[0-9][0-9][0-9].npz')):
  base=dict(np.load(path));j=int(path.stem);P=base['pose'];K=base['K'];h,w=base['depth'].shape;neighbors=sorted(data,key=lambda n:np.linalg.norm(C['poses'][n,:3,3]-P[:3,3]))[:12];Ds=[];Ws=[]
  for n in neighbors:
   xyz,color,conf=data[n];q=(xyz-P[:3,3])@P[:3,:3];uv=q[:,:2]/np.maximum(q[:,2:],1e-8)*[K[0,0],K[1,1]]+K[:2,2];keep=(q[:,2]>1)&(q[:,2]<40)&(uv[:,0]>=1)&(uv[:,0]<w-2)&(uv[:,1]>=1)&(uv[:,1]<h-2);uv,q,color,conf=uv[keep],q[keep],color[keep],conf[keep];idx=np.rint(uv).astype(int);refcolor=base['rgb'][idx[:,1],idx[:,0]].astype('float32');colorerr=np.linalg.norm(color.astype('float32')-refcolor,axis=1)/255;keep=colorerr<.25;idx,q,conf,colorerr=idx[keep],q[keep],conf[keep],colorerr[keep];order=np.argsort(q[:,2]);_,ii=np.unique(idx[order,1]*w+idx[order,0],return_index=True);ii=order[ii];idx,q,conf,colorerr=idx[ii],q[ii],conf[ii],colorerr[ii];d=np.zeros((h,w),'float32');weight=np.zeros((h,w),'float32');d[idx[:,1],idx[:,0]]=q[:,2];weight[idx[:,1],idx[:,0]]=np.minimum(conf,6)*np.exp(-(colorerr/.15)**2);Ds.append(d);Ws.append(weight)
  ds=np.array(Ds);weights=np.array(Ws);masked=np.where(ds>0,ds,np.nan)
  import warnings
  with warnings.catch_warnings():warnings.simplefilter('ignore');center=np.nanmedian(masked,axis=0)
  agree=(ds>0)&(np.abs(ds-center)<.1+.015*center);support=agree.sum(0);weights*=agree;order=np.argsort(np.where(ds>0,ds,np.inf),axis=0);sd=np.take_along_axis(ds,order,axis=0);sw=np.take_along_axis(weights,order,axis=0);cs=np.cumsum(sw,axis=0);mid=np.argmax(cs>=cs[-1:]*.5,axis=0);measured=np.take_along_axis(sd,mid[None],axis=0)[0];old=base['depth'];valid=(support>=3)&(measured>1)&(np.abs(measured-old)<.5+.1*np.maximum(old,measured));valid|=(support>=4)&(old==0)&(measured>1);known=base['measured']
  # Keep the original measured geometry. New reliable cross-time observations
  # only replace neural-only pixels; all remaining original coverage retained.
  valid&=~known;hard=old.copy();hard[valid]=measured[valid];soft=old.copy();soft[valid]=.5*old[valid]+.5*measured[valid];soft[valid&(old==0)]=measured[valid&(old==0)]
  for tag,d in zip(tags,[hard,soft]):np.savez_compressed(OUT/'depths'/tag/path.name,**{**base,'depth':d,'measured':known|valid,'propagated':valid,'RGB_support':support.astype('uint8')})
  reports.append({'view':j,'original_measured':int(known.sum()),'added_RGB_supported_pixels':int(valid.sum()),'different_timestamps_required':3,'neighbors':neighbors});print('PROPAGATE',j,reports[-1]['added_RGB_supported_pixels'],flush=True)
 for tag in tags:save(OUT/'depths'/tag/'report.json',{'method':tag,'source_RGB_views':88,'LiDAR_used':False,'PatchMatch_used':False,'rows':reports})
if __name__=='__main__':run()
