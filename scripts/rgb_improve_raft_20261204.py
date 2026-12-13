"""RAFT disparity: local ZNCC subpixel search, then RGB-local bias correction.
Fixed exhaustive local hypotheses, no PatchMatch or learned retraining.
"""
import argparse,time
import numpy as np,cv2
from rgb_improve_20261204 import ROOT,OUT,OLD,C,NAMES,CAL,IMAGES,save,calibrate
def refine(dl,left,right):
 g=cv2.cvtColor(left,cv2.COLOR_BGR2GRAY).astype('float32');r=cv2.cvtColor(right,cv2.COLOR_BGR2GRAY).astype('float32');yy,xx=np.indices(dl.shape,dtype='float32');mu=cv2.boxFilter(g,-1,(9,9));var=np.maximum(cv2.boxFilter(g*g,-1,(9,9))-mu*mu,0);shifts=np.linspace(-3,3,25);best=np.full(dl.shape,-2,'float32');second=np.full(dl.shape,-2,'float32');cost=[]
 for shift in shifts:
  warped=cv2.remap(r,(xx-dl-shift).astype('float32'),yy,cv2.INTER_LINEAR,borderValue=0);m=cv2.boxFilter(warped,-1,(9,9));v=np.maximum(cv2.boxFilter(warped*warped,-1,(9,9))-m*m,0);cov=cv2.boxFilter(g*warped,-1,(9,9))-mu*m;ncc=cov/np.maximum(np.sqrt(var*v),1e-5);cost.append(ncc)
 scores=np.array(cost);arg=scores.argmax(0);y,x=np.indices(dl.shape);val=scores[arg,y,x];other=np.max(np.where(np.abs(np.arange(25)[:,None,None]-arg)>4,scores,-2),axis=0);valid=(var>9)&(val>.8)&(val-other>.03)&(arg>0)&(arg<24)&(xx-dl>=4)&(xx-dl<dl.shape[1]-5);a=np.clip(arg,1,23);lo=scores[a-1,y,x];mid=scores[a,y,x];hi=scores[a+1,y,x];offset=.5*(lo-hi)/np.minimum(lo-2*mid+hi,-1e-5);offset=np.clip(offset,-1,1);delta=(arg-12+offset)*.25;result=dl+np.where(valid,delta,0);return result,valid,delta
def run(ncc=False):
 raw=ROOT/'data/extracted/01-26-15-41-24';frames=sorted(p for p in raw.iterdir() if (p/'rgb/left_distorted.png').exists());T=CAL['T'].reshape(3,1)/1000;r1,r2,p1,p2,*_=cv2.stereoRectify(CAL['mtx_left'],CAL['dist_left'],CAL['mtx_right'],CAL['dist_right'],(1440,1080),CAL['R'],T,newImageSize=(960,720),alpha=0,flags=cv2.CALIB_ZERO_DISPARITY);maps=[cv2.initUndistortRectifyMap(CAL['mtx_'+s],CAL['dist_'+s],r,p[:3,:3],(960,720),cv2.CV_32FC1) for s,r,p in [('left',r1,p1),('right',r2,p2)]];tag='raft_ncc_local' if ncc else 'raft_local';dest=OUT/'depths'/tag;dest.mkdir(parents=True,exist_ok=True);rows=[];cv2.setNumThreads(3)
 scale=2/3;A=np.array([[scale,0,(scale-1)/2],[0,scale,(scale-1)/2],[0,0,1]]);yy,xx=np.indices((720,960));original=np.stack(((xx+.5)/scale-.5,(yy+.5)/scale-.5,np.ones_like(xx)),-1);rays=original@np.linalg.inv(CAL['mtx_left']).T;rect=rays@r1.T;uv=rect[:,:,:2]/rect[:,:,2:]*[p1[0,0],p1[1,1]]+p1[:2,2];mx,my=uv[:,:,0].astype('float32'),uv[:,:,1].astype('float32')
 for j,name in enumerate(NAMES):
  if not name.startswith('left/'):continue
  start=time.time();frame=int(ROOT.__class__(name).stem);z=np.load(OLD/'raft_factory'/f'{frame:03d}.npz');dl=z['disparity'];initial=z['depth']>0;rate=0;median_shift=0
  if ncc:
   left,right=[cv2.remap(cv2.imread(str(frames[frame]/'rgb'/f'{side}_distorted.png')),*mp,cv2.INTER_LINEAR) for side,mp in zip(['left','right'],maps)];dl,accepted,shift=refine(dl,left,right);rate=float((accepted&initial).sum()/max(initial.sum(),1));median_shift=float(np.median(shift[accepted&initial])) if (accepted&initial).any() else 0
  drect=np.where(initial,abs(p2[0,3])/np.maximum(dl,1e-5),0).astype('float32');dep=cv2.remap(drect,mx,my,cv2.INTER_LINEAR)/rect[:,:,2];okay=cv2.remap(initial.astype('float32'),mx,my,cv2.INTER_LINEAR)>.99;dep=np.where(okay&(dep>1)&(dep<45),dep,0).astype('float32');K=A@C['K'][j];corrected,row=calibrate(dep,K,j,True);rgb=cv2.resize(cv2.imread(str(IMAGES/name))[:,:,::-1],(960,720),interpolation=cv2.INTER_AREA);np.savez_compressed(dest/f'{j:03d}.npz',depth=corrected,rgb=rgb,K=K,pose=C['poses'][j],view=j);row.update(ncc_accepted_fraction=rate,ncc_median_shift_px=median_shift,seconds=time.time()-start);rows.append(row);print(tag,frame,round(row['seconds'],1),row['local_RGB_relative'],rate,flush=True)
 save(dest/'report.json',{'RGB_only':True,'PatchMatch':False,'NCC':ncc,'rows':rows,'RGB_median_relative':float(np.median([r['local_RGB_relative'] for r in rows]))})
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--ncc',action='store_true');a=p.parse_args();run(a.ncc)
