"""Adaptive metric response + uncertainty-aware GP residual, RGB anchors only.
Paper-inspired adaptation, not the paper's exact Poisson solver/benchmark.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import argparse,json,warnings
import numpy as np,cv2
from scipy.optimize import least_squares
from scipy.linalg import cho_factor,cho_solve,solve_triangular
from scipy.spatial.distance import cdist
from rgb_conditioned_common import OUT,PRIOR,NATIVE,ROOT,C,NAMES,save,test_ids

def blocks():
    p=OUT/'spatial_mask.json'
    if p.exists():return json.loads(p.read_text())
    axes=np.load(ROOT/'experiments/rgb_gap_roi_20261124/RGB_axes.npz');A,O=axes['axes'],axes['origin'];j=NAMES.index('left/000026.png');a=np.load(PRIOR/'anchors'/f'{j:03d}.npz');uv=a['uv'];K=C['K'][j];q=np.c_[(uv-K[:2,2])/[K[0,0],K[1,1]]*a['depth'][:,None],a['depth']];world=q@C['poses'][j,:3,:3].T+C['poses'][j,:3,3];v=(world-O)@A;ok=~test_ids(a['point_id']);ok&=(uv[:,0]>1440*.15)&(uv[:,0]<1440*.85)&(uv[:,1]>1080*.4)&(uv[:,1]<1080*.9);v=v[ok];assert len(v)>100
    centers=[]
    for fraction in [.2,.5,.8]:
        desired=np.array([np.quantile(v[:,0],fraction),np.median(v[:,2])]);dist=np.linalg.norm(v[:,[0,2]]-desired,axis=1)
        if centers:dist[np.min(np.linalg.norm(v[:,None,[0,2]]-np.array(centers)[None],axis=2),axis=1)<2]=np.inf
        center=v[np.argmin(dist),[0,2]];centers.append(center.tolist())
    d={'definition':'Three1.4m by1.4m RGB-local XZ footprints, all heights. Centers chosen from frame26 RGB anchors before new LiDAR evaluation. Remove RGB-depth anchors in these footprints in ALL images, but keep original RGB pixels and historical RGB camera trajectory. This is a simulated missing-depth experiment, not a scene never seen by SfM.','axes':A.tolist(),'origin':O.tolist(),'centers_xz':centers,'halfwidth_m':.7};save(p,d);return d
def in_blocks(world,halfwidth=None):
    d=blocks();q=(world-np.array(d['origin']))@np.array(d['axes']);centers=np.array(d['centers_xz']);return np.any(np.max(np.abs(q[...,None,[0,2]]-centers),axis=-1)<(d['halfwidth_m'] if halfwidth is None else halfwidth),axis=-1)

def response(d,param):
    lam,loga,beta,s0=param;v=np.clip(d,.5,80)/s0
    logv=np.log(v);u=logv+.5*lam*logv**2+lam**2*logv**3/6 if abs(lam)<1e-4 else np.expm1(np.clip(lam*logv,-20,20))/lam
    u=np.exp(loga)*u+beta
    if abs(lam)<1e-4:out=s0*np.exp(np.clip(u-.5*lam*u*u+lam**2*u**3/3,-6,6));valid=np.ones(np.shape(d),bool)
    else:
        base=1+lam*u;valid=base>1e-4;out=s0*np.exp(np.clip(np.log(np.maximum(base,1e-4))/lam,-6,6))
    return np.clip(out,.5,80),valid
def fit(x,y,kind):
    s0=float(np.exp(np.mean(np.log(y))));initial=[float(kind) if kind!='adaptive' else 0.,0.,0.]
    def objective(p):
        p=np.array([float(kind),*p]) if kind!='adaptive' else p
        val,okay=response(x,[*p,s0]);return (val-y)+np.where(okay,0,50.)
    if kind=='adaptive':r=least_squares(objective,initial,bounds=([-2,-2,-2],[2,2,2]),loss='soft_l1',f_scale=.2,max_nfev=80);param=[*r.x,s0]
    else:r=least_squares(objective,[0.,0.],bounds=([-2,-2],[2,2]),loss='soft_l1',f_scale=.2,max_nfev=60);param=[float(kind),*r.x,s0]
    return param
def features(uv,depth,rgb,h,w):
    return np.c_[uv[:,0]/w/.2,uv[:,1]/h/.2,np.log(np.maximum(depth,1))/.35,rgb/255/.6]
def kernel(x,y,amp):
    distance=np.sqrt(3)*cdist(x,y);return amp**2*(1+distance)*np.exp(-distance)
def gp(train_x,residual,query):
    # Deterministic spatially distributed subset keeps exact GP feasible on CPU.
    if len(train_x)>320:
        order=np.lexsort((train_x[:,1],train_x[:,0]));ids=order[np.linspace(0,len(order)-1,320).astype(int)];train_x=train_x[ids];residual=residual[ids]
    amp=float(np.clip(np.std(residual),.03,.25));K=kernel(train_x,train_x,amp);K.flat[::len(K)+1]+=.04**2;L=cho_factor(K,lower=True,check_finite=False);alpha=cho_solve(L,residual,check_finite=False);means=[];stds=[]
    for start in range(0,len(query),768):
        k=kernel(query[start:start+768],train_x,amp);mu=k@alpha;v=solve_triangular(L[0],k.T,lower=True,check_finite=False);sd=np.sqrt(np.maximum(amp**2-np.sum(v*v,axis=0),0));means.append(mu);stds.append(sd)
    return np.concatenate(means),np.concatenate(stds),len(train_x)

def prepare(j,masked=False):
    z=dict(np.load(NATIVE/f'{j:03d}.npz'));a=np.load(PRIOR/'anchors'/f'{j:03d}.npz');h,w=z['depth'].shape;uv=cv2.perspectiveTransform(a['uv'].astype('float32')[:,None],z['K']@np.linalg.inv(C['K'][j]))[:,0];d=a['depth'];ids=a['point_id'];okay=(uv[:,0]>=1)&(uv[:,0]<w-2)&(uv[:,1]>=1)&(uv[:,1]<h-2);xy=np.rint(uv).astype(int);xy[:,0]=np.clip(xy[:,0],0,w-1);xy[:,1]=np.clip(xy[:,1],0,h-1);pd=z['depth'][xy[:,1],xy[:,0]];okay&=(pd>1);uv,d,ids,pd,xy=uv[okay],d[okay],ids[okay],pd[okay],xy[okay];test=test_ids(ids);train=~test;hole=np.zeros(len(d),bool)
    if masked:
        q=np.c_[(uv-z['K'][:2,2])/[z['K'][0,0],z['K'][1,1]]*d[:,None],d];world=q@z['pose'][:3,:3].T+z['pose'][:3,3];hole=in_blocks(world,1.4 if masked=='large' else None);train&=~hole
    assert train.sum()>100
    # Inner RGB-only validation picks global coordinate; outer test stays unused.
    val=train&(ids%7==0);tr=train&~val
    if val.sum()<20:val=train&(np.arange(len(d))%5==0);tr=train&~val
    candidates=[]
    for kind in [-1,0,1,'adaptive']:
        p=fit(pd[tr],d[tr],kind);pred,good=response(pd[val],p);err=np.median(np.where(good,np.abs(pred-d[val]),100));candidates.append((err,kind))
    selected=min(candidates,key=lambda x:x[0])[1];p=fit(pd[train],d[train],selected);global_d,valid=response(z['depth'],p);valid&=z['depth']>1;global_d=np.where(valid,global_d,0).astype('float32');base_at=global_d[xy[:,1],xy[:,0]];train&=base_at>1
    res=np.clip(np.log(d[train]/base_at[train]),-.5,.5);rgb=z['rgb'][xy[:,1],xy[:,0]];tx=features(uv[train],base_at[train],rgb[train],h,w)
    # Predict on a4px grid, plus exact anchor pixels for internal checks.
    gy,gx=np.mgrid[0:h:4,0:w:4];coarse=np.c_[gx.ravel(),gy.ravel()];gd=global_d[gy,gx].ravel();crgb=z['rgb'][gy,gx].reshape(-1,3);query=features(coarse,gd,crgb,h,w);anchor_q=features(uv,base_at,rgb,h,w);mu,sd,n=gp(tx,res,np.concatenate([query,anchor_q]));count=len(query);coarse_mu=mu[:count].reshape(gy.shape).astype('float32');coarse_sd=sd[:count].reshape(gy.shape).astype('float32');yy,xx=np.indices((h,w),dtype='float32');field=cv2.remap(coarse_mu,xx/4,yy/4,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE);uncertainty=cv2.remap(coarse_sd,xx/4,yy/4,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE);corrected=np.where(valid,global_d*np.exp(np.clip(field,-.35,.35)),0).astype('float32');confident=(2*uncertainty*corrected<=.5)&valid
    pred_anchor=base_at*np.exp(np.clip(mu[count:],-.35,.35));record={'view':j,'response_coordinate':str(selected),'response_parameters':p,'train_anchors':int(train.sum()),'gp_subset':n,'outer_test_count':int(test.sum()),'outer_test_raw_median_cm':float(np.median(np.abs(pd[test]-d[test]))*100),'outer_test_global_median_cm':float(np.median(np.abs(base_at[test]-d[test]))*100),'outer_test_gp_median_cm':float(np.median(np.abs(pred_anchor[test]-d[test]))*100),'masked_RGB_anchor_count':int(hole.sum()),'masked_raw_median_cm':float(np.median(np.abs(pd[hole]-d[hole]))*100) if hole.any() else None,'masked_GP_median_cm':float(np.median(np.abs(pred_anchor[hole]-d[hole]))*100) if hole.any() else None,'note':'RGB internal diagnostics only; not LiDAR errors. GP variance is model uncertainty, not a verified accuracy guarantee.'}
    return z,global_d,corrected,np.where(confident,corrected,0),uncertainty,record
def run():
    blocks();records=[];masked_records=[]
    for j in range(88):
        z,g,p,c,sd,r=prepare(j);records.append(r)
        for name,depth in [('response_global',g),('response_gp',p),('response_gp_confident',c)]:
            dest=OUT/'depths'/name;dest.mkdir(parents=True,exist_ok=True);np.savez_compressed(dest/f'{j:03d}.npz',**{**z,'depth':depth,'GP_log_std':sd})
        z,g,p,c,sd,r=prepare(j,True);masked_records.append(r);dest=OUT/'depths/response_gp_masked';dest.mkdir(parents=True,exist_ok=True);np.savez_compressed(dest/f'{j:03d}.npz',**{**z,'depth':p,'GP_log_std':sd});print('RESPONSE_GP',j,'RGB test',round(records[-1]['outer_test_raw_median_cm'],2),round(records[-1]['outer_test_gp_median_cm'],2),'masked',r['masked_RGB_anchor_count'],flush=True)
    for name in ['response_global','response_gp','response_gp_confident','response_gp_masked']:
        save(OUT/'depths'/name/'alignment.json',{'method':name,'RGB_views':88,'complete':True,'LiDAR_used':False,'training':'Only RGB SfM anchor metric depths, globally held-out point IDs20%','uncertainty_gate':'GP two-sigma depth <=0.5m; model-based not a calibrated guarantee' if name.endswith('confident') else None,'records':masked_records if name.endswith('masked') else records})
def large():
    folder=OUT/'depths/response_gp_masked_large';folder.mkdir(parents=True,exist_ok=True);rows=[]
    for j in range(88):
        z,g,p,c,sd,r=prepare(j,'large');np.savez_compressed(folder/f'{j:03d}.npz',**{**z,'depth':p,'GP_log_std':sd});rows.append(r)
    save(folder/'alignment.json',{'method':'GP with2.8m footprints across ALL images, some footprints overlap into a larger missing strip','RGB_views':88,'complete':True,'LiDAR_used':False,'mask_halfwidth_m':1.4,'records':rows});print('LARGE_MASK_COMPLETED',sum(r['masked_RGB_anchor_count'] for r in rows),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--large',action='store_true');a=p.parse_args();large() if a.large else run()
