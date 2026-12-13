"""Verify newly fetched RGB candidates against metric RGB-only geometry."""
import sys,os,time,json,cv2,numpy as np
from pathlib import Path
from scipy.optimize import least_squares
from rgb_hole_revisit_common import ROOT,OUT,C,NAMES,IMAGES,PRECISE,save
def infer():
    os.environ['TORCH_HOME']=str(ROOT/'experiments/rgb_research_20261124/torch_cache');sys.path[:0]=[str(ROOT/'third_party/roma_v2/src'),str(ROOT/'experiments/student_hall_imageonly_20261106/deps')]
    import torch
    from romav2 import RoMaV2
    torch.set_num_threads(3);assert torch.backends.mps.is_available()
    model=RoMaV2(RoMaV2.Cfg(setting='fast',compile=False));model.bidirectional=True;dest=OUT/'extra_dense_matches';dest.mkdir(exist_ok=True);screen=json.loads((OUT/'additional_RGB_registration_screen.json').read_text());queries=[r for r in screen['rows'] if r.get('geometric_candidate')]
    for qi,row in enumerate(queries):
        refs=sorted(row['pairs'],key=lambda r:-r['fundamental_inliers'])[:3]
        for item in refs:
            j=NAMES.index(item['reference']);path=dest/f'q{qi:02d}_r{j:03d}.npz'
            if path.exists():continue
            start=time.time();pred=model.match(IMAGES/item['reference'],row['path']);warp=pred['warp_AB'][0].detach().float().cpu().numpy();back=pred['warp_BA'][0].detach().float().cpu().numpy();over=pred['overlap_AB'][0,:,:,0].detach().float().cpu().numpy();z=np.load(PRECISE/f'{j:03d}.npz');yy,xx=np.indices(z['depth'].shape);mask=z['measured'].astype(bool)&(z['depth']>1)&(z['depth']<40)&(xx%3==0)&(yy%3==0);y,x=np.where(mask);d=z['depth'][y,x];K=z['K'];P=z['pose'];q=np.c_[(x-K[0,2])/K[0,0]*d,(y-K[1,2])/K[1,1]*d,d];world=q@P[:3,:3].T+P[:3,3];full=q[:,:2]/q[:,2:]*[C['K'][j,0,0],C['K'][j,1,1]]+C['K'][j,:2,2];grid=(full+.5)/[1440,1080]*512-.5
            def sample(a,g):return cv2.remap(a,g[:,0].astype('float32')[:,None],g[:,1].astype('float32')[:,None],cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=9).reshape(len(g),-1)
            flow=sample(warp,grid);confidence=sample(over,grid).ravel();reverse=sample(back,(flow+1)*256-.5);cycle=np.linalg.norm((reverse+1)*256-(grid+.5),axis=1);good=(confidence>.8)&(cycle<1)&(full[:,0]>=0)&(full[:,0]<1440)&(full[:,1]>=0)&(full[:,1]<1080);uv=(flow+1)*[360,270]-.5;np.savez_compressed(path,world=world[good],uv=uv[good],reference=j,reference_uv=full[good],query=qi,query_path=row['path'],query_member=row['RGB_member'],warp=warp.astype('float16'),back=back.astype('float16'),overlap=over.astype('float16'));print('NEW_RGB_DENSE',qi,j,int(good.sum()),round(time.time()-start,1),flush=True);del pred;torch.mps.empty_cache()
    save(OUT/'extra_dense_queries.json',queries)
def fit():
    queries=json.loads((OUT/'extra_dense_queries.json').read_text());rows=[];accepted=[]
    for qi,row in enumerate(queries):
        zs=[dict(np.load(p)) for p in sorted((OUT/'extra_dense_matches').glob(f'q{qi:02d}_r*.npz'))];xyz=np.concatenate([z['world'] for z in zs]);uv=np.concatenate([z['uv'] for z in zs]);refs=np.concatenate([np.full(len(z['uv']),int(z['reference'])) for z in zs]);ix=np.floor(uv/5).astype(int);_,ii=np.unique(ix[:,1]*1000+ix[:,0],return_index=True);xyz,uv,refs=xyz[ii],uv[ii],refs[ii];train=(np.arange(len(uv))%5)!=0;K=C['K'][0].copy();K[:2]*=.5;r={'query':qi,'path':row['path'],'matches':len(xyz),'accepted':False,'calibration':'Nominal half-resolution January RGB K used for pose screening; no pose accepted without held-out validation. Different-date camera intrinsics may differ.'}
        if len(xyz)>=80:
            ok,rv,tv,ins=cv2.solvePnPRansac(xyz[train],uv[train],K,None,iterationsCount=12000,reprojectionError=3,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
            if ok and ins is not None and len(ins)>=30:
                selected=np.flatnonzero(train)[ins.ravel()];rv,tv=cv2.solvePnPRefineLM(xyz[selected],uv[selected],K,None,rv,tv);v0=np.r_[rv.ravel(),tv.ravel(),0.]
                def residual(v):
                    k=K.copy();k[0,0]*=np.exp(v[6]);k[1,1]*=np.exp(v[6]);pred=cv2.projectPoints(xyz[selected],v[:3],v[3:6],k,None)[0][:,0];return np.r_[(pred-uv[selected]).ravel(),v[6]*10]
                f=least_squares(residual,v0,loss='soft_l1',f_scale=1,max_nfev=100,bounds=(np.r_[np.full(6,-np.inf),-.2],np.r_[np.full(6,np.inf),.2]));k=K.copy();k[0,0]*=np.exp(f.x[6]);k[1,1]*=np.exp(f.x[6]);pred=cv2.projectPoints(xyz,f.x[:3],f.x[3:6],k,None)[0][:,0];err=np.linalg.norm(pred-uv,axis=1);R=cv2.Rodrigues(f.x[:3])[0];E=np.eye(4);E[:3,:3]=R;E[:3,3]=f.x[3:6];P=np.linalg.inv(E);positive=(xyz@R.T+f.x[3:6])[:,2]>1;good=(err<3)&positive;test=~train;r.update(inliers=int(good.sum()),ratio=float(good.mean()),heldout_median_px=float(np.median(err[test])),heldout_within3px=float(good[test].mean()),supported_reference_photos=int(len(np.unique(refs[good]))),nearest_old_camera_m=float(np.linalg.norm(C['poses'][:,:3,3]-P[:3,3],axis=1).min()),focal_multiplier=float(np.exp(f.x[6])))
                r['accepted']=bool(good.sum()>=80 and good.mean()>.5 and np.median(err[test])<4 and good[test].mean()>.45 and len(np.unique(refs[good]))>=2 and r['nearest_old_camera_m']<20)
                if r['accepted']:accepted.append({'query':qi,'path':row['path'],'pose':P.tolist(),'K':k.tolist()})
        rows.append(r);print('NEW_RGB_POSE',r,flush=True)
    save(OUT/'additional_RGB_metric_pose_results.json',{'rows':rows,'accepted':accepted,'note':'A passing fundamental-matrix screen alone is not registration. Public RGB-only pose evidence, same-scene development. No LiDAR geometry used.'})
if __name__=='__main__':
    infer();fit()
