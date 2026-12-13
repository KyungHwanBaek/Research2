"""Fresh MapAnything inference conditioned on RGB-only metric measurements."""
import os,sys,time,argparse
import numpy as np,cv2
from rgb_conditioned_common import ROOT,OUT,PRIOR,C,NAMES,IMAGES,save,sha,test_ids,design
from mentor_metric_native_map import align,scatter

def sparse_depth(j,K,shape):
    a=np.load(PRIOR/'anchors'/f'{j:03d}.npz');uv=cv2.perspectiveTransform(a['uv'].astype('float32')[:,None],K@np.linalg.inv(C['K'][j]))[:,0];h,w=shape;valid=~test_ids(a['point_id']);valid&=(uv[:,0]>=1)&(uv[:,0]<w-2)&(uv[:,1]>=1)&(uv[:,1]<h-2);xy=np.rint(uv[valid]).astype(int);dep=a['depth'][valid];order=np.argsort(dep);_,i=np.unique(xy[order,1]*w+xy[order,0],return_index=True);i=order[i];d=np.zeros(shape,'float32');d[xy[i,1],xy[i,0]]=dep[i];return d

def run(mode):
    os.environ['PYTORCH_ENABLE_MPS_FALLBACK']='1';os.environ['HF_HUB_OFFLINE']='1';os.environ['HF_HOME']=str(ROOT/'experiments/student_hall_imageonly_20261106/hf_cache');sys.path[:0]=[str(ROOT/'experiments/student_hall_imageonly_20261106/deps'),str(ROOT/'third_party/map_anything')]
    import torch
    from PIL import Image
    from mapanything.models import MapAnything
    from mapanything.utils.image import preprocess_inputs
    torch.set_num_threads(3);torch.manual_seed(20261207);assert torch.backends.mps.is_available()
    model=MapAnything.from_pretrained(str(ROOT/'experiments/student_hall_rgb_20261124/map_research_weights'),local_files_only=True).to('mps').eval();data={};rows=[];folder=OUT/'depths'/('map_'+mode);folder.mkdir(parents=True,exist_ok=True)
    paths=sorted((PRIOR/'map12').glob('batch_*.npz'));assert len(paths)==14
    for path in paths:
        ids=np.load(path)['ids'];views=preprocess_inputs([{'img':Image.open(IMAGES/NAMES[j]).convert('RGB'),'intrinsics':C['K'][j].astype('float32'),'camera_poses':C['poses'][j].astype('float32'),'is_metric_scale':True} for j in ids],resize_mode='longest_side',size=518,verbose=False);inputs=[]
        for j,v in zip(ids,views):
            K=v['intrinsics'][0].numpy();shape=tuple(v['img'].shape[-2:])
            if mode=='sparse':d=sparse_depth(int(j),K,shape)
            else:
                z=np.load(PRIOR/'depths/rgb_measured_plus_map'/f'{j:03d}.npz');assert z['depth'].shape==shape and np.allclose(z['K'],K,atol=1e-3);d=np.where(z['measured'],z['depth'],0).astype('float32')
            assert (d>0).sum()>30;(OUT/'conditioning_inputs'/mode).mkdir(parents=True,exist_ok=True);np.savez_compressed(OUT/'conditioning_inputs'/mode/f'{j:03d}.npz',depth=d,K=K,view=j);v['depth_z']=torch.from_numpy(d)[None];v['is_metric_scale']=torch.tensor([True]);inputs.append(int((d>0).sum()))
        start=time.time()
        with torch.inference_mode():pred=model.infer(views,memory_efficient_inference=True,minibatch_size=1,use_amp=False,apply_mask=True,mask_edges=False,apply_confidence_mask=False)
        poses=np.array([p['camera_poses'][0].float().cpu().numpy() for p in pred]);s,R,t=align(poses,C['poses'][ids],'sim3');rmse=np.sqrt(np.mean(np.sum((s*(poses[:,:3,3]@R.T)+t-C['poses'][ids,:3,3])**2,axis=1)))
        for a,(j,p,v) in enumerate(zip(ids,pred,views)):
            dep=p['depth_z'][0,:,:,0].float().cpu().numpy();points=p['pts3d_cam'][0].float().cpu().numpy();rgb=np.uint8(np.clip(p['img_no_norm'][0].float().cpu().numpy(),0,1)*255);K=v['intrinsics'][0].cpu().numpy();keep=(dep>1)&(dep<45)&np.isfinite(points).all(-1);world=points[keep]@poses[a,:3,:3].T+poses[a,:3,3];world=s*(world@R.T)+t;d,col=scatter(world,rgb[keep],K,C['poses'][j],dep.shape);data.setdefault(int(j),[]).append((d,col,K))
        row={'batch':path.name,'input_depth_pixels':inputs,'uniform_scale':s,'RGB_camera_RMSE_m':float(rmse),'seconds':time.time()-start};rows.append(row);print('CONDITIONED',mode,path.name,round(row['seconds'],1),'scale',round(s,4),flush=True);del pred;torch.mps.empty_cache()
    for j,items in data.items():
        d=np.array([x[0] for x in items]);valid=d>0
        import warnings
        with warnings.catch_warnings():warnings.simplefilter('ignore');med=np.nanmedian(np.where(valid,d,np.nan),axis=0)
        med=np.nan_to_num(med).astype('float32');choose=np.argmin(np.where(valid,np.abs(d-med),np.inf),axis=0);colors=np.array([x[1] for x in items]);rgb=np.take_along_axis(colors,choose[None,:,:,None],axis=0)[0];np.savez_compressed(folder/f'{j:03d}.npz',depth=med,rgb=rgb,K=items[0][2],pose=C['poses'][j],view=j)
    assert len(data)==88;save(folder/'alignment.json',{'method':'MapAnything input-conditioned on RGB '+mode+' depth, native points aligned with all RGB cameras per12-view batch then rasterized','RGB_views':88,'complete':True,'LiDAR_used':False,'new_network_training':False,'input_depth_sparsity_report':rows,'SfM_holdout':'Globally shared mixed64-bit point-ID20% excluded from sparse input. Dense variant is not independent of SfM holdout.'})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['sparse','dense']);a=p.parse_args();run(a.mode)
