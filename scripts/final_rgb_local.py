"""Local inverse-depth affine completion in RGB-only spatial holdouts."""
import numpy as np,cv2
from scipy.spatial import cKDTree
from rgb_conditioned_common import test_ids,NATIVE
from rgb_conditioned_response import in_blocks
from final_rgb_common import OUT,OLD,C,save

def predict(j,half):
    z=dict(np.load(NATIVE/f'{j:03d}.npz'));a=np.load(OLD/'anchors'/f'{j:03d}.npz');K=z['K'];h,w=z['depth'].shape;uv=cv2.perspectiveTransform(a['uv'].astype('float32')[:,None],K@np.linalg.inv(C['K'][j]))[:,0];gt=a['depth'];okay=(uv[:,0]>=1)&(uv[:,0]<w-2)&(uv[:,1]>=1)&(uv[:,1]<h-2);xy=np.rint(uv).astype(int);xy[:,0]=np.clip(xy[:,0],0,w-1);xy[:,1]=np.clip(xy[:,1],0,h-1);pd=z['depth'][xy[:,1],xy[:,0]];okay&=pd>1;q=np.c_[(uv-K[:2,2])/[K[0,0],K[1,1]]*gt[:,None],gt];world=q@z['pose'][:3,:3].T+z['pose'][:3,3];removed=in_blocks(world,half);train=okay&~test_ids(a['point_id'])&~removed;assert train.sum()>80
    coords=uv[train];anchor_pd=pd[train];anchor_gt=gt[train];tree=cKDTree(coords);gy,gx=np.mgrid[0:h:3,0:w:3];query=np.c_[gx.ravel(),gy.ravel()];depth=z['depth'][gy,gx].ravel();distance,indices=tree.query(query,k=min(32,len(coords)),workers=2);delta=(coords[indices]-query[:,None])/80;wgt=np.exp(-distance/60-(np.log(np.maximum(anchor_pd[indices],1)/np.maximum(depth[:,None],1))/.3)**2);wgt[distance>140]=0;X=np.concatenate([np.maximum(depth[:,None],1)[...,None]/anchor_pd[indices][...,None],np.ones((*indices.shape,1)),delta],axis=-1);y=np.maximum(depth[:,None],1)/anchor_gt[indices];ridge=np.array([.2,.2,1.,1.]);M=np.einsum('nki,nk,nkj->nij',X,wgt,X)+np.diag(ridge)[None];b=np.einsum('nki,nk,nk->ni',X,wgt,y);b[:,0]+=.2;beta=np.linalg.solve(M,b[...,None])[...,0];den=beta[:,0]+beta[:,1];supported=(np.sum(wgt>.05,axis=1)>=6)&(depth>1)&(den>.6)&(den<1.67);ratio=np.where(supported,1/den,1).reshape(gy.shape).astype('float32');yy,xx=np.indices((h,w),dtype='float32');field=cv2.remap(ratio,xx/3,yy/3,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE);d=np.where(z['depth']>1,z['depth']*field,0).astype('float32');d[(d<1)|(d>45)]=0
    return {**z,'depth':d}, {'view':j,'removed_anchor_observations':int((removed&okay).sum()),'train_anchors':int(train.sum()),'supported_coarse_queries':int(supported.sum())}
def run():
    for case,half in [('local_mask_small',.7),('local_mask_large',1.4)]:
        dest=OUT/'depths'/case;dest.mkdir(parents=True,exist_ok=True);rows=[]
        for j in range(88):
            z,r=predict(j,half);np.savez_compressed(dest/f'{j:03d}.npz',**z);rows.append(r)
        save(dest/'alignment.json',{'method':case,'mask_halfwidth_m':half,'RGB_views':88,'LiDAR_used':False,'model':'Weighted local affine inverse-depth regression: query/neighbor prior inverse-depth relation plus2 image-plane slopes,32 neighbors, ridge prior to identity. No stair template.','information_removed':'All RGB metric anchor observations within three3D XZ footprints across all images. RGB images and old RGB SfM cameras retained.','rows':rows});print('LOCAL_PREDICTED',case,flush=True)
if __name__=='__main__':run()
