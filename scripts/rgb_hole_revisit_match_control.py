"""Positive control for the new-source dense matching gate."""
import sys,os,numpy as np,cv2
from rgb_hole_revisit_common import ROOT,OUT,C,NAMES,IMAGES,PRECISE,save
def run():
    os.environ['TORCH_HOME']=str(ROOT/'experiments/rgb_research_20261124/torch_cache');sys.path[:0]=[str(ROOT/'third_party/roma_v2/src'),str(ROOT/'experiments/student_hall_imageonly_20261106/deps')]
    import torch
    from romav2 import RoMaV2
    torch.set_num_threads(3);assert torch.backends.mps.is_available();m=RoMaV2(RoMaV2.Cfg(setting='fast',compile=False));m.bidirectional=True;rows=[];j=NAMES.index('left/000026.png');z=np.load(PRECISE/f'{j:03d}.npz');yy,xx=np.indices(z['depth'].shape);valid=z['measured']&(z['depth']>1)&(xx%3==0)&(yy%3==0);y,x=np.where(valid);K=z['K'];q=np.c_[(x-K[0,2])/K[0,0],(y-K[1,2])/K[1,1],np.ones(len(x))];uv=q[:,:2]*[C['K'][j,0,0],C['K'][j,1,1]]+C['K'][j,:2,2];grid=(uv+.5)/[1440,1080]*512-.5
    def sample(a,xy):return cv2.remap(a,xy[:,0].astype('float32')[:,None],xy[:,1].astype('float32')[:,None],cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=9).reshape(len(xy),-1)
    for target in ['left/000026.png','left/000028.png']:
        dest=OUT/('control_'+target.replace('/','_'));cv2.imwrite(str(dest),cv2.resize(cv2.imread(str(IMAGES/target)),(720,540)));pred=m.match(IMAGES/NAMES[j],dest);flow=sample(pred['warp_AB'][0].detach().float().cpu().numpy(),grid);over=sample(pred['overlap_AB'][0,:,:,0].detach().float().cpu().numpy(),grid).ravel();back=sample(pred['warp_BA'][0].detach().float().cpu().numpy(),(flow+1)*256-.5);cycle=np.linalg.norm((back+1)*256-(grid+.5),axis=1);good=(over>.8)&(cycle<1);rows.append({'reference':NAMES[j],'query':target,'eligible_RGB_points':len(x),'passed_same_gate':int(good.sum()),'max_overlap':float(over.max())});print('DENSE_POSITIVE_CONTROL',rows[-1],flush=True);del pred;torch.mps.empty_cache()
    save(OUT/'dense_matching_positive_control.json',rows)
if __name__=='__main__':run()
