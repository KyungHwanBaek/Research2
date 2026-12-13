#!/usr/bin/env python3
"""H2: dense learned correspondences independent of LiDAR or neural depth priors."""
import argparse,json,os,sys,time
from pathlib import Path
import numpy as np
from rgb_research_common import ROOT,OLD,OUT,IMAGES,initialize,save

def pairs(holdout=False):
    initialize();folder=OUT/'holdout' if holdout else OUT;c=np.load(folder/'cameras.npz' if holdout else OLD/'cameras.npz');names=c['names'].tolist();lookup={n:j for j,n in enumerate(names)}
    rows=[]
    for i,n in enumerate(names):
        if not n.startswith('left/'):continue
        frame=int(Path(n).stem);rn='right/'+n.split('/')[-1]
        if rn in lookup:rows.append([i,lookup[rn],'stereo'])
        for delta in [1,2,4]:
            name=f'left/{frame+delta:06d}.png'
            if name in lookup:rows.append([i,lookup[name],'temporal'])
    save(folder/'dense_pairs.json',{'rule':'Each registered left RGB: same-time right plus left images +1,+2,+4 captures, independent of LiDAR. Unordered pair evaluated bidirectionally.','pairs':rows})
    return rows,names

def infer(smoke=False,holdout=False):
    initialize();os.environ['TORCH_HOME']=str(OUT/'torch_cache')
    sys.path[:0]=[str(ROOT/'third_party/roma_v2/src'),str(ROOT/'experiments/student_hall_imageonly_20261106/deps')]
    import torch
    torch.set_num_threads(3);torch.set_float32_matmul_precision('highest')
    assert torch.backends.mps.is_available(),'Run with Metal hardware access enabled'
    from romav2 import RoMaV2
    model=RoMaV2(RoMaV2.Cfg(setting='fast',compile=False));model.bidirectional=True
    folderbase=OUT/'holdout' if holdout else OUT;imagebase=folderbase/'images' if holdout else IMAGES
    todo,names=pairs(holdout)
    if smoke:todo=[[names.index('left/000026.png'),names.index('left/000028.png'),'temporal']]
    folder=folderbase/'dense_matches';folder.mkdir(exist_ok=True)
    for a,b,kind in todo:
        target=folder/f'{a:03d}_{b:03d}.npz'
        if target.exists():continue
        t=time.time();pred=model.match(imagebase/names[a],imagebase/names[b]);arrays={}
        # Full regular image grid preserves subpixel learned matches and reverse
        # flow, so triangulation can test cycles and combine observations.
        for k in ['warp_AB','warp_BA','overlap_AB','overlap_BA','precision_AB','precision_BA']:
            if k in pred and pred[k] is not None:arrays[k]=pred[k].detach().float().cpu().numpy().astype('float16')
        np.savez_compressed(target,**arrays,a=a,b=b,kind=kind,names=np.array([names[a],names[b]]))
        del pred;torch.mps.empty_cache()
        print('DENSE',a,b,kind,round(time.time()-t,2),{k:list(v.shape) for k,v in arrays.items()},flush=True)
    save(folderbase/('dense_smoke.json' if smoke else 'dense_complete.json'),{'pairs_completed':len(list(folder.glob('*.npz'))),'matcher':'Official RoMa v2 2.0.1, fast512, bidirectional','Metal':True})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['infer','smoke','pairs']);p.add_argument('--holdout',action='store_true');a=p.parse_args()
    if a.stage=='pairs':pairs(a.holdout)
    else:infer(a.stage=='smoke',a.holdout)
