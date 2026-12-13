#!/usr/bin/env python3
"""Rebuild SfM features/matches from all 96 RGB photographs with LightGlue."""
from pathlib import Path
import json,os,sys,time
import cv2,numpy as np
root=Path(__file__).resolve().parents[1];out=root/'experiments/student_hall_rgb_20261124';folder=out/'learned_sfm';folder.mkdir(exist_ok=True)
os.environ['TORCH_HOME']=str(out/'lightglue_torch')
sys.path[:0]=[str(out/'lightglue_deps'),str(root/'experiments/student_hall_imageonly_20261106/deps'),str(root/'third_party/lightglue')]
import torch
sys.modules['pycolmap']=None
from lightglue import SuperPoint,LightGlue
assert torch.backends.mps.is_available();torch.set_num_threads(3);cv2.setNumThreads(2)
source=root/'experiments/student_hall_refinement_20261027/sfm_full/images';names=[f'{eye}/{frame:06d}.png' for frame in range(48) for eye in ['left','right']]
(folder/'features').mkdir(exist_ok=True);(folder/'pairs').mkdir(exist_ok=True)
extractor=SuperPoint(max_num_keypoints=4096).eval().to('mps');matcher=LightGlue(features='superpoint',flash=False).eval().to('mps');cache={};start=time.time()
for i,name in enumerate(names):
 target=folder/'features'/f'{i:03d}.npz'
 if not target.exists():
  image=cv2.imread(str(source/name),cv2.IMREAD_GRAYSCALE)
  with torch.inference_mode():f=extractor.extract(torch.from_numpy(image.copy())[None].float().to('mps')/255,resize=None)
  np.savez_compressed(target,**{k:v.cpu().numpy() for k,v in f.items() if isinstance(v,torch.Tensor)})
 print('FEATURES',i,name,flush=True)
def feature(i):
 if i not in cache:
  z=np.load(folder/'features'/f'{i:03d}.npz');cache[i]={k:torch.from_numpy(z[k]).to('mps') for k in z.files}
 return cache[i]
pairs=[]
for a in range(96):
 for b in range(a+1,96):
  gap=b//2-a//2
  if gap<=6 or (gap in [8,12,16] and a%2==b%2):pairs.append((a,b))
for number,(a,b) in enumerate(pairs):
 target=folder/'pairs'/f'{a:03d}_{b:03d}.npz'
 if not target.exists():
  with torch.inference_mode():matched=matcher({'image0':feature(a),'image1':feature(b)})
  matches=matched['matches'][0].cpu().numpy();scores=matched['scores'][0].cpu().numpy()
  np.savez_compressed(target,matches=matches[scores>=.15],scores=scores[scores>=.15])
 if number%20==0:print('PAIR',number,len(pairs),round(time.time()-start,1),flush=True)
 # Bound GPU keypoint storage while keeping a useful temporal neighborhood.
 if number%40==0:
  cache={k:v for k,v in cache.items() if abs(k-a)<20};torch.mps.empty_cache()
with (folder/'matches.txt').open('w') as file:
 for a,b in pairs:
  matches=np.load(folder/'pairs'/f'{a:03d}_{b:03d}.npz')['matches']
  if len(matches)<15:continue
  file.write(f'{names[a]} {names[b]}\n')
  file.writelines(f'{m[0]} {m[1]}\n' for m in matches);file.write('\n')
(folder/'feature_report.json').write_text(json.dumps({'RGB_images':96,'source':'Original 1440x1080 undistorted RGB','extractor':'SuperPoint max4096','matcher':'LightGlue','pair_policy':'all eye combinations within 6 timestamps; same eye at offsets 8,12,16','pairs':len(pairs),'seconds':time.time()-start,'LiDAR_used':False},indent=2))
print('COMPLETE',len(pairs),time.time()-start,flush=True)
