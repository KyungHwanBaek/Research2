"""More temporal context and exposure robustness for metric RGB multiview depth.
Same images/cameras; original RGB colors retained. No sensor inputs.
"""
import os,sys,time,argparse,numpy as np,cv2
from rgb_surface_common import ROOT,OUT,IMAGES,C,NAMES,SOURCE,save
def infer(tone=False,depth_cues=False,strict=False):
 depth_cues=depth_cues or strict
 os.environ['PYTORCH_ENABLE_MPS_FALLBACK']='1';os.environ['HF_HUB_OFFLINE']='1';os.environ['HF_HOME']=str(ROOT/'experiments/student_hall_imageonly_20261106/hf_cache');sys.path[:0]=[str(ROOT/'experiments/student_hall_imageonly_20261106/deps'),str(ROOT/'third_party/map_anything')]
 import torch
 from PIL import Image
 from mapanything.models import MapAnything
 from mapanything.utils.image import preprocess_inputs
 assert torch.backends.mps.is_available();torch.set_num_threads(3);torch.manual_seed(20261204)
 model=MapAnything.from_pretrained(str(ROOT/'experiments/student_hall_rgb_20261124/map_research_weights'),local_files_only=True).to('mps').eval();tag='RGB_depth_strict' if strict else ('RGB_depth_conditioned' if depth_cues else ('context24_tone' if tone else 'context24'));folder=OUT/tag;folder.mkdir(parents=True,exist_ok=True);context=12 if depth_cues else 24;stride=context//2;starts=list(range(0,89-context,stride));starts=sorted(set(starts+[88-context]));clahe=cv2.createCLAHE(clipLimit=2.,tileGridSize=(8,8));rows=[];strict_cache={}
 for batch,start in enumerate(starts):
  path=folder/f'batch_{batch:03d}.npz'
  if path.exists():continue
  ids=list(range(start,start+context));raw=[];original=[]
  for j in ids:
   if depth_cues:
    measured=np.load(SOURCE/f'{j:03d}.npz');image=Image.fromarray(measured['rgb']);given=np.where(measured['measured'],measured['depth'],0).astype('float32')
    if strict:
     if j not in strict_cache:
      from rgb_surface_propagate import cloud
      world,_,_=cloud(j-j%2,5);P=measured['pose'];q=(world-P[:3,3])@P[:3,:3];K=measured['K'];uv=q[:,:2]/np.maximum(q[:,2:],1e-8)*[K[0,0],K[1,1]]+K[:2,2];h,w=given.shape;keep=(q[:,2]>1)&(q[:,2]<40)&(uv[:,0]>=1)&(uv[:,0]<w-2)&(uv[:,1]>=1)&(uv[:,1]<h-2);idx=np.rint(uv[keep]).astype(int);mask=np.zeros((h,w),bool);mask[idx[:,1],idx[:,0]]=True;strict_cache[j]=mask
     given=np.where(strict_cache[j],given,0)
    entry={'img':image,'intrinsics':measured['K'].astype('float32'),'camera_poses':C['poses'][j].astype('float32'),'is_metric_scale':True,'depth_z':given}
   else:
    image=Image.open(IMAGES/NAMES[j]).convert('RGB');entry={'img':image,'intrinsics':C['K'][j].astype('float32'),'camera_poses':C['poses'][j].astype('float32'),'is_metric_scale':True}
   original.append(entry)
   if tone:
    rgb=np.array(image);lab=cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB);lab[:,:,0]=np.uint8(.6*lab[:,:,0]+.4*clahe.apply(lab[:,:,0]));image=Image.fromarray(cv2.cvtColor(lab,cv2.COLOR_LAB2RGB))
   raw.append({**entry,'img':image})
  inputs=preprocess_inputs(raw,resize_mode='longest_side',size=518,verbose=False);originputs=preprocess_inputs(original,resize_mode='longest_side',size=518,verbose=False)
  # Depth encoder indexes this batch flag even though the public infer API
  # also documents scalar bools. Use its explicit batch-tensor form.
  if depth_cues:
   for view in inputs:view['is_metric_scale']=torch.ones(1,dtype=torch.bool)
  t=time.time()
  with torch.inference_mode():pred=model.infer(inputs,memory_efficient_inference=True,minibatch_size=1,use_amp=False,apply_mask=True,mask_edges=False,apply_confidence_mask=False)
  arrays={'depth':[],'confidence':[],'rgb':[],'K':[]}
  for p,i,oi in zip(pred,inputs,originputs):
   arrays['depth'].append(p['depth_z'][0,:,:,0].float().cpu().numpy());arrays['confidence'].append(p['conf'][0].float().cpu().numpy());arrays['K'].append(i['intrinsics'][0].cpu().numpy())
   # Inverse of official ImageNet input normalization, for original RGB only.
   tensor=oi['img'][0].float().cpu();orig=tensor.permute(1,2,0).numpy();orig=orig*np.array([.229,.224,.225])+np.array([.485,.456,.406]);arrays['rgb'].append(np.uint8(np.clip(orig,0,1)*255))
  np.savez_compressed(path,ids=ids,**arrays);rows.append({'batch':batch,'ids':ids,'seconds':time.time()-t});print('CONTEXT',tag,batch,round(time.time()-t,1),flush=True);del pred,inputs,originputs;torch.mps.empty_cache()
 save(folder/'report.json',{'method':tag,'context_views':context,'stride':stride,'unique_RGB_images':88,'RGB_depth_as_network_input':depth_cues,'minimum_RGB_support':5 if strict else 3,'depth_source':'Only depth pixels flagged measured from RGB multi-ray triangulation; all neural prior pixels zeroed' if depth_cues else None,'tone':'40% CLAHE LAB luminance, clip2,tile8; input only, original colors restored' if tone else 'original RGB','LiDAR_used':False,'PatchMatch_used':False,'rows':rows})
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--tone',action='store_true');p.add_argument('--depth',action='store_true');p.add_argument('--strict',action='store_true');a=p.parse_args();infer(a.tone,a.depth,a.strict)
