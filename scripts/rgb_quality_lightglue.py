#!/usr/bin/env python3
"""Learned RGB correspondence recovery; 2D-3D PnP checks use no sensor depths."""
from pathlib import Path
import json,os,sys,time
import cv2,numpy as np
from scipy.spatial import cKDTree

root=Path(__file__).resolve().parents[1];out=root/'experiments/student_hall_rgb_20261124'
os.environ['TORCH_HOME']=str(out/'lightglue_torch')
sys.path[:0]=[str(out/'lightglue_deps'),str(root/'experiments/student_hall_imageonly_20261106/deps'),str(root/'third_party/lightglue')]
import torch
# LightGlue's package initializer imports its unused SIFT backend, which would
# load a second OpenMP runtime via pycolmap. All SfM tracks were exported by a
# separate process; disable this optional backend rather than allow duplicate OMP.
sys.modules['pycolmap']=None
from lightglue import LightGlue,SuperPoint
assert torch.backends.mps.is_available()
torch.set_num_threads(3);cv2.setNumThreads(2)
source=root/'experiments/student_hall_refinement_20261027/sfm_full'
ref=np.load(out/'cameras.npz');scale=float(ref['scale']);cal=np.load(root/'data/extracted/01-26-15-41-24/calibration.npz')
tracks=np.load(out/'rgb_track_transfer.npz')
byname={name:(tracks['uv'][tracks['offsets'][j]:tracks['offsets'][j+1]],tracks['xyz'][tracks['offsets'][j]:tracks['offsets'][j+1]],tracks['ids'][tracks['offsets'][j]:tracks['offsets'][j+1]]) for j,name in enumerate(tracks['names'].tolist())}
extractor=SuperPoint(max_num_keypoints=4096).eval().to('mps')
matcher=LightGlue(features='superpoint',flash=False,depth_confidence=-1,width_confidence=-1).eval().to('mps')
cache={}
def features(name):
 if name not in cache:
  gray=cv2.imread(str(source/'images'/name),cv2.IMREAD_GRAYSCALE)
  tensor=torch.from_numpy(gray.copy())[None].float().to('mps')/255
  with torch.inference_mode():feature=extractor.extract(tensor,resize=None)
  cache[name]={k:v.cpu() if isinstance(v,torch.Tensor) else v for k,v in feature.items()}
 return {k:v.to('mps') if isinstance(v,torch.Tensor) else v for k,v in cache[name].items()}

rows=[];recovered=[];start=time.time()
for frame in [18,19,46,47]:
 neighbors=[i for i in range(max(0,frame-6),min(48,frame+7)) if f'left/{i:06d}.png' in byname]
 for side in ['left','right']:
  name=f'{side}/{frame:06d}.png';f0=features(name);uv0=f0['keypoints'][0].cpu().numpy();correspondences={};pair_rows=[]
  for neighbor in neighbors:
   known=f'{side}/{neighbor:06d}.png'
   if known not in byname:continue
   f1=features(known)
   with torch.inference_mode():matched=matcher({'image0':f0,'image1':f1})
   pairs=matched['matches'][0].cpu().numpy();score=matched['scores'][0].cpu().numpy()
   keypoints=f1['keypoints'][0].cpu().numpy()
   xy,xyz,ids=byname[known];distance,index=cKDTree(xy).query(keypoints[pairs[:,1]])
   good=distance<3
   for pair,confidence,idx in zip(pairs[good],score[good],index[good]):
    old=correspondences.get(int(pair[0]))
    if old is None or confidence>old[0]:correspondences[int(pair[0])]=(float(confidence),xyz[idx],int(ids[idx]))
   pair_rows.append({'known':known,'matches':len(pairs),'linked_RGB_tracks':int(good.sum())})
   print('MATCH',name,known,len(pairs),int(good.sum()),flush=True)
  used=set();selected=[]
  for key,row in sorted(correspondences.items(),key=lambda item:-item[1][0]):
   if row[2] not in used:selected.append((key,row));used.add(row[2])
  uv=np.array([uv0[key] for key,row in selected]);xyz=np.array([row[1] for key,row in selected]);K=cal['mtx_'+side]
  row={'name':name,'RGB_correspondences':len(selected),'pairs':pair_rows,'accepted':False}
  if len(xyz)>=30:
   ok,r,t,ins=cv2.solvePnPRansac(xyz,uv,K,None,iterationsCount=20000,reprojectionError=3.,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
   if ok and ins is not None:
    ii=ins.ravel();r,t=cv2.solvePnPRefineLM(xyz[ii],uv[ii],K,None,r,t)
    err=np.linalg.norm(cv2.projectPoints(xyz[ii],r,t,K,None)[0][:,0]-uv[ii],axis=1)
    E=np.eye(4);E[:3,:3]=cv2.Rodrigues(r)[0];E[:3,3]=t.ravel();P=np.linalg.inv(E)
    near=min(np.linalg.norm(P[:3,3]-p[:3,3]) for p in ref['poses'])
    accept=len(ii)>=30 and len(ii)/len(xyz)>=.15 and np.median(err)<1.5 and near<15
    row.update(inliers=len(ii),inlier_ratio=len(ii)/len(xyz),median_reprojection_px=float(np.median(err)),nearest_existing_camera_m=float(near),accepted=bool(accept))
    if accept:recovered.append((name,P,K))
  rows.append(row);print('REGISTRATION',json.dumps({k:v for k,v in row.items() if k!='pairs'}),flush=True)
  del f0;torch.mps.empty_cache()
report={'method':'SuperPoint + LightGlue → existing RGB SfM track transfer within 3px → 2D-3D PnP RANSAC','RGB_images_recovered':len(recovered),'seconds':time.time()-start,'rows':rows,'LiDAR_used':False}
(out/'sfm_extended/lightglue_recovery.json').write_text(json.dumps(report,indent=2))
if recovered:
 names=ref['names'].tolist()+[x[0] for x in recovered];poses=np.concatenate((ref['poses'],np.array([x[1] for x in recovered])));K=np.concatenate((ref['K'],np.array([x[2] for x in recovered])))
 order=sorted(range(len(names)),key=lambda j:(int(Path(names[j]).stem),names[j]))
 np.savez(out/'cameras_extended.npz',names=np.array(names)[order],poses=poses[order],K=K[order],scale=scale)
