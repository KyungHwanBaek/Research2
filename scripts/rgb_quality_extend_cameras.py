#!/usr/bin/env python3
"""Try RGB-only 2D-3D PnP recovery of the eight unregistered photographs."""
from pathlib import Path
import json
import cv2,numpy as np,pycolmap

root=Path(__file__).resolve().parents[1];out=root/'experiments/student_hall_rgb_20261124'
source=root/'experiments/student_hall_refinement_20261027/sfm_full'
rec=pycolmap.Reconstruction(source/'sparse');ref=np.load(out/'cameras.npz');scale=float(ref['scale'])
cal=np.load(root/'data/extracted/01-26-15-41-24/calibration.npz')
cv2.setNumThreads(3);sift=cv2.SIFT_create(nfeatures=18000,contrastThreshold=.008)
clahe=cv2.createCLAHE(clipLimit=1.5,tileGridSize=(8,8))
def image(name):return clahe.apply(cv2.imread(str(source/'images'/name),cv2.IMREAD_GRAYSCALE))
cache={};byname={im.name:im for im in rec.images.values()}
def descriptors(name):
 if name in cache:return cache[name]
 im=byname[name];pts=[p for p in im.points2D if p.has_point3D() and rec.points3D[p.point3D_id].error<2 and rec.points3D[p.point3D_id].track.length()>=3]
 # compute() preserves the supplied keypoint class_id, which links descriptors to 3D tracks.
 kp=[cv2.KeyPoint(float(p.xy[0]),float(p.xy[1]),6.,class_id=i) for i,p in enumerate(pts)]
 keys,desc=sift.compute(image(name),kp)
 xyz=np.array([rec.points3D[pts[k.class_id].point3D_id].xyz*scale for k in keys])
 ids=np.array([pts[k.class_id].point3D_id for k in keys]);cache[name]=(desc,xyz,ids)
 return cache[name]

rows=[];recovered=[]
for frame in [18,19,46,47]:
 neighbors=[i for i in range(max(0,frame-5),min(48,frame+6)) if f'left/{i:06d}.png' in byname]
 for side in ['left','right']:
  name=f'{side}/{frame:06d}.png';keys,desc=sift.detectAndCompute(image(name),None);matches={}
  for neighbor in neighbors:
   refname=f'{side}/{neighbor:06d}.png'
   if refname not in byname:continue
   rd,xyz,ids=descriptors(refname)
   if rd is None or len(rd)<2:continue
   matcher=cv2.FlannBasedMatcher(dict(algorithm=1,trees=4),dict(checks=96))
   for pair in matcher.knnMatch(desc,rd,k=2):
    if len(pair)!=2:continue
    a,b=pair
    if a.distance<.72*b.distance:
     old=matches.get(a.queryIdx)
     if old is None or a.distance<old[0]:matches[a.queryIdx]=(a.distance,xyz[a.trainIdx],int(ids[a.trainIdx]))
  used=set();selected=[]
  for query,row in sorted(matches.items(),key=lambda item:item[1][0]):
   if row[2] in used:continue
   used.add(row[2]);selected.append((query,row))
  uv=np.array([keys[q].pt for q,r in selected],dtype='float64');xyz=np.array([r[1] for q,r in selected])
  K=cal['mtx_'+side];row={'name':name,'RGB_correspondences':len(selected),'neighbors':neighbors,'accepted':False}
  if len(xyz)>=30:
   ok,r,t,ins=cv2.solvePnPRansac(xyz,uv,K,None,iterationsCount=10000,reprojectionError=3.,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
   if ok and ins is not None:
    ii=ins.ravel();r,t=cv2.solvePnPRefineLM(xyz[ii],uv[ii],K,None,r,t)
    err=np.linalg.norm(cv2.projectPoints(xyz[ii],r,t,K,None)[0][:,0]-uv[ii],axis=1)
    E=np.eye(4);E[:3,:3]=cv2.Rodrigues(r)[0];E[:3,3]=t.ravel();P=np.linalg.inv(E)
    near=min(np.linalg.norm(P[:3,3]-p[:3,3]) for p in ref['poses'])
    accept=len(ii)>=30 and len(ii)/len(xyz)>=.15 and np.median(err)<1.5 and near<15
    row.update(inliers=len(ii),inlier_ratio=len(ii)/len(xyz),median_reprojection_px=float(np.median(err)),nearest_existing_camera_m=float(near),accepted=bool(accept))
    if accept:recovered.append((name,P,K))
  rows.append(row);print(json.dumps(row),flush=True)
report={'method':'CLAHE SIFT at RGB SfM track locations → FLANN 2D-3D matches → PnP RANSAC → RGB reprojection checks','recovered_RGB_images':len(recovered),'rows':rows,'LiDAR_used':False}
(out/'sfm_extended/recovery.json').write_text(json.dumps(report,indent=2))
if recovered:
 names=ref['names'].tolist()+[x[0] for x in recovered]
 poses=np.concatenate((ref['poses'],np.array([x[1] for x in recovered])))
 K=np.concatenate((ref['K'],np.array([x[2] for x in recovered])))
 order=sorted(range(len(names)),key=lambda j:(int(Path(names[j]).stem),names[j]))
 np.savez(out/'cameras_extended.npz',names=np.array(names)[order],poses=poses[order],K=K[order],scale=scale)
