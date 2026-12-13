#!/usr/bin/env python3
"""Refine a fixed stereo rig from RGB matches, preserving its physical baseline."""
from pathlib import Path
import json
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

root=Path(__file__).resolve().parents[1];out=root/'experiments/student_hall_rgb_20261124'
raw=root/'data/extracted/01-26-15-41-24';frames=sorted(p for p in raw.iterdir() if (p/'rgb/left_distorted.png').exists())
c=np.load(raw/'calibration.npz');R0=c['R'];T0=c['T'].reshape(3)
if np.linalg.norm(T0)>1:T0=T0/1000
baseline=np.linalg.norm(T0);sift=cv2.SIFT_create(nfeatures=6000,contrastThreshold=.015)
train=[0,6,10,16,22,28,34,40,44];check=[3,9,15,21,27,33,39,45]
cv2.setNumThreads(3)
def matches(i):
 features=[sift.detectAndCompute(cv2.imread(str(frames[i]/'rgb'/f'{s}_distorted.png'),0),None) for s in ['left','right']]
 nearest=cv2.BFMatcher().knnMatch(features[0][1],features[1][1],k=2)
 pairs=[a for a,b in nearest if a.distance<.7*b.distance]
 a=np.float32([features[0][0][m.queryIdx].pt for m in pairs]);b=np.float32([features[1][0][m.trainIdx].pt for m in pairs])
 a=cv2.undistortPoints(a[:,None],c['mtx_left'],c['dist_left'])[:,0]
 b=cv2.undistortPoints(b[:,None],c['mtx_right'],c['dist_right'])[:,0]
 _,mask=cv2.findFundamentalMat(a*1800,b*1800,cv2.USAC_MAGSAC,1.,.999,10000)
 return a[mask.ravel()>0],b[mask.ravel()>0]
all_matches={i:matches(i) for i in train+check}
a=np.concatenate([all_matches[i][0] for i in train]);b=np.concatenate([all_matches[i][1] for i in train]);ah=np.column_stack((a,np.ones(len(a))));bh=np.column_stack((b,np.ones(len(b))))
def unpack(x):
 R=Rotation.from_rotvec(x[:3]).as_matrix()@R0
 T=T0+np.array([0,x[3],x[4]]);T=T/np.linalg.norm(T)*baseline
 return R,T

def residual(x):
 R,T=unpack(x);skew=np.array([[0,-T[2],T[1]],[T[2],0,-T[0]],[-T[1],T[0],0]])
 E=skew@R;ea=ah@E.T;eb=bh@E
 error=np.sum(bh*ea,axis=1)/np.sqrt(ea[:,0]**2+ea[:,1]**2+eb[:,0]**2+eb[:,1]**2)*1800
 # Weak prior favours the factory rig when the image-only essential fit is ambiguous.
 return np.r_[error,x[:3]/.002,x[3:]/.001]
fit=least_squares(residual,np.zeros(5),bounds=([-0.005]*3+[-.002]*2,[.005]*3+[.002]*2),loss='soft_l1',f_scale=.5,max_nfev=200)
R,T=unpack(fit.x)
def vertical(a,b,R,T):
 r1,r2,p1,p2,*_=cv2.stereoRectify(c['mtx_left'],c['dist_left'],c['mtx_right'],c['dist_right'],(1440,1080),R,T.reshape(3,1),newImageSize=(960,720),alpha=0,flags=cv2.CALIB_ZERO_DISPARITY)
 aa=cv2.perspectiveTransform(a[:,None],p1[:3,:3]@r1)[:,0];bb=cv2.perspectiveTransform(b[:,None],p2[:3,:3]@r2)[:,0]
 return np.abs(aa[:,1]-bb[:,1])
rows=[]
for i in check:
 aa,bb=all_matches[i];before=vertical(aa,bb,R0,T0);after=vertical(aa,bb,R,T)
 rows.append({'frame':i,'matches':len(aa),'original_vertical_median_px':float(np.median(before)),'refined_vertical_median_px':float(np.median(after))})
np.savez(out/'rgb_stereo_calibration.npz',R=R,T=T)
report={'method':'RGB-only Sampson epipolar fit with factory-rig prior','training_frames':train,'validation_frames':check,'physical_baseline_m':float(baseline),'correction':fit.x.tolist(),'validation':rows}
(out/'rgb_stereo_calibration.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
