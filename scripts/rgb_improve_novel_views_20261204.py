"""Supplementary evaluation at captures outside the current88 RGB input list.
Localize using RGB-only feature/3D matches. No LiDAR pose or ICP fitting.
Same scene, historically explored project: not an independent-scene benchmark.
"""
import argparse,numpy as np,cv2
from scipy.spatial import cKDTree
from rgb_improve_20261204 import ROOT,OUT,CAM,C,NAMES,IMAGES,save,CAL
TEST=[18,19,46,47]
def poses():
 import pycolmap
 rec=pycolmap.Reconstruction(str(CAM.parent/'sparse'));images={im.name:im for im in rec.images.values()};sfm={};sift=cv2.SIFT_create(nfeatures=10000,contrastThreshold=.012);cv2.setNumThreads(3)
 for j,name in enumerate(NAMES):
  if not name.startswith('left/'):continue
  im=images[name];points=[p for p in im.points2D if p.has_point3D() and rec.points3D[p.point3D_id].error<2 and rec.points3D[p.point3D_id].track.length()>=4]
  if not points:continue
  image=cv2.imread(str(IMAGES/name),0);kp,desc=sift.detectAndCompute(image,None);xy=np.array([k.pt for k in kp]);tree=cKDTree(xy);uv=np.array([p.xy for p in points]);distance,index=tree.query(uv);keep=distance<1.5;sfm[j]=(desc[index[keep]],np.array([rec.points3D[p.point3D_id].xyz for p in points])[keep],np.array([p.point3D_id for p in points])[keep]);print('LOCALIZATION_REF',j,int(keep.sum()),flush=True)
 rawfolder=ROOT/'data/extracted/01-26-15-41-24';frames=sorted(p for p in rawfolder.iterdir() if (p/'rgb/left_distorted.png').exists());rows=[];Ps=[];fs=[];ks=[]
 for f in TEST:
  im=cv2.imread(str(frames[f]/'rgb/left_distorted.png'),0);im=cv2.undistort(im,CAL['mtx_left'],CAL['dist_left']);kp,desc=sift.detectAndCompute(im,None);neighbors=sorted(sfm,key=lambda j:abs(int(ROOT.__class__(NAMES[j]).stem)-f))[:12];des=np.concatenate([sfm[j][0] for j in neighbors]);xyz=np.concatenate([sfm[j][1] for j in neighbors]);pid=np.concatenate([sfm[j][2] for j in neighbors]);pairs=cv2.BFMatcher().knnMatch(desc,des,k=8);good=[]
  for matches in pairs:
   first=matches[0];second=next((b for b in matches[1:] if pid[b.trainIdx]!=pid[first.trainIdx]),None)
   if second is not None and first.distance<.75*second.distance:good.append(first)
  if len(good)<8:rows.append({'frame':f,'matches':len(good),'status':'insufficient_RGB_matches'});continue
  uv=np.float32([kp[a.queryIdx].pt for a in good]);points=np.array([xyz[a.trainIdx] for a in good]);K=C['K'][0].copy();ok,rvec,tvec,inside=cv2.solvePnPRansac(points,uv,K,None,iterationsCount=2000,reprojectionError=2.5,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
  if not ok or inside is None or len(inside)<20:rows.append({'frame':f,'matches':len(good),'status':'insufficient_RGB_PnP_inliers','inliers':0 if inside is None else len(inside)});continue
  inside=inside.ravel();rvec,tvec=cv2.solvePnPRefineLM(points[inside],uv[inside],K,None,rvec,tvec);pred=cv2.projectPoints(points[inside],rvec,tvec,K,None)[0][:,0];error=np.linalg.norm(pred-uv[inside],axis=1);R=cv2.Rodrigues(rvec)[0];E=np.eye(4);E[:3,:3]=R;E[:3,3]=tvec.ravel();P=np.linalg.inv(E);Ps.append(P);fs.append(f);ks.append(K);rows.append({'frame':f,'matches':len(good),'inliers':len(inside),'median_reprojection_px':float(np.median(error)),'RGB_only':True});print('PNP',rows[-1],flush=True)
 folder=OUT/'novel_views';folder.mkdir(exist_ok=True);np.savez(folder/'cameras.npz',frame=fs,poses=Ps,K=ks);save(folder/'localization.json',{'method':'OpenCV SIFT to RGB SfM point observations; ratio compares different3D point IDs to avoid duplicate-observation rejection. RANSAC PnP then LM. Target capture not part of current88 reconstruction images.','limits':'Same scene; test images used to estimate their viewing poses, not to change the reconstructed meshes. Project already explored historically.','views':rows});print('NOVEL_POSES',fs,flush=True)
def evaluate(cases):
 import h5py,open3d as o
 from rgb_improve_eval_20261204 import sha,metrics
 folder=OUT/'novel_views';camera=np.load(folder/'cameras.npz');records=[]
 for c in cases:
  path=OUT/'models'/c/'surface.ply';records.append({'case':c,'mesh':str(path),'sha256':sha(path)})
 p=ROOT/'experiments/rgb_major_recovery_20261124/models/isotropic_rgb_graphcut/surface.ply';records.append({'case':'previous_RGB_mesh','mesh':str(p),'sha256':sha(p)});save(folder/'frozen.json',{'camera_sha256':sha(folder/'cameras.npz'),'models':records,'LiDAR_pose_or_geometry_fitting':False});rawfolder=ROOT/'data/extracted/01-26-15-41-24';frames=sorted(p for p in rawfolder.iterdir() if (p/'rgb/left_distorted.png').exists());E=np.load(rawfolder/'cam2lidar.npy').copy();E[:3,3]/=1000;E[3]=[0,0,0,1];L=np.linalg.inv(E);refs=[]
 with h5py.File(rawfolder/'storage.hdf5','r') as h:
  for f,P in zip(camera['frame'],camera['poses']):
   raw=h['frame'][frames[int(f)].name]['lidar/points'][:].reshape(-1,3);r=np.linalg.norm(raw,axis=1);q=raw@L[:3,:3].T+L[:3,3];K=CAL['mtx_left'];uv=q[:,:2]/np.maximum(q[:,2:],1e-9)*[K[0,0],K[1,1]]+K[:2,2];keep=np.isfinite(raw).all(1)&(r>=3)&(r<=35)&(q[:,2]>1)&(uv[:,0]>=0)&(uv[:,0]<1440)&(uv[:,1]>=0)&(uv[:,1]<1080);raw,r,q,uv=raw[keep],r[keep],q[keep],uv[keep];ix=np.floor(uv).astype(int);order=np.argsort(q[:,2]);_,ii=np.unique(ix[order,1]*1440+ix[order,0],return_index=True);ii=order[ii];raw,r=raw[ii],r[ii];LP=P@L;d=raw/r[:,None]@LP[:3,:3].T;rays=np.c_[np.broadcast_to(LP[:3,3],d.shape),d].astype('float32');refs.append({'frame':int(f),'rays':rays,'distance':r})
 results={}
 for row in records:
  scene=o.t.geometry.RaycastingScene(nthreads=3);scene.add_triangles(o.t.geometry.TriangleMesh.from_legacy(o.io.read_triangle_mesh(row['mesh'])));es=[];per=[]
  for r in refs:
   d=scene.cast_rays(o.core.Tensor(r['rays']),nthreads=3)['t_hit'].numpy();err=np.abs(d-r['distance']);es.append(err);per.append({'frame':r['frame'],**metrics(err)})
  result={'all':metrics(np.concatenate(es)),'per_frame':per};results[row['case']]=result;save(folder/'evaluation.json',results);print('NOVEL',row['case'],result['all'],flush=True);del scene
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['poses','evaluate']);p.add_argument('--cases',nargs='+');a=p.parse_args();poses() if a.stage=='poses' else evaluate(a.cases)
