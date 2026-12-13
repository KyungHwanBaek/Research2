"""Evaluation-only all-direction raw-return audit of the frozen RGB voids."""
import json,h5py,numpy as np
from pathlib import Path
from rgb_hole_revisit_common import ROOT,OUT,BASE,CAM,C,NAMES,save,sha
def run():
    frozen=json.loads((OUT/'evaluation/frozen.json').read_text());assert sha(BASE)==frozen['baseline_sha256'] and sha(CAM)==frozen['camera_sha256']
    for row in frozen['records']:assert sha(row['patch'])==row['patch_sha256']
    root=ROOT/'data/extracted/01-26-15-41-24';frames=sorted(p for p in root.iterdir() if (p/'rgb/left_distorted.png').exists());cal=np.load(root/'calibration.npz');E=np.load(root/'cam2lidar.npy').copy();E[:3,3]/=1000;E[3]=[0,0,0,1];L=np.linalg.inv(E);a=np.load(OUT/'chart_audit.npz');axes=np.load(OUT/'RGB_chart.npz');A,O=axes['axes'],axes['origin'];xs,zs,res=a['xs'],a['zs'],float(a['res']);counts={};rr=[];dd=[];labels=[];ff=[];inFOV=[]
    with h5py.File(root/'storage.hdf5','r') as h5:
        for j,name in enumerate(NAMES):
            if not name.startswith('left/'):continue
            f=int(Path(name).stem);raw=h5['frame'][frames[f].name]['lidar/points'][:].reshape(-1,3);distance=np.linalg.norm(raw,axis=1);valid=np.isfinite(raw).all(1)&(distance>0);raw,distance=raw[valid],distance[valid];camera=raw@L[:3,:3].T+L[:3,3];P=C['poses'][j];world=camera@P[:3,:3].T+P[:3,3];local=(world-O)@A;ix=np.rint((local[:,0]-xs[0])/res).astype(int);iz=np.rint((local[:,2]-zs[0])/res).astype(int);inside=(ix>=0)&(ix<len(xs))&(iz>=0)&(iz<len(zs))&(local[:,1]>-6)&(local[:,1]<10);ix=np.clip(ix,0,len(xs)-1);iz=np.clip(iz,0,len(zs)-1);label=a['labels'][iz,ix];void=inside&a['void'][iz,ix];rg=(distance>=3)&(distance<=35);K=cal['mtx_left'];uv=camera[:,:2]/np.maximum(camera[:,2:],1e-8)*[K[0,0],K[1,1]]+K[:2,2];fov=(camera[:,2]>1)&(uv[:,0]>=0)&(uv[:,0]<1440)&(uv[:,1]>=0)&(uv[:,1]<1080)
            for rid in np.unique(label[void]):
                m=void&(label==rid);row=counts.setdefault(int(rid),{'raw_all_positive':0,'range3to35_all_directions':0,'range3to35_RGB_FoV':0});row['raw_all_positive']+=int(m.sum());row['range3to35_all_directions']+=int((m&rg).sum());row['range3to35_RGB_FoV']+=int((m&rg&fov).sum())
            take=void&rg;pose=P@L;direction=(raw[take]/distance[take,None])@pose[:3,:3].T;rr.append(np.c_[np.broadcast_to(pose[:3,3],direction.shape),direction].astype('float32'));dd.append(distance[take]);labels.append(label[take]);ff.append(np.full(int(take.sum()),f,'int16'));inFOV.append(fov[take])
    np.savez_compressed(OUT/'evaluation/void_all_direction_returns.npz',rays=np.concatenate(rr),distance=np.concatenate(dd),region=np.concatenate(labels),frame=np.concatenate(ff),RGB_FoV=np.concatenate(inFOV))
    save(OUT/'evaluation/raw_return_scope.json',{'scope':'All positive finite raw returns from all44 RGB-registered timestamps in predeclared RGB top-down void mask. No sensor-derived geometry modification. Unregistered4 timestamps have no RGB pose and are not assigned arbitrary transforms.','regions':counts,'range3to35_all_directions':int(sum(x['range3to35_all_directions'] for x in counts.values()))});print('ALL_DIRECTION_VOID_RETURN_SCOPE',len(counts),sum(x['range3to35_all_directions'] for x in counts.values()),flush=True)
if __name__=='__main__':run()
