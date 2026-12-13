"""Retrieve only RGB/calibration from extra official public sequences.

The archive's sensor and NIR members are skipped and never used as geometry.
No remote archive path is passed to extractall or executed.
"""
from pathlib import Path,PurePosixPath
import sys,json,time,urllib.request,tarfile,shutil
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'experiments/rgb_major_recovery_20261124';OUT=BASE/'extra_rgb_sources';SEQS=['01-26-15-57-57','01-26-16-12-52','01-26-16-19-13','01-26-16-24-35']
def pull():
 OUT.mkdir(exist_ok=True)
 for seq in SEQS:
  dest=OUT/seq;dest.mkdir(exist_ok=True);manifest=dest/'download.json'
  if manifest.exists():continue
  url=f'https://huggingface.co/datasets/DivisonOfficer/Pixel-aligned_RGB-NIR_stereo_dataset/resolve/main/{seq}.tar.gz';start=time.time();count=0
  with urllib.request.urlopen(url,timeout=90) as response,tarfile.open(fileobj=response,mode='r|gz',bufsize=1024*1024) as archive:
   for member in archive:
    if not member.isfile():continue
    p=PurePosixPath(member.name);parts=p.parts;target=None
    if p.name=='calibration.npz':target=dest/'calibration.npz'
    elif len(parts)>=3 and parts[-2]=='rgb' and p.name in ['left.png','right.png','left_distorted.png','right_distorted.png'] and parts[-3] not in ['.','..']:target=dest/parts[-3]/'rgb'/p.name
    if target is None:continue
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists() and target.stat().st_size==member.size:continue
    with archive.extractfile(member) as source,target.open('wb') as output:shutil.copyfileobj(source,output,1024*1024)
    count+=1
    if count%100==0:print('EXTRA_RGB',seq,count,round(time.time()-start,1),flush=True)
  manifest.write_text(json.dumps({'sequence':seq,'url':url,'saved_RGB_and_calibration_members':count,'seconds':time.time()-start,'LiDAR_or_NIR_extracted':False},indent=2));print('EXTRA_COMPLETE',seq,count,round(time.time()-start,1),flush=True)
def prepare():
 import cv2,numpy as np
 target=BASE/'cross_sequence_new/images';target.mkdir(parents=True,exist_ok=True);queries=[];seqs=[(OUT/s,8) for s in SEQS]+[(ROOT/'data/extracted/sampled_540p/09-05-17-34-36',12)]
 for raw,stride in seqs:
  cal=np.load(raw/'calibration.npz');frames=sorted(p for p in raw.iterdir() if (p/'rgb/left_distorted.png').exists() or (p/'rgb/left.png').exists());K=cal['mtx_left'];count=0
  for f in range(0,len(frames),stride):
   distorted=(frames[f]/'rgb/left_distorted.png').exists();path=frames[f]/'rgb'/('left_distorted.png' if distorted else 'left.png');name=f'{raw.name}_{f:04d}';dest=target/(name+'.png')
   if not dest.exists():
    im=cv2.imread(str(path));im=cv2.undistort(im,K,cal['dist_left']) if distorted else im;cv2.imwrite(str(dest),im)
   queries.append({'key':name,'path':str(dest),'sequence':raw.name,'frame':f,'capture_name':frames[f].name,'source':str(path),'K':K.tolist()});count+=1
  print('QUERY_SEQUENCE',raw.name,len(frames),count,flush=True)
 (OUT/'query_manifest.json').write_text(json.dumps(queries,indent=2));print('EXTRA_QUERIES',len(queries),flush=True)
if __name__=='__main__':globals()[sys.argv[1]]()
