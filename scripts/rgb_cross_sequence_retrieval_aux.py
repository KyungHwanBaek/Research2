"""RGB-only global retrieval and dense2D-3D checking for extra viewpoints."""
from pathlib import Path
import sys,os,json,time
import cv2,numpy as np
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'experiments/rgb_major_recovery_20261124';OUT=BASE/'cross_sequence_aux';PREV=ROOT/'experiments/rgb_research_20261124';IMAGES=ROOT/'experiments/student_hall_refinement_20261027/sfm_full/images'
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2))
def run():
 OUT.mkdir(exist_ok=True);(OUT/'images').mkdir(exist_ok=True);os.environ['TORCH_HOME']=str(PREV/'torch_cache');sys.path[:0]=[str(ROOT/'third_party/roma_v2/src'),str(ROOT/'experiments/student_hall_imageonly_20261106/deps')]
 import torch
 from romav2 import RoMaV2
 torch.set_num_threads(2);m=RoMaV2(RoMaV2.Cfg(setting='fast',compile=False));m.bidirectional=True;c=np.load(PREV/'dense_bundle/cameras.npz');names=c['names'].tolist();refs=[(j,str(IMAGES/n)) for j,n in enumerate(names) if n.startswith('left/')];queries=[]
 for seq in ['01-26-15-34-37','01-26-15-36-18']:
  raw=ROOT/'data/extracted'/seq;cal=np.load(raw/'calibration.npz');fs=sorted(p for p in raw.iterdir() if (p/'rgb/left_distorted.png').exists());stride=2 if len(fs)<150 else 3
  for f in range(0,len(fs),stride):
   dest=OUT/'images'/f'{seq}_{f:04d}.png'
   if not dest.exists():
    im=cv2.imread(str(fs[f]/'rgb/left_distorted.png'));cv2.imwrite(str(dest),cv2.undistort(im,cal['mtx_left'],cal['dist_left']))
   queries.append({'key':f'{seq}_{f:04d}','path':str(dest),'sequence':seq,'frame':f,'K':cal['mtx_left'].tolist()})
 for f in [18,19,47]:queries.append({'key':f'main_{f}','path':str(IMAGES/f'left/{f:06d}.png'),'sequence':'main','frame':f,'K':c['K'][0].tolist()})
 cache=OUT/'embeddings.npz'
 if cache.exists():z=np.load(cache);re,qe=z['ref'],z['query']
 else:
  def descriptor(path):
   im=cv2.cvtColor(cv2.resize(cv2.imread(path),(224,224)),cv2.COLOR_BGR2RGB);x=torch.from_numpy(im).permute(2,0,1)[None].float().to('mps')/255
   with torch.inference_mode():v=m.f(x)[-1].mean((1,2));v=v/torch.linalg.norm(v,dim=-1,keepdim=True)
   return v[0].float().cpu().numpy()
  re=np.array([descriptor(p) for _,p in refs]);qe=[]
  for q in queries:qe.append(descriptor(q['path']));print('RETRIEVE',q['key'],flush=True)
  qe=np.array(qe);np.savez_compressed(cache,ref=re,query=qe)
 sim=qe@re.T;ranking=[]
 for i,q in enumerate(queries):
  top=np.argsort(sim[i])[::-1][:3];ranking.append({**q,'score':float(sim[i,top[0]]),'references':[{'index':refs[j][0],'name':names[refs[j][0]],'score':float(sim[i,j])} for j in top]})
 # Candidate selection is RGB-only, with temporal diversity; semantic similarity
 # itself is never accepted as proof that scenes coincide.
 selected=[]
 for row in sorted(ranking,key=lambda x:x['score'],reverse=True):
  if row['sequence']=='main' or not any(x['sequence']==row['sequence'] and abs(x['frame']-row['frame'])<8 for x in selected):selected.append(row)
  if len(selected)>=20:break
 for row in ranking:
  if row['sequence']=='main' and row not in selected:selected.append(row)
 save(OUT/'retrieval.json',{'queries':len(queries),'reference_left_views':len(refs),'all_ranking':ranking,'selected':selected,'policy':'DINOv3 global pooled RoMa features for retrieval; explicit dense matches and pose checks required before any scene merging. No LiDAR.'})
 for row in selected:
  for ref in row['references']:
   j=ref['index'];target=OUT/f'{row["key"]}_ref{j:03d}.npz'
   if target.exists():continue
   pred=m.match(IMAGES/names[j],row['path']);warp=pred['warp_AB'][0].detach().float().cpu().numpy();over=pred['overlap_AB'][0,:,:,0].detach().float().cpu().numpy();back=pred['warp_BA'][0].detach().float().cpu().numpy();z=np.load(PREV/'ray_depth_dense/multi'/f'{j:03d}.npz');dep,K,P=z['depth'],z['K'],z['pose'];yy,xx=np.indices(dep.shape);ok=(dep>1)&(xx%4==0)&(yy%4==0);y,x=np.where(ok);d=dep[y,x];world=np.c_[(x-K[0,2])/K[0,0]*d,(y-K[1,2])/K[1,1]*d,d]@P[:3,:3].T+P[:3,3];uv=np.c_[(x+.5)*1440/384-.5,(y+.5)*1080/384-.5];grid=(uv+.5)/[1440,1080]*512-.5
   def sample(ar,xy):return cv2.remap(ar,xy[:,0].astype('float32').reshape(-1,1),xy[:,1].astype('float32').reshape(-1,1),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=9).reshape(len(xy),-1)
   flow=sample(warp,grid);conf=sample(over,grid).ravel();rev=sample(back,(flow+1)*256-.5);cycle=np.linalg.norm((rev+1)*256-(grid+.5),axis=1);good=(conf>.8)&(cycle<1);q=(flow+1)*[720,540]-.5;np.savez_compressed(target,world=world[good],uv=q[good],reference_uv=uv[good],reference_name=names[j],query_key=row['key'],query_path=row['path'],K=row['K']);print('VERIFY_PAIR',row['key'],ref['name'],int(good.sum()),flush=True);del pred;torch.mps.empty_cache()
 save(OUT/'matching_complete.json',{'pairs':len(list(OUT.glob('*_ref*.npz'))),'LiDAR_used':False})
if __name__=='__main__':run()
