"""Visual evidence from immutable completed models, not new reconstruction runs."""
from pathlib import Path
import json, hashlib, gc
import numpy as np
import open3d as o
import h5py, cv2
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/rgb_research_explained_20261125'
AS=OUT/'assets'
NEW=ROOT/'outputs/rgb_prior_completion_20261124/assets'
OLD=ROOT/'outputs/rgb_complete_research_20261124/assets'
BASE=ROOT/'experiments/rgb_prior_completion_20261124'
PREV=ROOT/'experiments/rgb_major_recovery_20261124'
RGB=ROOT/'experiments/student_hall_refinement_20261027/sfm_full/images'
FONT='/System/Library/Fonts/Supplemental/AppleGothic.ttf'

def J(p): return json.loads(p.read_text())
def save(p,j): p.write_text(json.dumps(j,ensure_ascii=False,indent=2)+'\n')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def F(n=28): return ImageFont.truetype(FONT,n)

def panels(items,path,width=720,height=360,boxes=None):
 canvas=Image.new('RGB',(len(items)*width+(len(items)-1)*20,height+45),'white');d=ImageDraw.Draw(canvas)
 for k,(label,source) in enumerate(items):
  im=Image.open(source).convert('RGB') if isinstance(source,(str,Path)) else source.copy()
  scale=min(width/im.width,height/im.height);size=tuple(round(v*scale) for v in im.size)
  im=im.resize(size,Image.Resampling.LANCZOS);x=k*(width+20)+(width-size[0])//2;y=45+(height-size[1])//2;canvas.paste(im,(x,y))
  d.text((k*(width+20)+6,4),label,font=F(27),fill='black')
  if boxes:
   for box in boxes:
    b=(x+box[0]*size[0],y+box[1]*size[1],x+box[2]*size[0],y+box[3]*size[1]);d.rectangle(b,outline='#df7b20',width=4)
 canvas.save(path)
 return path

def reference(frame=34):
 rawdir=ROOT/'data/extracted/01-26-15-41-24';folders=sorted(p for p in rawdir.iterdir() if (p/'rgb/left_distorted.png').is_file())
 with h5py.File(rawdir/'storage.hdf5','r') as h:raw=h['frame'][folders[frame].name]['lidar/points'][:].reshape(-1,3)
 dist=np.linalg.norm(raw,axis=1);v=np.isfinite(raw).all(1)&(dist>=3)&(dist<=35);raw,dist=raw[v],dist[v]
 E=np.load(rawdir/'cam2lidar.npy').copy();E[:3,3]/=1000;E[3]=[0,0,0,1];L=np.linalg.inv(E);K=np.load(rawdir/'calibration.npz')['mtx_left']
 q=raw@L[:3,:3].T+L[:3,3];uv=q[:,:2]/np.maximum(q[:,2:],1e-6)*[K[0,0],K[1,1]]+K[:2,2]
 keep=(q[:,2]>1)&(uv[:,0]>=0)&(uv[:,0]<1440)&(uv[:,1]>=0)&(uv[:,1]<1080);raw,dist,q,uv=raw[keep],dist[keep],q[keep],uv[keep]
 pix=np.floor(uv).astype(int);order=np.argsort(q[:,2]);_,ix=np.unique(pix[order,1]*1440+pix[order,0],return_index=True);ix=order[ix]
 return dict(raw=raw[ix],distance=dist[ix],uv=uv[ix],L=L,frame=frame)

def overlay(ref,error,hit,path):
 im=np.asarray(Image.open(RGB/f"left/{ref['frame']:06d}.png").convert('RGB').resize((720,540)))
 im=Image.fromarray((im*.45).astype('uint8'));d=ImageDraw.Draw(im)
 for (u,v),e,h in zip(ref['uv']/2,error,hit):
  color=(38,206,100) if e<=.10 else ((245,192,32) if e<=.5 else (238,78,64))
  b=(u-1.7,v-1.7,u+1.7,v+1.7)
  if h:d.ellipse(b,fill=color)
  else:d.ellipse(b,outline='white',width=1)
 im.save(path)

def find_record(path,method):
 return next(r for r in J(path)['models'] if r['method']==method)

def model_records():
 r={}
 for label,folder,method in [('R01','student_hall_rgb_20261124','mvs_baseline'),('H09','rgb_research_20261124','roma_denseBA_graphcut'),('V01','rgb_followup_20261124','support1')]:
  rr=find_record(ROOT/'experiments'/folder/'frozen_models.json',method)
  for k in ['mesh','camera']:rr[k]=str(ROOT/rr[k]) if not Path(rr[k]).is_absolute() else rr[k]
  r[label]=rr
 for label,method in [('W02','supported_global'),('C26','isotropic_rgb_graphcut'),('C28','wide_sgm_s2')]:r[label]=J(PREV/'frozen_cases'/f'{method}.json')
 names={cid:n for cid,n,_ in J(BASE/'case_catalog.json')}
 for cid in ['D06','D15','D21','D29','D32','D33','D34']:r[cid]=J(BASE/'frozen_cases'/f'{names[cid]}.json')
 return r

def projection(mesh,camera,path,masks):
 master=np.load(ROOT/'experiments/rgb_research_20261124/dense_bundle/cameras.npz');i=master['names'].tolist().index('left/000026.png');j=camera['names'].tolist().index('left/000026.png')
 T=master['poses'][i]@np.linalg.inv(camera['poses'][j]);mesh.transform(T);A,C=masks['axes'],masks['origin'];x,z=np.meshgrid(masks['xs'],masks['zs']);world=np.stack([x,np.full_like(x,20),z],-1)@A.T+C
 dirs=np.broadcast_to(-A[:,1],world.shape);rays=np.concatenate([world,dirs],-1).astype('float32');scene=o.t.geometry.RaycastingScene(nthreads=2);scene.add_triangles(o.t.geometry.TriangleMesh.from_legacy(mesh));hit=scene.cast_rays(o.core.Tensor(rays),nthreads=2);t=hit['t_hit'].numpy();valid=np.isfinite(t)&(t<=26)
 mesh.compute_triangle_normals();normal=np.asarray(mesh.triangle_normals)[hit['primitive_ids'].numpy()[valid]];light=.5+.4*np.abs(normal@A[:,1]);im=np.full((*valid.shape,3),[19,26,24],np.uint8);im[valid]=np.clip(light[:,None]*[205,210,207],0,255).astype('uint8');im=Image.fromarray(np.rot90(im,-1));im.save(path)
 del scene

def crop_image(path,box):
 im=Image.open(path).convert('RGB');return im.crop(tuple(round(v*s) for v,s in zip(box,[im.width,im.height]*2)))

def main():
 AS.mkdir(parents=True,exist_ok=True);(OUT/'local_evidence').mkdir(exist_ok=True)
 ref=reference();records=model_records();stats={};masks=dict(np.load(PREV/'global_void_check/RGB_masks.npz'))
 for cid,r in records.items():
  need_map=cid in ['R01','H09','V01','W02','C26','D21','D33','D34']
  need_top=cid in ['C26','C28','D06','D29','D33','D34']
  if not need_map and not need_top:continue
  stamp=OUT/'local_evidence'/f'{cid}.json'
  if stamp.exists() and (not need_top or (AS/f'{cid}_top.png').exists()):stats[cid]=J(stamp);continue
  meshpath=Path(r['mesh']);camfile=Path(r['camera']);assert sha(meshpath)==r['sha256'],cid;assert sha(camfile)==r['camera_sha256'],cid
  camera=np.load(camfile);mesh=o.io.read_triangle_mesh(str(meshpath));data={'model':cid,'mesh_sha256':r['sha256'],'camera_sha256':r['camera_sha256'],'existing_geometry_unchanged':True}
  if need_map:
   i=camera['names'].tolist().index('left/000034.png');P=camera['poses'][i]@ref['L'];dirs=ref['raw']/ref['distance'][:,None]@P[:3,:3].T;rays=np.c_[np.broadcast_to(P[:3,3],dirs.shape),dirs].astype('float32');scene=o.t.geometry.RaycastingScene(nthreads=2);scene.add_triangles(o.t.geometry.TriangleMesh.from_legacy(mesh));t=scene.cast_rays(o.core.Tensor(rays),nthreads=2)['t_hit'].numpy();h=np.isfinite(t);err=np.where(h,np.abs(t-ref['distance']),np.inf);overlay(ref,err,h,AS/f'{cid}_error34.png')
   data.update(frame=34,returns=len(h),MAE_cm=float(np.minimum(err,1).mean()*100),hit_percent=float(h.mean()*100),within10_percent=float((err<=.10).mean()*100));np.savez_compressed(OUT/'local_evidence'/f'{cid}_frame34.npz',uv=ref['uv'],error=err,hit=h);del scene
  if need_top:projection(mesh,camera,AS/f'{cid}_top.png',masks)
  save(stamp,data);stats[cid]=data;print('EVIDENCE',cid,flush=True);del mesh,camera;gc.collect()
 # Same raw input across the overview and the error panels.
 panels([('입력 RGB',RGB/'left/000034.png'),('현재 전체 오차 최저 D21',NEW/'rgbnir_graph_s1_34.jpg')],AS/'overview.png',height=390)
 panels([('동일 시점 RGB',RGB/'left/000034.png'),('동일 시점 NIR',BASE/'nir/images/left/000034.png')],AS/'input_rgb_nir.png',height=350)
 # Geometry crop plus measured error at the same unselected capture.
 geos={'R01':ROOT/'outputs/rgb_reconstruction_20261124/previews/mvs_baseline/geometry_34.jpg','H09':ROOT/'outputs/rgb_research_20261124/previews/roma_denseBA_graphcut/geometry_34.jpg','V01':ROOT/'outputs/rgb_work_report_20261124/assets/followup_support1.png','W02':OLD/'supported_global_34.jpg','C26':NEW/'C26_34.jpg','D21':NEW/'rgbnir_graph_s1_34.jpg'}
 viewbox=(.03,.40,.70,.86)
 for name,a,b in [('roma','R01','H09'),('support','H09','V01'),('camera','W02','C26'),('nir','C26','D21')]:
  # The fixed RGB stair window is used on both sides, not fitted to the score.
  p1=panels([(a+' 형상 확대',crop_image(geos[a],viewbox)),(b+' 형상 확대',crop_image(geos[b],viewbox))],AS/f'{name}_geometry.png',height=270)
  if name=='nir':
   cam=np.load(PREV/'multitrack/isotropic/cameras.npz');j=cam['names'].tolist().index('left/000034.png');f=f'{j:03d}.npz';rgbz=np.load(PREV/'isotropic_geometry/ray_depth_factory/multi'/f);nirz=np.load(BASE/'nir/ray_depth_nir/multi'/f);joint=np.load(BASE/'rgbnir/ray_depth_dense/multi'/f);assert np.allclose(rgbz['pose'],cam['poses'][j]);rd,nd,jd=rgbz['depth'],nirz['depth'],joint['depth'];added=(rd<=0)&(nd>0);mask=(rgbz['rgb']*.45).astype('uint8');mask[added]=[35,195,210]
   maps=[]
   for label,d in [('RGB depth 후보',rd),('NIR 추가 pixel',None),('결합 depth 후보',jd)]:
    if d is None:im=Image.fromarray(mask)
    else:
     col=cv2.applyColorMap(np.uint8(np.clip(d/60,0,1)*255),cv2.COLORMAP_TURBO)[:,:,::-1];col[d<=0]=[19,26,24];im=Image.fromarray(col)
    maps.append((label,im))
   p1=panels(maps,AS/'nir_added_depth.png',width=480,height=255)
   save(OUT/'nir_added_pixels.json',{'capture':34,'grid':list(rd.shape),'RGB_depth_pixels':int((rd>0).sum()),'NIR_added_candidate_pixels':int(added.sum()),'combined_depth_pixels':int((jd>0).sum()),'role':'Before downstream consistency filtering and meshing; not final verified surface coverage.','target_LiDAR_used':False})
  p2=panels([(a+' 거리 오차',AS/f'{a}_error34.png'),(b+' 거리 오차',AS/f'{b}_error34.png')],AS/f'{name}_errors.png',height=390,boxes=[viewbox] if name!='nir' else None)
  if name=='nir':
   # The top row illustrates depth insertion rather than a geometry crop.
   top=Image.open(p1);top=top.resize((1460,round(top.height*1460/top.width)),Image.Resampling.LANCZOS);top.save(p1)
  im1,im2=Image.open(p1),Image.open(p2);can=Image.new('RGB',(im1.width,im1.height+im2.height+20),'white');can.paste(im1,(0,0));can.paste(im2,(0,im1.height+20));can.save(AS/f'{name}_evidence.png')
 # User-indicated gap: current crop results, including a conservative failure.
 gap=ROOT/'outputs/rgb_gap_roi_20261124/assets'
 panels([('P00 기존',gap/'baseline_photo_gray.png'),('P03 crop 재매칭',gap/'crop_pair_photo_gray.png'),('P04 짧은 면만 추가',gap/'supported_patch_photo_gray.png')],AS/'gap_comparison.png',width=560,height=330)
 panels([('P00 관측 근거',Image.open(gap/'baseline_evidence.png').rotate(90,expand=True)),('P03 관측 근거',Image.open(gap/'crop_pair_evidence.png').rotate(90,expand=True))],AS/'gap_support.png',height=240)
 # Exact inference arrays, with one fixed 0..60m colour range on both maps.
 cam=np.load(PREV/'multitrack/isotropic/cameras.npz');j=cam['names'].tolist().index('left/000024.png');prior=BASE/'dp2_l_960_w8';diag=J(prior/'RGB_anchor_diagnostic.json');row=next(v for v in diag['per_view'] if v['view']==j)
 depth_panels=[('입력 RGB 24',Image.open(RGB/'left/000024.png'))]
 for label,mode in [('보정 전 depth','raw'),('RGB anchor 보정 후','anchor')]:
  d=np.load(prior/mode/f'{j:03d}.npz')['depth'];u=np.clip(d/60,0,1);colored=cv2.applyColorMap((u*255).astype('uint8'),cv2.COLORMAP_TURBO)[:,:,::-1];colored[~np.isfinite(d)|(d<=0)]=0;depth_panels.append((label,Image.fromarray(colored)))
 panels(depth_panels,AS/'anchor_depth.png',width=560,height=350)
 bar=np.tile(np.arange(256,dtype='uint8'),(28,1));bar=cv2.applyColorMap(bar,cv2.COLORMAP_TURBO)[:,:,::-1];scale=Image.new('RGB',(1680,90),'white');scale.paste(Image.fromarray(bar).resize((1500,28)),(90,8));dr=ImageDraw.Draw(scale)
 for value in [0,15,30,45,60]:dr.text((75+round(value/60*1500),45),f'{value}m',font=F(25),fill='black')
 scale.save(AS/'depth_legend.png');anchor_summary={'view':j,'capture':24,'coefficients':row['coefficients'],'example_internal_raw_percent':row['test_relative_raw']*100,'example_internal_corrected_percent':row['test_relative_corrected']*100,'median88_raw_percent':float(np.median([r['test_relative_raw'] for r in diag['per_view'] if r['test_relative_raw'] is not None])*100),'median88_corrected_percent':float(np.median([r['test_relative_corrected'] for r in diag['per_view'] if r['test_relative_corrected'] is not None])*100)};save(OUT/'anchor_figure_data.json',anchor_summary)
 # The same world windows, not separately centred crops, for each model.
 lab=np.rot90(masks['label20'],-1);regionrows=[]
 locator=Image.open(AS/'C26_top.png');dr=ImageDraw.Draw(locator)
 for rid in range(1,6):
  yy,xx=np.where(lab==rid);bb=(int(xx.min()),int(yy.min()),int(xx.max()),int(yy.max()));dr.rectangle(bb,outline='#df7b20',width=4);dr.text((bb[0]+3,max(0,bb[1]-42)),str(rid),font=F(40),fill='#df7b20')
 locator.save(AS/'global_regions_locator.png')
 for rid in [1,4]:
  yy,xx=np.where(lab==rid);margin=35;box=(max(0,int(xx.min())-margin),max(0,int(yy.min())-margin),min(lab.shape[1],int(xx.max())+margin),min(lab.shape[0],int(yy.max())+margin))
  row=[]
  for cid in ['D06','D33','D34']:
   row.append((cid+f' 영역 {rid}',Image.open(AS/f'{cid}_top.png').crop(box)))
  rp=panels(row,AS/f'graph_region{rid}.png',width=560,height=250);regionrows.append(Image.open(rp))
 can=Image.new('RGB',(regionrows[0].width,sum(im.height for im in regionrows)+20),'white');y=0
 for im in regionrows:can.paste(im,(0,y));y+=im.height+20
 can.save(AS/'graph_regions.png')
 yy,xx=np.where((lab>=1)&(lab<=4));box=(max(0,int(xx.min())-35),max(0,int(yy.min())-35),min(lab.shape[1],int(xx.max())+35),min(lab.shape[0],int(yy.max())+35))
 topitems=[]
 for cid in ['C26','C28','D29']:
  im=Image.open(AS/f'{cid}_top.png');dr=ImageDraw.Draw(im)
  for rid in range(1,5):
   ry,rx=np.where(lab==rid);bb=(int(rx.min()),int(ry.min()),int(rx.max()),int(ry.max()));dr.rectangle(bb,outline='#df7b20',width=3);dr.text((bb[0]+2,bb[1]+2),str(rid),font=F(25),fill='#df7b20')
  topitems.append((cid,im.crop(box)))
 panels(topitems,AS/'poisson_top.png',width=560,height=340)
 # Removed faces are shown at a common image window; counts are from the construction record.
 display_depth={}
 for cid in ['D15','D32']:
  cache=OUT/'local_evidence'/f'{cid}_display34.npz'
  if cache.exists():display_depth[cid]=np.load(cache)['depth'];continue
  rec=records[cid];assert sha(Path(rec['mesh']))==rec['sha256'];assert sha(Path(rec['camera']))==rec['camera_sha256'];cam=np.load(rec['camera']);k=cam['names'].tolist().index('left/000034.png');P,K=cam['poses'][k],cam['K'][k].copy();K[0]/=2;K[1]/=2;y,x=np.indices((540,720));dirs=np.stack([(x-K[0,2])/K[0,0],(y-K[1,2])/K[1,1],np.ones_like(x)],-1)@P[:3,:3].T;rays=np.concatenate([np.broadcast_to(P[:3,3],dirs.shape),dirs],-1).astype('float32');m=o.io.read_triangle_mesh(rec['mesh']);scene=o.t.geometry.RaycastingScene(nthreads=2);scene.add_triangles(o.t.geometry.TriangleMesh.from_legacy(m));d=scene.cast_rays(o.core.Tensor(rays),nthreads=2)['t_hit'].numpy();display_depth[cid]=d;np.savez_compressed(cache,depth=d);del m,scene;gc.collect()
 before,after=display_depth['D15'],display_depth['D32'];changed=np.isfinite(before)&(~np.isfinite(after)|(after>before+.05));im=np.array(Image.open(NEW/'dp2_h_960_w4_anchor_loose_graft_34.jpg'));im[changed]=[224,123,32]
 panels([('D15 거르기 전',NEW/'dp2_h_960_w4_anchor_loose_graft_34.jpg'),('D32 거른 후',NEW/'dp2_h_960_w4_anchor_loose_graft_free_space_34.jpg'),('제거로 달라진 위치',Image.fromarray(im))],AS/'free_space.png',width=560,height=365)
 save(OUT/'free_space_visual.json',{'capture':34,'changed_display_pixels':int(changed.sum()),'definition':'Finite front surface removed, or first intersection moves >5cm farther, same RGB display rays. Orange is geometric change, not verified accuracy.','target_LiDAR_used':False})
 gen=ROOT/'outputs/rgb_generalization_20261124/assets'
 panels([('G01 기본 OpenMVS',gen/'mvs_baseline_22_gray.png'),('G04 추가 지지 조건 완화',gen/'graphcut_s1_22_gray.png')],AS/'generalization.png',height=370,boxes=[(.2,.25,.8,.8)])
 save(OUT/'evidence_manifest.json',{'purpose':'Revisualize completed frozen models. No reconstruction method rerun or target-LiDAR fitting. Capture34 fixed before comparisons. Factory-FoV sensor points identical for all overlay panels.','fixed_capture':34,'models':stats,'anchor':anchor_summary,'figures':[str(p) for p in AS.glob('*.png')]})
 print('ALL_FIGURES_READY',flush=True)

if __name__=='__main__':main()
