"""Actual-mesh views and scientific plots for the complete research report."""
from pathlib import Path
import os,json,gc,sys,shutil
import numpy as np,open3d as o
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'experiments/rgb_major_recovery_20261124';OUT=ROOT/'outputs/rgb_complete_research_20261124';AS=OUT/'assets';os.environ.setdefault('MPLCONFIGDIR',str(BASE/'mpl_cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from rgb_quality_deliver import render
plt.rcParams.update({'font.size':14,'axes.titlesize':15,'figure.facecolor':'white','axes.spines.top':False,'axes.spines.right':False})
FONT='/System/Library/Fonts/Supplemental/Arial.ttf'
def J(p):return json.loads(Path(p).read_text())
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2))
def records():
 catalog=J(BASE/'case_catalog.json');ids={name:cid for cid,name,_ in catalog};titles={name:title for _,name,title in catalog};ids.update(baseline='Base',supported_global='W02');titles.update(baseline='Previous RGB baseline',supported_global='Previous W02');data={p.stem:J(p) for p in (BASE/'evaluation').glob('*.json') if 'all_views' in J(p)}
 return catalog,ids,titles,data
def aligned_mesh(case):
 rec=J(BASE/'frozen_cases'/f'{case}.json');c=np.load(rec['camera']);master=np.load(ROOT/'experiments/rgb_research_20261124/dense_bundle/cameras.npz');i=c['names'].tolist().index('left/000026.png');j=master['names'].tolist().index('left/000026.png');T=master['poses'][j]@np.linalg.inv(c['poses'][i]);mesh=o.io.read_triangle_mesh(rec['mesh']);mesh.transform(T);mesh.compute_triangle_normals();return mesh,T
def bests():
 _,ids,titles,data=records();eligible={n:r for n,r in data.items() if n in ids};best=min(eligible,key=lambda n:eligible[n]['all_views']['clipped_MAE_m']);return best,ids,titles,data
def photo_search_sheet():
 root=BASE/'cross_sequence_new';r=J(root/'retrieval.json');queries=r['all_ranking'];seqs=['01-26-15-57-57','01-26-16-12-52','01-26-16-19-13','01-26-16-24-35','09-05-17-34-36'];selected=[max([x for x in queries if x['sequence']==s],key=lambda x:x['score']) for s in seqs];images=[('Target hall RGB34',ROOT/'experiments/student_hall_refinement_20261027/sfm_full/images/left/000034.png')]+[(q['sequence']+' '+str(q['frame']),Path(q['path'])) for q in selected];can=Image.new('RGB',(1440,800),'white');dr=ImageDraw.Draw(can);ft=ImageFont.truetype(FONT,23)
 for k,(label,p) in enumerate(images):
  x=k%3*480;y=k//3*400;can.paste(Image.open(p).convert('RGB').resize((480,360)),(x,y+40));dr.text((x+6,y+6),label,font=ft,fill='black')
 can.save(AS/'extra_all_sequences.jpg',quality=95)
 matches=[]
 for p in root.glob('*_ref*.npz'):
  z=np.load(p)
  if len(z['uv']):matches.append({'file':p.name,'matches':len(z['uv'])})
 save(BASE/'extra_search_summary.json',{'new_queries':295,'all_queries_including_main':r['queries'],'sampled_sequences':seqs,'selected_queries':len(r['selected']),'dense_pair_checks':len(list(root.glob('*_ref*.npz'))),'positive_pairs':matches,'new_sequence_positive_pairs':sum(not m['file'].startswith('main_') for m in matches),'new_verified_poses':0,'statement':'No added-source photo passed even the required dense correspondence gate. Main47 was already tested and rejected by PnP; do not count it as a new source.'})
def performance():
 best,ids,titles,data=bests();old=data['supported_global'];new=data[best];save(OUT/'current_best.json',{'best_all_views':best,'CID':ids[best],'previous_best':'supported_global','all_MAE_before_cm':old['all_views']['clipped_MAE_m']*100,'all_MAE_after_cm':new['all_views']['clipped_MAE_m']*100,'relative_reduction_percent':(1-new['all_views']['clipped_MAE_m']/old['all_views']['clipped_MAE_m'])*100,'gap_before_cm':old['gap_omni']['clipped_MAE_m']*100,'gap_after_cm':new['gap_omni']['clipped_MAE_m']*100})
 a=np.load(BASE/'evaluation/supported_global_all_errors.npz');b=np.load(BASE/'evaluation'/f'{best}_all_errors.npz');frames=np.unique(a['frame']);sums=[];deltas=[];count=[]
 for f in frames:
  x=a['error'][a['frame']==f];y=b['error'][b['frame']==f];assert len(x)==len(y);sums.append([np.minimum(x,1).sum(),np.minimum(y,1).sum()]);count.append(len(x));deltas.append((np.minimum(x,1).mean()-np.minimum(y,1).mean())*100)
 sums=np.array(sums);count=np.array(count);groups=[np.arange(i,min(i+4,len(frames))) for i in range(0,len(frames),4)];rng=np.random.default_rng(20261124);boot=[]
 for _ in range(5000):
  rows=np.concatenate([groups[j] for j in rng.integers(0,len(groups),len(groups))]);boot.append((sums[rows,0].sum()-sums[rows,1].sum())/count[rows].sum()*100)
 save(BASE/'per_frame_comparison.json',{'best':best,'frames_improved':int((np.array(deltas)>0).sum()),'frames_total':len(frames),'weighted_delta_cm':(sums[:,0].sum()-sums[:,1].sum())/count.sum()*100,'block_bootstrap95_cm':np.percentile(boot,[2.5,97.5]).tolist(),'limits':'4registered-capture blocks resampled within the already-exposed development scene; selection bias and independent-scene generalization not measured.','per_frame':[{'frame':int(f),'MAE_reduction_cm':float(d)} for f,d in zip(frames,deltas)]})
 fig,ax=plt.subplots(figsize=(9.2,3.6));ax.bar(np.arange(len(frames)),deltas,color=['#2f7663' if d>=0 else '#b26250' for d in deltas]);ax.axhline(0,color='black',lw=.8);ax.set_xticks(np.arange(0,len(frames),4),frames[::4]);ax.set_xlabel('RGB capture index');ax.set_ylabel('MAE reduction (cm)');ax.set_title(f'{ids[best]} versus previous W02 on the same raw returns');fig.tight_layout();fig.savefig(AS/'per_frame_improvement.png',dpi=200);plt.close(fig)
 points=[(name,r) for name,r in data.items() if name in ids];fig,ax=plt.subplots(figsize=(9.2,4.3));colors=[]
 for name,r in points:
  color='#d17d35' if name.startswith('vggt') else ('#31789b' if ('native' in name or '960' in name or 'recovered' in name) else '#477c61');x=r['gap_omni']['hit_coverage_percent'];y=r['gap_omni']['clipped_MAE_m']*100;ax.scatter(x,y,s=70,c=color,edgecolor='white',linewidth=.6)
  offsets={'supported_global':(-18,16),'factory_rgb_graphcut':(-10,20),'dense960':(4,6),'wide_sgm_s2':(-40,-6),'dense960_joint':(7,-6)}
  if name==best or name in offsets:ax.annotate(ids[name],(x,y),xytext=offsets.get(name,(6,7)),textcoords='offset points',fontsize=12,arrowprops={'arrowstyle':'-','color':'#888','lw':.6})
 ax.set_xlabel('Target ROI ray hit (%)');ax.set_ylabel('Clipped MAE (cm)');ax.set_xlim(0,105);ax.set_ylim(40,103);ax.set_title('A filled ray can still hit the wrong surface');ax.grid(alpha=.15);fig.tight_layout();fig.savefig(AS/'gap_accuracy_coverage.png',dpi=200);plt.close(fig)
 # Same observer, aligned through one RGB camera only; original geometry unchanged.
 axis=np.load(ROOT/'experiments/rgb_gap_roi_20261124/RGB_axes.npz');A,C=axis['axes'],axis['origin'];pos=np.array([12.,20.,5.])@A.T+C;target=np.array([-3.,2.,38.])@A.T+C;forward=(target-pos);forward/=np.linalg.norm(forward);right=np.cross(forward,A[:,1]);right/=np.linalg.norm(right);down=np.cross(forward,right);P=np.eye(4);P[:3,:3]=np.column_stack((right,down,forward));P[:3,3]=pos;K=np.array([[1700.,0,720],[0,1700.,540],[0,0,1.]])
 cases=list(dict.fromkeys(['supported_global',best,'vggt_high_anchor_graft']));can=Image.new('RGB',(720*len(cases),590),'white');dr=ImageDraw.Draw(can);ft=ImageFont.truetype(FONT,26)
 for k,name in enumerate(cases):
  mesh,T=aligned_mesh(name);im,_=render(mesh,P,K,gray=True);can.paste(Image.fromarray(im),(k*720,50));dr.text((k*720+10,8),ids[name]+'  ROI '+f"{data[name]['gap_omni']['clipped_MAE_m']*100:.1f} cm",font=ft,fill='black');del mesh;gc.collect()
 can.save(AS/'final_gap_comparison.jpg',quality=95)
def whole_void_figures():
 best,ids,titles,data=bests();mask=np.load(BASE/'global_void_check/RGB_masks.npz');A,C=mask['axes'],mask['origin'];x,z=np.meshgrid(mask['xs'],mask['zs']);local=np.stack((x,np.full_like(x,20),z),-1);world=local@A.T+C;direction=np.broadcast_to(-A[:,1],world.shape);rays=np.concatenate((world,direction),-1).astype('float32');cases=list(dict.fromkeys(['supported_global',best,'vggt_high_anchor_graft']));can=Image.new('RGB',(len(mask['zs']),len(cases)*(len(mask['xs'])+44)),'white');dr=ImageDraw.Draw(can);ft=ImageFont.truetype(FONT,29)
 for k,name in enumerate(cases):
  mesh,T=aligned_mesh(name);scene=o.t.geometry.RaycastingScene(nthreads=2);scene.add_triangles(o.t.geometry.TriangleMesh.from_legacy(mesh));hit=scene.cast_rays(o.core.Tensor(rays),nthreads=2);t=hit['t_hit'].numpy();valid=np.isfinite(t)&(t<=26);tri=hit['primitive_ids'].numpy()[valid];n=np.asarray(mesh.triangle_normals)[tri];light=.5+.4*np.abs(n@A[:,1]);image=np.full((*valid.shape,3),[19,26,24],np.uint8);image[valid]=np.clip(light[:,None]*np.array([205,210,207]),0,255).astype('uint8');image=np.rot90(image,-1);lab=np.rot90(mask['label20'],-1);img=Image.fromarray(image);draw=ImageDraw.Draw(img)
  for rid in np.unique(lab):
   if not rid:continue
   yy,xx=np.where(lab==rid);box=(int(xx.min()),int(yy.min()),int(xx.max()),int(yy.max()));draw.rectangle(box,outline=(242,177,54),width=3);draw.text((box[0]+3,max(0,box[1]-30)),str(rid),font=ft,fill=(255,205,70))
  y=k*(len(mask['xs'])+44);can.paste(img,(0,y+44));dr.text((12,y+6),ids[name]+'  RGB-aligned whole-route projection',font=ft,fill='black');del mesh,scene;gc.collect()
 can.save(AS/'whole_void_comparison.jpg',quality=96)
 fig,ax=plt.subplots(figsize=(9.2,4));rows=[]
 for p in (BASE/'global_void_check/results').glob('*.json'):
  row=J(p);name=row['method']
  if name not in ids:continue
  projection=next(r for r in row['projection'] if r['height']==20);area=sum(r['still_empty_area_m2'] for r in projection['baseline_regions']);sensor=[r for r in row['sensor_regions'] if r['returns']];error=sum(r['clipped_MAE_m']*r['returns'] for r in sensor)/sum(r['returns'] for r in sensor)*100;color='#d17d35' if name.startswith('vggt') else '#477c61';ax.scatter(area,error,s=65,color=color,edgecolor='white',lw=.6)
  offsets={'supported_global':(8,22),'vggt_high_anchor_graft':(-22,-20),'factory_rgb_graphcut':(-30,18)}
  if name==best or name in offsets:ax.annotate(ids[name],(area,error),xytext=offsets.get(name,(7,-14)),textcoords='offset points',fontsize=12,arrowprops={'arrowstyle':'-','color':'#888','lw':.6})
  rows.append({'method':name,'CID':ids[name],'still_empty_projected_m2':area,'clipped_MAE_cm':error})
 ax.set_xlabel('Baseline void area still empty in projection (m²)');ax.set_ylabel('MAE over 61,685 reference rays (cm)');ax.set_title('Smaller projected gaps do not establish correct geometry');ax.grid(alpha=.15);fig.tight_layout();fig.savefig(AS/'whole_void_accuracy.png',dpi=200);plt.close(fig);save(BASE/'global_void_check/comparison.json',rows)
if __name__=='__main__':
 AS.mkdir(exist_ok=True)
 if sys.argv[1]=='photos':photo_search_sheet()
 elif sys.argv[1]=='performance':performance()
 else:whole_void_figures()
