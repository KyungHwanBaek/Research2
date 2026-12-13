"""Actual geometry views and figures for the final public-prior experiment batch."""
import os,json,sys,gc,shutil
import numpy as np,open3d as o
from PIL import Image,ImageDraw,ImageFont
from rgb_prior_common import *
from rgb_prior_catalog import CASES
os.environ['MPLCONFIGDIR']=str(BASE/'mpl_cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from rgb_quality_deliver import render
AS=OUTPUT/'assets';FONT='/System/Library/Fonts/Supplemental/Arial.ttf'
def models():
 r={f.stem:json.loads(f.read_text()) for f in (BASE/'evaluation').glob('*.json')};ids={n:cid for cid,n,_ in CASES};titles={n:t for _,n,t in CASES}
 for label,case in [('C26','isotropic_rgb_graphcut'),('W02','supported_global')]:r[label]=json.loads((PREVIOUS/'evaluation'/f'{case}.json').read_text());ids[label]=label;titles[label]=label
 return r,ids,titles
def mesh(name):
 f=PREVIOUS/'frozen_cases'/f'{dict(C26="isotropic_rgb_graphcut",W02="supported_global").get(name,name)}.json' if name in ['C26','W02'] else BASE/'frozen_cases'/f'{name}.json';rec=json.loads(f.read_text());c=np.load(rec['camera']);master=np.load(ROOT/'experiments/rgb_research_20261124/dense_bundle/cameras.npz');j=c['names'].tolist().index('left/000026.png');k=master['names'].tolist().index('left/000026.png');T=master['poses'][k]@np.linalg.inv(c['poses'][j]);m=o.io.read_triangle_mesh(rec['mesh']);m.transform(T);m.compute_triangle_normals();return m

def run():
 AS.mkdir(parents=True,exist_ok=True);data,ids,titles=models();best=min(data,key=lambda n:data[n]['all_views']['clipped_MAE_m']);bestgap=min(data,key=lambda n:data[n]['gap_omni']['clipped_MAE_m']);newbest=min([n for _,n,_ in CASES if n in data],key=lambda n:data[n]['all_views']['clipped_MAE_m'])
 oldall=data['C26']['all_views']['clipped_MAE_m']*100;newall=data[newbest]['all_views']['clipped_MAE_m']*100;oldgap=data['C26']['gap_omni']['clipped_MAE_m']*100;newgap=data[bestgap]['gap_omni']['clipped_MAE_m']*100
 interpretation=f"새 조건 중 전체 경로 최저 모델은 {ids[newbest]}로 {newall:.2f}cm이며, 이전 C26은 {oldall:.2f}cm이다. 이번 비교의 전체 최저 조건은 {ids[best]}이다. 새 36조건 중 좁은 빈 영역 최저는 {ids[bestgap]}의 {newgap:.2f}cm로, 전체 경로 기준 C26의 {oldgap:.2f}cm와 비교된다. 이 조건을 영역별로 골라 합친 모델은 만들지 않았다. 큰 다섯 영역의 결과와 면의 증가를 별도로 확인해야 하며, 모든 빈 영역이 정확히 복원됐다고 판단하지 않았다."
 save(OUTPUT/'batch_summary.json',{'best_overall':best,'best_narrow_ROI':bestgap,'best_new':newbest,'interpretation':interpretation})
 for n,old in [('C26','isotropic_rgb_graphcut'),('W02','supported_global')]:shutil.copyfile(ROOT/'outputs/rgb_complete_research_20261124/assets'/f'{old}_34.jpg',AS/f'{n}_34.jpg')
 # Preserve aspect ratio of original RGB and NIR.
 sheet=Image.new('RGB',(1440,1160),'white');dr=ImageDraw.Draw(sheet);font=ImageFont.truetype(FONT,26)
 for i,(name,path) in enumerate([('RGB 24',IMAGES/'left/000024.png'),('NIR 24',BASE/'nir/images/left/000024.png'),('RGB 34',IMAGES/'left/000034.png'),('NIR 34',BASE/'nir/images/left/000034.png')]):
  x=i%2*720;y=i//2*580;sheet.paste(Image.open(path).resize((720,540)),(x,y+40));dr.text((x+8,y+5),name,font=font,fill='black')
 sheet.save(AS/'nir_input_comparison.jpg',quality=95)
 axes=np.load(ROOT/'experiments/rgb_gap_roi_20261124/RGB_axes.npz');A,C=axes['axes'],axes['origin'];pos=np.array([12.,20.,5.])@A.T+C;target=np.array([-3.,2.,38.])@A.T+C;forward=target-pos;forward/=np.linalg.norm(forward);right=np.cross(forward,A[:,1]);right/=np.linalg.norm(right);down=np.cross(forward,right);P=np.eye(4);P[:3,:3]=np.column_stack((right,down,forward));P[:3,3]=pos;K=np.array([[1700.,0,720],[0,1700.,540],[0,0,1.]])
 void_stats={}
 for n in data:
  f=PREVIOUS/'global_void_check/results'/f'{dict(C26="isotropic_rgb_graphcut",W02="supported_global").get(n,n)}.json' if n in ['C26','W02'] else BASE/'global_void_check/results'/f'{n}.json'
  vr=json.loads(f.read_text());sr=[s for s in vr['sensor_regions'] if s['returns']]
  void_stats[n]=sum(s['returns']*s['clipped_MAE_m'] for s in sr)/sum(s['returns'] for s in sr)*100
 bestvoid=min(void_stats,key=void_stats.get)
 cases=['C26',newbest,bestgap]
 can=Image.new('RGB',(720*len(cases),590),'white');dr=ImageDraw.Draw(can)
 for k,n in enumerate(cases):
  m=mesh(n);im,_=render(m,P,K,gray=True);can.paste(Image.fromarray(im),(720*k,50));dr.text((720*k+7,5),ids[n]+f" ROI {data[n]['gap_omni']['clipped_MAE_m']*100:.1f} cm",font=font,fill='black');del m;gc.collect()
 can.save(AS/'prior_gap_comparison.jpg',quality=95)
 plt.rcParams.update({'font.size':13,'axes.spines.top':False,'axes.spines.right':False})
 fig,ax=plt.subplots(figsize=(9.2,4.5))
 for n,r in data.items():
  x=r['gap_omni']['hit_coverage_percent'];y=r['gap_omni']['clipped_MAE_m']*100;ax.scatter(x,y,s=55,color='#c87933' if 'nir' in n else '#387c68')
  if n in ['C26',best,bestgap]:ax.annotate(ids[n],(x,y),xytext=(6,8),textcoords='offset points')
 for color,label in [('#387c68','RGB and learned priors'),('#c87933','NIR depth variants')]:ax.scatter([],[],s=45,color=color,label=label)
 ax.legend(loc='upper right',fontsize=10,frameon=False)
 ax.set_xlabel('Target ROI ray hit (%)');ax.set_ylabel('Clipped MAE (cm)');ax.set_title('Observed accuracy and surface coverage are separate');ax.grid(alpha=.15);fig.tight_layout();fig.savefig(AS/'prior_gap_tradeoff.png',dpi=190);plt.close(fig)
 wholecases=list(dict.fromkeys(['C26',newbest,bestvoid,bestgap]))
 mask=np.load(PREVIOUS/'global_void_check/RGB_masks.npz');x,z=np.meshgrid(mask['xs'],mask['zs']);world=np.stack((x,np.full_like(x,20),z),-1)@A.T+C;direction=np.broadcast_to(-A[:,1],world.shape);rays=np.concatenate((world,direction),-1).astype('float32');w=len(mask['zs']);h=len(mask['xs']);can=Image.new('RGB',(w,len(wholecases)*(h+44)),'white');dr=ImageDraw.Draw(can)
 for k,n in enumerate(wholecases):
  m=mesh(n);scene=o.t.geometry.RaycastingScene(nthreads=2);scene.add_triangles(o.t.geometry.TriangleMesh.from_legacy(m));cast=scene.cast_rays(o.core.Tensor(rays),nthreads=2);t=cast['t_hit'].numpy();valid=np.isfinite(t)&(t<=26);light=.5+.4*np.abs(np.asarray(m.triangle_normals)[cast['primitive_ids'].numpy()[valid]]@A[:,1]);im=np.full((*valid.shape,3),[19,26,24],np.uint8);im[valid]=np.clip(light[:,None]*[205,210,207],0,255).astype('uint8');im=Image.fromarray(np.rot90(im,-1));draw=ImageDraw.Draw(im);lab=np.rot90(mask['label20'],-1)
  for rid in range(1,6):
   yy,xx=np.where(lab==rid)
   if not len(yy):continue
   box=(int(xx.min()),int(yy.min()),int(xx.max()),int(yy.max()));draw.rectangle(box,outline=(242,177,54),width=3);draw.text((box[0]+3,max(0,box[1]-30)),str(rid),font=font,fill=(255,205,70))
  can.paste(im,(0,k*(h+44)+44));dr.text((10,k*(h+44)+5),ids[n]+'  RGB camera aligned projection',font=font,fill='black');del m,scene;gc.collect()
 can.save(AS/'prior_whole_voids.jpg',quality=95)
 fig,ax=plt.subplots(figsize=(9.2,4.5));rows=[]
 for n in data:
  f=PREVIOUS/'global_void_check/results'/f'{dict(C26="isotropic_rgb_graphcut",W02="supported_global").get(n,n)}.json' if n in ['C26','W02'] else BASE/'global_void_check/results'/f'{n}.json'
  r=json.loads(f.read_text());area=sum(a['still_empty_area_m2'] for a in next(q for q in r['projection'] if q['height']==20)['baseline_regions']);sr=[s for s in r['sensor_regions'] if s['returns']];mae=sum(s['returns']*s['clipped_MAE_m'] for s in sr)/sum(s['returns'] for s in sr)*100;rows.append({'case':n,'CID':ids[n],'empty_m2':area,'global_void_MAE_cm':mae});ax.scatter(area,mae,s=55,color='#c87933' if 'nir' in n else '#387c68')
  if n in ['C26',best,bestgap,bestvoid]:
   offset=(-44,22) if n=='C26' else ((15,-22) if n==best else (6,9))
   ax.annotate(ids[n],(area,mae),xytext=offset,textcoords='offset points',arrowprops={'arrowstyle':'-','color':'#555555','lw':.7})
 for color,label in [('#387c68','RGB and learned priors'),('#c87933','NIR depth variants')]:ax.scatter([],[],s=45,color=color,label=label)
 ax.legend(loc='upper left',fontsize=10,frameon=False)
 ax.set_xlabel('Baseline void area still empty in projection (m²)');ax.set_ylabel('MAE over 61,685 reference rays (cm)');ax.grid(alpha=.15);fig.tight_layout();fig.savefig(AS/'prior_whole_tradeoff.png',dpi=190);plt.close(fig);save(OUTPUT/'whole_void_summary.json',rows)
 interpretation+=f" RGB에서 고정한 큰 빈 영역 중 측정값이 있는 네 곳을 합친 오차는 {ids[bestvoid]}가 {void_stats[bestvoid]:.2f}cm로 가장 낮았고, 이전 C26은 {void_stats['C26']:.2f}cm였다. 이 조건도 전체 경로에서는 {data[bestvoid]['all_views']['clipped_MAE_m']*100:.2f}cm로 악화됐다."
 oldroi=json.loads((PREVIOUS/'evaluation/wide_sgm_s2.json').read_text());oldv=json.loads((PREVIOUS/'global_void_check/results/wide_sgm_s2.json').read_text());ors=[s for s in oldv['sensor_regions'] if s['returns']];oldvmae=sum(s['returns']*s['clipped_MAE_m'] for s in ors)/sum(s['returns'] for s in ors)*100
 interpretation+=f" 이전 빈 영역 기준 C28은 네 곳 합산 {oldvmae:.2f}cm였으므로 {ids[bestvoid]}는 그 기준에서도 개선됐다. 반면 좁은 영역 하나의 C28 {oldroi['gap_omni']['clipped_MAE_m']*100:.2f}cm는 새 후보 {ids[bestgap]}보다 낮다. 새 후보는 전체 경로 오차를 C28의 {oldroi['all_views']['clipped_MAE_m']*100:.2f}cm에서 {data[bestgap]['all_views']['clipped_MAE_m']*100:.2f}cm로 낮춘 절충 결과다. C28과 새 후보의 RGB camera도 달라 공개 모델만의 효과로 해석하지 않는다."
 save(OUTPUT/'batch_summary.json',{'best_overall':best,'best_narrow_ROI':bestgap,'best_whole_void':bestvoid,'best_new':newbest,'interpretation':interpretation})
 save(OUTPUT/'selection.json',{'best':best,'bestgap':bestgap,'bestvoid':bestvoid,'best_new':newbest,'figures_cases':cases,'whole_figures_cases':wholecases,'ids':ids,'titles':titles})
if __name__=='__main__':run()
