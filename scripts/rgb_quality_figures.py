#!/usr/bin/env python3
"""Standalone scientific figures from the frozen reconstruction benchmark."""
from pathlib import Path
import json,os
import numpy as np
from PIL import Image,ImageDraw
root=Path(__file__).resolve().parents[1];exp=root/'experiments/student_hall_rgb_20261124';out=root/'outputs/rgb_reconstruction_20261124'
assert (exp/'frozen_models.json').exists()
rows=json.loads((exp/'evaluation/summary.json').read_text());protocol=json.loads((exp/'protocol.json').read_text())
os.environ['MPLCONFIGDIR']='/private/tmp/rgb_matplotlib_cache'
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
order=sorted(rows,key=lambda r:r['student_hall']['clipped_MAE_m']);labels=[r['method'] for r in order]
fig,axes=plt.subplots(1,2,figsize=(14,max(7,len(rows)*.35)),sharey=True)
for ax,subset,title in zip(axes,['student_hall','stair_ROI'],['Student-hall field of view','RGB-defined stair ROI']):
 values=np.array([r[subset]['clipped_MAE_m']*100 for r in order]);colors=['#606e68' if r['method']=='mvs_baseline' else '#268569' for r in order]
 ax.barh(np.arange(len(rows)),values,color=colors);ax.set_yticks(np.arange(len(rows)),labels);ax.set_title(title);ax.set_xlabel('Clipped MAE (cm); misses penalized at 100 cm');ax.set_xlim(0,110);ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
 for i,v in enumerate(values):ax.text(v+.8,i,f'{v:.1f}',va='center',fontsize=8)
axes[0].invert_yaxis();fig.suptitle('RGB-only geometry: withheld raw-LiDAR consistency',fontsize=15);fig.tight_layout();fig.savefig(out/'geometry_metrics.png',dpi=160);plt.close(fig)
boxes=protocol['evaluation_protocol']['stair_ROI_boxes_RGB_normalized_xy'];sheet=Image.new('RGB',(1440,410),(246,247,246));draw=ImageDraw.Draw(sheet)
for i,frame in enumerate([26,34,42]):
 image=Image.open(root/f'experiments/student_hall_refinement_20261027/sfm_full/images/left/{frame:06d}.png').convert('RGB').resize((480,360));box=boxes[str(frame)];d=ImageDraw.Draw(image);d.rectangle((box[0]*480,box[1]*360,box[2]*480,box[3]*360),outline=(255,198,25),width=3);sheet.paste(image,(480*i,40));draw.text((480*i+12,12),f'RGB frame {frame}: fixed stair ROI',fill=(20,30,25))
sheet.save(out/'stair_ROIs.jpg',quality=90)
fig,ax=plt.subplots(figsize=(10,3.5))
for name,label,color in [('cameras.npz','Original SIFT SfM','#808880'),('cameras_learned.npz','Learned features, free poses (rejected)','#b24738'),('cameras_learned_rig.npz','Learned features, fixed stereo rig','#16715c')]:
 z=np.load(exp/name);names=z['names'].tolist();poses=z['poses'];idx={n:j for j,n in enumerate(names)};frames=[];bs=[]
 for j,n in enumerate(names):
  other='right/'+n.split('/')[-1]
  if n.startswith('left/') and other in idx:frames.append(int(Path(n).stem));bs.append(np.linalg.norm(poses[j,:3,3]-poses[idx[other],:3,3])*100)
 ax.plot(frames,bs,'.-',label=label,color=color,markersize=3,linewidth=1)
ax.axhline(13.2133,color='black',linestyle='--',linewidth=1,label='Physical baseline 13.21 cm');ax.set(xlabel='Capture index',ylabel='Estimated stereo baseline (cm)',title='RGB-only camera-geometry validation');ax.legend(fontsize=8,ncol=2);ax.grid(alpha=.2);fig.tight_layout();fig.savefig(out/'RGB_camera_validation.png',dpi=160);plt.close(fig)
best=order[0]['method'];stair_best=min(rows,key=lambda r:r['stair_ROI']['clipped_MAE_m'])['method'];chosen=['mvs_baseline',best,stair_best]
if len(set(chosen))<3:chosen=['mvs_baseline',best,'rgb_graphcut']
panels=[('Input RGB',Image.open(root/'experiments/student_hall_refinement_20261027/sfm_full/images/left/000026.png').resize((720,540)))]
byname={r['method']:r for r in rows}
for name in chosen:
 row=byname[name];label=f'{name} | MAE {row["student_hall"]["clipped_MAE_m"]*100:.1f} cm | stair {row["stair_ROI"]["clipped_MAE_m"]*100:.1f} cm'
 panels.append((label,Image.open(out/'previews'/name/'view_26.jpg')))
sheet=Image.new('RGB',(1440,1160),(246,247,246));draw=ImageDraw.Draw(sheet)
for i,(label,image) in enumerate(panels):x=(i%2)*720;y=(i//2)*580;sheet.paste(image,(x,y+40));draw.text((x+12,y+12),label,fill=(20,30,25))
sheet.save(out/'top_comparison.jpg',quality=92)
