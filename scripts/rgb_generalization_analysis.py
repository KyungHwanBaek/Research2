#!/usr/bin/env python3
"""Read frozen evaluations, decompose errors and create actual result figures."""
from pathlib import Path
import json
import numpy as np
import open3d as o3d
from PIL import Image,ImageDraw,ImageFont
from rgb_quality_deliver import render,write_glb

ROOT=Path(__file__).resolve().parents[1]
EXP=ROOT/'experiments/rgb_generalization_20261124'
OUT=ROOT/'outputs/rgb_generalization_20261124'
ASSETS=OUT/'assets'
LABELS={'mvs_baseline':'G01  OpenMVS baseline','mvs_denseba':'G02  Dense BA + OpenMVS',
        'graphcut_s2':'G03  RoMa graph cut support 2','graphcut_s1':'G04  RoMa graph cut support 1'}


def common_hit_analysis():
    frames=json.loads((EXP/'protocol.json').read_text())['evaluation_common_frames']
    ea=[];eb=[];ha=[];hb=[]
    for f in frames:
        a=np.load(EXP/'evaluation'/f'mvs_baseline_frame{f:02d}.npz')
        b=np.load(EXP/'evaluation'/f'graphcut_s1_frame{f:02d}.npz')
        assert np.array_equal(a['uv'],b['uv']) and np.array_equal(a['reference_range'],b['reference_range'])
        ea.append(a['error']);eb.append(b['error']);ha.append(a['hit']);hb.append(b['hit'])
    a,b,ha,hb=map(np.concatenate,[ea,eb,ha,hb]);co=ha&hb;ne=~ha&hb;lo=ha&~hb;mi=~ha&~hb;N=len(a)
    r={'returns':N,'common_hits':int(co.sum()),'new_hits':int(ne.sum()),'lost_hits':int(lo.sum()),'both_missed':int(mi.sum()),
       'common_hit_baseline_clipped_mean_cm':float(np.minimum(a[co],1).mean()*100),
       'common_hit_G04_clipped_mean_cm':float(np.minimum(b[co],1).mean()*100),
       'common_hit_baseline_median_cm':float(np.median(a[co])*100),'common_hit_G04_median_cm':float(np.median(b[co])*100),
       'gain_common_hits_cm':float((np.minimum(a[co],1)-np.minimum(b[co],1)).sum()/N*100),
       'gain_new_hits_cm':float((1-np.minimum(b[ne],1)).sum()/N*100),
       'gain_lost_hits_cm':float((np.minimum(a[lo],1)-1).sum()/N*100)}
    (EXP/'evaluation/common_hit_analysis.json').write_text(json.dumps(r,indent=2));return r


def run():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ASSETS.mkdir(parents=True,exist_ok=True)
    summary={r['method']:r for r in json.loads((EXP/'evaluation/summary.json').read_text())}
    freeze=json.loads((EXP/'frozen_models.json').read_text()); models={r['method']:r for r in freeze['models']}
    rng=np.random.default_rng(20261124);frames=[x['frame'] for x in summary['mvs_baseline']['per_frame']];N=len(frames)
    indices=np.array([np.concatenate([(start+np.arange(4))%N for start in rng.integers(0,N,size=(N+3)//4)])[:N] for _ in range(2000)])
    diagnostics=[]
    for method in LABELS:
        row=summary[method]; total=[];hitall=[];by={r['frame']:r for r in row['per_frame']}
        for frame in frames:
            z=np.load(EXP/'evaluation'/f'{method}_frame{frame:02d}.npz');total.append(z['error']);hitall.append(z['hit'])
        e=np.concatenate(total);h=np.concatenate(hitall);miss=1-h.mean();hc=float(np.minimum(e[h],1).mean())
        base={r['frame']:r for r in summary['mvs_baseline']['per_frame']}
        nr=np.array([by[f]['returns'] for f in frames]); mae=np.array([by[f]['clipped_MAE_m'] for f in frames]); bm=np.array([base[f]['clipped_MAE_m'] for f in frames])
        delta=(nr[indices]*(mae-bm)[indices]).sum(1)/nr[indices].sum(1)
        diag={'method':method,'missing_fraction':float(miss),'hit_only_clipped_mean_m':hc,
              'missing_MAE_contribution_m':float(miss),'hit_MAE_contribution_m':float(h.mean()*hc),
              'MAE_decomposition_check':float(miss+h.mean()*hc),
              'paired_block_bootstrap_delta_m_95pct':np.percentile(delta,[2.5,97.5]).tolist(),
              'improved_frames_vs_baseline':int((mae<bm).sum()),'frames':N}
        diagnostics.append(diag)
        camera=dict(np.load(models[method]['camera']));names=camera['names'].tolist();mesh=o3d.io.read_triangle_mesh(models[method]['mesh'])
        rawcal=np.load(ROOT/'data/extracted/01-26-15-34-37/calibration.npz')
        for desired in [16,22]:
            frame=min(frames,key=lambda f:abs(f-desired));j=names.index(f'left/{frame:06d}.png')
            gray,_=render(mesh,camera['poses'][j],rawcal['mtx_left'],gray=True)
            color,_=render(mesh,camera['poses'][j],rawcal['mtx_left'],gray=False)
            Image.fromarray(gray).save(ASSETS/f'{method}_{desired}_gray.png')
            Image.fromarray(color).save(ASSETS/f'{method}_{desired}_color.jpg',quality=94)
            original=Image.open(EXP/'images/left'/f'{frame:06d}.png').resize((720,540));original.save(ASSETS/f'input_{desired}.jpg',quality=94)
        write_glb(mesh,OUT/f'{method}.glb')
    (EXP/'interpretation.json').write_text(json.dumps({'bootstrap':'paired circular moving-block,4 captures,2000 replicates; within one correlated path only','models':diagnostics},indent=2))
    colors=['#515151','#22688f','#c17c25','#3c8b59']
    fig,ax=plt.subplots(figsize=(10,3.4));x=np.arange(4)
    ax.bar(x,[r['missing_MAE_contribution_m']*100 for r in diagnostics],color='#b9c2c9',label='Missing-surface penalty')
    ax.bar(x,[r['hit_MAE_contribution_m']*100 for r in diagnostics],bottom=[r['missing_MAE_contribution_m']*100 for r in diagnostics],color=colors,label='Error at intersected surfaces')
    ax.set_xticks(x,['G01','G02','G03','G04']);ax.set_ylabel('Clipped MAE contribution (cm)');ax.set_ylim(0,100);ax.legend(frameon=False,ncol=2,loc='upper left');ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True);fig.tight_layout();fig.savefig(ASSETS/'error_decomposition.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,3.4))
    for (method,label),color in zip(LABELS.items(),colors):
        ax.plot(frames,[r['clipped_MAE_m']*100 for r in summary[method]['per_frame']],label=label.split('  ')[0],color=color,marker='.',linewidth=1.5)
    ax.set_xlabel('RGB capture index');ax.set_ylabel('Clipped MAE (cm)');ax.set_ylim(0,100);ax.legend(frameon=False,ncol=4);ax.grid(alpha=.2);fig.tight_layout();fig.savefig(ASSETS/'per_frame.png',dpi=180);plt.close(fig)
    # Plot every trajectory in its own gauge: shape and consistency, no LiDAR alignment.
    fig,axes=plt.subplots(1,2,figsize=(10,3.4))
    for ax,method,title in zip(axes,['mvs_baseline','mvs_denseba'],['RGB SfM trajectory','Shared rig and dense BA trajectory']):
        c=np.load(models[method]['camera']);names=c['names'].tolist();poses=c['poses'];left=np.array([p[:3,3] for n,p in zip(names,poses) if n.startswith('left/')]);center=left.mean(0);_,_,vt=np.linalg.svd(left-center);uv=(left-center)@vt[:2].T
        ax.plot(uv[:,0],uv[:,1],'.-',color='#22688f');ax.set_title(title);ax.set_xlabel('Trajectory PCA axis 1 (m)');ax.set_ylabel('Axis 2 (m)');ax.axis('equal');ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(ASSETS/'trajectories.png',dpi=180);plt.close(fig)
    connectivity=json.loads((EXP/'rgb_connectivity.json').read_text())
    fig,ax=plt.subplots(figsize=(7.5,4.0));m=np.array(connectivity['matrix'])
    im=ax.imshow(np.log10(m+1),origin='lower',cmap='Blues',vmin=0,vmax=3.5)
    ax.axvline(13.5,color='#b74b3e',linewidth=1);ax.axhline(13.5,color='#b74b3e',linewidth=1)
    ax.set_xlabel('RGB capture index');ax.set_ylabel('RGB capture index');fig.colorbar(im,ax=ax,label='log10 (verified SIFT inliers + 1)')
    fig.tight_layout();fig.savefig(ASSETS/'connectivity.png',dpi=180);plt.close(fig)
    (OUT/'summary.json').write_text(json.dumps({'results':summary,'interpretation':diagnostics,'frames':frames,'source_experiment':str(EXP)},ensure_ascii=False,indent=2))
    common_hit_analysis()
    print(json.dumps(diagnostics,indent=2),flush=True)


if __name__=='__main__':run()
