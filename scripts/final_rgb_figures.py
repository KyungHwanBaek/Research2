"""Actual reconstructed geometry and real prediction comparisons for Word."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/final_rgb_mpl')
import json,gc,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import open3d as o
from final_rgb_common import ROOT,OUT,SRC,C,NAMES,BASE_RECORD
F=OUT/'figures';F.mkdir(exist_ok=True)
BASE=json.loads(BASE_RECORD.read_text())['selected_mesh']

def geometry(choices,filename):
    j=NAMES.index('left/000034.png');K=C['K'][j].copy();K[:2]*=640/1440;P=C['poses'][j]
    rays=o.t.geometry.RaycastingScene.create_rays_pinhole(o.core.Tensor(K),o.core.Tensor(np.linalg.inv(P)),640,480)
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for ax,(title,path) in zip(axes.flat,choices):
        mesh=o.io.read_triangle_mesh(str(path));scene=o.t.geometry.RaycastingScene(nthreads=3);scene.add_triangles(o.t.geometry.TriangleMesh.from_legacy(mesh));hits=scene.cast_rays(rays,nthreads=3);valid=np.isfinite(hits['t_hit'].numpy());norm=hits['primitive_normals'].numpy();light=np.array([.3,-.5,-.8]);light/=np.linalg.norm(light);shade=.3+.7*np.abs(norm@light);im=np.repeat(shade[...,None],3,-1);im[~valid]=[.055,.075,.065];ax.imshow(np.clip(im,0,1));ax.set_title(title,fontsize=13);ax.axis('off');del scene,mesh,hits;gc.collect()
    fig.suptitle('Same RGB camera (frame 34), same lighting; dark = no mesh intersection',fontsize=13);fig.tight_layout();fig.savefig(F/filename,dpi=170);plt.close(fig)

def run():
    geometry([('Previous retained RGB mesh',BASE),('Previous sparse + GP surface (44 left)',SRC/'models/map_sparse_gp_hard/surface.ply'),('Same depth, matched 88-view fusion',OUT/'models/new88_t120/surface.ply'),('Precise RGB + new prior + edge rule',OUT/'models/highres_newprior_edge/surface.ply')],'fusion_geometry.png')
    geometry([('Supported points + graph cut',OUT/'models/graph_rgb/surface.ply'),('Graph cut + RGB photo refinement',OUT/'models/graph_rgb_photo/surface.ply'),('Supported points + Poisson (45cm trim)',OUT/'models/poisson45/surface.ply'),('Stricter support-filtered TSDF',OUT/'models/supported88/surface.ply')],'surface_methods.png')
    j=NAMES.index('left/000026.png');selected=np.load(OUT/'depths/selector88'/f'{j:03d}.npz');prec=np.load(OUT/'depths/highres_newprior'/f'{j:03d}.npz')
    # A fused-depth RGB payload can already be black in invalid-depth pixels.
    # Display the genuine model-input photograph, not that masked color payload.
    photo=None
    for path in sorted((ROOT/'experiments/rgb_improve_20261204/map12').glob('batch_*.npz')):
        batch=np.load(path);ix=np.flatnonzero(batch['ids']==j)
        if len(ix):photo=batch['rgb'][ix[0]].copy();break
    assert photo is not None and photo.shape[:2]==selected['depth'].shape
    fig,axes=plt.subplots(1,3,figsize=(15,4.7));overlay=photo.copy();mask=selected['selected_new'];overlay[mask]=(.35*overlay[mask]+.65*np.array([255,140,20])).astype('uint8');axes[0].imshow(photo);axes[0].set_title('Original RGB, frame 26');axes[1].imshow(overlay);axes[1].set_title('Orange: RGB-selected replacement region');axes[2].imshow(prec['measured'],cmap='gray',vmin=0,vmax=1);axes[2].set_title('White: precise RGB depths kept exactly')
    for ax in axes:ax.axis('off')
    fig.suptitle('Selection uses RGB evidence only; orange/white indicate the operation, not correctness');fig.tight_layout();fig.savefig(F/'RGB_selection.png',dpi=170);plt.close(fig)

    from rgb_conditioned_response import in_blocks
    from rgb_conditioned_common import NATIVE
    z=np.load(NATIVE/f'{j:03d}.npz');b=np.load(OUT/'depths/local_mask_large'/f'{j:03d}.npz');d=z['depth'];yy,xx=np.indices(d.shape);K=z['K'];P=z['pose'];q=np.stack(((xx-K[0,2])/K[0,0],(yy-K[1,2])/K[1,1],np.ones(d.shape)),-1)*d[...,None];world=q@P[:3,:3].T+P[:3,3];mask=in_blocks(world.reshape(-1,3),1.4).reshape(d.shape)&(d>1);im=photo.copy();im[mask]=(.4*im[mask]+.6*np.array([255,120,10])).astype('uint8');fig,ax=plt.subplots(2,3,figsize=(14,7.4));ax[0,0].imshow(im);ax[0,0].set_title('2.8m depth-anchor masks, RGB kept');a=ax[0,1].imshow(d,cmap='turbo',vmin=0,vmax=40);ax[0,1].set_title('Original predicted depth (m)');ax[0,2].imshow(b['depth'],cmap='turbo',vmin=0,vmax=40);ax[0,2].set_title('Local regression depth (same scale)')
    for x in ax[0]:x.axis('off')
    change=ax[1,0].imshow(np.where((d>1)&(b['depth']>1),b['depth']-d,np.nan),cmap='coolwarm',vmin=-2,vmax=2);ax[1,0].set_title('Depth change, not accuracy (m)');ax[1,0].axis('off');fig.colorbar(change,ax=ax[1,0],shrink=.8)
    data=json.loads((OUT/'evaluation/final/masked_local_results.json').read_text());x=np.arange(2)
    for a,key,title in [(ax[1,1],'median_valid_uncapped_cm','Median depth error (cm)'),(ax[1,2],'MAE_valid_uncapped_cm','Mean depth error (cm), uncapped')]:
        orig=[data[k]['results']['unmodified_prior'][key] for k in ['small','large']];new=[data[k]['results']['local_mask_'+k][key] for k in ['small','large']];a.bar(x-.18,orig,.36,label='Original prior',color='#8e9aa6');a.bar(x+.18,new,.36,label='Local regression',color='#ca7e40');a.set_xticks(x,['1.4m masks','2.8m masks']);a.set_title(title);a.set_ylim(0,max(orig+new)*1.3);a.legend(fontsize=8,loc='upper left');a.grid(axis='y',alpha=.2)
        for pos,v in zip(np.r_[x-.18,x+.18],orig+new):a.text(pos,v+1,f'{v:.1f}',ha='center',fontsize=9)
    fig.tight_layout();fig.savefig(F/'local_completion.png',dpi=170);plt.close(fig)
    print('FIGURES_COMPLETE',flush=True)
if __name__=='__main__':run()
