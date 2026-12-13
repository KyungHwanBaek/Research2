#!/usr/bin/env python3
"""Actual mesh renders and RGB-evidence coverage for the marked planter gap."""
from pathlib import Path
import json,os,sys
import numpy as np
import open3d as o
from scipy.spatial import cKDTree
from PIL import Image,ImageDraw,ImageFont
from rgb_quality_deliver import render,write_glb
import rgb_gap_roi_20261124 as g

NAMES={'baseline':'P00 baseline','raw_visibility':'P01 raw visibility','crop_multi':'P02 crop multi ray','crop_pair':'P03 crop temporal pair','supported_patch':'P04 supported patch'}


def top(mesh,pointcloud,context=False):
    A,C=g.axes();w,h=(500,700) if context else (360,720)
    lo,hi=([-13.5,22],[-4.5,39]) if context else ([-11.5,25],[-7,34])
    yy,xx=np.indices((h,w));q=np.stack((lo[0]+(xx+.5)/w*(hi[0]-lo[0]),np.full((h,w),4.5),hi[1]-(yy+.5)/h*(hi[1]-lo[1])),-1);orig=q@A.T+C;directions=np.broadcast_to(-A[:,1],orig.shape);rays=np.concatenate((orig,directions),-1).astype('float32')
    scene=o.t.geometry.RaycastingScene(nthreads=3);scene.add_triangles(o.t.geometry.TriangleMesh.from_legacy(mesh));hit=scene.cast_rays(o.core.Tensor(rays),nthreads=3);t=hit['t_hit'].numpy();valid=np.isfinite(t)&(t<=4)&(t>=0)
    im=np.full((h,w,3),[19,26,24],np.uint8);ids=hit['primitive_ids'].numpy()[valid];bary=hit['primitive_uvs'].numpy()[valid];weights=np.c_[1-bary.sum(1),bary];colors=np.asarray(mesh.vertex_colors);tri=np.asarray(mesh.triangles);rgb=(colors[tri[ids]]*weights[:,:,None]).sum(1);im[valid]=(np.clip(rgb,0,1)*255).astype('uint8')
    world=orig[valid]+t[valid,None]*directions[valid];dist,_=cKDTree(pointcloud).query(world,workers=3);supported=dist<=.25;colored=im.copy();colored_valid=colored[valid];colored_valid[~supported]=[219,147,65];colored[valid]=colored_valid
    info={'display_height_band_m':[.5,4.5],'top_ray_coverage_percent':float(valid.mean()*100),'hit_pixels_near_RGB_point_25cm_percent':float(supported.mean()*100) if len(supported) else None,'evidence_supported_window_percent':float(supported.sum()/valid.size*100),'window_m':{'xmin':lo[0],'xmax':hi[0],'zmin':lo[1],'zmax':hi[1]}}
    return im,colored,info


def run():
    assets=g.DELIVERY/'assets';assets.mkdir(exist_ok=True)
    frozen=json.loads((g.OUT/'frozen_models.json').read_text());frozen['models'].append(json.loads((g.OUT/'frozen_supported_patch.json').read_text()));c=np.load(g.CAMERA);names=c['names'].tolist();meta=json.loads((g.OUT/'crop_protocol.json').read_text())['crops'];j=names.index('left/000024.png');rect=meta[str(j)]['rect'];base=o.io.read_point_cloud(str(g.BASE_POINTS));points=np.asarray(base.points);rows=[]
    for record in frozen['models']:
        name=record['method'];mesh=o.io.read_triangle_mesh(record['mesh']);pc=points
        if name!='baseline':pc=np.r_[points,np.load(g.OUT/(('crop_multi' if name=='supported_patch' else name)+'_additions.npz'))['points']]
        gray,_=render(mesh,c['poses'][j],c['K'][j],width=1440,height=1080,gray=True);color,_=render(mesh,c['poses'][j],c['K'][j],width=1440,height=1080,gray=False)
        for mode,img in [('gray',gray),('color',color)]:Image.fromarray(img).crop(tuple(rect)).save(assets/f'{name}_photo_{mode}.png')
        im,evidence,info=top(mesh,pc);Image.fromarray(im).save(assets/f'{name}_top.png');Image.fromarray(evidence).save(assets/f'{name}_evidence.png');rows.append({'method':name,**info})
        im,_,_=top(mesh,pc,True);Image.fromarray(im).save(assets/f'{name}_context_top.png')
        write_glb(mesh,g.DELIVERY/f'{name}.glb');print('RENDER',name,info,flush=True)
    g.save(g.OUT/'display_diagnostic.json',rows)
    # An unchanged RGB photo is included to keep the scene correspondence clear.
    Image.open(g.IMAGES/'left/000024.png').crop(tuple(rect)).save(assets/'input_crop24.png')
    # A compact comparison uses the same camera, crop, scales and height band.
    font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',22)
    canvas=Image.new('RGB',(len(frozen['models'])*360,780),'white');d=ImageDraw.Draw(canvas)
    for i,record in enumerate(frozen['models']):
        name=record['method'];im=Image.open(assets/f'{name}_top.png');canvas.paste(im,(i*360,55));d.text((i*360+8,5),NAMES[name],font=font,fill='black')
    canvas.save(assets/'gap_top_comparison.png')
    evaluation=json.loads((g.OUT/'evaluation/summary.json').read_text());omni=json.loads((g.OUT/'evaluation_omni/summary.json').read_text());g.save(g.DELIVERY/'summary.json',{'RGB_FoV_evaluation':evaluation,'omni_ROI_evaluation':omni,'display':rows,'labels':NAMES})
    # Matching resolution illustration uses the actual crop, with no invented detail.
    crop=Image.open(g.OUT/'crops'/f'{j:03d}.png');crop.save(assets/'matching_crop24.png')


if __name__=='__main__':run()
