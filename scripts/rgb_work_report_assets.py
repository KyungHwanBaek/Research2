#!/usr/bin/env python3
"""Render actual full meshes for the Word report; no fabricated reconstruction images."""
from pathlib import Path
import json
import numpy as np,open3d as o3d
from PIL import Image
from rgb_quality_deliver import render
from rgb_research_common import ROOT,OUT as RESEARCH

DELIVERY=ROOT/'outputs/rgb_work_report_20261124'

def run():
    dest=DELIVERY/'assets';dest.mkdir(parents=True,exist_ok=True)
    hold=RESEARCH/'holdout';c=np.load(hold/'cameras.npz');j=c['names'].tolist().index('left/000008.png')
    for method in ['mvs_baseline','roma_stereo','roma_wide','roma_multi']:
        target=dest/f'holdout_{method}.png'
        if target.exists():continue
        mesh=o3d.io.read_triangle_mesh(str(hold/'models'/method/'surface.ply'));im,_=render(mesh,c['poses'][j],c['K'][j],gray=True);Image.fromarray(im).save(target);print('HOLDOUT_IMAGE',method,flush=True)
    follow=ROOT/'experiments/rgb_followup_20261124';c=np.load(RESEARCH/'dense_bundle/cameras.npz');j=c['names'].tolist().index('left/000034.png')
    for p in sorted((follow/'models').glob('*/surface.ply')):
        target=dest/f'followup_{p.parent.name}.png'
        if target.exists():continue
        mesh=o3d.io.read_triangle_mesh(str(p));im,_=render(mesh,c['poses'][j],c['K'][j],gray=True);Image.fromarray(im).save(target);print('FOLLOWUP_IMAGE',p.parent.name,flush=True)

if __name__=='__main__':run()
