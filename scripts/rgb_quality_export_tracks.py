#!/usr/bin/env python3
"""Export RGB-only SfM tracks without loading PyCOLMAP alongside PyTorch."""
from pathlib import Path
import numpy as np,pycolmap
root=Path(__file__).resolve().parents[1];out=root/'experiments/student_hall_rgb_20261124'
rec=pycolmap.Reconstruction(root/'experiments/student_hall_refinement_20261027/sfm_full/sparse')
ref=np.load(out/'cameras.npz');names=ref['names'].tolist();scale=float(ref['scale'])
byname={im.name:im for im in rec.images.values()};uv=[];xyz=[];ids=[];offsets=[0]
for name in names:
 for p in byname[name].points2D:
  if p.has_point3D() and rec.points3D[p.point3D_id].error<2 and rec.points3D[p.point3D_id].track.length()>=3:
   uv.append(p.xy);xyz.append(rec.points3D[p.point3D_id].xyz*scale);ids.append(p.point3D_id)
 offsets.append(len(uv))
np.savez_compressed(out/'rgb_track_transfer.npz',names=names,uv=uv,xyz=xyz,ids=ids,offsets=offsets)
