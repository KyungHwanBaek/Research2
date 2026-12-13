"""Graph-cut surface hypothesis from consistent public-prior depth, optionally RGB scaffold."""
import sys,shutil,struct
import numpy as np
from rgb_prior_common import *
def run(source,joint='no'):
 name=source+('_jointgraph' if joint=='yes' else '_graphcut')
 if (BASE/'models'/name/'reconstruction.json').exists():return
 import rgb_followup_variables as v
 folder=BASE/(source+'_graph');folder.mkdir(exist_ok=True);(folder/'dense_bundle').symlink_to(CAM.parent,target_is_directory=True) if not (folder/'dense_bundle').exists() else None
 (folder/'ray_depth_dense').mkdir(exist_ok=True);dp=folder/'ray_depth_dense/multi'
 if not dp.exists():dp.symlink_to(BASE/source/'depth',target_is_directory=True)
 (folder/'dense_graphcut').mkdir(exist_ok=True);sc=folder/'dense_graphcut/scene.mvs'
 if not sc.exists():sc.symlink_to(PREVIOUS/'isotropic_geometry/dense_graphcut/scene.mvs')
 (folder/'models').mkdir(exist_ok=True);(folder/'logs').mkdir(exist_ok=True)
 v.OUT=folder;v.PREV=folder;v.init=lambda:None
 original_cloud=v.cloud;points=original_cloud(1,.06)
 if joint=='yes':
  target=folder/'joint_points.ply';a=PREVIOUS/'isotropic_geometry/points_s1_v0.06.ply'
  def load(p):
   with p.open('rb') as f:
    h=[]
    while True:
     line=f.readline();h.append(line)
     if line.strip()==b'end_header':break
    count=int(next(line for line in h if line.startswith(b'element vertex ')).split()[-1]);payload=f.read()
   return h,count,payload
  ha,na,pa=load(a);hb,nb,pb=load(points);assert [l for l in ha if not l.startswith(b'element vertex ')]==[l for l in hb if not l.startswith(b'element vertex ')]
  with target.open('wb') as f:f.write(b''.join(f'element vertex {na+nb}\n'.encode() if l.startswith(b'element vertex ') else l for l in ha));f.write(pa);f.write(pb)
  points=target
 name=source+('_jointgraph' if joint=='yes' else '_graphcut');v.cloud=lambda *args:points;v.CASES={name:dict(support=1,voxel=.06,free=1,holes=10,refine=True,label=name)};v.run(name);src=folder/'models'/name;dest=BASE/'models'/name;dest.mkdir(exist_ok=True);shutil.copyfile(src/'surface.ply',dest/'surface.ply');r=json.loads((src/'reconstruction.json').read_text());r.update(camera=str(CAM),source=source,RGB_scaffold_concatenated=joint=='yes',LiDAR_used=False);save(dest/'reconstruction.json',r);print('DEPTH_GRAPH_DONE',name,flush=True)
if __name__=='__main__':run(*sys.argv[1:])
