"""RGB-defined hole evidence audit; no sensor reference reads."""
import numpy as np,open3d as o
from rgb_prior_common import *
def run():
 masks=np.load(PREVIOUS/'global_void_check/RGB_masks.npz');A,C=masks['axes'],masks['origin'];xs,zs,lab=masks['xs'],masks['zs'],masks['label20'];master=np.load(ROOT/'experiments/rgb_research_20261124/dense_bundle/cameras.npz');c=np.load(CAM);T=master['poses'][master['names'].tolist().index('left/000026.png')]@np.linalg.inv(c['poses'][c['names'].tolist().index('left/000026.png')]);sources={'C26_RGB_matches':PREVIOUS/'isotropic_geometry/points_s1_v0.06.ply','NIR_raw_matches':BASE/'nir/points_s1_v0.06.ply','NIR_CLAHE_matches':BASE/'nir_clahe/points_s1_v0.06.ply','DepthPro2_L_prior':BASE/'dp2_l_960_w8_anchor_loose/dense.ply'};rows=[]
 for name,path in sources.items():
  if not path.exists():continue
  pc=o.io.read_point_cloud(str(path));p=np.asarray(pc.points)@T[:3,:3].T+T[:3,3];q=(p-C)@A;ix=np.floor((q[:,0]-(xs[0]-.05))/.1).astype(int);iz=np.floor(((zs[0]+.05)-q[:,2])/.1).astype(int);inside=(ix>=0)&(ix<len(xs))&(iz>=0)&(iz<len(zs))&(q[:,1]>=-6)&(q[:,1]<=20);r=np.zeros(len(q),int);r[inside]=lab[iz[inside],ix[inside]]
  for rid in range(1,6):
   use=r==rid;cells=np.unique(np.c_[ix[use],iz[use]],axis=0);total=int((lab==rid).sum());rows.append({'source':name,'region':rid,'points':int(use.sum()),'occupied_horizontal_cells':len(cells),'horizontal_evidence_percent':len(cells)/max(total,1)*100})
 save(BASE/'hole_evidence.json',{'definition':'Five frozen RGB-defined projected footprints,height-6..20m,10cmgrid. Point presence is not accuracy, not proof of camera visibility of a real floor. Prior points are inferred, not new measurements. No LiDAR read.','rows':rows});print('EVIDENCE_AUDIT',len(rows),flush=True)
if __name__=='__main__':run()
