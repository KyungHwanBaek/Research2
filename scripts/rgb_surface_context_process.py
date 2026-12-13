"""RGB-anchor correction and measured-pixel preservation for new context."""
import argparse,numpy as np
from rgb_surface_common import OUT,PREV,SOURCE,save
def run(tag):
 assert (OUT/tag/'report.json').exists(),'Inference incomplete'
 import rgb_improve_20261204 as m
 import rgb_improve_guided_20261204 as guide
 work=OUT/'processing'/tag;work.mkdir(parents=True,exist_ok=True)
 for name,target in [('anchors',PREV/'anchors'),('map12',OUT/tag)]:
  if not (work/name).exists():(work/name).symlink_to(target,target_is_directory=True)
 m.OUT=work;m.process('new12',True);guide.OUT=work;guide.run();dest=OUT/'depths'/tag;dest.mkdir(parents=True,exist_ok=True);rows=[]
 for path in sorted((work/'depths/rgb_measured_plus_map').glob('[0-9][0-9][0-9].npz')):
  z=dict(np.load(path));old=np.load(SOURCE/path.name);new=z['depth'];fallback=(new<=0)&(old['depth']>0);new[fallback]=old['depth'][fallback];z['measured']=z['measured']|old['measured'];new[old['measured']]=old['depth'][old['measured']];z['depth']=new;np.savez_compressed(dest/path.name,**z);rows.append({'view':int(path.stem),'fallback_pixels':int(fallback.sum()),'measured_RGB_pixels':int(z['measured'].sum())})
 assert len(rows)==88;save(dest/'report.json',{'method':tag,'LiDAR_used':False,'PatchMatch_used':False,'description':'24-view RGB prior calibrated using original measured SfM anchors, then dense RGB geometry-guided residual. Original measured pixels fixed. Old prior only fills newly invalid pixels.','rows':rows})
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('tag');run(p.parse_args().tag)
