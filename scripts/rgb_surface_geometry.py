"""Geometry from explicit RGB cameras/matches; measured points guide old prior."""
import argparse,numpy as np
from rgb_surface_common import ROOT,OUT,PREV,C,OLD_CAM,save
def run(tag,cam=OLD_CAM,matches=None,reproject=False,size=384,minconf=3,pixel_sigma=1.5,reprojection_max=3.):
 cam=ROOT.__class__(cam);new=dict(np.load(cam));work=OUT/'geometry'/tag;work.mkdir(parents=True,exist_ok=True);matches=ROOT.__class__(matches) if matches else ROOT/'experiments/rgb_research_20261124/dense_matches';assert len(list(matches.glob('*.npz')))==164;link=work/'dense_matches'
 if not link.exists():link.symlink_to(matches,target_is_directory=True)
 code=(ROOT/'scripts/rgb_research_triangulate.py').read_text().replace('size=384;','size='+str(size)+';').replace('))*1.5',f'))*{pixel_sigma}').replace('(error<3)',f'(error<{reprojection_max})').replace('(match_error<3)',f'(match_error<{reprojection_max})').replace("'pixel_noise_assumption':1.5","'pixel_noise_assumption':"+str(pixel_sigma)).replace("'reprojection_max_native_px':3","'reprojection_max_native_px':"+str(reprojection_max));ns={'__name__':'surface_rgb_geometry'}
 if reproject:
  from rgb_surface_reprojection import refine
  marker='        match_error=np.zeros(N);count=np.zeros(N)';assert code.count(marker)==1;code=code.replace(marker,'        refit=ray_depth_refine(j,refit,uv,K,P,c,candidates,agree)\n        xyz=P[:3,3]+refit[:,None]*np.c_[(uv[:,0]-K[0,2])/K[0,0],(uv[:,1]-K[1,2])/K[1,1],np.ones(N)]@P[:3,:3].T\n'+marker);ns['ray_depth_refine']=refine
 exec(compile(code,'surface_rgb_geometry','exec'),ns);ns['OUT']=work;ns['initialize']=lambda:None;ns['camera_file']=lambda *args:cam
 if not (work/'ray_depth_dense/report.json').exists():ns['generate']('dense')
 source=work/'depths/new12_local';source.mkdir(parents=True,exist_ok=True)
 for path in (PREV/'depths/new12_local').glob('[0-9][0-9][0-9].npz'):
  z=dict(np.load(path));j=int(path.stem);A=z['K']@np.linalg.inv(C['K'][j]);z['K']=A@new['K'][j];z['pose']=new['poses'][j];np.savez_compressed(source/path.name,**z)
 code=(ROOT/'scripts/rgb_improve_guided_20261204.py').read_text().replace("ro=ROOT/'experiments/rgb_major_recovery_20261124/isotropic_geometry/ray_depth_factory/multi'","ro=OUT/'ray_depth_dense/multi'").replace('1440/384','1440/dep.shape[1]').replace('1080/384','1080/dep.shape[0]').replace("a['confidence']>=3","a['confidence']>="+str(minconf)).replace("'dense_RGB_confidence_min_views':3","'dense_RGB_confidence_min_views':"+str(minconf))
 marker='  # Downsample only the correction anchors; retain every measured depth pixel.'
 fallback="""  if len(gt)<90:
   corrected=z['depth'].copy();known=measured>0;combined=corrected.copy();combined[known]=measured[known]
   for output_tag,depth in [('map_rgb_guided',corrected),('rgb_measured_plus_map',combined),('rgb_measured_only',measured)]:np.savez_compressed(folders[output_tag]/path.name,**{**z,'depth':depth,'measured':known})
   reports.append({'view':j,'dense_RGB_pixels':int(known.sum()),'prior_pixels':int((corrected>0).sum()),'correction_anchor_count':0,'local_correction_skipped':'Fewer than30 reliable correction samples; prior retained, no invented anchors.'});print('GUIDE_INSUFFICIENT_RGB',j,len(gt),flush=True);continue
"""
 assert code.count(marker)==1;code=code.replace(marker,fallback+marker);ns={'__name__':'surface_RGB_guide'};exec(compile(code,'surface_RGB_guide','exec'),ns);ns['OUT']=work;ns['C']=new;ns['run']();target=OUT/'depths'/tag;target.parent.mkdir(parents=True,exist_ok=True)
 if not target.exists():target.symlink_to(work/'depths/rgb_measured_plus_map',target_is_directory=True)
 save(work/'construction.json',{'tag':tag,'camera':str(cam),'matches':str(matches),'fixed_ray_reprojection':reproject,'triangulation_grid':size,'RGB_support_min':minconf,'assumed_pixel_noise':pixel_sigma,'reprojection_max_native_px':reprojection_max,'LiDAR_used':False,'PatchMatch_used':False,'prior':'Same12-view RGB prior, crop intrinsics and camera poses updated consistently, depth reconditioned on newly triangulated RGB points.'})
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('tag');p.add_argument('--camera',default=str(OLD_CAM));p.add_argument('--matches');p.add_argument('--reproject',action='store_true');p.add_argument('--size',type=int,default=384);p.add_argument('--minconf',type=int,default=3);p.add_argument('--pixel-sigma',type=float,default=1.5);p.add_argument('--reprojection-max',type=float,default=3.);a=p.parse_args();run(a.tag,a.camera,a.matches,a.reproject,a.size,a.minconf,a.pixel_sigma,a.reprojection_max)
