"""Actual raycast renders and fixed-view error overlays for later research notes.
This does not generate a Word report or alter reconstruction geometry.
"""
import json,gc
import numpy as np,cv2,open3d as o
from PIL import Image,ImageDraw,ImageFont
from rgb_improve_20261204 import ROOT,OUT,C,NAMES,CAL,IMAGES,save
def run():
 dest=OUT/'evidence';dest.mkdir(exist_ok=True);font=ImageFont.truetype('/System/Library/Fonts/Supplemental/AppleGothic.ttf',24);ref=np.load(OUT/'evaluation/reference.npz');q=ref['raw']@ref['L2C'][:3,:3].T+ref['L2C'][:3,3];K0=CAL['mtx_left'];uv=q[:,:2]/q[:,2:]*[K0[0,0],K0[1,1]]+K0[:2,2];batch=OUT/'evaluation/range_weighted';cases={'previous_RGB_mesh':ROOT/'experiments/rgb_major_recovery_20261124/models/isotropic_rgb_graphcut/surface.ply','rgb_measured_plus_map_weighted_t80':OUT/'models/rgb_measured_plus_map_weighted_t80/surface.ply'};titles={'previous_RGB_mesh':'기존 RGB 복원','rgb_measured_plus_map_weighted_t80':'RGB 신뢰도와 거리를 반영한 복원'}
 for frame in [24,34]:
  j=NAMES.index(f'left/{frame:06d}.png');P=C['poses'][j];K=K0.copy();K[:2]*=2/3;rays=o.t.geometry.RaycastingScene.create_rays_pinhole(o.core.Tensor(K),o.core.Tensor(np.linalg.inv(P)),960,720);rgb=cv2.cvtColor(cv2.imread(str(IMAGES/NAMES[j])),cv2.COLOR_BGR2RGB);rgb=cv2.resize(rgb,(960,720));panels=[]
  for case,path in cases.items():
   mesh=o.io.read_triangle_mesh(str(path));scene=o.t.geometry.RaycastingScene(nthreads=3);scene.add_triangles(o.t.geometry.TriangleMesh.from_legacy(mesh));hit=scene.cast_rays(rays,nthreads=3);v=np.isfinite(hit['t_hit'].numpy());normal=hit['primitive_normals'].numpy();light=.3+.7*np.abs(normal@np.array([.3,-.5,-.8])/np.linalg.norm([.3,-.5,-.8]));im=np.zeros((720,960,3),'uint8');im[:]=[17,26,22];im[v]=np.clip(light[v,None]*205,0,255).astype('uint8');Image.fromarray(im).save(dest/f'{case}_{frame}_mesh.jpg',quality=94)
   e=np.load(batch/f'{case}_errors.npz')['error'];choose=ref['frame']==frame;coords=np.rint(uv[choose]*2/3).astype(int);error=e[choose];overlay=rgb.copy()
   for (x,y),er in zip(coords,error):
    if not np.isfinite(er):color=(180,180,180)
    elif er<=.2:color=(int(er/.2*255),210,40)
    else:color=(255,int(max(0,1-(er-.2)/.8)*210),40)
    cv2.circle(overlay,(int(x),int(y)),2,color,-1,cv2.LINE_AA)
   Image.fromarray(overlay).save(dest/f'{case}_{frame}_errors.jpg',quality=94);panel=Image.new('RGB',(960,1500),'white');d=ImageDraw.Draw(panel);d.text((14,8),titles[case],font=font,fill='black');panel.paste(Image.fromarray(im),(0,40));panel.paste(Image.fromarray(overlay),(0,780));panels.append(panel);del mesh,scene;gc.collect()
  canvas=Image.new('RGB',(1920,1550),'white');canvas.paste(panels[0],(0,0));canvas.paste(panels[1],(960,0));d=ImageDraw.Draw(canvas);d.text((16,1510),'아래 점: 초록 0~20cm, 노랑·빨강 20cm 이상, 회색 면 미검출. 두 결과에 같은 측정점 사용.',font=font,fill='black');canvas.save(dest/f'comparison_{frame}.jpg',quality=94);print('EVIDENCE',frame,flush=True)
 save(dest/'manifest.json',{'images':'Actual original mesh raycasts, not fabricated illustrations. Error colors are clipped1m reference range residual at shared raw returns.','frames':[24,34],'same_RGB_camera':True,'Word_created':False})
if __name__=='__main__':run()
