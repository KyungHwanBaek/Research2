"""Save actual geometry/error screenshots per finished candidate, for later report."""
import json,gc,numpy as np,cv2,open3d as o
from PIL import Image,ImageDraw,ImageFont
from rgb_expansion_common import OUT,PREV,CAL,NAMES,IMAGES
def run():
 out=OUT/'evidence/individual';out.mkdir(parents=True,exist_ok=True);ref=np.load(PREV/'evaluation/reference.npz');q=ref['raw']@ref['L2C'][:3,:3].T+ref['L2C'][:3,3];K=CAL['mtx_left'];uv=q[:,:2]/q[:,2:]*[K[0,0],K[1,1]]+K[:2,2];font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',18)
 for batch in (OUT/'evaluation').glob('*/results.json'):
  frozen={r['method']:r for r in json.loads((batch.parent/'frozen.json').read_text())['records']}
  for name,v in json.loads(batch.read_text()).items():
   rec=frozen[name]
   if all((out/f'{name}_{fr}.jpg').exists() for fr in [26,34]):continue
   cam=np.load(rec['camera']);mesh=o.io.read_triangle_mesh(rec['mesh']);scene=o.t.geometry.RaycastingScene(nthreads=2);scene.add_triangles(o.t.geometry.TriangleMesh.from_legacy(mesh));error=np.load(batch.parent/(name+'_errors.npz'))['error']
   for fr in [26,34]:
    P=cam['poses'][NAMES.index(f'left/{fr:06d}.png')];k=K.copy();k[:2]*=.5;rays=o.t.geometry.RaycastingScene.create_rays_pinhole(o.core.Tensor(k),o.core.Tensor(np.linalg.inv(P)),720,540);hit=scene.cast_rays(rays,nthreads=2);good=np.isfinite(hit['t_hit'].numpy());normal=hit['primitive_normals'].numpy();light=.3+.7*np.abs(normal@np.array([.3,-.5,-.8])/np.linalg.norm([.3,-.5,-.8]));image=np.full((540,720,3),[17,26,22],'uint8');image[good]=np.clip(light[good,None]*205,0,255).astype('uint8');overlay=cv2.resize(cv2.cvtColor(cv2.imread(str(IMAGES/f'left/{fr:06d}.png')),cv2.COLOR_BGR2RGB),(720,540));take=ref['frame']==fr
    for (x,y),e in zip(np.rint(uv[take]*.5).astype(int),error[take]):
     color=(180,180,180) if not np.isfinite(e) else ((int(e/.2*255),210,40) if e<=.2 else (255,int(max(0,1-(e-.2)/.8)*210),40));cv2.circle(overlay,(int(x),int(y)),2,color,-1,cv2.LINE_AA)
    canvas=Image.new('RGB',(1440,590),'white');canvas.paste(Image.fromarray(image),(0,40));canvas.paste(Image.fromarray(overlay),(720,40));ImageDraw.Draw(canvas).text((10,8),f'{name} | same-return capped error {v["all"]["clipped_MAE_cm"]:.2f} cm | capture {fr}',font=font,fill='black');canvas.save(out/f'{name}_{fr}.jpg',quality=92)
   print('CAPTURED',name,flush=True);del scene,mesh;gc.collect()
if __name__=='__main__':run()
