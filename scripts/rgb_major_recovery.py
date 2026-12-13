"""Fresh high-resolution RGB surface recovery; sensor evaluation stays separate."""
from pathlib import Path
import sys,json,time,subprocess
import numpy as np,cv2
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'experiments/rgb_major_recovery_20261124';DEL=ROOT/'outputs/rgb_complete_research_20261124';SRC=ROOT/'experiments/student_hall_refinement_20261027/sfm_full';DENSE=ROOT/'experiments/rgb_research_20261124/dense_bundle';OLD=ROOT/'experiments/student_hall_rgb_20261124';B=ROOT/'third_party/openmvs'
CASES={'dense960':dict(dense=True,clahe=False,res=960,views=8,iters=4,geom=2),'dense_native':dict(dense=True,clahe=True,res=1440,views=12,iters=6,geom=3),'original_native':dict(dense=False,clahe=True,res=1440,views=12,iters=6,geom=3)}
CASES['recovered90']=dict(dense=True,clahe=True,res=960,views=12,iters=5,geom=2)
for mode in ['fixed','shared']:
 CASES['track_'+mode]=dict(dense=True,clahe=False,res=960,views=8,iters=4,geom=2)
CASES['factory960']=dict(dense=True,clahe=False,res=960,views=8,iters=4,geom=2)
def camera_for(case):
 if case=='factory960':return OUT/'multitrack/factory/cameras.npz'
 if case.startswith('track_'):return OUT/'multitrack'/case.removeprefix('track_')/'cameras.npz'
 return OUT/'pose_recovery/cameras.npz' if case=='recovered90' else (DENSE/'cameras.npz' if CASES[case]['dense'] else OLD/'cameras.npz')
def save(p,o):p.write_text(json.dumps(o,ensure_ascii=False,indent=2))
def init():
 for p in [OUT,OUT/'models',OUT/'logs',DEL,DEL/'assets']:p.mkdir(parents=True,exist_ok=True)
 if not (OUT/'design.json').exists():save(OUT/'design.json',{'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'objective':'Recalculate depth and surfaces at native RGB resolution to recover large missing regions, beyond adding sparse triangles.','cases':CASES,'inputs':'88 RGB photos, known RGB stereo calibration, original RGB SfM and RGB dense BA. No LiDAR point/pose/scale fitting.','comparison':'Same development scene, previous sensor results already known. Each batch frozen before evaluating; no claim of blind test.','image_enhancement':'CLAHE only on LAB luminance, clip1.5 tiles8x8. Original RGB retained for later appearance and held-out RGB checks.','risk':'More depth and larger triangles can fill unsupported surfaces. Ray precision, visibility and evidence proximity must be reported alongside missing coverage.'})
def prepare():
 init();names=np.load(DENSE/'cameras.npz')['names'];target=OUT/'enhanced_images';clahe=cv2.createCLAHE(clipLimit=1.5,tileGridSize=(8,8));cv2.setNumThreads(2)
 for n in names:
  dest=target/str(n);dest.parent.mkdir(parents=True,exist_ok=True)
  if dest.exists():continue
  im=cv2.imread(str(SRC/'images'/str(n)));lab=cv2.cvtColor(im,cv2.COLOR_BGR2LAB);lab[:,:,0]=clahe.apply(lab[:,:,0]);cv2.imwrite(str(dest),cv2.cvtColor(lab,cv2.COLOR_LAB2BGR))
 print('PREPARED',len(names),flush=True)
def run(case):
 init();cfg=CASES[case];folder=OUT/case;folder.mkdir(exist_ok=True);col=folder/'colmap';col.mkdir(exist_ok=True);images=OUT/'enhanced_images' if cfg['clahe'] else SRC/'images'
 if not (col/'sparse').exists():
  if cfg['dense']:(col/'sparse').symlink_to(DENSE/'sparse',target_is_directory=True)
  else:
   import pycolmap
   rec=pycolmap.Reconstruction(SRC/'sparse');rec.transform(pycolmap.Sim3d(float(np.load(OLD/'cameras.npz')['scale']),pycolmap.Rotation3d(),np.zeros(3)));(col/'sparse').mkdir();rec.write(col/'sparse')
 if not (col/'images').exists():(col/'images').symlink_to(images,target_is_directory=True)
 stages=[]
 commands=[('import',[B/'InterfaceCOLMAP','-i',col,'-o',folder/'scene.mvs','--image-folder',images,'--max-threads','2'],folder/'scene.mvs'),('depth',[B/'DensifyPointCloud','-i',folder/'scene.mvs','-o',folder/'dense.mvs','-w',folder,'--resolution-level','0','--max-resolution',cfg['res'],'--min-resolution',640 if cfg['res']==960 else 960,'--number-views',cfg['views'],'--number-views-fuse','2','--iters',cfg['iters'],'--geometric-iters',cfg['geom'],'--max-threads','2','--estimate-roi','0','--crop-to-roi','0','--tower-mode','0'],folder/'dense.mvs'),('mesh',[B/'ReconstructMesh','-i',folder/'dense.mvs','-o',folder/'mesh.mvs','-w',folder,'--max-threads','2','--close-holes','10','--smooth','1','--free-space-support','1','--crop-to-roi','0'],folder/'mesh.ply'),('refine',[B/'RefineMesh','-i',folder/'dense.mvs','--mesh-file',folder/'mesh.ply','-o',folder/'refined.mvs','-w',folder,'--max-threads','2','--resolution-level','0' if cfg['res']==1440 else '1','--min-resolution','640','--max-views','8','--decimate','1','--close-holes','10','--ensure-edge-size','0','--scales','2','--gradient-step','10.02','--archive-type','2'],folder/'refined.ply')]
 for label,args,target in commands:
  if target.exists():continue
  start=time.time()
  with (OUT/'logs'/f'{case}_{label}.log').open('w') as log:p=subprocess.run(list(map(str,args)),stdout=log,stderr=subprocess.STDOUT)
  stages.append({'stage':label,'exit':p.returncode,'seconds':time.time()-start,'command':list(map(str,args))});save(folder/'commands.json',stages);print('STAGE',case,label,p.returncode,round(time.time()-start,1),flush=True);assert p.returncode==0 and target.exists()
 import open3d as o
 from scipy.spatial import cKDTree
 m=o.io.read_triangle_mesh(str(folder/'refined.ply'));pc=o.io.read_point_cloud(str(folder/'dense.ply'));_,ids=cKDTree(np.asarray(pc.points)).query(np.asarray(m.vertices),workers=2);m.vertex_colors=o.utility.Vector3dVector(np.asarray(pc.colors)[ids]);m.compute_vertex_normals();dest=OUT/'models'/case;dest.mkdir(exist_ok=True);o.io.write_triangle_mesh(str(dest/'surface.ply'),m);save(dest/'reconstruction.json',{'config':cfg,'camera':str(camera_for(case)),'points':len(pc.points),'triangles':len(m.triangles),'LiDAR_used':False,'stages':stages})
if __name__=='__main__':
 if sys.argv[1]=='prepare':prepare()
 else:run(sys.argv[1])
