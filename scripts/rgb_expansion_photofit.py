"""Direct RGB photo-consistency optimization of the fused prior surface.
Only RefineMesh; no depth estimation / PatchMatch. All inputs copied first.
"""
import shutil,subprocess,time,open3d as o
from rgb_expansion_common import ROOT,OUT,PREV,OLD_CAM,save
def run():
 source=PREV/'models/weighted_compact/surface.ply';scene=ROOT/'experiments/rgb_major_recovery_20261124/isotropic_geometry/dense_graphcut/scene.mvs'
 for regularity in [.05,.2]:
  tag='direct_RGB_photofit_r'+str(int(regularity*100));folder=OUT/'photofit'/tag;folder.mkdir(parents=True,exist_ok=True);inp=folder/'input_copy.ply';shutil.copy2(source,inp);start=time.time()
  args=[ROOT/'third_party/openmvs/RefineMesh','-i',scene,'--mesh-file',inp,'-o',folder/'refined.mvs','-w',folder,'--max-threads','3','--resolution-level','0','--min-resolution','960','--max-views','8','--decimate','1','--close-holes','0','--ensure-edge-size','0','--scales','2','--gradient-step','20.02','--regularity-weight',str(regularity),'--archive-type','2']
  with (folder/'run.log').open('w') as log:r=subprocess.run(list(map(str,args)),stdout=log,stderr=subprocess.STDOUT)
  assert r.returncode==0,r.returncode
  m=o.io.read_triangle_mesh(str(folder/'refined.ply'));m.compute_vertex_normals();dest=OUT/'models'/tag;dest.mkdir(parents=True,exist_ok=True);o.io.write_triangle_mesh(str(dest/'surface.ply'),m);save(dest/'reconstruction.json',{'method':tag,'camera':str(OLD_CAM),'source':str(source),'source_is_copy':True,'method_description':'Direct optimization of existing RGB-guided neural-fused mesh against all88 RGB photos. No new point generation or arbitrary hole caps.','LiDAR_used':False,'PatchMatch_used':False,'triangles':len(m.triangles),'seconds':time.time()-start,'command':list(map(str,args))});print('PHOTOFIT',tag,len(m.triangles),round(time.time()-start),flush=True)
if __name__=='__main__':run()
