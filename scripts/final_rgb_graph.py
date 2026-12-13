"""Visibility graph-cut and RGB photometric mesh refinement, NOT PatchMatch."""
import struct,subprocess,time,gc,json
from pathlib import Path
import numpy as np,open3d as o
from final_rgb_common import ROOT,OUT,SRC,C,CAM,NAMES,save
IMAGES=ROOT/'experiments/student_hall_refinement_20261027/sfm_full/images'
def run():
    folder=OUT/'graph';folder.mkdir(parents=True,exist_ok=True);col=folder/'colmap';col.mkdir(exist_ok=True)
    for name,path in [('sparse',CAM.parent/'sparse'),('images',IMAGES)]:
        if not (col/name).exists():(col/name).symlink_to(path,target_is_directory=True)
    stages=[]
    def command(label,args):
        start=time.time()
        with (folder/(label+'.log')).open('w') as f:r=subprocess.run([str(a) for a in args],stdout=f,stderr=subprocess.STDOUT)
        stages.append({'stage':label,'args':list(map(str,args)),'exit':r.returncode,'seconds':time.time()-start});save(folder/'stages.json',stages);print('GRAPH_STAGE',label,r.returncode,round(time.time()-start,1),flush=True);assert r.returncode==0,label
    binary=ROOT/'third_party/openmvs';command('import',[binary/'InterfaceCOLMAP','-i',col,'-o',folder/'scene.mvs','--image-folder',IMAGES,'--max-threads','3'])
    indices={}
    with (col/'sparse/images.bin').open('rb') as f:
        for i in range(struct.unpack('<Q',f.read(8))[0]):
            f.read(64);name=bytearray()
            while True:
                x=f.read(1)
                if x==b'\0':break
                name+=x
            n=struct.unpack('<Q',f.read(8))[0];f.seek(n*24,1);indices[name.decode()]=i
    data={j:dict(np.load(SRC/'depths/map_sparse_gp_hard'/f'{j:03d}.npz')) for j in range(88)};occupied=set();records=[]
    for j,z in data.items():
        d=z['depth'];K=z['K'];P=z['pose'];yy,xx=np.indices(d.shape);y,x=np.where((d>1)&(xx%3==0)&(yy%3==0));dd=d[y,x];q=np.c_[(x-K[0,2])/K[0,0]*dd,(y-K[1,2])/K[1,1]*dd,dd];world=q@P[:3,:3].T+P[:3,3];neighbors=sorted([k for k in data if k%2==0 and k//2!=j//2],key=lambda k:np.linalg.norm(data[k]['pose'][:3,3]-P[:3,3]))[:8];supports=np.zeros((len(world),len(neighbors)),bool)
        for n,k in enumerate(neighbors):
            a=data[k];v=(world-a['pose'][:3,3])@a['pose'][:3,:3];kk=a['K'];uv=v[:,:2]/np.maximum(v[:,2:],1e-8)*[kk[0,0],kk[1,1]]+kk[:2,2];h,w=a['depth'].shape;inside=(v[:,2]>1)&(uv[:,0]>=0)&(uv[:,0]<w-1)&(uv[:,1]>=0)&(uv[:,1]<h-1);ix=np.rint(uv).astype(int);ix[:,0]=np.clip(ix[:,0],0,w-1);ix[:,1]=np.clip(ix[:,1],0,h-1);pd=a['depth'][ix[:,1],ix[:,0]];supports[:,n]=inside&(pd>1)&(np.abs(pd-v[:,2])<.15+.02*v[:,2])
        for a in np.flatnonzero(supports.sum(1)>=2):
            key=tuple(np.floor(world[a]/.07).astype(int))
            if key in occupied:continue
            occupied.add(key);views=sorted([indices[NAMES[j]]]+[indices[NAMES[neighbors[k]]] for k in np.flatnonzero(supports[a])]);normal=P[:3,3]-world[a];normal/=np.linalg.norm(normal);rgb=z['rgb'][y[a],x[a]];records.append(struct.pack('<fffBBBfffB',*world[a],*rgb,*normal,len(views))+np.array(views,dtype='<u4').tobytes()+struct.pack('<B',len(views))+np.ones(len(views),dtype='<f4').tobytes())
    header=f'ply\nformat binary_little_endian 1.0\nelement vertex {len(records)}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nproperty float nx\nproperty float ny\nproperty float nz\nproperty list uchar uint view_indices\nproperty list uchar float view_weights\nend_header\n'
    with (folder/'points.ply').open('wb') as f:
        f.write(header.encode())
        for b in records:f.write(b)
    point_count=len(records);del records,occupied,data;gc.collect();print('GRAPH_POINTS',point_count,flush=True)
    command('reconstruct',[binary/'ReconstructMesh','-i',folder/'scene.mvs','-p',folder/'points.ply','-o',folder/'mesh.mvs','-w',folder,'--max-threads','3','--close-holes','10','--smooth','1','--free-space-support','1','--crop-to-roi','0'])
    def export(src,case):
        mesh=o.io.read_triangle_mesh(str(src));mesh.compute_vertex_normals();dest=OUT/'models'/case;dest.mkdir(parents=True,exist_ok=True);o.io.write_triangle_mesh(str(dest/'surface.ply'),mesh);save(dest/'construction.json',{'method':case,'camera':str(CAM),'source_depth':'map_sparse_gp_hard','RGB_views':88,'points':point_count,'triangles':len(mesh.triangles),'LiDAR_used':False,'PatchMatch_used':False,'DensifyPointCloud_used':False,'point_visibility':'>=2 other capture timestamps agree within15cm+2% depth','stages':stages});link=OUT/'depths'/case
        if not link.exists():link.symlink_to(SRC/'depths/map_sparse_gp_hard',target_is_directory=True)
    export(folder/'mesh.ply','graph_rgb')
    command('photo_refine',[binary/'RefineMesh','-i',folder/'scene.mvs','--mesh-file',folder/'mesh.ply','-o',folder/'refined.mvs','-w',folder,'--max-threads','3','--resolution-level','1','--min-resolution','640','--max-views','8','--decimate','1','--close-holes','10','--ensure-edge-size','0','--scales','2','--gradient-step','10.02','--archive-type','2']);export(folder/'refined.ply','graph_rgb_photo')
if __name__=='__main__':run()
