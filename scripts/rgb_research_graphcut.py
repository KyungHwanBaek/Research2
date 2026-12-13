#!/usr/bin/env python3
"""Visibility graph cut from RGB multi-ray depths, after dense-track pose BA."""
from pathlib import Path
import json,struct,subprocess,time
import numpy as np,open3d as o3d
from scipy.spatial import cKDTree
from rgb_research_common import ROOT,OUT,IMAGES,initialize,save

def run():
    initialize();folder=OUT/'dense_graphcut';folder.mkdir(exist_ok=True);colmap=folder/'colmap';colmap.mkdir(exist_ok=True)
    for n,p in [('sparse',OUT/'dense_bundle/sparse'),('images',IMAGES)]:
        if not (colmap/n).exists():(colmap/n).symlink_to(p,target_is_directory=True)
    stages=[]
    def command(label,args):
        t=time.time()
        with (OUT/'logs'/f'dense_graphcut_{label}.log').open('w') as log:p=subprocess.run([str(x) for x in args],stdout=log,stderr=subprocess.STDOUT)
        stages.append({'stage':label,'command':[str(x) for x in args],'exit':p.returncode,'seconds':time.time()-t});save(folder/'run.json',stages);print('GRAPH',label,p.returncode,round(time.time()-t,1),flush=True);assert p.returncode==0
    b=ROOT/'third_party/openmvs';command('import',[b/'InterfaceCOLMAP','-i',colmap,'-o',folder/'scene.mvs','--image-folder',IMAGES,'--max-threads','3'])
    view_index={}
    with (colmap/'sparse/images.bin').open('rb') as f:
        count=struct.unpack('<Q',f.read(8))[0]
        for i in range(count):
            f.read(64);name=bytearray()
            while True:
                char=f.read(1)
                if char==b'\0':break
                name+=char
            num=struct.unpack('<Q',f.read(8))[0];f.seek(num*24,1);view_index[name.decode()]=i
    cam=np.load(OUT/'dense_bundle/cameras.npz');names=cam['names'].tolist();data={int(p.stem):dict(np.load(p)) for p in (OUT/'ray_depth_dense/multi').glob('*.npz')};occupied=set();records=[];counts=[]
    for j,z in sorted(data.items()):
        d=z['depth'];K=z['K'];P=z['pose'];yy,xx=np.indices(d.shape);ok=(d>1)&(xx%2==0)&(yy%2==0);y,x=np.where(ok);dd=d[ok];q=np.c_[(x-K[0,2])/K[0,0]*dd,(y-K[1,2])/K[1,1]*dd,dd];world=q@P[:3,:3].T+P[:3,3]
        neigh=sorted([k for k in data if k!=j],key=lambda k:np.linalg.norm(data[k]['pose'][:3,3]-P[:3,3]))[:8];supported=np.zeros((len(world),len(neigh)),bool)
        for ki,k in enumerate(neigh):
            v=data[k];Q=(world-v['pose'][:3,3])@v['pose'][:3,:3];kk=v['K'];u=Q[:,:2]/np.maximum(Q[:,2:],.01)*[kk[0,0],kk[1,1]]+kk[:2,2];h,w=v['depth'].shape;inside=(Q[:,2]>1)&(u[:,0]>=0)&(u[:,0]<w)&(u[:,1]>=0)&(u[:,1]<h);ui=np.clip(np.rint(u[:,0]).astype(int),0,w-1);vi=np.clip(np.rint(u[:,1]).astype(int),0,h-1);sample=v['depth'][vi,ui];supported[:,ki]=inside&(sample>0)&(np.abs(Q[:,2]-sample)<(.1+.03*Q[:,2]))
        kept=0
        for a in np.flatnonzero(supported.sum(1)>=2):
            key=tuple(np.floor(world[a]/.06).astype(int))
            if key in occupied:continue
            occupied.add(key);views=sorted([view_index[names[j]]]+[view_index[names[neigh[k]]] for k in np.flatnonzero(supported[a])]);normal=P[:3,3]-world[a];normal/=np.linalg.norm(normal);rgb=z['rgb'][y[a],x[a]]
            records.append(struct.pack('<fffBBBfffB',*world[a],*rgb,*normal,len(views))+np.array(views,dtype='<u4').tobytes()+struct.pack('<B',len(views))+np.ones(len(views),dtype='<f4').tobytes());kept+=1
        counts.append({'view':j,'kept':kept});print('GRAPH_POINTS',j,kept,flush=True)
    header=f'''ply
format binary_little_endian 1.0
element vertex {len(records)}
property float x
property float y
property float z
property uchar red
property uchar green
property uchar blue
property float nx
property float ny
property float nz
property list uchar uint view_indices
property list uchar float view_weights
end_header
'''
    with (folder/'points.ply').open('wb') as f:
        f.write(header.encode())
        for r in records:f.write(r)
    pointcount=len(records);del records,data,occupied
    command('mesh',[b/'ReconstructMesh','-i',folder/'scene.mvs','-p',folder/'points.ply','-o',folder/'mesh.mvs','-w',folder,'--max-threads','3','--close-holes','10','--smooth','1','--free-space-support','1','--crop-to-roi','0'])
    command('refine',[b/'RefineMesh','-i',folder/'scene.mvs','--mesh-file',folder/'mesh.ply','-o',folder/'refined.mvs','-w',folder,'--max-threads','3','--resolution-level','1','--min-resolution','640','--max-views','8','--decimate','1','--close-holes','10','--ensure-edge-size','0','--scales','2','--gradient-step','10.02','--archive-type','2'])
    mesh=o3d.io.read_triangle_mesh(str(folder/'refined.ply'));cloud=o3d.io.read_point_cloud(str(folder/'points.ply'));_,ids=cKDTree(np.asarray(cloud.points)).query(np.asarray(mesh.vertices),workers=3);mesh.vertex_colors=o3d.utility.Vector3dVector(np.asarray(cloud.colors)[ids]);mesh.compute_vertex_normals();dest=OUT/'models/roma_denseBA_graphcut';dest.mkdir(exist_ok=True);o3d.io.write_triangle_mesh(str(dest/'surface.ply'),mesh)
    save(dest/'reconstruction.json',{'method':'Dense RoMa/SIFT stereo BA + consensus points + visibility graph cut + RGB photometric refinement','camera':str(OUT/'dense_bundle/cameras.npz'),'RGB_points':pointcount,'triangles':len(mesh.triangles),'view_counts':counts,'stages':stages,'LiDAR_used':False,'scope':'Exploratory original scene, not a repeat of the separate-scene final test'})

if __name__=='__main__':run()
