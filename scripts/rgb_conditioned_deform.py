"""Topology-preserving correction to prior best mesh, from new RGB depths.
Per-vertex normal displacement must agree across >=3 RGB timestamps.
"""
import argparse,json,gc
import numpy as np,cv2,open3d as o
from scipy.spatial import cKDTree
from rgb_conditioned_common import ROOT,OUT,C,CAM,NAMES,save,sha
def remap(image,x,y):
    return np.concatenate([cv2.remap(image,x[:,s:s+16000],y[:,s:s+16000],cv2.INTER_LINEAR).ravel() for s in range(0,x.shape[1],16000)])

def run(source,all_views=False):
    base_record=ROOT/'experiments/rgb_surface_recovery_20261204/research_record.json';record=json.loads(base_record.read_text());base=record['selected_mesh'];assert sha(base)==record['selected_mesh_sha256'];folder=OUT/'depths'/source;assert (folder/'alignment.json').exists();mesh=o.io.read_triangle_mesh(base);mesh.compute_vertex_normals();v=np.asarray(mesh.vertices);normal=np.asarray(mesh.vertex_normals);left=[j for j,n in enumerate(NAMES) if n.startswith('left/')];centers=C['poses'][left,:3,3];tree=cKDTree(centers);data={j:dict(np.load(folder/f'{j:03d}.npz')) for j in left};delta=np.zeros(len(v),'float32');accepted=np.zeros(len(v),bool)
    for start in range(0,len(v),120000):
        qv=v[start:start+120000];qn=normal[start:start+120000];_,near=tree.query(qv,k=6,workers=2);samples=np.full((len(qv),44 if all_views else 6),np.nan,'float32')
        if all_views:near=np.broadcast_to(np.arange(44),(len(qv),44))
        for k in range(samples.shape[1]):
            for n in np.unique(near[:,k]):
                ix=np.flatnonzero(near[:,k]==n);j=left[n];z=data[j];P=z['pose'];K=z['K'];q=(qv[ix]-P[:3,3])@P[:3,:3];uv=q[:,:2]/np.maximum(q[:,2:],1e-8)*[K[0,0],K[1,1]]+K[:2,2];h,w=z['depth'].shape;inside=(q[:,2]>1)&(uv[:,0]>=2)&(uv[:,0]<w-3)&(uv[:,1]>=2)&(uv[:,1]<h-3);x=uv[:,0].astype('float32')[None];y=uv[:,1].astype('float32')[None]
                d=remap(z['depth'],x,y);valid=remap((z['depth']>1).astype('float32'),x,y)>.99;a=qn[ix]@P[:3,2];res=d-q[:,2];okay=inside&valid&(np.abs(a)>.25)&(np.abs(res)<.3+.015*q[:,2]);shift=res/np.where(np.abs(a)>.25,a,1);okay&=np.abs(shift)<.3;samples[ix[okay],k]=shift[okay]
        with __import__('warnings').catch_warnings():
            __import__('warnings').simplefilter('ignore');med=np.nanmedian(samples,axis=1);support=np.sum(np.isfinite(samples)&(np.abs(samples-med[:,None])<.08),axis=1)
        good=(support>=3)&np.isfinite(med);delta[start:start+len(qv)]=np.where(good,np.clip(med,-.3,.3),0);accepted[start:start+len(qv)]=good
    # Triangle-neighbor smoothing of supported normal displacements, never a stair template.
    tri=np.asarray(mesh.triangles);supported=accepted[tri].all(1)
    for _ in range(2):
        means=delta[tri].mean(1);sums=np.zeros(len(v));counts=np.zeros(len(v))
        for k in range(3):sums+=np.bincount(tri[:,k],weights=means*supported,minlength=len(v));counts+=np.bincount(tri[:,k],weights=supported,minlength=len(v))
        delta=np.where(accepted,.7*delta+.3*np.divide(sums,counts,out=np.zeros_like(sums),where=counts>0),0).astype('float32')
    moved=v+.5*delta[:,None]*normal;mesh.vertices=o.utility.Vector3dVector(moved);mesh.compute_vertex_normals();dest=OUT/'models'/('best_mesh_'+source+('_allviews' if all_views else ''));dest.mkdir(parents=True,exist_ok=True);assert o.io.write_triangle_mesh(str(dest/'surface.ply'),mesh);save(dest/'construction.json',{'method':dest.name,'base':base,'base_sha256':record['selected_mesh_sha256'],'camera':str(CAM),'source_depth':source,'LiDAR_used':False,'PatchMatch_used':False,'topology_preserved':True,'holes_filled':False,'triangles':len(tri),'accepted_vertices':int(accepted.sum()),'moved_over1mm':int((np.abs(.5*delta)>.001).sum()),'max_move_m':float(np.max(np.abs(.5*delta))),'rule':('At least3 ofALL44 RGB timestamps' if all_views else 'At least3 of6 nearest RGB timestamps')+' agree within8cm normal shift; normal derivative>.25; shift<30cm;2 smoothing passes; half-strength. Fixed before this batch sensor evaluation.'});print('DEFORMED',source,int(accepted.sum()),len(v),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',choices=['response_gp','map_dense','map_sparse_gp']);p.add_argument('--all-views',action='store_true');a=p.parse_args();run(a.source,a.all_views)
