#!/usr/bin/env python3
"""Controlled follow-up of the best RGB-only pipeline. LiDAR evaluation is separate."""
from pathlib import Path
import argparse,json,struct,subprocess,time,hashlib
import numpy as np,open3d as o3d
from scipy.spatial import cKDTree
from rgb_research_common import ROOT,OUT as PREV,IMAGES,save,sha

OUT=ROOT/'experiments/rgb_followup_20261124'
CASES={
 'support1':dict(support=1,voxel=.06,free=1,holes=10,refine=True,label='다른 view 지지 조건 완화'),
 'support3':dict(support=3,voxel=.06,free=1,holes=10,refine=True,label='다른 view 지지 조건 강화'),
 'voxel4cm':dict(support=2,voxel=.04,free=1,holes=10,refine=True,label='점 중복 제거 간격 6cm에서 4cm'),
 'free0':dict(support=2,voxel=.06,free=0,holes=10,refine=True,label='free space support 비활성화'),
 'no_refine':dict(support=2,voxel=.06,free=1,holes=10,refine=False,label='photometric mesh refinement 제외'),
 'holes50':dict(support=2,voxel=.06,free=1,holes=50,refine=True,label='작은 구멍 닫기 10에서 50 edges'),
}

def init():
    for p in [OUT,OUT/'models',OUT/'logs']:p.mkdir(exist_ok=True,parents=True)
    if not (OUT/'design.json').exists():
        save(OUT/'design.json',{'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'purpose':'One-variable experiments around previous best; assess accuracy versus coverage, record failures.','baseline':str(PREV/'models/roma_denseBA_graphcut/surface.ply'),'baseline_sha256':sha(PREV/'models/roma_denseBA_graphcut/surface.ply'),'common_inputs':'Same RGB 88 photos, dense BA cameras, RoMa v2 matches and precomputed multi-ray depths. NIR/LiDAR excluded.','baseline_parameters':dict(support=2,voxel=.06,free=1,holes=10,refine=True),'cases':CASES,'evaluation':'Original student-hall scene, already exposed exploratory evaluation. Freeze all variants first. No LiDAR input to reconstruction or scale/pose fitting.','caveat':'close-holes is an OpenMVS mesh-boundary edge-count threshold, not centimetres. All changes are engineering/research experiments, not claimed algorithm novelty.'})

def view_order():
    result={}
    with (PREV/'dense_bundle/sparse/images.bin').open('rb') as f:
        count=struct.unpack('<Q',f.read(8))[0]
        for j in range(count):
            f.read(64);name=bytearray()
            while True:
                b=f.read(1)
                if b==b'\0':break
                name+=b
            n=struct.unpack('<Q',f.read(8))[0];f.seek(n*24,1);result[name.decode()]=j
    return result

def cloud(support,voxel):
    if support==2 and voxel==.06 and (PREV/'dense_graphcut/points.ply').exists():return PREV/'dense_graphcut/points.ply'
    target=OUT/f'points_s{support}_v{voxel:.2f}.ply'
    if target.exists():return target
    c=np.load(PREV/'dense_bundle/cameras.npz');names=c['names'].tolist();order=view_order();data={int(p.stem):dict(np.load(p)) for p in (PREV/'ray_depth_dense/multi').glob('*.npz')};occupied=set();records=[];counts=[]
    for j,z in sorted(data.items()):
        d=z['depth'];K=z['K'];P=z['pose'];yy,xx=np.indices(d.shape);good=(d>1)&(xx%2==0)&(yy%2==0);y,x=np.where(good);depth=d[good];q=np.c_[(x-K[0,2])/K[0,0]*depth,(y-K[1,2])/K[1,1]*depth,depth];world=q@P[:3,:3].T+P[:3,3]
        neigh=sorted([k for k in data if k!=j],key=lambda k:np.linalg.norm(data[k]['pose'][:3,3]-P[:3,3]))[:8];supports=np.zeros((len(world),len(neigh)),bool)
        for ki,k in enumerate(neigh):
            v=data[k];Q=(world-v['pose'][:3,3])@v['pose'][:3,:3];kk=v['K'];u=Q[:,:2]/np.maximum(Q[:,2:],.01)*[kk[0,0],kk[1,1]]+kk[:2,2];h,w=v['depth'].shape;inside=(Q[:,2]>1)&(u[:,0]>=0)&(u[:,0]<w)&(u[:,1]>=0)&(u[:,1]<h);ui=np.clip(np.rint(u[:,0]).astype(int),0,w-1);vi=np.clip(np.rint(u[:,1]).astype(int),0,h-1);sample=v['depth'][vi,ui];supports[:,ki]=inside&(sample>0)&(np.abs(Q[:,2]-sample)<(.1+.03*Q[:,2]))
        kept=0
        for a in np.flatnonzero(supports.sum(1)>=support):
            key=tuple(np.floor(world[a]/voxel).astype(int))
            if key in occupied:continue
            occupied.add(key);views=sorted([order[names[j]]]+[order[names[neigh[k]]] for k in np.flatnonzero(supports[a])]);normal=P[:3,3]-world[a];normal/=np.linalg.norm(normal);rgb=z['rgb'][y[a],x[a]]
            records.append(struct.pack('<fffBBBfffB',*world[a],*rgb,*normal,len(views))+np.array(views,dtype='<u4').tobytes()+struct.pack('<B',len(views))+np.ones(len(views),dtype='<f4').tobytes());kept+=1
        counts.append({'view':j,'kept':kept});print('POINTS',support,voxel,j,kept,flush=True)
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
    with target.open('wb') as f:
        f.write(header.encode())
        for rec in records:f.write(rec)
    save(target.with_suffix('.json'),{'points':len(records),'support':support,'voxel_m':voxel,'views':counts,'LiDAR_used':False});return target

def run(case):
    init();config=CASES[case];folder=OUT/case;folder.mkdir(exist_ok=True);target=OUT/'models'/case;target.mkdir(exist_ok=True)
    if (target/'reconstruction.json').exists():return
    (folder/'colmap').mkdir(exist_ok=True)
    if not (folder/'colmap/images').exists():(folder/'colmap/images').symlink_to(IMAGES,target_is_directory=True)
    points=cloud(config['support'],config['voxel']);stages=[]
    def command(label,args):
        t=time.time()
        with (OUT/'logs'/f'{case}_{label}.log').open('w') as f:p=subprocess.run([str(x) for x in args],stdout=f,stderr=subprocess.STDOUT)
        stages.append({'stage':label,'command':[str(x) for x in args],'exit':p.returncode,'seconds':time.time()-t});save(folder/'commands.json',stages);print('STAGE',case,label,p.returncode,round(time.time()-t,1),flush=True)
        assert p.returncode==0
    b=ROOT/'third_party/openmvs';scene=PREV/'dense_graphcut/scene.mvs'
    if case=='no_refine':source=PREV/'dense_graphcut/mesh.ply'
    else:
        command('mesh',[b/'ReconstructMesh','-i',scene,'-p',points,'-o',folder/'mesh.mvs','-w',folder,'--max-threads','3','--close-holes',config['holes'],'--smooth','1','--free-space-support',config['free'],'--crop-to-roi','0'])
        source=folder/'mesh.ply'
        if config['refine']:
            command('refine',[b/'RefineMesh','-i',scene,'--mesh-file',source,'-o',folder/'refined.mvs','-w',folder,'--max-threads','3','--resolution-level','1','--min-resolution','640','--max-views','8','--decimate','1','--close-holes',config['holes'],'--ensure-edge-size','0','--scales','2','--gradient-step','10.02','--archive-type','2']);source=folder/'refined.ply'
    mesh=o3d.io.read_triangle_mesh(str(source));assert len(mesh.triangles)>0 and np.isfinite(np.asarray(mesh.vertices)).all()
    pc=o3d.io.read_point_cloud(str(points));_,ids=cKDTree(np.asarray(pc.points)).query(np.asarray(mesh.vertices),workers=3);mesh.vertex_colors=o3d.utility.Vector3dVector(np.asarray(pc.colors)[ids]);mesh.compute_vertex_normals();o3d.io.write_triangle_mesh(str(target/'surface.ply'),mesh)
    save(target/'reconstruction.json',{'method':case,'config':config,'camera':str(PREV/'dense_bundle/cameras.npz'),'RGB_points':len(pc.points),'triangles':len(mesh.triangles),'commands':stages,'LiDAR_used':False});print('DONE',case,len(mesh.triangles),flush=True)

def freeze():
    init();assert all((OUT/'models'/case/'reconstruction.json').exists() for case in CASES)
    assert not (OUT/'frozen_models.json').exists()
    records=[]
    for case in CASES:
        path=OUT/'models'/case/'surface.ply';records.append({'method':case,'mesh':str(path),'sha256':sha(path),'camera':str(PREV/'dense_bundle/cameras.npz'),'camera_sha256':sha(PREV/'dense_bundle/cameras.npz')})
    save(OUT/'frozen_models.json',{'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'design_sha256':sha(OUT/'design.json'),'script_sha256':sha(Path(__file__)),'models':records});print('FROZEN',len(records),flush=True)

def evaluate():
    import rgb_quality_evaluate as legacy
    frozen=json.loads((OUT/'frozen_models.json').read_text());assert frozen['design_sha256']==sha(OUT/'design.json')
    legacy.OUT=PREV;legacy.RAW=ROOT/'data/extracted/01-26-15-41-24';c=dict(np.load(PREV/'dense_bundle/cameras.npz'));cal=np.load(legacy.RAW/'calibration.npz');c['K']=np.array([cal['mtx_left' if n.startswith('left/') else 'mtx_right'] for n in c['names']]);rows=legacy.reference(c)
    results=[];(OUT/'evaluation').mkdir(exist_ok=True)
    for rec in frozen['models']:
        assert sha(rec['mesh'])==rec['sha256'];mesh=o3d.io.read_triangle_mesh(rec['mesh']);scene=o3d.t.geometry.RaycastingScene(nthreads=3);scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh));ee=[];hh=[];ff=[];ss=[];per=[]
        for row in rows:
            t=scene.cast_rays(o3d.core.Tensor(row['rays']),nthreads=3)['t_hit'].numpy();hit=np.isfinite(t);err=np.where(hit,np.abs(t-row['distance']),np.inf);ee.append(err);hh.append(hit);ff.append(np.full(len(err),row['frame']));ss.append(row['stair']);per.append({'frame':row['frame'],**legacy.metrics(err,hit)})
        e,h,f,s=map(np.concatenate,[ee,hh,ff,ss]);result={'method':rec['method'],'all_views':legacy.metrics(e,h),'student_hall':legacy.metrics(e[f>=20],h[f>=20]),'stair_ROI':legacy.metrics(e[s],h[s]),'per_frame':per};results.append(result);save(OUT/'evaluation'/f'{rec["method"]}.json',result);save(OUT/'evaluation/summary.json',results);print(json.dumps(result['student_hall']|{'method':rec['method']}),flush=True)
        del mesh,scene

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['run','freeze','evaluate']);p.add_argument('--case',choices=list(CASES));a=p.parse_args()
    if a.stage=='run':run(a.case)
    else:globals()[a.stage]()
