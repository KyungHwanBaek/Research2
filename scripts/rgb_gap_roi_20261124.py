#!/usr/bin/env python3
"""Inspect and reconstruct the left planter gap with RGB evidence only.

Raw camera rays and stereo calibration are the only metric reconstruction input.
LiDAR is confined to evaluate(), after all candidate geometries are hashed.
"""
import argparse,json,struct,subprocess,time,os,sys,hashlib
from pathlib import Path
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/rgb_gap_roi_20261124'
DELIVERY=ROOT/'outputs/rgb_gap_roi_20261124'
PREV=ROOT/'experiments/rgb_research_20261124'
FOLLOW=ROOT/'experiments/rgb_followup_20261124'
IMAGES=ROOT/'experiments/student_hall_refinement_20261027/sfm_full/images'
CAMERA=PREV/'dense_bundle/cameras.npz'
BASE_POINTS=FOLLOW/'points_s1_v0.06.ply'
BASE_MESH=FOLLOW/'models/support1/surface.ply'
CASES=['raw_visibility','crop_multi','crop_pair']


def save(p,obj):p.write_text(json.dumps(obj,ensure_ascii=False,indent=2))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
    return h.hexdigest()
def axes():
    z=np.load(OUT/'RGB_axes.npz');return z['axes'],z['origin']
def inside(world,core=False):
    A,C=axes();q=(world-C)@A
    lo,hi=([-11.5,.5,25],[-7,4.5,34]) if core else ([-12.5,.2,23],[-5.5,4.5,38])
    return np.all((q>=lo)&(q<=hi),axis=1)
def init():
    for p in [OUT,OUT/'logs',OUT/'models',OUT/'crops',DELIVERY,DELIVERY/'assets']:p.mkdir(parents=True,exist_ok=True)
    if (OUT/'design.json').exists():return
    save(OUT/'design.json',{
        'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        'question':'Can RGB correspondences recover the user-marked left planter gap, without replacing it by an arbitrary plane?',
        'region_definition':'Approximate correspondence of screenshot to RGB-only metric reconstruction, local axes from RGB building vertical lines and camera trajectory. Left planter/vegetation between building and stair. No LiDAR point coordinates used in region or surface construction.',
        'ROI_core_local_xyz_m':[[-11.5,.5,25],[-7,4.5,34]],
        'augmentation_context_local_xyz_m':[[-12.5,.2,23],[-5.5,4.5,38]],
        'inputs':'Existing RGB88-only dense BA poses, official RoMa v2 full-image flows, new high-resolution RGB crops. NIR and LiDAR excluded.',
        'baseline':'Existing support1 mesh and its 556196 RGB points, never overwritten.',
        'variants':{
            'raw_visibility':'Existing multi-ray depths, retain locally when >=2 other original RGB correspondences agree; use left and right visibility rather than requiring other left depth maps to be nonempty.',
            'crop_multi':'New left-planter image crops, RoMa fast512 bidirectional, +1/+2 temporal and same-time stereo; >=2 other rays consensus; same 6cm point voxel.',
            'crop_pair':'Same crop flows; best pair with >=0.5deg triangulation, overlap>0.8, cycle<1px, reprojection<2px, depth sigma<0.6m and at least one temporal agreeing view. Deliberately weaker support.'},
        'crop_geometry':'Project RGB-derived context box at height0.2..4.5m, add60 native pixels, clip to image; left/right frames20..30 if crop >=160x100.',
        'triangulation':'384 crop grid sampled every2px, overlap>0.7, cycle<1.5 at512 crop, angle>0.3deg, native reprojection<2.5px, depth1..60m, sigma<1m; multi-ray tolerance0.1+0.03z.',
        'surface':'Append RGB points with explicit camera visibility; existing cloud unchanged. OpenMVS graph cut free-space1, hole boundary10, smooth1; identical photo-refine gradient10.02.',
        'evaluation':'Original student-hall exploratory ROI, already exposed overall LiDAR scores and user screenshot. Freeze all variants before this ROI evaluation; no ICP/scale/extrinsic fitting. Report raw-return counts, missing penalty1m and false-front intersections. No sensor return means no direct accuracy verification there.',
        'display_metric':'Top-down ray coverage only in RGB-derived local box at height0.5..4.5m. This measures displayed surface coverage, not correctness or full-space reconstruction rate.'})


def prepare():
    init();c=np.load(CAMERA);A,C=axes();corners=np.array([[x,y,z] for x in [-12.5,-5.5] for y in [.2,4.5] for z in [23,38]])@A.T+C
    metadata={}
    for j,name in enumerate(c['names'].tolist()):
        frame=int(Path(name).stem)
        if frame<20 or frame>30:continue
        P,K=c['poses'][j],c['K'][j];q=(corners-P[:3,3])@P[:3,:3];q=q[q[:,2]>1]
        uv=q[:,:2]/q[:,2:]*[K[0,0],K[1,1]]+K[:2,2]
        x0,y0=np.maximum(0,np.floor(uv.min(0)-60)).astype(int);x1,y1=np.minimum([1440,1080],np.ceil(uv.max(0)+60)).astype(int)
        if x1-x0<160 or y1-y0<100:continue
        im=cv2.imread(str(IMAGES/name));target=OUT/'crops'/f'{j:03d}.png';cv2.imwrite(str(target),im[y0:y1,x0:x1]);metadata[j]={'name':name,'frame':frame,'rect':[int(x0),int(y0),int(x1),int(y1)]}
    pairs=[];lookup={v['name']:j for j,v in metadata.items()}
    for j,r in metadata.items():
        if not r['name'].startswith('left/'):continue
        for n,kind in [('right/'+Path(r['name']).name,'stereo')]+[(f'left/{r["frame"]+d:06d}.png','temporal') for d in [1,2]]:
            if n in lookup:pairs.append([j,lookup[n],kind])
    save(OUT/'crop_protocol.json',{'crops':metadata,'pairs':pairs});print('CROPS',len(metadata),'PAIRS',len(pairs),flush=True)


def infer():
    init();os.environ['TORCH_HOME']=str(PREV/'torch_cache');sys.path[:0]=[str(ROOT/'third_party/roma_v2/src'),str(ROOT/'experiments/student_hall_imageonly_20261106/deps')]
    import torch
    from romav2 import RoMaV2
    torch.set_num_threads(3);assert torch.backends.mps.is_available()
    model=RoMaV2(RoMaV2.Cfg(setting='fast',compile=False));model.bidirectional=True
    folder=OUT/'crop_matches';folder.mkdir(exist_ok=True)
    for a,b,kind in json.loads((OUT/'crop_protocol.json').read_text())['pairs']:
        p=folder/f'{a:03d}_{b:03d}.npz'
        if p.exists():continue
        t=time.time();pred=model.match(OUT/'crops'/f'{a:03d}.png',OUT/'crops'/f'{b:03d}.png');arr={}
        for k in ['warp_AB','warp_BA','overlap_AB','overlap_BA']:
            arr[k]=pred[k].detach().float().cpu().numpy().astype('float16')
        np.savez_compressed(p,**arr,a=a,b=b,kind=kind);del pred;torch.mps.empty_cache();print('CROP_MATCH',a,b,round(time.time()-t,2),flush=True)
    save(OUT/'crop_inference.json',{'model':'official RoMa v2 2.0.1 fast512 MPS','pairs':len(list(folder.glob('*.npz'))),'LiDAR_used':False})


def order():
    result={}
    with (PREV/'dense_bundle/sparse/images.bin').open('rb') as f:
        for j in range(struct.unpack('<Q',f.read(8))[0]):
            f.read(64);n=bytearray()
            while True:
                b=f.read(1)
                if b==b'\0':break
                n+=b
            k=struct.unpack('<Q',f.read(8))[0];f.seek(k*24,1);result[n.decode()]=j
    return result


def warp_sample(z,j,uv,rectA,rectB):
    a=int(z['a']);direction='AB' if j==a else 'BA';reverse='BA' if j==a else 'AB';rA=np.array(rectA);rB=np.array(rectB);whA=rA[2:]-rA[:2];whB=rB[2:]-rB[:2]
    grid=(uv-rA[:2]+.5)/whA*512-.5
    def remap(ar,xy):
        # OpenCV limits each output dimension to <32767. A flattened 384-grid
        # exceeds that limit, so sample bounded chunks without changing pixels.
        pieces=[]
        for start in range(0,len(xy),16000):
            part=xy[start:start+16000]
            pieces.append(cv2.remap(ar.astype('float32'),part[:,0].astype('float32').reshape(-1,1),part[:,1].astype('float32').reshape(-1,1),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=9).reshape(len(part),-1))
        return np.concatenate(pieces)
    flow=remap(z['warp_'+direction][0],grid);overlap=remap(z['overlap_'+direction][0,:,:,0],grid).ravel();uvB=rB[:2]+(flow+1)*whB/2-.5
    back=remap(z['warp_'+reverse][0],(flow+1)*256-.5);cycle=np.linalg.norm((back+1)*256-(grid+.5),axis=1)
    return uvB,overlap,cycle


def ray(uv,K,P):
    v=np.c_[(uv-K[:2,2])/[K[0,0],K[1,1]],np.ones(len(uv))]@P[:3,:3].T
    return v/np.linalg.norm(v,axis=1)[:,None]


def crop_points(case):
    c=np.load(CAMERA);protocol=json.loads((OUT/'crop_protocol.json').read_text());meta={int(k):v for k,v in protocol['crops'].items()};flows={}
    for p in (OUT/'crop_matches').glob('*.npz'):
        z=dict(np.load(p));flows[(int(z['a']),int(z['b']))]=z
    result=[];report=[]
    for j,m in meta.items():
        if not m['name'].startswith('left/'):continue
        x0,y0,x1,y1=m['rect'];yy,xx=np.mgrid[1:384:2,1:384:2];uv=np.c_[x0+(xx.ravel()+.5)/384*(x1-x0)-.5,y0+(yy.ravel()+.5)/384*(y1-y0)-.5]
        P,K=c['poses'][j],c['K'][j];da=ray(uv,K,P);cands=[]
        for (a,b),z in flows.items():
            if j not in (a,b):continue
            k=b if j==a else a;v,conf,cycle=warp_sample(z,j,uv,m['rect'],meta[k]['rect']);B=c['poses'][k];kk=c['K'][k];db=ray(v,kk,B);delta=B[:3,3]-P[:3,3];cos=(da*db).sum(1);den=1-cos*cos;ad=da@delta;bd=db@delta;s=(ad-cos*bd)/np.maximum(den,1e-10);t=cos*s-bd;xyz=(P[:3,3]+s[:,None]*da+B[:3,3]+t[:,None]*db)/2
            qa=(xyz-P[:3,3])@P[:3,:3];qb=(xyz-B[:3,3])@B[:3,:3];pa=qa[:,:2]/np.maximum(qa[:,2:],1e-8)*[K[0,0],K[1,1]]+K[:2,2];pb=qb[:,:2]/np.maximum(qb[:,2:],1e-8)*[kk[0,0],kk[1,1]]+kk[:2,2];err=np.maximum(np.linalg.norm(pa-uv,axis=1),np.linalg.norm(pb-v,axis=1));sigma=np.maximum(s,0)/(np.sqrt(np.maximum(den,1e-10))*np.mean([K[0,0],kk[0,0]]))*1.5
            angle=.5 if case=='crop_pair' else .3;ov=.8 if case=='crop_pair' else .7;cy=1 if case=='crop_pair' else 1.5;er=2 if case=='crop_pair' else 2.5;sg=.6 if case=='crop_pair' else 1
            valid=(conf>ov)&(cycle<cy)&(den>np.sin(np.deg2rad(angle))**2)&(err<er)&(qa[:,2]>1)&(qa[:,2]<60)&(qb[:,2]>1)&(t>0)&(s>0)&(sigma<sg)
            if case=='crop_pair':valid&=str(z['kind'])=='temporal'
            cands.append({'k':k,'depth':qa[:,2],'xyz':xyz,'sigma':sigma,'valid':valid,'ray':db,'uv':v})
        if not cands:continue
        dep=np.array([x['depth'] for x in cands]);sig=np.array([x['sigma'] for x in cands]);valid=np.array([x['valid'] for x in cands]);N=len(uv);seed=np.argmin(np.where(valid,sig,np.inf),axis=0);sd=dep[seed,np.arange(N)];agree=valid&(np.abs(dep-sd)<(.1+.03*sd));support=agree.sum(0)
        if case=='crop_pair':world=np.array([x['xyz'] for x in cands])[seed,np.arange(N)];keep=(support>=1)
        else:
            I=np.eye(3);M=I-da[:,:,None]*da[:,None,:];rhs=M@P[:3,3]
            for i,x in enumerate(cands):
                mat=I-x['ray'][:,:,None]*x['ray'][:,None,:];w=agree[i].astype(float);M+=w[:,None,None]*mat;rhs+=w[:,None]*(mat@c['poses'][x['k'],:3,3])
            world=np.linalg.solve(M+np.eye(3)*1e-10,rhs[...,None])[...,0];q=(world-P[:3,3])@P[:3,:3];keep=(support>=2)&(np.abs(q[:,2]-sd)<(.1+.03*sd))
            # Every retained visibility must explain the final multi-ray point.
            for i,x in enumerate(cands):
                B=c['poses'][x['k']];q=(world-B[:3,3])@B[:3,:3];kk=c['K'][x['k']];v=q[:,:2]/np.maximum(q[:,2:],1e-8)*[kk[0,0],kk[1,1]]+kk[:2,2];agree[i]&=(q[:,2]>1)&(np.linalg.norm(v-x['uv'],axis=1)<2.5)
            q=(world-P[:3,3])@P[:3,:3];source_uv=q[:,:2]/np.maximum(q[:,2:],1e-8)*[K[0,0],K[1,1]]+K[:2,2]
            keep&=(agree.sum(0)>=2)&(q[:,2]>1)&(np.linalg.norm(source_uv-uv,axis=1)<2.5)
        keep&=inside(world);photo=cv2.imread(str(IMAGES/m['name']))[:,:,::-1];qxy=np.rint(uv).astype(int);qxy[:,0]=np.clip(qxy[:,0],0,1439);qxy[:,1]=np.clip(qxy[:,1],0,1079)
        for a in np.flatnonzero(keep):result.append((world[a],photo[qxy[a,1],qxy[a,0]],j,[x['k'] for i,x in enumerate(cands) if agree[i,a]]))
        report.append({'view':j,'name':m['name'],'accepted_context_points':int(keep.sum())});print('CROP_POINTS',case,j,int(keep.sum()),flush=True)
    save(OUT/(case+'_points.json'),{'observations':len(result),'views':report,'LiDAR_used':False});return result


def raw_points():
    c=np.load(CAMERA);names=c['names'].tolist();matches=[]
    for p in (PREV/'dense_matches').glob('*.npz'):
        a,b=map(int,p.stem.split('_'));matches.append((a,b,p))
    result=[];report=[]
    for p in sorted((PREV/'ray_depth_dense/multi').glob('*.npz')):
        j=int(p.stem);z=dict(np.load(p));d,K,P=z['depth'],z['K'],z['pose'];y,x=np.indices(d.shape);ok=(d>1)&(x%2==0)&(y%2==0);y,x=np.where(ok);dd=d[y,x];world=np.c_[(x-K[0,2])/K[0,0]*dd,(y-K[1,2])/K[1,1]*dd,dd]@P[:3,:3].T+P[:3,3];roi=inside(world);world=world[roi];uv=np.c_[(x[roi]+.5)*1440/384-.5,(y[roi]+.5)*1080/384-.5];rgb=z['rgb'][y[roi],x[roi]];views=[[] for _ in world]
        if not len(world):continue
        for a,b,path in matches:
            if j not in (a,b):continue
            k=b if j==a else a;flow=dict(np.load(path));v,conf,cy=warp_sample(flow,j,uv,[0,0,1440,1080],[0,0,1440,1080]);B=c['poses'][k];kk=c['K'][k];q=(world-B[:3,3])@B[:3,:3];pred=q[:,:2]/np.maximum(q[:,2:],1e-8)*[kk[0,0],kk[1,1]]+kk[:2,2];good=(q[:,2]>1)&(conf>.5)&(cy<1.5)&(np.linalg.norm(pred-v,axis=1)<3)
            for a in np.flatnonzero(good):views[a].append(k)
        keep=[a for a,v in enumerate(views) if len(v)>=2]
        for a in keep:result.append((world[a],rgb[a],j,views[a]))
        report.append({'view':j,'context_depth_points':len(world),'accepted':len(keep)});print('RAW_POINTS',j,len(world),len(keep),flush=True)
    save(OUT/'raw_visibility_points.json',{'observations':len(result),'views':report,'LiDAR_used':False});return result


def cloud(case):
    import open3d as o3d
    from scipy.spatial import cKDTree
    c=np.load(CAMERA);names=c['names'].tolist();indices=order();base=o3d.io.read_point_cloud(str(BASE_POINTS));xyz=np.asarray(base.points);occupied={tuple(k) for k in np.floor(xyz/.06).astype(int)};new=raw_points() if case=='raw_visibility' else crop_points(case);records=[];positions=[];colors=[];core=0
    for point,rgb,j,views in new:
        key=tuple(np.floor(point/.06).astype(int))
        if key in occupied:continue
        occupied.add(key);vis=sorted(set([indices[names[j]]]+[indices[names[k]] for k in views]));normal=c['poses'][j,:3,3]-point;normal/=np.linalg.norm(normal)
        records.append(struct.pack('<fffBBBfffB',*point,*rgb,*normal,len(vis))+np.array(vis,dtype='<u4').tobytes()+struct.pack('<B',len(vis))+np.ones(len(vis),dtype='<f4').tobytes());positions.append(point);colors.append(rgb);core+=int(inside(point[None],True)[0])
    target=OUT/(case+'_points.ply')
    with BASE_POINTS.open('rb') as f:
        header=b''
        while not header.endswith(b'end_header\n'):header+=f.readline()
        payload=f.read()
    header=header.decode().replace(f'element vertex {len(xyz)}',f'element vertex {len(xyz)+len(records)}')
    with target.open('wb') as f:
        f.write(header.encode());f.write(payload)
        for row in records:f.write(row)
    np.savez(OUT/(case+'_additions.npz'),points=np.array(positions).reshape(-1,3),rgb=np.array(colors).reshape(-1,3))
    save(OUT/(case+'_cloud.json'),{'baseline_points':len(xyz),'added_points':len(records),'added_core_points':core,'point_voxel_m':.06,'LiDAR_used':False});print('ADDED',case,len(records),'CORE',core,flush=True);return target


def reconstruct(case):
    init();folder=OUT/case;folder.mkdir(exist_ok=True);dest=OUT/'models'/case;dest.mkdir(exist_ok=True)
    if (dest/'reconstruction.json').exists():return
    points=cloud(case);b=ROOT/'third_party/openmvs';stages=[];scene=PREV/'dense_graphcut/scene.mvs'
    commands=[('mesh',[b/'ReconstructMesh','-i',scene,'-p',points,'-o',folder/'mesh.mvs','-w',folder,'--max-threads','3','--close-holes','10','--smooth','1','--free-space-support','1','--crop-to-roi','0']),
              ('refine',[b/'RefineMesh','-i',scene,'--mesh-file',folder/'mesh.ply','-o',folder/'refined.mvs','-w',folder,'--max-threads','3','--resolution-level','1','--min-resolution','640','--max-views','8','--decimate','1','--close-holes','10','--ensure-edge-size','0','--scales','2','--gradient-step','10.02','--archive-type','2'])]
    for label,args in commands:
        t=time.time()
        with (OUT/'logs'/f'{case}_{label}.log').open('w') as log:p=subprocess.run([str(x) for x in args],stdout=log,stderr=subprocess.STDOUT)
        stages.append({'stage':label,'command':[str(x) for x in args],'exit':p.returncode,'seconds':time.time()-t});save(folder/'commands.json',stages);print('STAGE',case,label,p.returncode,round(time.time()-t,1),flush=True);assert p.returncode==0
    import open3d as o3d
    from scipy.spatial import cKDTree
    mesh=o3d.io.read_triangle_mesh(str(folder/'refined.ply'));pc=o3d.io.read_point_cloud(str(points));_,ids=cKDTree(np.asarray(pc.points)).query(np.asarray(mesh.vertices),workers=3);mesh.vertex_colors=o3d.utility.Vector3dVector(np.asarray(pc.colors)[ids]);mesh.compute_vertex_normals();o3d.io.write_triangle_mesh(str(dest/'surface.ply'),mesh)
    save(dest/'reconstruction.json',{'method':case,'camera':str(CAMERA),'RGB_points':len(pc.points),'triangles':len(mesh.triangles),'cloud':str(points),'stages':stages,'LiDAR_used':False})


def freeze():
    init();target=OUT/'frozen_models.json';assert not target.exists();rows=[{'method':'baseline','mesh':str(BASE_MESH),'sha256':sha(BASE_MESH)}]
    for case in CASES:
        path=OUT/'models'/case/'surface.ply';assert path.exists();rows.append({'method':case,'mesh':str(path),'sha256':sha(path)})
    save(target,{'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'models':rows,'camera':str(CAMERA),'camera_sha256':sha(CAMERA),'design_sha256':sha(OUT/'design.json'),'script_sha256':sha(Path(__file__))});print('FROZEN',len(rows),flush=True)


def evaluate():
    import open3d as o3d
    import rgb_quality_evaluate as ev
    frozen=json.loads((OUT/'frozen_models.json').read_text());assert sha(CAMERA)==frozen['camera_sha256'];assert sha(OUT/'design.json')==frozen['design_sha256']
    ev.OUT=PREV;ev.RAW=ROOT/'data/extracted/01-26-15-41-24';c=dict(np.load(CAMERA));cal=np.load(ev.RAW/'calibration.npz');c['K']=np.array([cal['mtx_left' if n.startswith('left/') else 'mtx_right'] for n in c['names']]);rows=ev.reference(c);A,C=axes();references=[]
    for r in rows:
        pts=r['rays'][:,:3]+r['distance'][:,None]*r['rays'][:,3:];r['core']=inside(pts,True);r['context']=inside(pts);references.append(r)
    dest=OUT/'evaluation';dest.mkdir(exist_ok=True);summary=[]
    for rec in frozen['models']:
        assert sha(rec['mesh'])==rec['sha256'];mesh=o3d.io.read_triangle_mesh(rec['mesh']);scene=o3d.t.geometry.RaycastingScene(nthreads=3);scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh));ee=[];hh=[];ff=[];cc=[];context=[];front=[];per=[]
        for r in references:
            pred=scene.cast_rays(o3d.core.Tensor(r['rays']),nthreads=3)['t_hit'].numpy();hit=np.isfinite(pred);error=np.where(hit,np.abs(pred-r['distance']),np.inf);ee.append(error);hh.append(hit);ff.append(np.full(len(hit),r['frame']));cc.append(r['core']);context.append(r['context']);front.append(hit&(pred<r['distance']-.5));per.append({'frame':r['frame'],'ROI_returns':int(r['core'].sum()),'ROI_context_returns':int(r['context'].sum())})
        e,h,f,co,ct,fr=map(np.concatenate,[ee,hh,ff,cc,context,front]);result={'method':rec['method'],'student_hall':ev.metrics(e[f>=20],h[f>=20]),'ROI_core':ev.metrics(e[co],h[co]) if co.any() else {'returns':0},'ROI_context':ev.metrics(e[ct],h[ct]) if ct.any() else {'returns':0},'ROI_false_front_percent':float(fr[co].mean()*100) if co.any() else None,'per_frame':per}
        summary.append(result);save(dest/(rec['method']+'.json'),result);save(dest/'summary.json',summary);print(json.dumps(result,ensure_ascii=False)[:850],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','infer','reconstruct','freeze','evaluate']);p.add_argument('--case',choices=CASES);a=p.parse_args()
    if a.stage=='reconstruct':reconstruct(a.case)
    else:globals()[a.stage]()
