"""Boundary-constrained metric surface patches, with RGB-only validation.

Unlike the previous plane trials, the unknown is a curved height field. Its
boundary comes from the retained RGB mesh, not a hand-inserted stair or plane.
"""
import argparse,json,numpy as np,cv2,open3d as o
from scipy import sparse,ndimage
from scipy.sparse.linalg import spsolve
from rgb_hole_revisit_common import OUT,C,CAM,NAMES,BASE,PRECISE,save,sha

def solve(height,unknown,method,prior=None,weight=None):
    h,w=height.shape;valid=~unknown&np.isfinite(height)
    # Fill outside-of-footprint context only to set distant crop boundary values.
    # Original holes remain unknown and are solved rather than copied.
    nearest=ndimage.distance_transform_edt(~valid,return_distances=False,return_indices=True)
    filled=np.where(valid,height,height[tuple(nearest)])
    yy,xx=np.indices((h,w));unknown=unknown.copy();unknown[[0,-1],:]=False;unknown[:,[0,-1]]=False
    n=h*w;L=sparse.diags([-np.ones(n-w),-np.ones(n-1),np.full(n,4.),-np.ones(n-1),-np.ones(n-w)],[-w,-1,0,1,w],shape=(n,n),format='lil')
    # Do not wrap left and right image boundaries together.
    for y in range(1,h):L[y*w,y*w-1]=0;L[y*w-1,y*w]=0
    L=L.tocsr();Q=L if method=='harmonic' else (L.T@L).tocsr();u=np.flatnonzero(unknown.ravel());known=np.flatnonzero(~unknown.ravel());v=filled.ravel().astype(float);A=Q[u][:,u].tocsc();rhs=-(Q[u][:,known]@v[known])
    if method=='screened':
        p=np.asarray(prior).ravel()[u];weight=np.asarray(weight).ravel()[u];weight=np.where(np.isfinite(p),weight,0);p=np.nan_to_num(p);A=A+sparse.diags(weight);rhs+=weight*p
    if len(u):v[u]=spsolve(A,rhs)
    return v.reshape(h,w)

def crop_solve(height,mask,method,prior,weight,pad=15):
    yy,xx=np.where(mask);y0=max(0,yy.min()-pad);y1=min(len(height),yy.max()+pad+1);x0=max(0,xx.min()-pad);x1=min(height.shape[1],xx.max()+pad+1);crop=height[y0:y1,x0:x1].copy();target=mask[y0:y1,x0:x1];unknown=~np.isfinite(crop)|target;crop[target]=np.nan
    out=solve(crop,unknown,method,prior[y0:y1,x0:x1],weight[y0:y1,x0:x1]);return (slice(y0,y1),slice(x0,x1)),out

def load():
    a=dict(np.load(OUT/'chart_audit.npz'));m=dict(np.load(OUT/'measured_chart.npz'));p=dict(np.load(OUT/'prior_chart.npz'));h=np.where(a['valid'],a['height'],np.nan);prior=p['height'];weight=.01*np.clip(p['support']/4,0,1)/(1+np.nan_to_num(p['spread'],nan=10)**2);weight[p['support']<2]=0
    return a,m,h,prior,weight

def validation():
    a,m,h,p,w=load();reliable=np.isfinite(m['height'])&(m['support']>=2)&(m['spread']<.3)&a['valid']&(a['up']>.7)&(np.abs(m['height']-h)<.35);rng=np.random.default_rng(20261211);yy,xx=np.where(reliable);candidates=rng.permutation(len(yy));centers=[]
    for k in candidates:
        y,x=yy[k],xx[k]
        if not (100<y<650 and 25<x<len(a['xs'])-25):continue
        if any((x-b)**2+(y-c)**2<35**2 for c,b in centers):continue
        centers.append((int(y),int(x)))
        if len(centers)==12:break
    rows=[]
    for width in [1.2,2.4]:
        for i,(y,x) in enumerate(centers):
            radius=int(round(width/float(a['res'])/2));mask=np.zeros(h.shape,bool);mask[y-radius:y+radius+1,x-radius:x+radius+1]=True;target=mask&reliable
            if target.sum()<15:continue
            row={'width_m':width,'center_yx':[y,x],'RGB_targets':int(target.sum()),'methods':{}}
            for method in ['harmonic','biharmonic','screened']:
                sl,out=crop_solve(h,mask,method,p,w);gt=m['height'][sl];sel=target[sl];err=np.abs(out[sel]-gt[sel]);row['methods'][method]={'median_cm':float(np.median(err)*100),'mean_cm':float(err.mean()*100)}
            rows.append(row)
    summary={}
    for method in ['harmonic','biharmonic','screened']:
        summary[method]={'median_of_block_median_cm':float(np.median([r['methods'][method]['median_cm'] for r in rows])),'mean_of_block_mean_cm':float(np.mean([r['methods'][method]['mean_cm'] for r in rows]))}
    save(OUT/'RGB_hide_recover.json',{'definition':'Contiguous metric-chart blocks removed from all current mesh-height inputs. Targets are direct triangulated RGB heights with>=2 timestamps and inter-view spread<30cm. RGB photos, historical camera estimates and the already predicted RGB prior remain. Development diagnostic, not independent ground truth.','blocks':rows,'summary':summary});print('RGB_HIDE_RECOVER',summary,flush=True)

def complete():
    a,m,h,prior,weight=load();rows=json.loads((OUT/'audit.json').read_text())['regions'];outputs={k:np.full(h.shape,np.nan,'float32') for k in ['harmonic','biharmonic','screened']};uncertainty=np.full(h.shape,np.nan,'float32');allowed=np.zeros(h.shape,bool);records=[]
    for row in rows:
        if row['upward_boundary_fraction']<.7 or row['boundary_samples']<30 or row['max_distance_to_boundary_m']>3:continue
        rid=row['region'];target=(a['labels']==rid)&a['void'];pred={}
        for method in outputs:
            sl,z=crop_solve(h,target,method,prior,weight);pred[method]=z[target[sl]];outputs[method][target]=pred[method]
        spread=np.ptp(np.array(list(pred.values())),axis=0);uncertainty[target]=spread;allowed|=target
        records.append({**row,'cross_method_median_spread_cm':float(np.median(spread)*100),'cross_method_max_spread_cm':float(spread.max()*100)})
    np.savez_compressed(OUT/'completed_charts.npz',**outputs,uncertainty=uncertainty,allowed=allowed)
    save(OUT/'completion_regions.json',records);print('COMPLETION_FIELDS',len(records),'cells',int(allowed.sum()),'median disagreement',float(np.nanmedian(uncertainty)),flush=True)

def patches():
    a,m,h,prior,weight=load();z=np.load(OUT/'completed_charts.npz');chart=np.load(OUT/'RGB_chart.npz');A,origin=chart['axes'],chart['origin'];allowed=z['allowed'];u=z['uncertainty'];res=float(a['res']);gx,gz=np.meshgrid(a['xs'],a['zs']);baseline=o.io.read_triangle_mesh(str(BASE));scene=o.t.geometry.RaycastingScene(nthreads=3);scene.add_triangles(o.t.geometry.TriangleMesh.from_legacy(baseline))
    source={j:dict(np.load(PRECISE/f'{j:03d}.npz')) for j in range(0,88,2)}
    for name,method,tolerance,visibility_gate in [('harmonic','harmonic',.5,False),('biharmonic','biharmonic',.5,False),('screened','screened',.5,False),('rgb_guarded','screened',.3,True)]:
        target=allowed&(u<tolerance)&np.isfinite(z[method]);height=np.where(target,z[method],h);grid=np.stack((gx,height,gz),-1);world=grid@A.T+origin;H,W=h.shape;ids=np.arange(H*W).reshape(H,W);tri=np.stack([np.stack([ids[:-1,:-1],ids[:-1,1:],ids[1:,:-1]],-1),np.stack([ids[:-1,1:],ids[1:,1:],ids[1:,:-1]],-1)],axis=-2).reshape(-1,3);v=world.reshape(-1,3);flag=target.ravel()[tri].any(1)&np.isfinite(v[tri]).all((1,2));tri=tri[flag];vv=v[tri];edge=np.maximum.reduce([np.linalg.norm(vv[:,a]-vv[:,b],axis=1) for a,b in [(0,1),(1,2),(2,0)]]);normal=np.cross(vv[:,1]-vv[:,0],vv[:,2]-vv[:,0]);up=np.abs(normal@A[:,1])/np.maximum(np.linalg.norm(normal,axis=1),1e-8);tri=tri[(edge<.6)&(up>.3)];centers=v[tri].mean(1);count=np.zeros(len(tri),'uint8');conflict=np.zeros(len(tri),'uint8');new_visible=np.zeros(len(tri),'uint8')
        for j,b in source.items():
            P=b['pose'];K=b['K'];q=(centers-P[:3,3])@P[:3,:3];uv=q[:,:2]/np.maximum(q[:,2:],1e-8)*[K[0,0],K[1,1]]+K[:2,2];hh,ww=b['depth'].shape;inside=(q[:,2]>1)&(q[:,2]<45)&(uv[:,0]>=1)&(uv[:,0]<ww-2)&(uv[:,1]>=1)&(uv[:,1]<hh-2);ix=np.rint(uv).astype(int);ix[:,0]=np.clip(ix[:,0],0,ww-1);ix[:,1]=np.clip(ix[:,1],0,hh-1);known=b['measured'][ix[:,1],ix[:,0]].astype(bool);dep=b['depth'][ix[:,1],ix[:,0]];conflict+=inside&known&(dep>1)&(q[:,2]<dep-.2-.01*dep)
            delta=centers-P[:3,3];dist=np.linalg.norm(delta,axis=1);rays=np.c_[np.broadcast_to(P[:3,3],delta.shape),delta/np.maximum(dist[:,None],1e-8)].astype('float32');hit=scene.cast_rays(o.core.Tensor(rays),nthreads=3)['t_hit'].numpy();visible=inside&(~np.isfinite(hit)|(hit>dist-.2));count+=visible;new_visible+=inside&(~np.isfinite(hit)|(hit>dist+.2))
        keep=(conflict<2)&(count>=2)
        if visibility_gate:keep&=new_visible>=2
        tri=tri[keep];patch=o.geometry.TriangleMesh(o.utility.Vector3dVector(v),o.utility.Vector3iVector(tri));patch.remove_unreferenced_vertices();patch.compute_vertex_normals();dest=OUT/'models'/name;dest.mkdir(parents=True,exist_ok=True);o.io.write_triangle_mesh(str(dest/'patch.ply'),patch);save(dest/'construction.json',{'method':name,'baseline':str(BASE),'baseline_sha256':sha(BASE),'patch_triangles':len(patch.triangles),'patch_vertices':len(patch.vertices),'predicted_chart_area_m2':float(target.sum()*res*res),'camera':str(CAM),'LiDAR_used':False,'PatchMatch_used':False,'cross_method_max_disagreement_m':tolerance,'RGB_check':'At least2 left capture viewpoints unoccluded; reject>=2 direct-RGB depth free-space conflicts. Guarded variant also needs>=2 cameras where old mesh was missing or behind the new patch. This is an inference, not measured truth.','uncertainty_note':'Agreement among three smoothers is not calibrated posterior accuracy.'});print('PATCH',name,len(tri),float(target.sum()*res*res),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['validation','complete','patches']);a=p.parse_args();globals()[a.stage]()
