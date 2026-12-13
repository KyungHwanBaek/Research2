#!/usr/bin/env python3
"""H3: a piecewise tread/riser prior fitted to RGB geometry and projected edges.

The camera frame is not a gravity frame. Estimate vertical from building lines
before fitting stairs; never infer gravity from the arbitrary SfM world Y axis.
"""
from pathlib import Path
import argparse,json,os
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/rgb_research_matplotlib')
import cv2,numpy as np,open3d as o3d
from scipy.optimize import least_squares,differential_evolution
from scipy.ndimage import distance_transform_edt
from scipy.ndimage import gaussian_filter1d
from rgb_research_common import ROOT,OLD,OUT,IMAGES,initialize,save

def vertical(c):
    names=c['names'].tolist();normals=[];weights=[];rows=[]
    for frame in [0,10,20,26,30,34,38,42]:
        n=f'left/{frame:06d}.png'
        if n not in names:continue
        j=names.index(n);im=cv2.imread(str(IMAGES/n),0);lines=cv2.createLineSegmentDetector().detect(im)[0]
        if lines is None:continue
        for x0,y0,x1,y1 in lines.reshape(-1,4):
            length=np.hypot(x1-x0,y1-y0)
            if length<65 or abs(y1-y0)<4*abs(x1-x0):continue
            l=np.cross([x0,y0,1],[x1,y1,1]);nrm=c['poses'][j,:3,:3]@c['K'][j].T@l;nrm/=np.linalg.norm(nrm)
            normals.append(nrm);weights.append(min(length,250));rows.append([frame,float(x0),float(y0),float(x1),float(y1)])
    normals=np.array(normals);weights=np.array(weights)
    _,_,vt=np.linalg.svd(normals*np.sqrt(weights[:,None]),full_matrices=False);up=vt[-1]
    for _ in range(8):
        e=np.abs(normals@up);w=weights*np.minimum(1,.015/np.maximum(e,1e-9));_,_,vt=np.linalg.svd(normals*np.sqrt(w[:,None]),full_matrices=False);up=vt[-1]
    if up@(-c['poses'][names.index('left/000026.png'),:3,1])<0:up=-up
    return up,rows

def scaffold():
    initialize();folder=OUT/'stair_structure';folder.mkdir(exist_ok=True)
    c=np.load(OLD/'cameras.npz');names=c['names'].tolist();up,lines=vertical(c)
    origin=c['poses'][names.index('left/000026.png'),:3,3]
    direction=c['poses'][names.index('left/000042.png'),:3,3]-origin
    direction-=up*(direction@up);direction/=np.linalg.norm(direction)
    across=np.cross(direction,up);across/=np.linalg.norm(across);axes=np.column_stack((across,up,direction))
    # Region boundaries are selected from RGB photographs, not sensor maps.
    polygons={26:[[.02,.70],[.02,.46],[.42,.36],[.41,.70]],
              34:[[.02,.80],[.02,.56],[.44,.38],[.35,.80]]}
    points=[];colors=[]
    for f,poly in polygons.items():
        j=names.index(f'left/{f:06d}.png');z=dict(np.load(OLD/'mvs_depth'/f'{j:03d}.npz'));d=z['depth'];h,w=d.shape
        mask=np.zeros((h,w),np.uint8);cv2.fillPoly(mask,[np.rint(np.array(poly)*[w,h]).astype('int32')],1)
        y,x=np.indices(d.shape);ok=(mask>0)&(d>1)&(d<45)&(x%3==0)&(y%3==0);yy,xx=np.where(ok);depth=d[ok];K=z['K']
        p=np.column_stack(((xx-K[0,2])/K[0,0]*depth,(yy-K[1,2])/K[1,1]*depth,depth));world=p@z['pose'][:3,:3].T+z['pose'][:3,3]
        points.append(world);colors.append(z['rgb'][ok]/255)
    world=np.concatenate(points);rgb=np.concatenate(colors);local=(world-origin)@axes
    np.savez(folder/'scaffold.npz',world=world,local=local,rgb=rgb,axes=axes,origin=origin)
    save(folder/'RGB_region_and_vertical.json',{'up_from_RGB_lines':up.tolist(),'run_direction':direction.tolist(),'RGB_polygons':polygons,'line_segments':lines,'scaffold_points':len(world),'LiDAR_used':False})
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    plt.figure(figsize=(12,5));plt.scatter(local[:,2],local[:,1],s=.5,c=local[:,0],cmap='viridis');plt.xlabel('Run direction (m)');plt.ylabel('RGB-estimated height (m)');plt.grid();plt.tight_layout();plt.savefig(folder/'scaffold_profile.png');plt.close()
    print('STAIR_SCAFFOLD',len(world),axes.tolist(),np.percentile(local,[2,50,98],axis=0).tolist(),flush=True)

def fit():
    folder=OUT/'stair_structure';z=np.load(folder/'scaffold.npz');local=z['local'];axes=z['axes'];origin=z['origin']
    c=np.load(OLD/'cameras.npz');names=c['names'].tolist()
    # Fit a modest strip supported by both RGB views, not the entire unseen stair.
    xmin,xmax=-4.,-.8;smin,smax=8.,44.;bins=np.arange(smin,smax+.2,.2);centers=(bins[:-1]+bins[1:])/2
    mid=[];counts=[]
    for lo,hi in zip(bins[:-1],bins[1:]):
        h=local[(local[:,0]>=xmin)&(local[:,0]<=xmax)&(local[:,2]>=lo)&(local[:,2]<hi),1]
        mid.append(np.median(h) if len(h)>=5 else np.nan);counts.append(len(h))
    mid=np.array(mid);ok=np.isfinite(mid);mid=np.interp(centers,centers[ok],mid[ok]);smooth=gaussian_filter1d(mid,2)
    slope=np.gradient(smooth,.2);active=slope>.065
    # Fill short gaps within a flight, retaining actual landings as plateaus.
    from scipy.ndimage import binary_closing,binary_opening
    active=binary_opening(binary_closing(active,iterations=2),iterations=2)
    changes=np.diff(np.r_[False,active,False].astype(int));segments=list(zip(np.where(changes==1)[0],np.where(changes==-1)[0]))
    flights=[]
    for lo,hi in segments:
        if hi-lo<6:continue
        a,b=centers[lo],centers[min(hi,len(centers)-1)];h0,h1=smooth[lo],smooth[min(hi,len(centers)-1)]
        if h1-h0<.24:continue
        count=max(2,int(round((h1-h0)/.15)));width=(b-a)/count
        positions=np.linspace(a,b,count+1);heights=np.linspace(h0,h1,count+1)
        flights.append({'start':float(a),'end':float(b),'count':count,'positions':positions,'heights':heights})
    assert flights,'No RGB-supported rising flights'
    trainframes=[26,30,34];valframes=[24,28,32]
    edge_maps={};raw_photos={}
    for f in trainframes+valframes:
        photo=cv2.imread(str(IMAGES/f'left/{f:06d}.png'));raw_photos[f]=photo
        gray=cv2.cvtColor(photo,cv2.COLOR_BGR2GRAY);edges=np.zeros(gray.shape,np.uint8)
        lines=cv2.createLineSegmentDetector().detect(gray)[0]
        for x0,y0,x1,y1 in lines.reshape(-1,4):
            if abs(x1-x0)<35 or abs(y1-y0)>.22*abs(x1-x0):continue
            cv2.line(edges,(round(float(x0)),round(float(y0))),(round(float(x1)),round(float(y1))),1,2)
        edge_maps[f]=np.minimum(distance_transform_edt(edges==0),30).astype('float32')
    def project(points,f):
        j=names.index(f'left/{f:06d}.png');q=(points-origin)@np.eye(3) if False else (points-c['poses'][j,:3,3])@c['poses'][j,:3,:3]
        uv=q[:,:2]/np.maximum(q[:,2:],1e-6)*[c['K'][j,0,0],c['K'][j,1,1]]+c['K'][j,:2,2]
        return uv,q[:,2]
    def points_for(flight,params):
        n=flight['count'];pos=params[:n+1];height=params[n+1:]
        xs=np.linspace(xmin+.15,xmax-.15,11);return np.array([[x,height[k],pos[k]] for k in range(n+1) for x in xs])@axes.T+origin
    def edge_residual(points,frames,masks=None):
        rows=[]
        for f in frames:
            uv,depth=project(points,f);good=(depth>1)&(uv[:,0]>=0)&(uv[:,0]<1439)&(uv[:,1]>=0)&(uv[:,1]<1079)
            value=cv2.remap(edge_maps[f],uv[:,0].astype('float32').reshape(-1,1),uv[:,1].astype('float32').reshape(-1,1),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=30).ravel()
            # Invisibility must not improve the objective by deleting residuals.
            if masks is not None:
                rows.extend(np.where(good,value,30)[masks[f]])
            else:rows.extend(np.where(good,value,30))
        return np.array(rows)
    reports=[];patches=[];initialpatches=[]
    for fidx,flight in enumerate(flights):
        n=flight['count'];initial=np.r_[flight['positions'],flight['heights']]
        masks={}
        for f in trainframes+valframes:
            uv,dep=project(points_for(flight,initial),f)
            inside=(dep>1)&(uv[:,0]>2)&(uv[:,0]<1437)&(uv[:,1]>2)&(uv[:,1]<1077)
            # Visibility is frozen from the initial RGB scaffold. Exclude railings
            # in front of the stairs; do not score edges hidden by them.
            j=names.index(f'left/{f:06d}.png');dmap=np.load(OLD/'mvs_depth'/f'{j:03d}.npz')['depth']
            sample=cv2.remap(dmap,uv[:,0].astype('float32').reshape(-1,1),uv[:,1].astype('float32').reshape(-1,1),cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT,borderValue=0).ravel()
            masks[f]=inside&((sample==0)|(dep<sample+.35+.02*dep))
        def residual(params):
            pos=params[:n+1];height=params[n+1:];edge=edge_residual(points_for(flight,params),trainframes,masks)/4
            # RGB geometry is a soft scaffold; shape priors discourage inverted
            # or vanishing steps while allowing real nonuniform treads/landings.
            anchor=(params-initial)/np.r_[np.full(n+1,.35),np.full(n+1,.12)]
            order=np.r_[np.maximum(.18-np.diff(pos),0)*20,np.maximum(.06-np.diff(height),0)*30,np.maximum(np.diff(height)-.30,0)*20]
            regular=np.r_[np.diff(pos,2)*2,np.diff(height,2)*5]
            return np.r_[edge,anchor,order,regular]
        # Optimize positive increments rather than soft penalties alone. This
        # prevents visually attractive fits from creating inverted/giant risers.
        packed=np.r_[initial[0],initial[n+1],np.diff(initial[:n+1]),np.diff(initial[n+1:])]
        def unpack(v):return np.r_[v[0]+np.r_[0,np.cumsum(v[2:2+n])],v[1]+np.r_[0,np.cumsum(v[2+n:])]]
        lower=np.r_[packed[0]-.45,packed[1]-.18,np.full(n,.18),np.full(n,.06)]
        upper=np.r_[packed[0]+.45,packed[1]+.18,np.full(n,max(1.5,float(np.max(packed[2:2+n]))*1.5)),np.full(n,.30)]
        fit=least_squares(lambda v:residual(unpack(v)),np.clip(packed,lower+1e-6,upper-1e-6),bounds=(lower,upper),loss='soft_l1',f_scale=1,max_nfev=150,diff_step=.003)
        fit.x=unpack(fit.x)
        before=edge_residual(points_for(flight,initial),valframes,masks);after=edge_residual(points_for(flight,fit.x),valframes,masks)
        pos=fit.x[:n+1];height=fit.x[n+1:]
        reports.append({'flight':fidx,'steps':n,'run_m':[float(pos.min()),float(pos.max())],'initial':initial.tolist(),'fitted':fit.x.tolist(),'heldout_visible_edge_samples':len(before),'heldout_RGB_edge_before_px':float(np.median(before)) if len(before) else None,'heldout_RGB_edge_after_px':float(np.median(after)) if len(after) else None,'success':bool(fit.success)})
        def create_patch(pos,height):
            verts=[];faces=[]
            def quad(v):
                start=len(verts);verts.extend(v);faces.extend([[start,start+1,start+2],[start,start+2,start+3]])
            xs=np.linspace(xmin,xmax,25)
            for k in range(n):
                for a,b in zip(xs[:-1],xs[1:]):
                    quad([[a,height[k],pos[k]],[b,height[k],pos[k]],[b,height[k],pos[k+1]],[a,height[k],pos[k+1]]])
                    quad([[a,height[k],pos[k+1]],[b,height[k],pos[k+1]],[b,height[k+1],pos[k+1]],[a,height[k+1],pos[k+1]]])
            v=np.array(verts)@axes.T+origin;mesh=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v),o3d.utility.Vector3iVector(faces));uv,depth=project(v,26);color=cv2.remap(raw_photos[26][:,:,::-1],uv[:,0].astype('float32').reshape(-1,1),uv[:,1].astype('float32').reshape(-1,1),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(150,150,150)).reshape(-1,3)/255
            mesh.vertex_colors=o3d.utility.Vector3dVector(color);return mesh
        patches.append(create_patch(pos,height));initialpatches.append(create_patch(initial[:n+1],initial[n+1:]))
    combined=o3d.geometry.TriangleMesh()
    for patch in patches:combined+=patch
    combined.compute_vertex_normals();o3d.io.write_triangle_mesh(str(folder/'structural_patch.ply'),combined)
    baseline=o3d.io.read_triangle_mesh(str(OLD/'models/mvs_baseline/surface.ply'));v=np.asarray(baseline.vertices);tri=np.asarray(baseline.triangles);centroid=(v[tri].mean(1)-origin)@axes
    remove=np.zeros(len(tri),bool)
    for flight in flights:
        profile=np.interp(centroid[:,2],flight['positions'],flight['heights'])
        remove|=(centroid[:,0]>xmin)&(centroid[:,0]<xmax)&(centroid[:,2]>flight['start'])&(centroid[:,2]<flight['end'])&(np.abs(centroid[:,1]-profile)<.45)
    baseline.remove_triangles_by_mask(remove);baseline.remove_unreferenced_vertices()
    control=o3d.geometry.TriangleMesh(baseline)
    for patch in initialpatches:control+=patch
    control.compute_vertex_normals();destcontrol=OUT/'models/stair_prior';destcontrol.mkdir(exist_ok=True);o3d.io.write_triangle_mesh(str(destcontrol/'surface.ply'),control)
    save(destcontrol/'reconstruction.json',{'method':'RGB scaffold + tread/riser prior, without projected-edge optimization','camera':str(OLD/'cameras.npz'),'triangles':len(control.triangles),'LiDAR_used':False})
    baseline+=combined;baseline.compute_vertex_normals()
    dest=OUT/'models/stair_structural';dest.mkdir(exist_ok=True);o3d.io.write_triangle_mesh(str(dest/'surface.ply'),baseline)
    save(dest/'reconstruction.json',{'method':'RGB projected-edge stair inverse graphics','camera':str(OLD/'cameras.npz'),'flights':reports,'patch_triangles':len(combined.triangles),'removed_generic_triangles':int(remove.sum()),'triangles':len(baseline.triangles),'LiDAR_used':False,'status':'Explicit structural hypothesis; RGB edge alignment does not establish metric accuracy.'})
    save(folder/'fit_report.json',{'training_RGB_frames':trainframes,'heldout_RGB_frames':valframes,'flights':reports,'up_source':'RGB building vertical lines','prior_riser_range_m':[.06,.30],'strip_width_m':[xmin,xmax],'patch_is_inferred':True})
    # Show what the prior predicted on RGB views that did not drive optimization.
    for f in valframes:
        im=raw_photos[f].copy()
        for flight,report in zip(flights,reports):
            p=np.array(report['fitted']);n=flight['count'];uv,_=project(points_for(flight,p),f)
            for line in uv.reshape(n+1,11,2):cv2.polylines(im,[np.rint(line).astype('int32')],False,(0,210,255),2)
        cv2.imwrite(str(folder/f'heldout_edges_{f}.jpg'),im)
    print('STAIR_FIT',reports,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['scaffold','fit']);a=p.parse_args();globals()[a.stage]()
