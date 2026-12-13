"""Audit the current selected mesh in an RGB-derived surface chart."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/rgb_hole_revisit_mpl')
import numpy as np,cv2,open3d as o
from scipy.ndimage import binary_closing,binary_fill_holes,distance_transform_edt
from scipy.spatial.transform import Rotation
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from rgb_hole_revisit_common import ROOT,OUT,C,NAMES,BASE,save,protocol
def run():
    protocol();old=np.load(ROOT/'experiments/rgb_research_20261124/dense_bundle/cameras.npz');old_names=old['names'].tolist();idx=[old_names.index(n) for n in NAMES];P=old['poses'][idx];Q=C['poses'];rot=Rotation.from_matrix(Q[:,:3,:3]@P[:,:3,:3].transpose(0,2,1)).mean().as_matrix();offset=np.median(Q[:,:3,3]-P[:,:3,3]@rot.T,axis=0)
    axes=np.load(ROOT/'experiments/rgb_gap_roi_20261124/RGB_axes.npz');A=rot@axes['axes'];origin=axes['origin']@rot.T+offset;alignment=np.linalg.norm(P[:,:3,3]@rot.T+offset-Q[:,:3,3],axis=1)
    np.savez(OUT/'RGB_chart.npz',axes=A,origin=origin,rotation_from_historical_RGB=rot,translation=offset)
    mesh=o.io.read_triangle_mesh(str(BASE));scene=o.t.geometry.RaycastingScene(nthreads=3);scene.add_triangles(o.t.geometry.TriangleMesh.from_legacy(mesh));res=.1;xs=np.arange(-16,12,res);zs=np.arange(0,80,res);gx,gz=np.meshgrid(xs,zs);local=np.stack((gx,np.full(gx.shape,20),gz),-1);world=local@A.T+origin;direction=np.broadcast_to(-A[:,1],world.shape);hit=scene.cast_rays(o.core.Tensor(np.concatenate([world,direction],-1).astype('float32')),nthreads=3);height=20-hit['t_hit'].numpy();normal=hit['primitive_normals'].numpy();up=np.abs(normal@A[:,1]);valid=np.isfinite(height)&(height>-6)&(height<10)
    # Detect bounded gaps. Closing only defines the 2D footprint, never fills geometry.
    hull=binary_fill_holes(binary_closing(valid,iterations=3));void=hull&~valid
    num,lab,stats,_=cv2.connectedComponentsWithStats(void.astype('uint8'),8);rows=[];keep=np.zeros_like(void)
    for rid,(x,y,w,h,count) in enumerate(stats[1:],1):
        if count*res*res<.3:continue
        mask=lab==rid;edge=binary_closing(mask,iterations=1)^mask
        ring=cv2.dilate(mask.astype('uint8'),np.ones((9,9),'uint8')).astype(bool)&~mask&valid
        boundary_height=height[ring];boundary_up=up[ring]
        clearance=distance_transform_edt(mask).max()*res
        rows.append({'region':rid,'area_m2':float(count*res*res),'box_xz_m':[float(xs[x]),float(xs[min(x+w,len(xs)-1)]),float(zs[y]),float(zs[min(y+h,len(zs)-1)])],
          'max_distance_to_boundary_m':float(clearance),'boundary_samples':int(ring.sum()),'boundary_height_median_m':float(np.median(boundary_height)) if len(boundary_height) else None,'upward_boundary_fraction':float((boundary_up>.5).mean()) if len(boundary_up) else 0})
        keep|=mask
    np.savez_compressed(OUT/'chart_audit.npz',height=height,up=up,valid=valid,void=keep,labels=lab,xs=xs,zs=zs,res=res)
    save(OUT/'audit.json',{'RGB_axis_transfer_camera_center_median_cm':float(np.median(alignment)*100),'regions':sorted(rows,key=lambda r:-r['area_m2']),'total_bounded_void_m2':float(keep.sum()*res*res),'coordinate_note':'Axes inherited from RGB vertical lines and camera trajectory, rotated to current RGB cameras. Not sensor-derived.'})
    fig,ax=plt.subplots(1,2,figsize=(9,12));im=ax[0].imshow(np.ma.masked_where(~valid,height),origin='lower',extent=[xs[0],xs[-1],zs[0],zs[-1]],cmap='terrain',vmin=-3,vmax=8);ax[0].set_title('Current RGB mesh: top-down height (m)');fig.colorbar(im,ax=ax[0],shrink=.45);ax[1].imshow(valid,origin='lower',extent=[xs[0],xs[-1],zs[0],zs[-1]],cmap='gray');ax[1].imshow(np.ma.masked_where(~keep,lab),origin='lower',extent=[xs[0],xs[-1],zs[0],zs[-1]],cmap='tab20',alpha=.9)
    for row in rows:
        x0,x1,z0,z1=row['box_xz_m'];ax[1].text((x0+x1)/2,(z0+z1)/2,str(row['region']),fontsize=8,color='red',bbox={'facecolor':'white','alpha':.8,'pad':1})
    for a in ax:a.set_xlabel('RGB chart X (m)');a.set_ylabel('RGB chart Z (m)')
    ax[1].set_title('Colored: bounded projected voids, not proven absent objects');fig.tight_layout();fig.savefig(OUT/'hole_audit.png',dpi=160);plt.close(fig)
    print('AUDIT_DONE',len(rows),float(keep.sum()*res*res),[(x['region'],round(x['area_m2'],2),round(x['upward_boundary_fraction'],2)) for x in sorted(rows,key=lambda r:-r['area_m2'])[:12]],flush=True)
if __name__=='__main__':run()
