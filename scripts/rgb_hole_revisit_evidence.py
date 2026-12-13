"""Rasterize direct RGB measurements and a depth prior in the same chart."""
import numpy as np
from scipy import ndimage
from rgb_hole_revisit_common import OUT,PRECISE,PRIOR,save
def raster(folder,measured):
    chart=np.load(OUT/'RGB_chart.npz');A,origin=chart['axes'],chart['origin'];grid=np.load(OUT/'chart_audit.npz');xs,zs,res=grid['xs'],grid['zs'],float(grid['res']);h,w=len(zs),len(xs);ids=[];heights=[];frames=[]
    for path in sorted(folder.glob('[0-9][0-9][0-9].npz')):
        j=int(path.stem);z=np.load(path);d=z['depth'];yy,xx=np.indices(d.shape);valid=(d>1)&(d<40)&(xx%2==0)&(yy%2==0)
        if measured:valid&=z['measured'].astype(bool)
        K=z['K'];P=z['pose'];q=np.stack(((xx-K[0,2])/K[0,0]*d,(yy-K[1,2])/K[1,1]*d,d),-1);world=q@P[:3,:3].T+P[:3,3];local=(world-origin)@A
        if not measured:
            dx=world[:,2:]-world[:,:-2];dy=world[2:]-world[:-2];n=np.cross(dx[1:-1],dy[:,1:-1]);up=np.zeros(d.shape);up[1:-1,1:-1]=np.abs(n@A[:,1])/np.maximum(np.linalg.norm(n,axis=-1),1e-8);valid&=up>.6
        ix=np.floor((local[:,:,0]-xs[0])/res).astype(int);iz=np.floor((local[:,:,2]-zs[0])/res).astype(int);valid&=(ix>=0)&(ix<w)&(iz>=0)&(iz<h)&(local[:,:,1]>-6)&(local[:,:,1]<10)
        ids.append((iz[valid]*w+ix[valid]).astype('int32'));heights.append(local[:,:,1][valid].astype('float32'));frames.append(np.full(int(valid.sum()),j//2,'int16'))
    ids=np.concatenate(ids);heights=np.concatenate(heights);frames=np.concatenate(frames);order=np.argsort(ids,kind='stable');ids,heights,frames=ids[order],heights[order],frames[order];unique,start,count=np.unique(ids,return_index=True,return_counts=True);result=np.full(h*w,np.nan,'float32');spread=np.full(h*w,np.nan,'float32');support=np.zeros(h*w,'uint8')
    for cell,s,n in zip(unique,start,count):
        a=heights[s:s+n];result[cell]=np.median(a);spread[cell]=np.percentile(a,80)-np.percentile(a,20);support[cell]=min(255,len(np.unique(frames[s:s+n])))
    return {'height':result.reshape(h,w),'spread':spread.reshape(h,w),'support':support.reshape(h,w),'observations':len(ids)}
def run():
    meta={}
    for name,folder,measured in [('measured',PRECISE,True),('prior',PRIOR,False)]:
        r=raster(folder,measured);meta[name]={'observations':r.pop('observations'),'cells_with_2_timestamps':int((r['support']>=2).sum())};np.savez_compressed(OUT/(name+'_chart.npz'),**r);print('CHART_EVIDENCE',name,meta[name],flush=True)
    save(OUT/'RGB_evidence_summary.json',meta)
if __name__=='__main__':run()
