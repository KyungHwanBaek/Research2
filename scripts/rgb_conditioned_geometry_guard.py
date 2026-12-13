"""Reject new face inversions/collapses before evaluating RGB mesh updates."""
import argparse,json,numpy as np,open3d as o
from rgb_conditioned_common import OUT,save
def run(source):
    folder=OUT/'models'/('best_mesh_'+source);meta=json.loads((folder/'construction.json').read_text());base=o.io.read_triangle_mesh(meta['base']);candidate=o.io.read_triangle_mesh(str(folder/'surface.ply'));v=np.asarray(base.vertices);w=np.asarray(candidate.vertices).copy();t=np.asarray(base.triangles);assert np.array_equal(t,np.asarray(candidate.triangles));history=[]
    def bad_faces():
        bad=[]
        for s in range(0,len(t),200000):
            tri=t[s:s+200000];a=np.cross(v[tri[:,1]]-v[tri[:,0]],v[tri[:,2]]-v[tri[:,0]]);b=np.cross(w[tri[:,1]]-w[tri[:,0]],w[tri[:,2]]-w[tri[:,0]]);na=np.linalg.norm(a,axis=1);nb=np.linalg.norm(b,axis=1);bad.extend((s+np.flatnonzero((na>1e-10)&(((a*b).sum(1)<=0)|(nb<.05*na)))).tolist())
        return np.array(bad,dtype=int)
    for iteration in range(10):
        bad=bad_faces();history.append(int(len(bad)))
        if not len(bad):break
        ids=np.unique(t[bad]);w[ids]=v[ids]+(.5 if iteration<5 else 0)*(w[ids]-v[ids])
    remaining=bad_faces()
    if len(remaining):w[:]=v;history.append('fallback_to_unchanged_base');remaining=bad_faces()
    assert not len(remaining);candidate.vertices=o.utility.Vector3dVector(w);candidate.compute_vertex_normals();o.io.write_triangle_mesh(str(folder/'surface.ply'),candidate);meta['geometry_guard']={'inverted_or_collapsed_faces_per_pass':history,'remaining':0,'rule':'halve local displacement, then restore offending vertices; if unresolved restore entire base. No sensor data.'};meta['moved_over1mm']=int((np.linalg.norm(w-v,axis=1)>.001).sum());meta['max_move_m']=float(np.linalg.norm(w-v,axis=1).max());save(folder/'construction.json',meta);target=OUT/'depths'/('best_mesh_'+source)
    if not target.exists():target.symlink_to(OUT/'depths'/meta['source_depth'],target_is_directory=True)
    print('GEOMETRY_GUARDED',source,meta['moved_over1mm'],history,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source');run(p.parse_args().source)
