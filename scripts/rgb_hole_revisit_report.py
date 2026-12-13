"""Record all additional attempts and render their real added geometry."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/rgb_hole_revisit_plot')
import json,gc,numpy as np,open3d as o
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image,ImageDraw,ImageFont
from rgb_hole_revisit_common import ROOT,OUT,BASE,CAM,save,sha
CASES=['harmonic','biharmonic','screened','rgb_guarded','rgb_preserved','loop15','loop30']
def run():
    fov={};omni={};verified={}
    def check(p,h):
        key=str(p)
        if key not in verified:verified[key]=sha(p)
        assert verified[key]==h,key
    for batch in ['evaluation','evaluation_preserved','evaluation_loops']:
        folder=OUT/batch;f=json.loads((folder/'frozen.json').read_text());check(BASE,f['baseline_sha256']);check(CAM,f['camera_sha256']);check(OUT/'protocol.json',f['protocol_sha256']);check(OUT/'chart_audit.npz',f['chart_audit_sha256']);check(OUT/'completed_charts.npz',f['prediction_sha256'])
        for row in f['records']:check(row['patch'],row['patch_sha256'])
        fov.update(json.loads((folder/'results.json').read_text()))
    for batch in ['evaluation_omni','evaluation_omni_loops']:
        folder=OUT/batch;f=json.loads((folder/'frozen.json').read_text());check(BASE,f['baseline_sha256']);check(CAM,f['camera_sha256'])
        for row in f['records']:check(row['patch'],row['sha256'])
        omni.update(json.loads((folder/'results.json').read_text()))
    chart=np.load(OUT/'RGB_chart.npz');A,O=chart['axes'],chart['origin'];a=np.load(OUT/'chart_audit.npz');gx,gz=np.meshgrid(a['xs'],a['zs']);local=np.stack([gx,np.full(gx.shape,20),gz],-1);world=local@A.T+O;ray=np.concatenate([world,np.broadcast_to(-A[:,1],world.shape)],-1).astype('float32');area={}
    for case in CASES:
        mesh=o.io.read_triangle_mesh(str(OUT/'models'/case/'patch.ply'));scene=o.t.geometry.RaycastingScene(nthreads=3);scene.add_triangles(o.t.geometry.TriangleMesh.from_legacy(mesh));hit=scene.cast_rays(o.core.Tensor(ray),nthreads=3)['t_hit'].numpy();added=a['void']&np.isfinite(hit)&(hit>10)&(hit<26);area[case]={'newly_covered_RGB_chart_void_m2':float(added.sum()*float(a['res'])**2),'triangles':len(mesh.triangles)};del mesh,scene;gc.collect()
    registration=json.loads((OUT/'additional_RGB_metric_pose_results.json').read_text());record={'date_KST':'2026-12-11','new_cases':7,'selected_mesh':str(BASE),'selected_mesh_sha256':sha(BASE),'decision':'Retain the previous RGB model. Experimental added surfaces are separate. No materially validated solution for all large holes. Tiny boundary-loop score changes are not treated as meaningful accuracy gains.',
       'FoV_results':fov,'all_direction_void_results':omni,'patch_coverage':area,'additional_RGB':{'previews':10,'additional_sample_photos':80,'SIFT_candidate_queries':4,'RoMa_verified_new_poses':len(registration['accepted']),'catalog_archives':38,'newly_published_archives':0},
       'limitations':['Same development scene, repeated sensor evaluations.','The292723 all-direction raw returns and155754 common-FoV returns are different evaluation sets.','Raw-return counts are observations across scans, not distinct physical surface points.','2.61cm RGB hide-and-recover is a proxy on selected reliable local patches, not LiDAR accuracy or full-scene reconstruction error.','A return can be outside its same-time camera FoV and still project into other photographs. Frustum inclusion does not prove visibility or texture.','No LiDAR fitting, geometry input, pose/scale fitting, or neural fine-tuning.','PatchMatch and DensifyPointCloud were not executed.']}
    save(OUT/'final_record.json',record);save(OUT/'verification.json',{'frozen_files_verified':len(verified),'baseline_preserved':True,'camera_preserved':True,'all_7_patches_verified':True,'source_sha256':{str(p):sha(p) for p in sorted((ROOT/'scripts').glob('rgb_hole_revisit_*.py'))}})
    # Same actual camera and lighting in the local RGB-derived void chart.
    mesh=o.io.read_triangle_mesh(str(BASE));tensor=o.t.geometry.TriangleMesh.from_legacy(mesh);del mesh;gc.collect();xs=np.arange(-13,2,.035);zs=np.arange(20,39,.035);x,z=np.meshgrid(xs,zs);local=np.stack([x,np.full(x.shape,20),z],-1);world=local@A.T+O;rr=np.concatenate([world,np.broadcast_to(-A[:,1],world.shape)],-1).astype('float32');fig,axes=plt.subplots(1,3,figsize=(12,6));light=A@np.array([.3,.8,.5]);light/=np.linalg.norm(light)
    for ax,(case,title) in zip(axes,[('baseline','Existing RGB mesh'),('screened','Boundary-constrained curved surface'),('loop30','Actual 3D boundary-loop completion')]):
        scene=o.t.geometry.RaycastingScene(nthreads=3);scene.add_triangles(tensor)
        if case!='baseline':
            patch=o.io.read_triangle_mesh(str(OUT/'models'/case/'patch.ply'));scene.add_triangles(o.t.geometry.TriangleMesh.from_legacy(patch));del patch
        hit=scene.cast_rays(o.core.Tensor(rr),nthreads=3);valid=np.isfinite(hit['t_hit'].numpy());normal=hit['primitive_normals'].numpy();shade=.3+.65*np.abs(normal@light);im=np.repeat(shade[...,None],3,axis=-1);im[~valid]=[.055,.075,.065];added=valid&(hit['geometry_ids'].numpy()>0)
        if case!='baseline':im[added]=shade[added,None]*np.array([1.,.55,.2])
        ax.imshow(np.clip(im,0,1),origin='lower',extent=[xs[0],xs[-1],zs[0],zs[-1]]);ax.set_title(title,fontsize=11);ax.set_xlabel('RGB chart X (m)');ax.set_ylabel('RGB chart Z (m)');del scene,hit;gc.collect()
    fig.suptitle('Actual geometry, same view; orange = inferred added faces, not proof of correct shape',fontsize=11);fig.tight_layout();fig.savefig(OUT/'void_surface_comparison.png',dpi=180);plt.close(fig)
    # Only a small selection of actual newly downloaded images, all rejected by pose validation.
    queries=json.loads((OUT/'extra_dense_queries.json').read_text());can=Image.new('RGB',(1200,500),'white');font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',20);dr=ImageDraw.Draw(can)
    for i,row in enumerate(queries):
        im=Image.open(row['path']);im.thumbnail((295,420));x=i*300;can.paste(im,(x,62));dr.text((x+4,5),row['sequence'],font=font,fill='black');dr.text((x+4,32),'SIFT candidate; dense gate failed',font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',15),fill='black')
    can=can.crop((0,0,1200,310));can.save(OUT/'additional_RGB_candidates.jpg',quality=95)
    table=['추가 빈 영역 실험 결과','기존 RGB 모델 유지. 새로운 데이터로 확인된 추가 카메라 위치는0개임.','추가RGB80장,SIFT후보4개,RoMa정밀검사12쌍 모두 실제 3D 점에 대응할 검증을 통과하지 못함.','곡면 보완3종,RGB가시성제약2종,실제3D경계보완2종을 수행함.','']
    for case in ['baseline']+CASES:
        table.append(f"{case}: 정면누락포함점수 {fov[case]['all']['clipped1m_missing1m_cm']:.5f}cm, 전방위빈영역점수 {omni[case]['all_predeclared_voids']['clipped1m_missing1m_cm']:.5f}cm")
    table+=['','빈공간을 더 채운 후보도 실제정확도는 충분하지 않았음. 검증범위를넓혀 카메라바깥의큰누락을추가로확인했으나 완전복원해결을주장하지않음.']
    (OUT/'summary_ko.txt').write_text('\n'.join(table)+'\n');print('HOLE_REVISIT_RECORDED',area,flush=True)
if __name__=='__main__':run()
