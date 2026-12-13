"""Conclude the final experiments and verify the frozen outputs."""
import json,csv,shutil,numpy as np
from pathlib import Path
from final_rgb_common import OUT,ROOT,CAM,BASE_RECORD,sha,save
def run():
    merged={}; locations={}; verified={}
    def check(p,digest):
        p=Path(p);key=str(p.resolve())
        if key not in verified:verified[key]=sha(p)
        assert verified[key]==digest,str(p)
    for batch in ['final','selector','highres']:
        folder=OUT/'evaluation'/batch
        f=json.loads((folder/'frozen.json').read_text())
        check(CAM,f['camera_sha256']);check(OUT/'protocol.json',f['protocol_sha256']);check(f['baseline'],f['baseline_sha256'])
        for row in f['records']:
            check(row['mesh'],row['mesh_sha256']);check(Path(row['mesh']).with_name('construction.json'),row['construction_sha256'])
            for p,h in row['depth_sha256'].items():check(p,h)
        for k,v in json.loads((folder/'results.json').read_text()).items():merged[k]=v;locations[k]=folder
    baseline=merged['previous_best_pipeline']['mesh_ray_range']['all']; old=json.loads(BASE_RECORD.read_text())
    ref=np.load(locations['previous_best_pipeline']/'previous_best_pipeline_mesh_errors.npz');old_error=ref['error'];frames=ref['frame'];paired={}
    for k in merged:
        z=np.load(locations[k]/(k+'_mesh_errors.npz'));err=z['error'];common=np.isfinite(err)&np.isfinite(old_error)
        paired[k]={'common_hit_count':int(common.sum()),'old_common_mean_cm':float(old_error[common].mean()*100),'new_common_mean_cm':float(err[common].mean()*100),'newly_within20cm':int(((err<=.2)&(old_error>.2)).sum()),'newly_outside20cm':int(((err>.2)&(old_error<=.2)).sum())}
    new=[k for k in merged if k!='previous_best_pipeline']; new_without_negligible_graft=[k for k in new if k!='graft_verified']
    numeric=min(new_without_negligible_graft,key=lambda k:merged[k]['mesh_ray_range']['all']['clipped1m_missing1m_cm'])
    newly_generated=min([k for k in new if k not in ['graft_verified','selector_hybrid','rendered88','selector88']],key=lambda k:merged[k]['mesh_ray_range']['all']['clipped1m_missing1m_cm'])
    record={'date_KST':'2026-12-11','new_surface_cases':len(new),'results':merged,'paired':paired,
            'selected_mesh':old['selected_mesh'],'selected_mesh_sha256':old['selected_mesh_sha256'],
            'decision':'Keep the previous selected RGB model. No material replacement improvement. Graft adds only51 triangles and has negligible capped-score change.',
            'best_material_new_score_case':numeric,'best_rebuilt_case':newly_generated,
            'best_newly_rebuilt_score':merged[newly_generated]['mesh_ray_range']['all'],
            'baseline':baseline,'same_scene_development':True,'LiDAR_fitting':False,
            'network_weights_retrained':False,'PatchMatch_or_DensifyPointCloud_run':False,
            'final_conclusion':'Depth prediction improved, fusion mismatch was consequential, but no verified solution for all large holes. No further experiment promised.'}
    save(OUT/'final_conclusion.json',record)
    rows=[]
    for k,v in merged.items():
        for stage,groups in v.items():
            for group,stats in groups.items():rows.append({'case':k,'stage':stage,'group':group,**stats})
    with (OUT/'all_results.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    save(OUT/'verification.json',{'frozen_output_files_verified':len(verified),'models':len(new),'baseline_unchanged':sha(old['selected_mesh'])==old['selected_mesh_sha256'],'camera_unchanged':True,'primary_protocol_unchanged':True,'supplementary_plans':{str(p):sha(p) for p in [OUT/'selector_plan.json',OUT/'highres_plan.json']},'source_sha256':{str(p):sha(p) for p in sorted((ROOT/'scripts').glob('final_rgb_*.py'))}})
    logs=OUT/'logs';logs.mkdir(exist_ok=True)
    for p in Path('/tmp').glob('final_rgb*.log'):shutil.copy2(p,logs/p.name)
    (OUT/'final_summary_ko.txt').write_text('최종 결론: 기존 RGB 모델을 유지함. 큰 빈 공간의 정확한 완전 복원은 해결하지 못함.\n새 표면17개를 구성하고 동일155,754개 LiDAR 측정점으로 평가함.\n희소 입력+GP 깊이의 표면은 융합 조건을 맞춰53.67cm에서38.32cm까지 개선함. 정밀RGB 관측값과기존형상보존까지 결합한 재생성후보는38.10cm임. 기존 선택모델36.59cm보다 나쁨. 모두1m상한과누락벌점이있는 점수이며실제무제한평균오차가 아님.\nRGB 기준점으로영역별 선택,새면의여러시점가시성 검사,graphcut/사진보정,Poisson,마스킹후국소회귀를구현하고평가함. 효과없는시도와실패로그도 보존함. LiDAR로형상을맞추거나가중치를학습하지 않았음. PatchMatch는실행하지 않았음.\n')
    print('FINAL_RECORD',len(new),len(verified),numeric,newly_generated,flush=True)
if __name__=='__main__':run()
