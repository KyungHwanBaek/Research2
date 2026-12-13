"""Short plain-text evidence record, CSVs and real geometry images; no Word."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/mentor_metric_mpl')
import csv,json,gc,shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import open3d as o
from mentor_metric_common import OUT,ROOT,C,CAM,NAMES,BASE_RECORD,save,sha

def label(case):
    known={'previous_best_pipeline':'기존 최종 RGB 모델','map_native_first':'MapAnything 첫 카메라 정렬','map_native_rigid':'MapAnything 전체 카메라 rigid 정렬','map_native_sim3':'MapAnything 전체 카메라 Sim3 정렬','map_native_sim3_supported':'MapAnything Sim3 + 다시점 검사'}
    if case in known:return known[case]
    if case.startswith('raft_'):
        name,quality=case.removeprefix('raft_').rsplit('_',1)
        return 'RAFT '+name.replace('middlebury1440','Middlebury 1440px').replace('middlebury','Middlebury 960px').replace('eth3d','ETH3D 960px').replace('sceneflow','SceneFlow 960px')+(' / 기본 검사' if quality=='standard' else ' / 엄격 검사')
    return case

def collect():
    merged={}; curves={}
    for p in sorted((OUT/'evaluation').glob('*/results.json')):
        merged.update(json.loads(p.read_text()))
        q=p.with_name('accuracy_coverage.json')
        if q.exists():curves.update(json.loads(q.read_text()))
    return merged,curves

def tables(merged):
    rows=[]
    for case,result in merged.items():
        for stage,groups in result.items():
            for group,values in groups.items():rows.append({'case':case,'stage':stage,'group':group,**values})
    with (OUT/'metric_results.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    return rows

def figures(merged,curves):
    dest=OUT/'figures';dest.mkdir(exist_ok=True)
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    for case,rows in curves.items():
        label=case.removeprefix('raft_').removesuffix('_standard')
        axes[0].plot([r['coverage_percent'] for r in rows],[r['median_valid_uncapped_cm'] for r in rows],'-o',label=label)
    axes[0].set(title='RAFT: LR consistency vs metric depth',xlabel='Reference returns with valid depth (%)',ylabel='Median absolute depth-z error, valid only (cm)')
    axes[0].legend();axes[0].grid(alpha=.25)
    names=['map_native_first','map_native_rigid','map_native_sim3','map_native_sim3_supported']
    for case,label in zip(names,['First camera','All cameras, rigid','All cameras, Sim3','Sim3 + multi-view filter']):
        v=merged[case]['single_view_depth_z']['all'];axes[1].scatter(v['coverage_percent'],v['median_valid_uncapped_cm'],s=55,label=label)
    axes[1].set(title='MapAnything: metric alignment vs filtering',xlabel='Reference returns with valid depth (%)',ylabel='Median absolute depth-z error, valid only (cm)');axes[1].legend();axes[1].grid(alpha=.25)
    fig.suptitle('Accuracy and coverage are separate; development scene, not a blind test')
    fig.tight_layout();fig.savefig(dest/'depth_accuracy_coverage.png',dpi=170);plt.close(fig)

    # Actual mesh rendering, identical RGB camera. No generated/inpainted imagery.
    j=NAMES.index('left/000034.png');K=C['K'][j].copy();K[:2]*=512/1440;P=C['poses'][j];h,w=384,512
    yy,xx=np.indices((h,w));v=np.stack(((xx-K[0,2])/K[0,0],(yy-K[1,2])/K[1,1],np.ones((h,w))),-1);v=v@P[:3,:3].T;v/=np.linalg.norm(v,axis=-1,keepdims=True)
    rays=np.concatenate([np.broadcast_to(P[:3,3],v.shape),v],-1).astype('float32')
    baseline=Path(json.loads(BASE_RECORD.read_text())['selected_mesh'])
    choices=[('Previous best RGB pipeline',baseline),('MapAnything: first-camera alignment',OUT/'models/map_native_first/surface.ply'),('MapAnything: all-camera Sim3',OUT/'models/map_native_sim3/surface.ply'),('RAFT Middlebury, 1440px',OUT/'models/raft_middlebury1440_standard/surface.ply')]
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    light=P[:3,:3]@np.array([-.3,-.5,-1.]);light/=np.linalg.norm(light)
    for ax,(label,path) in zip(axes.flat,choices):
        if not path.exists():ax.text(.1,.5,'Pending');continue
        mesh=o.io.read_triangle_mesh(str(path));scene=o.t.geometry.RaycastingScene(nthreads=3);scene.add_triangles(o.t.geometry.TriangleMesh.from_legacy(mesh));hit=scene.cast_rays(o.core.Tensor(rays),nthreads=3);valid=np.isfinite(hit['t_hit'].numpy());n=hit['primitive_normals'].numpy();value=.35+.6*np.abs(n@light);im=np.repeat(value[...,None],3,axis=-1);im[~valid]=[.055,.075,.065];ax.imshow(np.clip(im,0,1));ax.set_title(label);ax.axis('off');del scene,mesh,hit;gc.collect()
    fig.suptitle('Actual mesh geometry, same RGB camera (frame 34); dark pixels = no ray hit')
    fig.tight_layout();fig.savefig(dest/'same_camera_geometry.png',dpi=170);plt.close(fig)

def verify():
    checks=[]
    for p in sorted((OUT/'evaluation').glob('*/frozen.json')):
        frozen=json.loads(p.read_text());assert frozen['protocol_sha256']==sha(OUT/'protocol.json');assert frozen['camera_sha256']==sha(CAM)
        assert sha(frozen['baseline'])==frozen['baseline_sha256']
        for r in frozen['records']:
            assert sha(r['mesh'])==r['mesh_sha256']
            assert sha(Path(r['mesh']).with_name('construction.json'))==r['construction_sha256']
            assert len(r['depth_sha256']) in [44,88]
            for file,digest in r['depth_sha256'].items():assert sha(file)==digest
        checks.append({'batch':p.parent.name,'frozen_files_verified':True,'cases':len(frozen['records'])})
    extra=OUT/'separate_sequence/01-26-15-36-18';frozen=json.loads((extra/'frozen.json').read_text())
    for record in frozen['records']:
        for file,digest in record['files'].items():assert sha(file)==digest
    save(OUT/'verification.json',{'batches':checks,'primary_protocol_unchanged_since_evaluation':True,'additional_sequence_depths_frozen':True,'final_source_sha256':{str(p):sha(p) for p in sorted((ROOT/'scripts').glob('mentor_metric_*.py'))},'synthetic_geometry_check':str(OUT/'synthetic_geometry_check.json'),'no_network_training':True,'LiDAR_for_geometry_or_fitting':False,'PatchMatch_or_DensifyPointCloud_executed':False})

def text_record(merged):
    lines=['사수 피드백 후속 실험 — 2026-12-07','',
    '결론: 사수의 핵심 제안인 calibration과 metric depth 복원은 12월 4일에 이미 대부분 수행했음. 이번에는 누락된 비교·검증을 추가로 수행함. 새 후보로 기존 최종 모델을 교체하지 않았음. 빈 공간을 정확하게 모두 채운 상태는 아님.','',
    '이미 수행했던 내용',
    'RAFT-Stereo: 실제 13.213cm stereo baseline, 카메라 내부/외부 보정값으로 rectification 후 disparity를 m 단위 깊이로 변환함. 공장 보정과 RGB 기반 보정 조건을 비교했음.',
    'MapAnything: RGB 카메라 intrinsics·poses 입력, stereo 간격을 이용한 scale 보정, RGB SfM 점을 기준으로 한 깊이 보정을 비교했음. 이것은 새 신경망 학습이나 LiDAR fine-tuning이 아님.','',
    '이번에 추가로 한 일',
    '1. RAFT의 공식 Middlebury·ETH3D·SceneFlow 가중치를 동일한 960×720 보정 영상과 20회 반복 조건으로 비교함. 좌→우와 우→좌 예측이 일치하는지 검사하고, 더 엄격한 조건에서는 사진 밝기 패턴의 일치도와 texture도 검사함. 엄격하게 거르면 남는 점이 정확해져도 누락은 증가할 수 있어 두 값을 분리함.',
    '2. MapAnything의 예측 3D 점과 카메라 배치를 함께 보존하고, RGB에서 이미 추정한 카메라 위치·방향 전체에 맞추는 코드를 추가함. 각 12장 묶음에 하나의 회전·이동 또는 하나의 균일 scale까지 적용함. 사진마다 다른 scale을 임의로 붙이지 않았고 LiDAR도 사용하지 않았음.',
    '3. 같은 MapAnything 예측으로 첫 카메라만 정렬, 모든 카메라 rigid 정렬, 모든 카메라 Sim3 정렬을 비교함. Sim3는 회전·이동·균일 scale의 결합임. 예측점을 정렬한 다음 RGB 카메라에 다시 투영한 깊이를 TSDF로 표면화함. 이 rasterization은 원본 3D 점의 손실 없는 직접 메시화와는 다름.',
    '4. 입력 해상도의 영향도 확인하려고 Middlebury 가중치를 원본 1440×1080 해상도에서 44쌍 모두 다시 실행함. 물리적인 stereo 보정과 반복 횟수는 유지함. LR 잔차 기준은 960px 기준 단위로 환산했으며, 사진 검사 window는 9px에서 13px로 조정함. 해상도에 맞춰 rectification을 다시 계산해 crop도 조금 달라지므로, 엄밀한 단일변수 resampling 비교는 아님.',
    '5. 다른 인접 촬영 구간에서 미리 고른 6개 시점에도 세 가중치를 새로 실행함. 카메라 궤적이 없는 상태이므로 개별 stereo 깊이만 검증했음. 새로운 공간 전체의 3D 재구성이나 독립적인 일반화 검증을 완료했다는 뜻은 아님.','',
    'MapAnything 정렬에서 무엇이 좋아졌나',
    ]
    align=[]
    for mode in ['first','rigid','sim3']:
        d=json.loads((OUT/'depths'/('map_native_'+mode)/'alignment.json').read_text());align.append(np.median([r['RGB_camera_center_RMSE_m'] for r in d['rows']])*100)
    paired=json.loads((OUT/'paired_native_alignment.json').read_text())
    lines += [f'12장 묶음별 RGB 카메라 위치 RMSE의 중앙값: 첫 카메라 정렬 {align[0]:.2f}cm → 전체 rigid {align[1]:.2f}cm → 전체 Sim3 {align[2]:.2f}cm. 이것은 RGB 카메라끼리의 정렬 정도이며, 실제 표면 정확도가 아님.','',
    f"첫 카메라 정렬과 전체 Sim3에서 모두 깊이가 있는 동일한 {paired['common_returns']:,}개 기준점만 비교해도 깊이 오차 중앙값은 {paired['first_median_cm']:.2f}cm → {paired['sim3_median_cm']:.2f}cm였음. 공통점은 전체 기준점의 {paired['coverage_percent']:.2f}%임. 이 값은 메시 전체의 평균 오차가 아님.",'',
    '깊이 예측 자체의 비교 — 오차 중앙값(cm) / 유효 예측 비율(%)',
    '평가 가능한 LiDAR 점 155,754개에 대한 optical-axis 깊이 z 비교임. 유효 예측 비율은 복원 성공률이 아님. 유효한 예측 중에서도 틀린 값이 있음.']
    for case,v in merged.items():
        if 'single_view_depth_z' not in v:continue
        d=v['single_view_depth_z']['all'];lines.append(f"{label(case)}: {d['median_valid_uncapped_cm']:.2f}cm / {d['coverage_percent']:.2f}%")
    lines += ['', '완성 표면 비교 — 기존과 같은 누락 포함 평가값(cm)',
    'LiDAR 레이저 방향으로 메시와의 교점을 찾아 거리를 비교함. 오차는 최대 1m로 제한하고 교점이 없으면 1m를 부여함. 아래 값은 이 제한을 둔 점수이며, 실제 평균 거리 오차나 복원률이라고 부르면 안 됨. 새 후보끼리는 동일한 TSDF 조건이고, 기존 최종 모델은 기존의 완성 파이프라인이므로 다른 범주의 참고 결과임.']
    for case,v in merged.items():lines.append(f"{label(case)}: {v['mesh_ray_range']['all']['clipped1m_missing1m_cm']:.2f}cm")
    base=merged['previous_best_pipeline']['mesh_ray_range']['all']
    lines += ['', '기존 평가값에서 반드시 구분할 점',
    f"기존 모델의 36.59cm는 1m 제한과 누락 벌점이 들어간 점수임. 같은 모델을 제한 없이 계산하면 교점이 있는 경우의 절대오차 중앙값은 {base['median_valid_uncapped_cm']:.2f}cm, 평균은 {base['MAE_valid_uncapped_cm']:.2f}cm임. 큰 오차가 일부 있어서 평균이 커진 것이고, 이번에 모델이 갑자기 나빠졌다는 뜻은 아님. 전체 기준점 중 20cm 이내인 비율은 {base['within20_all_percent']:.2f}%임. 교점이 있다는 것만으로 정확한 면이 있다는 뜻은 아니므로 hit 비율도 복원률로 쓰면 안 됨.",
    '', '추가 촬영 구간의 결과 — 개별 stereo 깊이만 검사함']
    extra=json.loads((OUT/'separate_sequence/01-26-15-36-18/results.json').read_text())
    for case,value in extra['results'].items():
        v=value['all'];lines.append(f"{label('raft_'+case)}: 중앙값 {v['median_valid_uncapped_cm']:.2f}cm / 유효 예측 {v['coverage_percent']:.2f}% (공통 기준점 {v['returns']:,}개)")
    lines += ['', '해석과 현재 상태',
    '전체 카메라 정렬은 MapAnything의 내부 정렬과 깊이 중앙값을 개선했지만 기존 최종 표면의 성능에는 미치지 못함. 엄격한 신뢰도 필터는 틀린 점 일부를 줄이는 대신 관측 면을 많이 버림. 따라서 오차 숫자 하나만 낮아졌다고 새 모델을 채택하지 않았음.',
    'LiDAR는 출력 파일을 고정하고 hash를 기록한 뒤 평가에만 읽었음. 카메라의 m 단위 크기는 알려진 stereo baseline에서 얻었음. 이번 실험도 기존에 평가를 반복한 개발 장면이므로 완전히 독립적인 최종 시험은 아님. 인접 구간 6시점 검사는 이와 별도의 작은 깊이 확인임.',
    '사수의 제안을 실행하지 않은 상태는 아님. 다만 calibration을 했다는 사실과 정확한 3D 형상을 확보했다는 사실은 구분해야 함. 거리 정확도가 충분히 확보되기 전에 빈 공간을 채우는 단계로 넘어가면, 보기만 그럴듯한 잘못된 면을 늘릴 수 있음.',
    '거리별 민감도도 보정값으로 계산했음. 960px 입력에서는 30m 거리의 시차가 약 5.62px에 불과해 0.1px의 시차 변화도 대략 53cm의 깊이 변화에 해당함. 이는 실제 관측 오차나 절대적인 해상도 한계가 아니라, 작은 matching 오차가 먼 곳에서 크게 확대되는 기하학적 민감도임. stereo_sensitivity.json에 계산값을 남김.',
    '다음 판단은 관측 영역의 잘못된 거리 원인(작은 stereo baseline, matching 오류, 카메라·시점 간 불일치)을 먼저 좁힌 뒤 해야 함. 더 고밀도인 깊이를 얻는 것만으로 전체 메시 정확도가 보장되지는 않음.',
    '', '파일 안내',
    'metric_results.csv: 장면 범위별 전체 수치. 깊이 z와 메시 ray-range를 구분해 저장함.',
    'figures/depth_accuracy_coverage.png: 정확도와 유효 예측 비율의 관계.',
    'figures/same_camera_geometry.png: 동일 RGB 카메라에서 실제 메시를 렌더링한 비교. 검은 부분은 그 시점의 ray가 메시에 닿지 않은 곳임.',
    'evaluation/*/frozen.json 및 verification.json: 평가 전에 고정한 파일과 재검사 기록.',
    'models/*/surface.ply: 이번 실험에서 실제 생성한 표면. 기존 결과는 덮어쓰지 않았음.',
    'Word 문서는 생성하지 않았으며 PatchMatch/DensifyPointCloud는 실행하지 않았음.'
    ]
    (OUT/'mentor_followup_summary.txt').write_text('\n'.join(lines)+'\n')

def main():
    merged,curves=collect();assert 'raft_middlebury1440_standard' in merged
    tables(merged);text_record(merged);figures(merged,curves);verify()
    logs=OUT/'logs';logs.mkdir(exist_ok=True)
    for p in Path('/tmp').glob('mentor_metric*.log'):shutil.copy2(p,logs/p.name)
    print('REPORT_COMPLETE',str(OUT/'mentor_followup_summary.txt'))
if __name__=='__main__':main()
