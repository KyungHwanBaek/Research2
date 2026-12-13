"""Plain research record and real data figures; no Word or generated geometry art."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/rgb_conditioned_mpl')
import json,csv,shutil,gc
from pathlib import Path
import numpy as np,cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import open3d as o
from rgb_conditioned_common import OUT,ROOT,PRIOR,NATIVE,C,CAM,NAMES,IMAGES,save,sha
from rgb_conditioned_response import in_blocks

LABEL={'map_native_sim3_control':'MapAnything 기존 입력','map_sparse':'MapAnything + SfM 깊이 입력','map_dense':'MapAnything + RGB 다중시점 깊이 입력','map_original_hard':'기존 MapAnything에 RGB 깊이점만 직접 삽입','map_dense_hard':'조건부 MapAnything에 같은 RGB 깊이점 삽입','response_global':'RGB 기준 적응형 거리 보정','response_gp':'적응형 보정 + GP 잔차 예측','response_gp_confident':'GP 불확실성으로 제한','response_gp_masked':'1.4m 구역 깊이 제외 후 GP 예측','response_gp_masked_large':'2.8m 구역 깊이 제외 후 GP 예측','previous_best_pipeline':'기존 최종 RGB 표면','best_mesh_response_gp':'기존 표면 + GP 깊이로 위치 보정','best_mesh_map_dense':'기존 표면 + 조건부 MapAnything로 위치 보정'}
LABEL.update({'map_sparse_gp':'희소 깊이 조건부 MapAnything + GP','map_sparse_gp_hard':'희소 조건부 MapAnything + GP + RGB 관측값 유지','best_mesh_map_sparse_gp_allviews':'기존 표면 + 결합 깊이,44시점 가시성 검사'})
def short(v):return f"중앙값 {v['median_valid_uncapped_cm']:.2f}cm / 제한 없는 평균 {v['MAE_valid_uncapped_cm']:.2f}cm / 유효 예측 {v['coverage_percent']:.2f}%"
def main():
    folder=OUT/'evaluation/all_conditions';r=json.loads((folder/'results.json').read_text());small=json.loads((folder/'simulated_hole_results.json').read_text());large=json.loads((folder/'simulated_large_hole_results.json').read_text());figs=OUT/'figures';figs.mkdir(exist_ok=True);combined=OUT/'evaluation/combined_sparse_gp/results.json'
    if combined.exists():r.update(json.loads(combined.read_text()))
    rows=[]
    for k,stages in r.items():
        for stage,groups in stages.items():
            for group,v in groups.items():rows.append({'case':k,'stage':stage,'group':group,**v})
    with (OUT/'results.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    old=r['previous_best_pipeline']['mesh_ray_range']['all'];best=min(r,key=lambda k:r[k]['mesh_ray_range']['all']['clipped1m_missing1m_cm']);top=r[best]['mesh_ray_range']['all']
    lines=['RGB 복원 추가 실험 — 2026-12-07','',
    '이전의 공간 일부를 가리고 예측해보자는 계획과, 사수의 metric 정확도를 먼저 확보하자는 의견을 함께 반영함. RGB가 제공한 거리 정보로 학습 모델을 제약하고, 주변 정보를 이용한 예측이 실제 거리에도 맞는지 확인함. LiDAR는 완성된 출력을 고정한 뒤 평가에만 읽었음.','',
    '1. RGB 깊이를 MapAnything의 입력으로 넣음',
    '이전에는 모델이 깊이를 먼저 예측한 뒤 결과의 scale이나 위치를 보정했음. 이번에는 RGB에서 계산한 m 단위 깊이를 모델의 depth_z 입력에 직접 넣어 새로 추론함. 신경망 가중치는 바꾸지 않았음. SfM 특징점 깊이를 넣는 조건과, RGB 다중시점 대응으로 직접 삼각측량한 깊이만 넣는 조건을 비교함. learned prior 깊이를 실제 측정값처럼 넣지 않았음. 두 조건 모두 RGB88장, 겹치는12장 묶음14개를 사용함.',
    'MapAnything 공식 기능을 활용했으며, 우리가 추가한 부분은 RGB에서 신뢰할 깊이 입력을 구성하고, 좌표·단위를 맞추고, 기존 입력과 동일한 조건으로 비교하는 코드임. 새로운 네트워크 구조를 제안하거나 새로 학습한 것은 아님.','',
    '2. 최근 metric depth 보정 연구를 참고해 거리 보정과 GP 예측을 구현함',
    '2026년9월의 adaptive response geometry 연구는 깊이 자체, log 깊이, inverse depth 중 어느 좌표에서 거리를 맞추는지가 중요하다고 제안함. 이를 참고해 RGB SfM 거리와 모델 깊이의 관계를 적응적으로 맞추고, 남은 log-depth 오차는 Gaussian Process(GP)로 주변에 전달하도록 구현함. 논문의 Poisson 잔차 해법을 그대로 재현한 것이 아니라 robust fitting과 GP를 결합한 별도 실험임.',
    'GP는 가까운 위치·비슷한 색·비슷한 깊이에서 보정량이 비슷할 수 있다는 가정으로 예측함. 계단 모양을 수동으로 삽입하지 않았음. 예측 평균 외에 불확실성도 계산하고, 추정 불확실성이 큰 영역을 제외하는 조건을 추가함. GP 불확실성은 실제 정확도를 보장하는 값은 아님.','',
    '3. 관측된 RGB 깊이를 일부러 지운 뒤 예측함',
    'RGB로 선택한3개 공간 구역에서1.4m 및2.8m 폭의 깊이 기준점을 모든 사진 시점에서 제외함. 큰 구역은 일부가 겹쳐 더 넓은 누락 띠가 됨. 사진의 RGB 픽셀은 남겨두며, 과거에 계산한 RGB 카메라 위치도 유지함. 따라서 처음부터 전혀 관측하지 못한 공간을 복원한 시험이나 완전히 독립된 시험은 아님.',
    f"작은 구역의 LiDAR 평가 기준점은 {small['reference_count']:,}개, 큰 구역은 {large['reference_count']:,}개임. 해당 구역의 LiDAR는 예측 입력으로 사용하지 않았음.",'',
    '사진별 깊이의 실제 거리 평가',
    '아래 값은 optical-axis 깊이 z의 유효 예측 오차 중앙값과 유효 예측 비율임. 비율은 복원 성공률이 아니며, 틀린 예측도 유효 값에 포함될 수 있음.']
    for k in ['map_native_sim3_control','map_sparse','map_dense','response_global','response_gp','response_gp_confident']:
        lines.append(LABEL[k]+': '+short(r[k]['single_view_depth_z']['all']))
    for k in ['map_sparse_gp','map_sparse_gp_hard']:
        if k in r:lines.append(LABEL[k]+': '+short(r[k]['single_view_depth_z']['all']))
    lines+=['첫 배치의 평가를 확인한 뒤, 효과가 있었던 희소 깊이 입력과 GP를 결합한 추가 배치를 수행함. 신뢰도·보정 파라미터는 그대로 유지했고 LiDAR 값에 맞춰 보정하지 않았음. 별도의 blind test는 아님. 기존 표면 보정에서는 가장 가까운6개 카메라만 보던 방식 대신 전체44개 RGB 시점의 가시성과 깊이 일관성을 검사하는 조건도 추가함.']
    noninjected=json.loads((OUT/'evaluation/strict_noninjected_results.json').read_text())
    lines+=['','입력 깊이점을 그대로 복사한 효과와 구분한 검사',f"SfM 희소 깊이 입력과 RGB dense 깊이 입력이 양쪽 모두0인 같은 픽셀의 LiDAR 기준점 {noninjected['reference_count']:,}개만 따로 비교함. 원래 모델과 조건부 모델 양쪽에 똑같은 RGB 깊이점을 직접 넣는 대조군도 만들어, 개선이 관측점 단순 복사 때문인지 입력 conditioning 때문인지 확인함."]
    for k in ['map_native_sim3_control','map_sparse','map_dense','map_original_hard','map_dense_hard']:lines.append(LABEL[k]+': '+short(noninjected['results'][k]))
    paired=json.loads((OUT/'evaluation/combined_sparse_gp/paired_and_noninjected.json').read_text())
    lines.append('희소 조건부 + GP, 같은 비입력 픽셀: '+short(noninjected['results']['map_sparse_gp']))
    lines.append(f"기존 모델과 결합 모델 모두에서 유효한 같은 {paired['common_valid_returns']:,}개 기준점만 비교한 중앙값도 {paired['baseline_paired_median_cm']:.2f}cm → {paired['combined_paired_median_cm']:.2f}cm였음. 단, GP 결합은 희소 입력 단독보다 중앙값은 낮아도 제한 없는 평균은 높아져, 모든 지표를 동시에 개선한 것은 아님.")
    lines+=['','깊이를 제외한 공간 구역의 LiDAR 평가']
    for group,case,title in [(small,'response_gp_masked','1.4m'),(large,'response_gp_masked_large','2.8m')]:
        lines.append(title+' 구역 / 원래 모델 깊이: '+short(group['results']['map_native_sim3_control']['single_view_depth_z']))
        lines.append(title+' 구역 / 주변 RGB 깊이로 보정·예측: '+short(group['results'][case]['single_view_depth_z']))
    lines+=['이 비교는 해당 공간의 RGB 깊이 앵커를 제거했을 때의 모델-prior 대 보정 결과임. 원본 사진과 카메라는 둘 다 이용하며, baseline의 입력 자체가 지워진 것은 아님. 실제 검은 메시 구멍이 모두 정확하게 메워졌다는 뜻은 아님.',
    '작은 누락 구역은 GP 보정 후 실제 오차가 오히려 커졌음. 큰 구역은 중앙값만 조금 줄었고 평균은 나빠졌음. 따라서 주변을 참고해 빈 곳을 정확하게 예측하는 방법이 검증되었다고 결론 내리지 않았음.','','3D 표면 평가']
    for k in ['previous_best_pipeline','map_native_sim3_control','map_sparse','map_dense','map_original_hard','map_dense_hard','response_gp','response_gp_masked','response_gp_masked_large','best_mesh_response_gp','best_mesh_map_dense']:
        v=r[k]['mesh_ray_range']['all'];lines.append(f"{LABEL[k]}: 누락 포함 점수 {v['clipped1m_missing1m_cm']:.3f}cm / 전체 기준점 중20cm 이내 {v['within20_all_percent']:.2f}%")
    for k in ['map_sparse_gp','map_sparse_gp_hard','best_mesh_map_sparse_gp_allviews']:
        if k in r:
            v=r[k]['mesh_ray_range']['all'];lines.append(f"{LABEL[k]}: 누락 포함 점수 {v['clipped1m_missing1m_cm']:.3f}cm / 전체 기준점 중20cm 이내 {v['within20_all_percent']:.2f}%")
    lines+=['새 깊이 표면은 모두 같은6cm TSDF와 RGB 근거점 거리 검사를 사용함. 기존 최종 표면은 과거의 완성 파이프라인이므로, 새 TSDF 후보끼리의 비교와는 구분함. 추가로 기존 최종 표면의 연결 관계를 유지하면서 새로운 깊이가 여러 RGB 시점에서 일치하는 정점만 이동시킨 조건도 시험함. 이 정점 보정은 빈 구멍을 채우는 작업이 아님. 새로 뒤집히거나 붕괴된 삼각형은 RGB 기하 검사로 보정을 줄이거나 되돌렸음.','','현재 판단',f"이번 비교에서 누락 포함 점수가 가장 낮은 결과: {LABEL[best]} ({top['clipped1m_missing1m_cm']:.3f}cm). 기존 값은 {old['clipped1m_missing1m_cm']:.3f}cm임.",
    '누락 포함 점수는 오차를1m로 제한하고 교점이 없으면1m를 주는 값임. 제한 없는 실제 평균 거리 오차와 구분해야 함. 전체 수치는 results.csv에 평균·중앙값·유효 비율·20cm 이내 비율로 분리해 남김.',
    'RGB 내부에서 잘 맞는다는 사실만으로 실제 거리가 정확하다고 판단하지 않았음. SfM 앵커20%는 point ID로 제외했으나 카메라 추정은 같은 장면에서 이미 수행되었고, dense RGB 입력도 관련 사진 관측을 사용함. 모두 개발 장면의 비교이며 다른 공간에서 일반화가 입증된 결과는 아님.',
    'GP의 불확실성 제한은 매우 보수적이면 많은 표면을 버릴 수 있음. 사진 정보가 전혀 없는 큰 구역의 실제 형상을 보장하려면 주변 반복 구조 가정이 맞는지도 별도로 검증해야 함. 이번 인위적 누락 시험은 그 가능성과 한계를 확인하는 단계임.',
    '', '참고한 공개 방법',
    'MapAnything depth conditioning: https://github.com/facebookresearch/map-anything',
    'Adaptive response geometry (2026): https://arxiv.org/abs/2609.36168',
    'Fast-FoundationStereo도 확인했으나 공식 설명상 속도를 위한 모델이며 offline 정확도에는 기존 FoundationStereo를 권장함. 기존 FoundationStereo 실험을 새 작업인 것처럼 반복 설명하지 않고, 이번에는 입력 깊이 제약과 예측 검증을 추가함.',
    'https://github.com/NVlabs/Fast-FoundationStereo',
    '', '그림 안내',
    'figures/conditioning_and_prediction.png: 실제 입력 사진, RGB 깊이 입력, 모델 예측과 변경량.',
    'figures/geometry_comparison.png: 동일 RGB 카메라에서 렌더링한 실제3D 표면.',
    'evaluation/all_conditions/frozen.json: 평가 전에 고정한 출력 hash. verification.json: 재검사 결과.',
    'Word 파일은 생성하지 않았고 PatchMatch/DensifyPointCloud는 실행하지 않았음.'
    ]
    (OUT/'research_summary.txt').write_text('\n'.join(lines)+'\n')

    j=NAMES.index('left/000026.png');base=np.load(NATIVE/f'{j:03d}.npz');dense=np.load(OUT/'depths/map_sparse_gp'/f'{j:03d}.npz');gpz=np.load(OUT/'depths/response_gp_masked_large'/f'{j:03d}.npz');dinput=np.load(OUT/'conditioning_inputs/sparse'/f'{j:03d}.npz');photo=None
    for p in sorted((PRIOR/'map12').glob('batch_*.npz')):
        zz=np.load(p);ix=np.flatnonzero(zz['ids']==j)
        if len(ix):photo=zz['rgb'][ix[0]].copy();break
    assert photo is not None;h,w=base['depth'].shape;yy,xx=np.indices((h,w));q=np.stack(((xx-base['K'][0,2])/base['K'][0,0],(yy-base['K'][1,2])/base['K'][1,1],np.ones((h,w))),-1)*base['depth'][...,None];world=q@base['pose'][:3,:3].T+base['pose'][:3,3];mask=in_blocks(world.reshape(-1,3),1.4).reshape(h,w)&(base['depth']>1);overlay=photo.copy();overlay[mask]=(.45*overlay[mask]+.55*np.array([255,115,20])).astype('uint8');fig,ax=plt.subplots(2,3,figsize=(14,8));ax[0,0].imshow(photo);ax[0,0].set_title('Original RGB frame26 (model crop)');m=ax[0,1].imshow(np.ma.masked_less(dinput['depth'],1),vmin=0,vmax=40,cmap='turbo');ax[0,1].set_title('RGB-derived measured depth INPUT (m)');ax[0,2].imshow(dense['depth'],vmin=0,vmax=40,cmap='turbo');ax[0,2].set_title('MapAnything with RGB depth input (m)');ax[1,0].imshow(overlay);ax[1,0].set_title('Simulated missing-depth footprints; RGB kept');ax[1,1].imshow(gpz['depth'],vmin=0,vmax=40,cmap='turbo');ax[1,1].set_title('GP prediction with2.8m depth masks (m)');change=np.where((base['depth']>1)&(dense['depth']>1),np.abs(dense['depth']-base['depth']),np.nan);z=ax[1,2].imshow(change,vmin=0,vmax=2,cmap='magma');ax[1,2].set_title('Depth change vs previous MapAnything (m)');fig.colorbar(z,ax=ax[1,2],shrink=.8);fig.colorbar(m,ax=ax[0,1],shrink=.8)
    ax[0,1].set_title('RGB SfM depth INPUT (m)');ax[0,2].set_title('Sparse-conditioned MapAnything + GP (m)')
    for a in ax.flat:a.axis('off')
    fig.suptitle('Actual RGB and computed depth; colors show distance/change, not accuracy');fig.tight_layout();fig.savefig(figs/'conditioning_and_prediction.png',dpi=160);plt.close(fig)

    j=NAMES.index('left/000034.png');K=C['K'][j].copy();K[:2]*=512/1440;P=C['poses'][j];rays=o.t.geometry.RaycastingScene.create_rays_pinhole(o.core.Tensor(K),o.core.Tensor(np.linalg.inv(P)),512,384);choices=[('Previous best RGB mesh',Path(json.loads((ROOT/'experiments/rgb_surface_recovery_20261204/research_record.json').read_text())['selected_mesh'])),('Sparse conditioning + GP + RGB points: TSDF',OUT/'models/map_sparse_gp_hard/surface.ply'),('GP, masked2.8m: TSDF',OUT/'models/response_gp_masked_large/surface.ply'),('Previous mesh +44-view depth correction',OUT/'models/best_mesh_map_sparse_gp_allviews/surface.ply')];fig,ax=plt.subplots(2,2,figsize=(12,8))
    for a,(title,path) in zip(ax.flat,choices):
        mesh=o.io.read_triangle_mesh(str(path));scene=o.t.geometry.RaycastingScene(nthreads=3);scene.add_triangles(o.t.geometry.TriangleMesh.from_legacy(mesh));hit=scene.cast_rays(rays,nthreads=3);valid=np.isfinite(hit['t_hit'].numpy());n=hit['primitive_normals'].numpy();light=np.array([.3,-.5,-.8]);light/=np.linalg.norm(light);shade=.3+.7*np.abs(n@light);im=np.repeat(shade[...,None],3,-1);im[~valid]=[.055,.075,.065];a.imshow(np.clip(im,0,1));a.set_title(title);a.axis('off');del mesh,scene,hit;gc.collect()
    fig.suptitle('Actual mesh geometry, same camera; dark pixels = no ray hit');fig.tight_layout();fig.savefig(figs/'geometry_comparison.png',dpi=160);plt.close(fig)
    verified=0
    for path in (OUT/'evaluation').glob('*/frozen.json'):
        frozen=json.loads(path.read_text());assert frozen['protocol_sha256']==sha(OUT/'protocol.json');assert frozen['camera_sha256']==sha(CAM)
        for item in frozen['records']:
            assert sha(item['mesh'])==item['mesh_sha256'];assert len(item['depth_sha256'])==88
            assert sha(Path(item['mesh']).with_name('construction.json'))==item['construction_sha256']
            for file,digest in item['depth_sha256'].items():assert sha(file)==digest
            verified+=1
        assert sha(frozen['baseline'])==frozen['baseline_sha256']
    extra=json.loads((OUT/'evaluation/combined_sparse_gp/supplement_frozen.json').read_text());assert extra['plan_sha256']==sha(OUT/'supplemental_combination_plan.json')
    save(OUT/'verification.json',{'frozen_models_verified':verified,'input_depths_sha256':{str(p):sha(p) for p in sorted((OUT/'conditioning_inputs').glob('*/*.npz'))},'source_sha256':{str(p):sha(p) for p in sorted((ROOT/'scripts').glob('rgb_conditioned*.py'))},'protocol_unchanged':True,'camera_unchanged':True,'sensor_for_fitting':False,'PatchMatch_executed':False,'best_development_case':best,'new_best_score_improves':top['clipped1m_missing1m_cm']<old['clipped1m_missing1m_cm'],'note':'Conditional dense variant/SfM camera trajectories share the same development scene, not blind testing.'})
    logs=OUT/'logs';logs.mkdir(exist_ok=True)
    for p in Path('/tmp').glob('rgb_conditioned*.log'):shutil.copy2(p,logs/p.name)
    print('RESEARCH_RECORDED',str(OUT/'research_summary.txt'),best,top['clipped1m_missing1m_cm'],flush=True)
if __name__=='__main__':main()
