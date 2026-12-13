#!/usr/bin/env python3
"""Deliver round-two hypotheses, failures and actual full-geometry results."""
import argparse,base64,csv,gzip,io,json,os,shutil,sys,zipfile
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/rgb_research_matplotlib')
import numpy as np,open3d as o3d
from PIL import Image,ImageDraw
import rgb_quality_deliver as previous
from rgb_research_common import ROOT,OLD,OUT,IMAGES,DELIVERY,initialize,save,sha

METHODS={
 'mvs_baseline':('기존 OpenMVS','비교 기준','RGB-only COLMAP → OpenMVS. 이전 기준 모델의 전체 형상을 그대로 사용.'),
 'previous_best':('이전 실험의 최저 오차 후보','이전 결과','OpenMVS + RGB DA3 보충점 → graph cut → 사진 기반 mesh refinement. 이전 실험의 최저 오차 후보이며 새 결과와 구분.'),
 'selfcal_focal':('공통 stereo self-calibration + MVS','H1 · 카메라부터 보정','시점마다 다른 stereo pose 대신 모든 촬영에 공통인 좌우 R/T, focal length, 카메라 궤적, RGB 3D track을 bundle adjustment. RGB stereo baseline으로 metre 단위를 고정한 뒤 MVS를 재실행.'),
 'roma_stereo':('RoMa · 같은 시점의 좌우 사진','H2 · 짧은 baseline 대조군','RoMa v2 dense RGB 대응, reverse cycle, reprojection, triangulation angle 검사. 같은 촬영 시점의 13.2cm 좌우 카메라 ray로 깊이를 계산하고 5cm TSDF.'),
 'roma_wide':('RoMa · 이동하며 찍은 사진','H2 · 긴 baseline','같은 시점의 stereo와 +1·2·4 촬영 시점의 사진 대응 중 추정 깊이 불확실성이 가장 낮은 ray pair를 선택. 카메라 이동에 따른 더 큰 삼각측량 각도를 활용.'),
 'roma_multi':('RoMa · 여러 시점 ray 동시 정합','H2 · 직접 구현','Dense RGB 대응에서 cycle/reprojection을 확인하고, 가정한 pixel noise와 triangulation angle로 depth uncertainty를 계산. 최소 2개 다른 시점의 consensus를 구해 여러 ray를 동시에 교차시킨 후 5cm TSDF.'),
 'roma_multi_selfcal':('Self-calibration + RoMa multi-ray','H1 + H2','동일한 RoMa 대응을 새 shared-rig/focal 카메라로 재삼각측량. 카메라 보정과 dense correspondence의 결합이 실제로 유리한지 확인하는 조합.'),
 'roma_multi_denseBA':('Dense track BA + RoMa multi-ray','추가 가설 · 직접 구현','RoMa의 cycle-consistent dense 대응 34,886개를 SIFT track과 함께 shared-rig/focal bundle adjustment에 추가. 카메라·점 위치를 다시 풀고 동일 multi-ray 방식으로 재복원. 원래 구간의 후속 탐색이며 별도 test의 재시험은 아님.'),
 'roma_denseBA_graphcut':('Dense BA + visibility graph cut','추가 가설 · 표면 생성','Dense track BA의 카메라에서 여러 RGB view로 지지되는 RoMa 점들을 만든 뒤 visibility graph cut으로 표면 생성. TSDF에 생긴 틈과 장면 연결 문제를 다른 표면 표현으로 시험하고 사진으로 정점 위치를 보정.'),
 'stair_prior':('계단 tread/riser prior','H3 · 구조 대조군','RGB 건물 수직선으로 up 방향을 추정. RGB MVS profile에서 4개 상승 구간과 총 22개 가설 step을 구성. 관측된 3.2m 폭의 strip만 구조 prior로 교체. 단 수와 크기는 정답이 아님.'),
 'stair_structural':('계단 구조 + RGB edge 최적화','H3 · 직접 구현','단의 진행 순서와 양의 riser 높이를 제약하고, 여러 RGB 사진에서 투영한 step lip과 수평 edge 사이 거리를 최소화. 가림을 RGB depth로 고려. 별도 RGB 시점의 edge alignment와 LiDAR 거리 일치도를 함께 확인.'),
}

def camera(method):return np.load(json.loads((OUT/'models'/method/'reconstruction.json').read_text())['camera'])
def preview(method):
    previous.EXP=OUT;previous.OUT=DELIVERY;previous.source_camera=camera
    previous.preview(method)

def prepare_figures(results):
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    labels=list(results);fig,ax=plt.subplots(1,2,figsize=(13,6))
    vals=[results[m]['student_hall']['clipped_MAE_m'] for m in labels]
    colors=['#999999' if m in ['mvs_baseline','previous_best'] else ('#ce704e' if m.startswith('stair') else '#487d91') for m in labels]
    ax[0].barh(labels,vals,color=colors);ax[0].invert_yaxis();ax[0].axvline(vals[0],color='#888',linestyle='--');ax[0].set_xlabel('Clipped ray MAE including misses (m), lower is better');ax[0].grid(axis='x',alpha=.2)
    for i,v in enumerate(vals):ax[0].text(v+.005,i,f'{v:.3f}',va='center',fontsize=9)
    ax[1].barh(labels,[results[m]['student_hall']['hit_coverage_percent'] for m in labels],color=colors);ax[1].invert_yaxis();ax[1].set_xlim(0,105);ax[1].set_xlabel('Ray hit coverage (%), not accuracy');ax[1].grid(axis='x',alpha=.2)
    fig.tight_layout();fig.savefig(DELIVERY/'geometry_metrics.png',dpi=160);plt.close(fig)
    selected=['mvs_baseline','previous_best','roma_multi_selfcal','roma_multi_denseBA','roma_denseBA_graphcut','stair_structural'];sheet=Image.new('RGB',(720*2,590*3),'white');draw=ImageDraw.Draw(sheet)
    for i,m in enumerate(selected):
        p=DELIVERY/'previews'/m/'geometry_34.jpg';photo=Image.open(p).resize((720,540));x=(i%2)*720;y=(i//2)*590;sheet.paste(photo,(x,y+40));draw.text((x+12,y+12),f'{m} | MAE {results[m]["student_hall"]["clipped_MAE_m"]:.3f}m',fill='black')
    sheet.save(DELIVERY/'same_view_geometry.jpg',quality=92)

def assemble():
    initialize();evaluated={r['method']:r for r in json.loads((OUT/'evaluation/summary.json').read_text())};results={m:evaluated[m] for m in METHODS}
    prepare_figures(results);base=results['mvs_baseline']['student_hall'];models={};records=[]
    def data_image(path):return 'data:image/'+('png' if Path(path).suffix=='.png' else 'jpeg')+';base64,'+base64.b64encode(Path(path).read_bytes()).decode()
    for m,(title,family,desc) in METHODS.items():
        info=json.loads((DELIVERY/'previews'/m/'preview.json').read_text());p=OUT/'models'/m/'surface.ply'
        with p.open('rb') as f:header=f.read(4096).split(b'end_header')[0].decode(errors='ignore')
        triangles=int(next(l.split()[-1] for l in header.splitlines() if l.startswith('element face ')))
        metrics=results[m]['student_hall'];delta=100*(base['clipped_MAE_m']-metrics['clipped_MAE_m'])/base['clipped_MAE_m'];c=camera(m);j=c['names'].tolist().index('left/000026.png')
        ev=results[m];ev['RGB_central_region']=ev['stair_ROI']
        models[m]={'title':title,'family':family,'description':desc,'finding':f'기존 OpenMVS 대비 오차 {abs(delta):.1f}% '+('감소' if delta>=0 else '증가')+f'. Coverage {metrics["hit_coverage_percent"]:.1f}%.','input_RGB_registered':len(c['names']),'RGB_considered':88,'triangles':triangles,'display_triangles':info['display_triangles'],'display_pose':c['poses'][j].tolist(),'evaluation':ev,'binary':json.loads((DELIVERY/'previews'/m/'model.json').read_text()),'renders':{k:data_image(DELIVERY/'previews'/m/f'{k}_34.jpg') for k in ['view','geometry']}}
        for subset in ['all_views','student_hall','stair_ROI']:records.append({'method':m,'subset':subset,**results[m][subset]})
    best=min(models,key=lambda m:models[m]['evaluation']['student_hall']['clipped_MAE_m']);newbest=min([m for m in models if m not in ['mvs_baseline','previous_best']],key=lambda m:results[m]['student_hall']['clipped_MAE_m'])
    improvement=100*(base['clipped_MAE_m']-results[newbest]['student_hall']['clipped_MAE_m'])/base['clipped_MAE_m']
    holdout=json.loads((OUT/'holdout/evaluation/summary.json').read_text());holdoutrows=''.join(f'<tr><td>{r["method"]}</td><td>{r["all_views"]["clipped_MAE_m"]:.3f} m</td><td>{r["all_views"]["hit_coverage_percent"]:.1f}%</td><td>{r["all_views"]["within_10cm_percent"]:.1f}%</td></tr>' for r in holdout)
    process='''<h3>설정 변경을 넘어 세 가설을 시험</h3><ol><li><b>H1 — 카메라 자체의 오류:</b> shared stereo self-calibration과 focal length까지 joint bundle adjustment. 2,600여 개의 전체 RGB track을 보정에서 제외하고 재투영으로 검증. 고정 rig보다는 개선됐으나 기존 COLMAP의 RGB 검증 오차보다 높았습니다.</li><li><b>H2 — baseline과 깊이 불확실성:</b> 공식 RoMa v2를 Mac Metal에서 실행. 좌우 stereo뿐 아니라 로봇 이동으로 생긴 긴 baseline의 대응을 계산하고, cycle 검사·삼각측량 각도·불확실성 기반 consensus·multi-ray intersection을 직접 연결했습니다.</li><li><b>H3 — 계단의 구조:</b> RGB 수직선에서 up 방향을 추정하고 tread/riser 형태를 명시적으로 모델링. 구조 prior만 쓴 모델과 RGB projected-edge 최적화 모델을 비교했습니다. step 수와 치수는 추론 가설이며 정답을 입력하지 않았습니다.</li><li><b>형상 고정 후 평가:</b> 모든 모델과 camera SHA256을 확정한 뒤 raw LiDAR ray로 평가. 같은 구간의 기존 점수는 이미 보았으므로 탐색 결과로 해석하고, RGB로 고른 다른 시퀀스에서도 H2를 고정 조건으로 시험했습니다.</li></ol>'''
    limits='''<ul><li>이번 추가 실험은 새 neural network를 학습하거나 논문 수준의 novelty를 입증한 결과가 아닙니다. 기존 알고리즘을 바탕으로 가설·자체 구현·대조군·실패 원인을 갖춘 연구 실험입니다.</li><li>원래 학생회관 구간은 이전 LiDAR 평가 결과에 이미 노출됐습니다. 별도 시퀀스 01-26-15-36-18은 이번 round의 개발·방법 선택에 해당 LiDAR를 사용하지 않았습니다. 평가 후 다시 튜닝하지 않았습니다.</li><li>LiDAR는 어떤 모델의 표면·카메라 위치·scale fitting에도 입력하지 않았습니다. RGB stereo baseline 13.213cm와 camera metadata를 사용했습니다.</li><li>거리 지표는 RGB 카메라 궤적과 camera–LiDAR extrinsics의 불확실성을 포함한 센서 일치도입니다. 측량 정답의 절대 정확도가 아닙니다. missing에는 1m, 거리 오차는 1m clipping을 적용했습니다.</li><li>기하 평가와 3D viewer는 구분됩니다. 평가는 전체 원본 mesh, 화면은 최대 12만 삼각형의 축소본입니다. 회색 모드로 형태를 확인하세요.</li><li>H3의 단 수는 높이 profile과 약한 15cm riser 가정에서 시작한 가설입니다. 여러 사진의 edge가 맞더라도 step 수와 metric geometry가 정답임을 뜻하지 않습니다. 관측된 폭 3.2m의 일부 strip만 교체했습니다.</li><li>H2의 uncertainty는 1.5px match noise 가정에서 계산한 근사값입니다. 실제 오차를 보장하는 통계적 신뢰구간이 아닙니다.</li></ul><h3>별도 RGB 구간에서의 평가</h3><p>밝은 실외 RGB contact sheet를 보고 구간을 선택했습니다. 32장 중 30장이 SfM에 등록됐습니다. 동일 parameters로 stereo / wide / multi-ray를 시험하고 geometry를 freeze한 뒤 처음 sensor 평가를 실행했습니다.</p><table><thead><tr><th>방법</th><th>MAE ↓</th><th>Coverage</th><th>10cm 이내</th></tr></thead><tbody>'''+holdoutrows+'''</tbody></table><h3>공식 자료와 사용 범위</h3><p><a href="https://github.com/Parskatt/RoMaV2">RoMa v2 공식 code/weights</a>, <a href="https://github.com/colmap/colmap">COLMAP</a>, <a href="https://github.com/cdcseacave/openMVS">OpenMVS</a>, <a href="https://github.com/isl-org/Open3D">Open3D</a>. <a href="https://github.com/davnords/RoMa-Omega">RoMa-Ω</a>와 <a href="https://github.com/facebookresearch/vggt-omega">VGGT-Ω</a>도 검토했으나 backbone 가중치 접근이 401로 거부되어 실행하지 않았습니다. 공개되지 않거나 실행하지 않은 방법을 결과에 포함하지 않았습니다.</p>'''
    process+='<p><b>추가 가설:</b> 긴 baseline의 RoMa 대응 34,886개를 SIFT track과 함께 bundle adjustment에 넣어 궤적과 3D point를 다시 추정했습니다. 이 카메라에서 만든 여러-view 지지 점군을 TSDF / visibility graph cut + 사진 기반 mesh refinement로 각각 복원했습니다. 별도 구간의 첫 평가 뒤 원래 학생회관에서 수행한 후속 실험이며, 별도 구간의 재시험은 아닙니다.</p>'
    limits+='<p><b>중요한 범위:</b> 위 별도 구간 표는 H2 초기 stereo / wide / multi-ray 분기의 고정 조건 비교입니다. 최종 dense BA + graph cut 조합을 별도 구간에서 시험한 결과는 아닙니다. 여러 조합이 함께 바뀐 최종 후보의 개선을 dense BA 단독의 기여로 해석할 수 없습니다.</p>'
    prior=results['previous_best']['student_hall']['clipped_MAE_m'];newvalue=results[newbest]['student_hall']['clipped_MAE_m']
    recordfinding=(f'이전 최저 오차 {prior:.3f}m → {newvalue:.3f}m로 낮아졌습니다.' if newvalue<prior else f'이전 최저 오차 {prior:.3f}m를 넘어서지는 못했습니다(새 후보 {newvalue:.3f}m).')
    overview=f'카메라 보정·긴 baseline 대응·계단 구조 prior의 세 가설과 dense track BA 후속 실험을 실제 구현했습니다. 새 후보 중 최저 오차는 {METHODS[newbest][0]}, 기존 OpenMVS 대비 {abs(improvement):.1f}% '+('감소했습니다. ' if improvement>=0 else '증가했습니다. ')+recordfinding+' Coverage 감소도 있으므로 거리 오차·누락을 함께 보세요. 최종 dense BA + graph cut 조합은 별도 장면에서 아직 검증하지 않았습니다.'
    payload={'models':models,'initial_method':newbest,'input_image':data_image(DELIVERY/'input_RGB.jpg'),'metric_image':data_image(DELIVERY/'geometry_metrics.png'),'roi_image':data_image(DELIVERY/'same_view_geometry.jpg'),'overview':overview,'process_html':process,'limits_html':limits,'evaluation_note':f'학생회관 26개 시점, {base["returns"]:,}개 raw LiDAR return. 3–35m, factory K로 고정된 공통 FOV, no ICP/scale fitting. 이전 점수에 노출된 탐색 구간입니다.'}
    template=(ROOT/'scripts/rgb_quality_viewer.html').read_text().replace('RGB 사진으로 만든 3D 복원 결과','RGB 3D 복원 · 추가 연구 실험').replace('RGB 88장 기준 · 96장 SfM 확장','학생회관 RGB 88장 · 별도 구간 30장').replace('계단 ROI를 지정한 RGB 영역','같은 시점에서 본 전체 형상').replace('LiDAR를 보기 전에 RGB에서 고정한 영역입니다. 계단 한 단의 높이를 직접 실측한 평가는 아닙니다.','모든 이미지는 원본 전체 mesh를 같은 RGB 카메라 시점에서 렌더링했습니다. 계단 ROI 지표는 이전 실험에서 RGB로 정한 동일 영역을 사용합니다.')
    (DELIVERY/'추가연구_3D_결과비교.html').write_text(template.replace('__EXPERIMENT_DATA__',json.dumps(payload,ensure_ascii=False)))
    with (DELIVERY/'metrics.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    save(DELIVERY/'summary.json',{'overview':overview,'new_best':newbest,'best_including_previous':best,'original_scene':results,'separate_scene':holdout,'model_sources':{m:str(OUT/'models'/m/'surface.ply') for m in models}})
    report=[overview,'','入力: RGB 좌우 44쌍 88장, 학생회관 01-26-15-41-24. NIR·LiDAR를 복원에서 제외. 96장 중 기존 RGB-only SfM 등록 88장을 동일하게 사용.','추가 검증 구간: 01-26-15-36-18, 32장 중 RGB-only SfM 등록 30장.','', 'H1 카메라 joint self-calibration']
    sel=json.loads((OUT/'selfcal_selection.json').read_text())
    for r in sel['results']:report.append(f'{r["mode"]}: 보정에서 제외한 RGB track의 median reprojection {r["heldout"]["median_px"]:.3f}px. 원래 COLMAP은 {r["original_heldout"]["median_px"]:.3f}px.')
    paircount=len(json.loads((OUT/'dense_pairs.json').read_text())['pairs'])
    report+=['shared R/T와 focal length를 함께 보정한 분기로 OpenMVS를 다시 실행. hard rig보다 RGB 검증이 낫지만 원래 COLMAP보다 낫지는 않았음.','', 'H2 긴 baseline dense correspondence',f'RoMa v2 2.0.1 official, 512×512 fast, bidirectional, Apple MPS. 원래 구간 {paircount} pair, 별도 구간도 동일한 pair 선택 규칙.','reverse cycle <1.5px(512 grid), overlap>.5, triangulation angle>.2deg, native reprojection<3px.','같은 시점 stereo / 최소 불확실성 pair / 2개 이상 다른 시점 consensus + multi-ray intersection의 대조군. 1.5px noise 가정의 uncertainty이며 실제 신뢰구간 아님. 5cm TSDF.','', 'H3 계단 inverse graphics','RGB LSD 수직선에서 up 추정 → RGB MVS profile에서 상승 flight 탐지 → tread/riser 모델 → 사진 수평 edge와 투영 오차 최소화.','양의 tread·riser increments를 최적화하여 inverted step을 방지. 26·30·34번 RGB로 fit, 24·28·32번 RGB로 edge 검증.','4개 flight, 총22개 step은 가설이며 단 수와 치수를 검증한 결과가 아님. 3.2m strip만 바꾸고 밖의 기존 형상 유지.','초기에는 가려진/화면 밖 edge가 30px 벌점으로 포화. RGB depth와 초기 model의 고정 visibility mask로 수정. soft height penalty만으로 큰 riser가 생긴 문제는 양의 increment hard bounds로 수정.','', '전체 형상 평가(학생회관, lower MAE is better)']
    for m in models:
        a=results[m]['student_hall'];s=results[m]['stair_ROI'];report.append(f'{METHODS[m][0]}: MAE {a["clipped_MAE_m"]:.4f}m, coverage {a["hit_coverage_percent"]:.2f}%, 10cm {a["within_10cm_percent"]:.2f}%, stair ROI MAE {s["clipped_MAE_m"]:.4f}m.');report.append(METHODS[m][2])
    report+=['','別도 구간(동일한 frozen 조건, evaluation 후 추가 튜닝 없음)']
    for r in holdout:report.append(f'{r["method"]}: {r["all_views"]}')
    denseba=json.loads((OUT/'dense_bundle/report.json').read_text())
    report+=['','추가 dense track BA 실험',f'RoMa dense track {denseba["added_dense_two_view_tracks"]}개를 기존 SIFT track에 추가하여 shared rig/focal/카메라/3D point를 joint optimize. Held-out SIFT median reprojection {denseba["heldout_RGB_before"]["median_px"]:.3f} → {denseba["heldout_RGB_after"]["median_px"]:.3f}px.','이 후속 분기는 별도 구간의 sensor 평가 이후 원래 구간에서 시작했으며, 별도 구간을 새로운 blind test라고 재사용하지 않았다.','동일한 dense-BA ray depth를 TSDF / visibility graph cut + photometric refinement로 비교.','', '해석과 남은 문제','센서 거리 일치도이며 절대 측량 정확도가 아니다. 원래 구간은 이전 점수에 노출돼 독립 test가 아니다.','계단 shape prior가 보기에는 매끈해져도 실제 geometry 오차를 줄이지 못할 수 있다. RGB edge 대응은 색 경계와 실제 형상 경계의 혼동이 남는다.','기존 공식 도구: COLMAP, OpenMVS, RoMa v2, Open3D. 직접 작성: shared calibration/held-out track 검증, uncertainty-seeded multi-ray consensus, dense track joint BA, 계단 constrained inverse graphics, frozen sensor 평가/독립 구간 설정/portable viewer.','RoMa-Ω/VGGT-Ω: 코드 검토, weight HEAD 요청 HTTP401. 실행했다고 주장하지 않음.','새 network/새 논문을 제안했다고 주장하지 않음. 현재 결과는 실패 조건과 ablation을 갖춘 자체 실험.','', '재현 코드와 실제 로그: 실험기록_코드.zip','원본 전체 geometry: experiments/rgb_research_20261124/models/*/surface.ply','별도 구간 geometry: experiments/rgb_research_20261124/holdout/models/*/surface.ply']
    (DELIVERY/'실험과정_결과.txt').write_text('\n'.join(report).replace('入力:','입력:').replace('別도','별도'))
    for m in [newbest]:
        mesh=o3d.io.read_triangle_mesh(str(OUT/'models'/m/'surface.ply'));c=camera(m);P=c['poses'][c['names'].tolist().index('left/000026.png')];q=((np.asarray(mesh.vertices)-P[:3,3])@P[:3,:3]-[0,-4,22])*[1,-1,-1];mesh.vertices=o3d.utility.Vector3dVector(q);previous.write_glb(mesh,DELIVERY/'새실험_최저오차_전체.glb');check=o3d.io.read_triangle_mesh(str(DELIVERY/'새실험_최저오차_전체.glb'));assert len(check.triangles)==len(mesh.triangles)
    with zipfile.ZipFile(DELIVERY/'실험기록_코드.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
        paths=list((ROOT/'scripts').glob('rgb_research_*'))+list((ROOT/'scripts').glob('rgb_quality_*'))+list(OUT.glob('*.json'))+list(OUT.glob('selfcal_*/*.json'))+list(OUT.glob('selfcal_*/cameras.npz'))+list(OUT.glob('models/*/*.json'))+list(OUT.glob('evaluation/*.json'))+list(OUT.glob('stair_structure/*.json'))+list(OUT.glob('holdout/*.json'))+list(OUT.glob('holdout/evaluation/*.json'))+list(OUT.glob('holdout/models/*/*.json'))+list(OUT.glob('dense_bundle/*.json'))+list(OUT.glob('dense_bundle/cameras.npz'))+list(OUT.glob('dense_graphcut/*.json'))+list(OUT.glob('logs/*.log'))
        for p in paths:
            if p.is_file():z.write(p,p.relative_to(ROOT))
        for name in ['metrics.csv','실험과정_결과.txt','summary.json']:z.write(DELIVERY/name,name)
    print('DELIVERED',newbest,improvement,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['preview','assemble']);p.add_argument('--method');a=p.parse_args()
    initialize();Image.open(IMAGES/'left/000026.png').resize((720,540)).save(DELIVERY/'input_RGB.jpg',quality=90)
    if a.stage=='preview':preview(a.method)
    else:assemble()
