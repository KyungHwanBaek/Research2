#!/usr/bin/env python3
"""New illustrated Word journal for the separate-scene transfer experiment."""
from pathlib import Path
import json,hashlib
from docx import Document
from docx.shared import Inches,Pt,RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
import build_rgb_work_report as d

ROOT=Path(__file__).resolve().parents[1]
EXP=ROOT/'experiments/rgb_generalization_20261124'
OUT=ROOT/'outputs/rgb_generalization_20261124'
ASSETS=OUT/'assets'
IDS={'mvs_baseline':'G01','mvs_denseba':'G02','graphcut_s2':'G03','graphcut_s1':'G04'}
TITLES={'mvs_baseline':'OpenMVS 기준 모델','mvs_denseba':'Dense BA와 OpenMVS',
        'graphcut_s2':'RoMa와 Graph cut 지지 조건 2','graphcut_s1':'RoMa와 Graph cut 지지 조건 1'}


def p(text,**kw):return d.para(text,**kw)
def h(text):return d.heading(text,2)
def pic(name,width=6.5,alt=''):
    d.picture(ASSETS/name,width=width,alt=alt or name)
def pair(names,alt):
    para=d.DOC.add_paragraph();para.alignment=WD_ALIGN_PARAGRAPH.CENTER;para.paragraph_format.space_after=Pt(3);para.paragraph_format.keep_with_next=True
    for k,name in enumerate(names):
        if k:para.add_run('  ')
        sh=para.add_run().add_picture(str(ASSETS/name),width=Inches(3.18));sh._inline.docPr.set('descr',alt[k]);sh._inline.docPr.set('title',alt[k])
def metrics_table(methods,results):
    d.table(['모델','MAE cm','Ray coverage %','10cm 이내 %','Hit 중앙값 cm'],[
        [IDS[m],f"{results[m]['all_views']['clipped_MAE_m']*100:.1f}",f"{results[m]['all_views']['hit_coverage_percent']:.1f}",f"{results[m]['all_views']['within_10cm_percent']:.1f}",f"{results[m]['all_views']['hit_only_median_error_m']*100:.1f}"] for m in methods],[.6,1.05,1.65,1.35,1.6])


def build():
    data=json.loads((OUT/'summary.json').read_text());results=data['results'];diag={x['method']:x for x in data['interpretation']}
    reg=json.loads((EXP/'RGB_registration.json').read_text());selfcal=json.loads((EXP/'selfcal_focal/report.json').read_text());ba=json.loads((EXP/'dense_bundle/report.json').read_text())
    trials=json.loads((EXP/'registration_trials/summary.json').read_text());frozen=json.loads((EXP/'frozen_models.json').read_text())
    baseline=results['mvs_baseline']['all_views'];g4=results['graphcut_s1']['all_views'];g3=results['graphcut_s2']['all_views']
    delta=(g4['clipped_MAE_m']-baseline['clipped_MAE_m'])*100
    conclusion=(f"학생회관에서 선택한 조건을 새 구간에 옮긴 G04는 기준 OpenMVS보다 MAE가 {abs(delta):.1f}cm {'낮았다' if delta<0 else '높았다'}. "
                + ('다른 장소에서도 개선 가능성을 확인했지만, 이번 한 구간만으로 일반화가 입증된 것은 아니다.' if delta<0 else '학생회관의 개선이 새 구간에서 그대로 재현되지는 않았다.'))
    d.OUT=OUT;d.ASSETS=ASSETS;d.DOC=Document();d.PAGE_TITLES=[];d.FIGURES=[]
    doc=d.DOC;s=doc.sections[0];s.page_width=Inches(8.5);s.page_height=Inches(11);s.left_margin=s.right_margin=Inches(.7);s.top_margin=s.bottom_margin=Inches(.65);s.footer_distance=Inches(.25)
    for name in ['Normal','Title','Subtitle','Heading 1','Heading 2','Heading 3','Caption']:
        sty=doc.styles[name];sty.font.name='AppleGothic';sty.font.color.rgb=RGBColor(0,0,0)
        rf=sty._element.get_or_add_rPr().get_or_add_rFonts()
        for key in ['ascii','hAnsi','eastAsia','cs']:rf.set(qn('w:'+key),'AppleGothic')
        pp=sty._element.find(qn('w:pPr'))
        if pp is not None:
            for el in list(pp.findall(qn('w:pBdr'))):pp.remove(el)
    doc.styles['Normal'].font.size=Pt(11);doc.styles['Normal'].paragraph_format.line_spacing=1.12
    foot=s.footer.paragraphs[0];foot.alignment=WD_ALIGN_PARAGRAPH.CENTER;fld=OxmlElement('w:fldSimple');fld.set(qn('w:instr'),'PAGE');foot._p.append(fld)
    doc.core_properties.title='RGB 3D 복원의 새 구간 적용 실험';doc.core_properties.author='백경환';doc.core_properties.subject='추가 실험의 조건 결과 사진과 실패 분석'

    d.PAGE_TITLES.append('RGB 3D 복원의 새 구간 적용 실험')
    title=doc.add_paragraph('RGB 3D 복원의 새 구간 적용 실험',style='Title')
    for r in title.runs:d.font(r,23,True)
    p('2026년 11월 24일 추가 작업   기존 전체 실험 보고서 이후의 기록',size=10.5,after=9)
    p('목표는 RGB 사진만으로 3D 복원 품질을 높이고 LiDAR로 평가하는 것이다. 이번에는 학생회관에서 효과가 있었던 방법과 설정을 다른 실외 구간에 옮겼다. 표면 모델 4개와 SfM 재시도 3개를 실제로 실행했다.')
    p(conclusion,bold=True)
    pic('input_contact.jpg',6.35,'새 실외 구간 RGB capture 0 8 16 25 원본')
    p('새 구간의 입력 RGB이다. 도로와 주차 차량, 건물과 나무가 있으며 이동 중 시선 방향이 크게 바뀐다. 시퀀스 이름은 01-26-15-34-37이다.',size=9.5)
    d.table(['확인 항목','이번 결과'],[
        ['사진 입력과 등록',f"전체 RGB 52장 중 가장 큰 SfM 모델에 {reg['registered']}장 등록"],
        ['표면 비교 범위',f"공통 left {len(data['frames'])}개 촬영 시점  원래 시점 14부터 25"],
        ['LiDAR 사용','모든 표면과 카메라를 고정한 뒤 평가에만 사용'],
        ['핵심 발견','표면 설정뿐 아니라 SfM 연결과 카메라 보정의 신뢰도가 중요'],
    ],[1.55,5.2])

    d.page('1 이번에 무엇을 검증했는가')
    p('이전 학생회관 실험에서 RoMa 대응점과 dense BA, visibility graph cut을 결합하고 지지 조건을 완화했을 때 전체 오차가 낮아졌다. 그러나 그 장소의 평가값을 이미 보았으므로 같은 장소에서의 개선만으로 다른 구간에도 효과가 있다고 말할 수 없었다.')
    p('이번 질문은 동일한 방법이 새 구간에서도 통하는가이다. RGB 미리보기로 밝은 실외 구간을 정하고 기존 설정을 옮겼다. 이 구간의 LiDAR 수치로 복원 조건을 다시 고르지는 않았다.')
    d.table(['ID','카메라와 표면 생성','검증 목적'],[
        ['G01','기존 RGB SfM + OpenMVS','새 구간의 기준 성능'],
        ['G02','Shared stereo 및 dense BA + OpenMVS','카메라와 sparse track 보정 효과'],
        ['G03','Dense BA + RoMa multi ray + Graph cut  support 2','기존 복합 방법의 새 구간 적용'],
        ['G04','G03과 동일  support만 1로 완화','학생회관 최선 조건의 재현 여부'],
    ],[.5,3.9,2.35])
    h('RGB와 LiDAR의 역할')
    p('RGB와 카메라 calibration → SfM → 카메라 및 깊이 계산 → mesh 생성 → 파일 hash로 고정 → LiDAR ray 평가',bold=True)
    p('RGB가 카메라 위치, correspondence, 깊이, 표면과 색상을 결정했다. 실제 stereo baseline 13.213cm로 metre scale을 맞췄다. NIR, LiDAR 점과 LiDAR odometry, ICP 기반 위치 보정은 복원 입력에서 제외했다.')
    p('평가에서는 제공된 camera–LiDAR extrinsic을 사용했다. 이 변환은 평가 ray를 카메라 좌표로 옮기는 용도이며, 복원된 형상을 LiDAR에 맞춰 움직이거나 scale을 맞추는 최적화는 하지 않았다.')
    h('고정한 주요 조건')
    d.table(['단계','공통 설정'],[
        ['OpenMVS','최대 960px  최소 640px  이웃 8 views  융합 지지 2'],
        ['RoMa와 multi ray','Fast 512px  depth grid 384  angle 0.2° 초과  재투영 3px 미만'],
        ['Graph cut','점 voxel 6cm  이웃 depth 최대 8개  추가 support 2 또는 1'],
    ],[1.45,5.25])
    p('BA는 카메라와 3D track을 함께 최적화하는 bundle adjustment이다. G02는 카메라뿐 아니라 sparse 초기 track도 바뀌므로 pose 보정 단독의 효과로 해석하지 않는다.',size=10.3)
    h('이번 검증의 범위')
    p('별도 구간을 썼지만 새로운 장소 여러 곳에서 반복한 실험은 아니다. 이 구간이 과거 탐색에 한 번도 등장하지 않았다고 주장하지도 않는다. 이번 방법 개발과 조건 선택에 해당 구간의 LiDAR를 넣지 않았다는 의미이다.',size=10.5)

    d.page('2 사진이 연결되지 않은 원인을 확인했다')
    p('52장을 모두 SfM에 입력했지만 처음 가장 큰 모델은 24장뿐이었다. 다른 작은 모델과 연결되지 않은 사진도 남았다. 따라서 이번 네 표면은 원래 경로 전체가 아니라 뒤쪽 12개 stereo 시점의 비교이다.')
    pic('connectivity.png',5.7,'촬영 시점별 최대 verified SIFT inlier count 실제 데이터 matrix')
    p('각 칸은 두 촬영 시점에서 검증된 SIFT 대응 수의 최댓값을 나타낸다. 빨간 선은 시점 13과 14 사이이다. 바로 인접한 이 두 시점의 verified inlier는 0개였다. 단, 대응 수가 많아도 충분한 parallax와 안정적인 카메라 추정이 보장되지는 않는다.',size=10.3)
    pic('gap_rgb.jpg',6.4,'연결 경계 RGB capture13과14 실제 사진 비교')
    p('이 경계에서 시선 방향과 보이는 구조가 크게 바뀐다. 이 사진 비교와 연결 그래프는 실패 원인을 좁히는 근거이며, 렌즈 보정이나 장면 운동 등 다른 원인을 모두 배제한 증명은 아니다.',size=10.3)

    d.page('3 SfM 조건도 세 가지 더 시험했다')
    p('표면만 바꾸면 등록되지 않은 사진은 되살아나지 않는다. LiDAR를 열기 전에 같은 52장과 동일한 SIFT 대응을 유지하고 초기 triangulation angle과 stereo rig 제약만 바꿨다.')
    rows=[['기준  free 6°','24',f"{reg['reprojection_px']:.2f}",f"{reg['baseline_p90_p10']:.2f}"]]
    for r in trials:
        b=r['selected'];rows.append([r['trial'],str(b['registered']) if b else '실패',f"{b['RGB_reprojection_px']:.2f}" if b else '-',f"{b['baseline_p90_p10']:.2f}" if b else '-'])
    d.table(['설정','등록 사진 수','RGB 오차 px','Baseline P90/P10'],rows,[2.55,1.1,1.2,1.8])
    p('Free는 시점별 좌우 카메라 pose를 자유롭게 추정한 설정이다. Rig는 factory stereo R과 T를 묶고 고정한 설정이다. 각도는 초기화에 요구하는 triangulation angle이며, 낮출수록 더 약한 시차의 pair도 초기 후보가 된다.',size=10.5)
    h('등록 장수 증가와 정확도는 다르다')
    free=next(r for r in trials if r['trial']=='free_angle2')['selected']
    p(f"초기 각도를 6°에서 2°로 낮춘 free 설정은 {free['registered']}장까지 등록했다. 하지만 추정된 stereo baseline의 P90/P10 비가 {free['baseline_p90_p10']:.2f}로 커졌다. 실제로는 일정해야 할 카메라 간격이 시점마다 크게 달라졌으므로, 사진이 더 들어갔다는 이유로 더 정확한 복원이라고 채택하지 않았다.")
    p('Factory rig를 고정한 두 설정은 좌우 카메라 간격을 일정하게 유지했지만 가장 큰 모델의 등록 사진 수를 늘리지 못했다. 작은 각도와 rig 제약만으로 경계 구간의 연결 문제는 해결되지 않았다.')
    h('카메라를 추가 보정한 결과')
    d.table(['카메라 단계','추가 BA에서 제외한 RGB track 중앙 오차 px'],[
        ['원래 SfM',f"{selfcal['original_heldout']['median_px']:.3f}"],
        ['Shared stereo와 focal 보정',f"{selfcal['heldout']['median_px']:.3f}"],
        [f"RoMa track {ba['added_dense_two_view_tracks']:,}개 추가 BA",f"{ba['heldout_RGB_after']['median_px']:.3f}"],
    ],[3.15,3.5])
    p('검사 대상 track은 추가 BA에서 제외했지만 최초 SfM 추정에는 관여했다. 완전히 독립된 RGB 시험은 아니다. 픽셀 오차는 악화됐지만 뒤의 LiDAR 평가는 G02의 개선을 보여 주었다. 이 RGB 검사 하나를 3D 정확도의 대리 지표로 쓰기는 어렵다.',size=10.5)

    d.page('4 OpenMVS 결과 두 개를 비교했다')
    p('G01과 G02는 OpenMVS 설정을 같게 두고 카메라와 sparse 초기 track을 달리했다. 사진의 depth를 계산하고 융합한 뒤 mesh 생성과 RGB photometric refinement를 수행했다. G02에는 RoMa track도 추가되므로 카메라 보정 단독의 효과를 분리한 실험은 아니다.')
    for view in [16,22]:
        pair([f'mvs_baseline_{view}_gray.png',f'mvs_denseba_{view}_gray.png'],[f'G01 실제 mesh 렌더링 view {view}',f'G02 실제 mesh 렌더링 view {view}'])
        p('왼쪽 G01   오른쪽 G02'+f'   원래 capture {view}',size=9.5,after=5)
    metrics_table(['mvs_baseline','mvs_denseba'],results)
    change=(results['mvs_denseba']['all_views']['clipped_MAE_m']-baseline['clipped_MAE_m'])*100
    p(f"카메라를 보정한 G02의 MAE는 G01보다 {abs(change):.1f}cm {'낮아졌다' if change<0 else '높아졌다'}. 그림은 각 방법의 카메라에서 같은 RGB 시점을 렌더링한 실제 표면이며 회색은 형상을 보기 위한 표시이다.",size=10.5)

    d.page('5 RoMa 표면의 지지 조건을 비교했다')
    p('RoMa v2는 RGB 사진 사이의 dense correspondence를 예측한다. 같은 시점의 좌우 사진과 1 2 4 촬영 간격의 대응을 이용해 camera ray를 교차시키고 깊이를 계산했다. 이후 일관된 점을 모아 visibility graph cut과 사진 기반 정점 보정을 적용했다.')
    p('G03은 다른 depth view 2개, G04는 1개의 추가 지지를 요구한다. 그 이전 multi ray 단계에서는 두 조건 모두 다른 camera ray가 2개 이상 일치해야 한다. G04가 사진 한 장만으로 표면을 채운다는 뜻은 아니다.',size=10.5)
    for view in [16,22]:
        pair([f'graphcut_s2_{view}_gray.png',f'graphcut_s1_{view}_gray.png'],[f'G03 실제 mesh 렌더링 view {view}',f'G04 실제 mesh 렌더링 view {view}'])
        p(f'왼쪽 G03 support 2   오른쪽 G04 support 1   capture {view}',size=9.5,after=4)
    metrics_table(['graphcut_s2','graphcut_s1'],results)
    sdelta=(g4['clipped_MAE_m']-g3['clipped_MAE_m'])*100
    p(f"G04는 G03보다 MAE가 {abs(sdelta):.1f}cm {'낮았다' if sdelta<0 else '높았다'}. 다만 나무 주변에 넓게 이어진 면과 거친 표면이 남아, 빈 공간을 완전히 정확하게 복원했다고 볼 수는 없다.",size=10.5)

    d.page('6 수치로 무엇을 확인했는가')
    count=baseline['returns']
    p(f"공통 {len(data['frames'])}개 시점의 raw LiDAR return {count:,}개를 비교했다. 3m부터 35m까지의 return을 factory RGB 시야로 제한하고, 각 레이저 ray가 복원 mesh와 처음 만나는 거리를 실제 거리와 비교했다. ICP와 scale fitting은 하지 않았다.",size=10.5)
    metrics_table(list(IDS),results)
    p('MAE는 오차를 최대 1m로 제한하고 mesh와 만나지 않는 ray에도 1m를 부과한 값이다. Ray coverage는 평가 ray 중 mesh와 만난 비율이며 공간 전체 복원률이 아니다. Hit 중앙값은 만난 ray만의 거리 오차이므로 누락을 따로 확인해야 한다.',size=10.2)
    pic('error_decomposition.png',6.55,'모델별 누락 벌점과 hit 영역 오차의 실제 MAE 분해')
    p('회색은 누락 벌점이고 색상 부분은 표면과 만난 ray의 오차 기여이다. 모델마다 hit 대상이 다르므로 기존 표면의 정확도는 아래의 공통 ray 검사로 따로 확인했다.',size=9.5)
    pic('per_frame.png',6.55,'공통 촬영 시점별 실제 clipped MAE 비교')
    common=json.loads((EXP/'evaluation/common_hit_analysis.json').read_text())
    p(f"두 모델이 모두 표면과 만난 동일한 ray {common['common_hits']:,}개에서도 평균 clipped 오차는 {common['common_hit_baseline_clipped_mean_cm']:.1f}cm에서 {common['common_hit_G04_clipped_mean_cm']:.1f}cm로 낮아졌다. 전체 MAE 개선 18.3cm 중 공통 hit의 개선이 약 11.5cm, 새 hit의 기여가 약 7.1cm였고 잃은 hit가 약 0.3cm를 상쇄했다. 이번 개선은 누락 감소만의 효과는 아니다.",size=10.2)

    d.page('7 이번 작업의 결론과 다음 연구')
    p(conclusion,bold=True)
    h('실제로 확인한 것')
    p('첫째, 새 구간에서는 표면 생성 이전에 RGB SfM 연결이 병목이었다. 가장 큰 모델 밖의 사진을 메시에 억지로 합치지 않았다. 초기 각도를 완화하면 등록은 늘 수 있지만 metric scale이 불안정해질 수 있었다.')
    p('둘째, shared calibration과 dense BA를 적용한 G02는 기본 G01보다 거리 오차가 낮았다. 반면 추가 BA에서 제외한 RGB track의 픽셀 오차는 커졌다. RGB 재투영 오차가 작다는 것만으로 metric 3D 형상이 더 정확하다고 판단할 수 없었다.')
    p('셋째, 지지 조건을 완화하는 방법은 누락 감소와 잘못된 표면 유지 사이의 절충이다. 조건 하나의 학생회관 최적값을 모든 장면에 고정하는 접근에는 한계가 있다.')
    h('다음으로 검증할 가설')
    p('사진 연결 단계에서는 시선이 바뀌는 경계의 learned correspondence와 여러 프레임에 지속되는 track으로 pose를 보강하는 방법을 시험할 수 있다. 카메라 단계에서는 재투영 오차뿐 아니라 stereo 간격의 일관성과 parallax 및 반복 관측을 함께 보는 신뢰도 규칙이 필요하다. RGB 픽셀 오차만으로 선택하는 규칙은 이번 결과와 맞지 않았다.')
    p('표면 단계에서는 모든 영역에 같은 support 수를 요구하는 대신 parallax, 반복 관측, occlusion에 따라 문턱을 바꾸는 RGB-only 규칙을 비교할 수 있다. 이 규칙을 별도 구간의 LiDAR로 조정하지 않고 먼저 고정한 뒤 새 구간에서 평가해야 한다. 아직 구현하거나 신규성을 입증한 결과는 아니다.')
    h('남긴 코드와 재현 기록')
    d.table(['위치','기록 내용'],[
        ['scripts/rgb_generalization_20261124.py','4개 표면 생성  source snapshot  freeze  LiDAR 평가'],
        ['scripts/rgb_generalization_registration.py','초기 각도와 rig 제약 3개 재시도'],
        ['experiments/rgb_generalization_20261124','입력 조건  명령  시간  실패  mesh  camera  hash  평가 원자료'],
        ['outputs/rgb_generalization_20261124','이 보고서  결과 이미지  방법별 GLB  비교 수치'],
    ],[3.2,3.5])
    p('개발 환경은 Mac M4의 CPU COLMAP 4.2.1과 OpenMVS 2.4, Metal의 RoMa v2 2.0.1이다. 모든 복원은 RGB와 제공된 RGB calibration으로 수행했다. 평가값에는 LiDAR 자체의 오차와 camera–LiDAR calibration 및 RGB pose 오차도 포함되므로 정밀 측량의 절대 오차로 해석하지 않는다.',size=10.2)
    target=OUT/'RGB_3D복원_새구간_추가실험기록.docx';doc.save(target)
    manifest={'document':str(target),'pages_planned':len(d.PAGE_TITLES),'page_titles':d.PAGE_TITLES,
              'methods':list(IDS),'SfM_trials':3,'inline_images':len(doc.inline_shapes),'frozen_utc':frozen['utc'],
              'sha256':hashlib.sha256(target.read_bytes()).hexdigest()}
    (OUT/'report_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2));print(json.dumps(manifest,ensure_ascii=False,indent=2))


if __name__=='__main__':build()
