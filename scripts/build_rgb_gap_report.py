#!/usr/bin/env python3
"""Focused Korean Word report for the user-marked left planter gap."""
from pathlib import Path
import json,hashlib
from docx import Document
from docx.shared import Inches,Pt,RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
import build_rgb_work_report as d

ROOT=Path(__file__).resolve().parents[1]
EXP=ROOT/'experiments/rgb_gap_roi_20261124'
OUT=ROOT/'outputs/rgb_gap_roi_20261124'
ASSETS=OUT/'assets'
METHODS=['baseline','raw_visibility','crop_multi','crop_pair','supported_patch']
LABELS=['기존 RGB 기준','원본 대응의 visibility 활용','Crop 다시점 복원','Crop temporal pair','RGB 근거를 제한한 patch']


def p(t,**kw):return d.para(t,**kw)
def h(t):return d.heading(t,2)
def image(name,width=6.5,alt=''):return d.picture(ASSETS/name,width=width,alt=alt or name)
def pair(names,labels,width=3.18):
    pp=d.DOC.add_paragraph();pp.alignment=WD_ALIGN_PARAGRAPH.CENTER;pp.paragraph_format.space_after=Pt(3);pp.paragraph_format.keep_with_next=True
    for i,(name,label) in enumerate(zip(names,labels)):
        if i:pp.add_run('  ')
        shape=pp.add_run().add_picture(str(ASSETS/name),width=Inches(width));shape._inline.docPr.set('descr',label);shape._inline.docPr.set('title',label)


def build():
    data=json.loads((OUT/'summary.json').read_text());omni={r['method']:r for r in data['omni_ROI_evaluation']};display={r['method']:r for r in data['display']};audit=json.loads((EXP/'evaluation/raw_return_audit.json').read_text());ref=json.loads((EXP/'evaluation_omni/reference_coverage.json').read_text());stages=json.loads((EXP/'stage_diagnostic.json').read_text());patch=json.loads((EXP/'models/supported_patch/reconstruction.json').read_text());cloud={m:json.loads((EXP/(m+'_cloud.json')).read_text()) for m in METHODS[1:4]}
    d.DOC=Document();d.OUT=OUT;d.ASSETS=ASSETS;d.PAGE_TITLES=[];doc=d.DOC;s=doc.sections[0];s.page_width=Inches(8.5);s.page_height=Inches(11);s.left_margin=s.right_margin=Inches(.7);s.top_margin=s.bottom_margin=Inches(.65);s.footer_distance=Inches(.25)
    for name in ['Normal','Title','Subtitle','Heading 1','Heading 2','Heading 3','Caption']:
        sty=doc.styles[name];sty.font.name='AppleGothic';sty.font.color.rgb=RGBColor(0,0,0);rf=sty._element.get_or_add_rPr().get_or_add_rFonts()
        for key in ['ascii','hAnsi','eastAsia','cs']:rf.set(qn('w:'+key),'AppleGothic')
        pp=sty._element.find(qn('w:pPr'))
        if pp is not None:
            for el in list(pp.findall(qn('w:pBdr'))):pp.remove(el)
    doc.styles['Normal'].font.size=Pt(11);doc.styles['Normal'].paragraph_format.line_spacing=1.12
    ft=s.footer.paragraphs[0];ft.alignment=WD_ALIGN_PARAGRAPH.CENTER;fld=OxmlElement('w:fldSimple');fld.set(qn('w:instr'),'PAGE');ft._p.append(fld)
    doc.core_properties.title='학생회관 왼쪽 빈 영역 복원 실험';doc.core_properties.author='백경환';doc.core_properties.subject='사용자가 표시한 누락 영역의 원인과 RGB 보완 실험'
    d.PAGE_TITLES.append('학생회관 왼쪽 빈 영역 복원 실험')
    title=doc.add_paragraph('학생회관 왼쪽 빈 영역 복원 실험',style='Title')
    for r in title.runs:d.font(r,23,True)
    p('2026년 11월 24일   표시한 빈 영역에 대한 별도 진단과 추가 실험',size=10.5,after=9)
    p('이전에는 전체 결과와 계단 ROI를 평가했지만, 표시한 왼쪽 빈 영역을 따로 평가하지 않았다. 이번에는 같은 물리 구간을 최신 RGB-only 모델에 대응시키고 원본 사진, 깊이, point cloud, mesh와 평가 범위를 단계별로 확인했다.')
    p('기존 평가에서는 이 영역의 LiDAR 표본이 빠져 있었다. Crop 재매칭으로 사진 점은 늘었지만, 넓게 채운 면의 정확도는 아직 부족했다. 관측 근거가 가까운 작은 면만 추가하는 보수적 후보도 따로 만들었다.',bold=True)
    pair(['target_top.png','input_pair_vertical.jpg'],['RGB 모델 위에서 정한 왼쪽 빈 영역의 위치','같은 구간의 실제 RGB crop22와26'],width=3.03)
    p('왼쪽 주황 상자는 RGB 추정 좌표로 정한 핵심 창이다. 오른쪽은 이 구간을 보는 실제 사진이다. 계단 옆 화단과 식재, 건물 가장자리가 포함되며 시점에 따라 가려지거나 화면 밖으로 나간다.',size=9.5)
    d.table(['이번 작업','내용'],[
        ['복원 입력','기존 RGB 88장과 RGB calibration  지역 재매칭은 22 crop의 30쌍'],
        ['새로운 후보','RGB 보완 3개와 관측 근거를 제한한 patch 1개'],
        ['LiDAR 역할','mesh와 camera를 고정한 뒤 별도 평가  복원 입력에 미사용'],
    ],[1.4,5.3])

    d.page('1 어느 단계에서 비어 있었는가')
    p('핵심 창은 RGB 추정 좌표 기준 가로 4.5m와 진행 방향 9m, 높이 0.5m부터 4.5m로 정의했다. 건물 상층 면이 아래의 구멍을 가리는 효과를 줄이기 위한 비교 창이며 실측으로 정한 치수는 아니다.')
    image('crops_contact.jpg',6.45,'실제로 재매칭한 왼쪽 화단 RGB crop20 22 24 26')
    p('원본 RGB의 왼쪽 부분을 잘라 같은 RoMa 512 grid로 다시 계산했다. 실제 사진의 픽셀을 더 세밀하게 매칭한 것이며, 새로운 장면 정보를 생성하거나 밝은 표면을 임의로 그린 것은 아니다.',size=10.5)
    d.table(['깊이 또는 점 단계','핵심 창의 관측 수'],[
        ['기존 같은 시점 좌우 stereo의 유효 깊이',str(stages[0]['core_observations'])],
        ['이동 시점까지 포함한 wide 후보',f"{stages[1]['core_observations']:,}"],
        ['여러 ray가 일치하는 multi 후보',f"{stages[2]['core_observations']:,}"],
        ['기존 최종 graph cut 입력의 점','41'],
    ],[4.85,1.65])
    p('위의 관측 수에는 같은 표면의 반복 관측이 포함된다. Multi 이후에는 2픽셀 간격 샘플링, 6cm voxel 중복 제거와 추가 depth-map 일관성 검사가 함께 적용되므로, 감소량 전체를 한 필터의 영향으로 해석하지 않았다.',size=10.2)
    p('사진에서 신뢰할 만한 깊이가 충분하지 않았고, 남은 점 중 일부도 후속 조건에서 제거됐다. 특히 화단 뒤의 바닥이나 식재에 가려진 면은 정면 사진만으로 위치와 모양을 확인하기 어렵다. 따라서 단순한 mesh 구멍 닫기만으로 정확한 복원이 되리라고 가정하지 않았다.',size=10.5)

    d.page('2 네 가지 보완 방법을 실행했다')
    p('기존 모델 P00은 유지하고 각 후보를 별도 파일로 만들었다. 처음 세 후보는 RGB 점을 추가한 뒤 동일한 OpenMVS graph cut과 photometric refinement를 수행했다. LiDAR 수치로 점의 위치나 camera scale을 조정하지 않았다.')
    d.table(['ID','변경한 방법','추가 RGB 점  핵심 창'],[
        ['P00','기존 support1 RGB-only mesh','기준 점 41개'],
        ['P01','다른 left depth-map이 비어 있어도 원래 RGB 대응 2개 이상이 지지하면 점 유지',f"+{cloud['raw_visibility']['added_core_points']}개"],
        ['P02','화단 crop에서 다시 RoMa 매칭 후 3개 이상 camera ray로 복원',f"+{cloud['crop_multi']['added_core_points']}개"],
        ['P03','Crop temporal pair로 복원  지지 시점 수는 완화하되 angle과 overlap 및 uncertainty 기준 강화',f"+{cloud['crop_pair']['added_core_points']}개"],
        ['P04','기존 mesh를 유지하고 RGB 점에 가까운 짧은 삼각형만 추가',f"context 전체 +{patch['added_triangles']}면"],
    ],[.5,4.85,1.35])
    h('무엇을 직접 구현했는가')
    p('RGB 좌표 창에서 사진별 crop을 정하고, crop의 correspondence를 원본 pixel 좌표로 되돌린 뒤 기존 camera ray로 삼각측량했다. 원래 대응에 따른 visibility를 PLY에 기록해 graph cut에 전달했다. 추가로 관측점과의 거리를 제한하는 patch 선택 코드를 작성했다.')
    h('조건을 얼마나 완화했는가')
    p('P02는 다른 ray 2개 이상의 일치와 2.5px 이내 재투영을 요구했다. P03은 최소 하나의 temporal pair를 허용하되 triangulation angle 0.5° 이상, overlap 0.8 초과와 깊이 uncertainty 추정 0.6m 미만을 요구했다. 여러 기준이 함께 달라졌으므로 시점 수 하나만의 효과를 분리한 실험은 아니다.',size=10.5)
    p('P04는 모든 정점과 edge 중점 및 중심이 RGB 추정점에서 25cm 이내인 삼각형만 추가했다. 최대 edge 길이는 0.8m로 제한했고 기존 면과 거의 겹치는 후보는 제외했다. 이 검사는 RGB 추정점의 내부 근거 확인이며 정확한 실측을 보장하지 않는다.',size=10.5)
    p('처음 세 후보의 RGB 렌더링에서 근거가 드문 넓은 면을 확인한 뒤 P04를 추가했다. 각 모델은 해당 LiDAR 평가 전에 hash로 고정했으며, 처음 세 모델을 소급해서 바꾸지 않았다.',size=10.2)

    d.page('3 빈 공간을 채운 모습과 관측 근거')
    p('동일한 좌표 창과 높이 범위에서 위에서 내려다본 실제 mesh 렌더링이다. 검은 부분은 이 비교 창에서 만나는 면이 없는 곳이다. 아래의 면적 비율은 화면상의 채움 정도이며 실제 공간의 복원률이나 정확도가 아니다.',size=10.5)
    image('comparison_top.png',6.6,'P00부터P04 동일한 높이 창에서 렌더링한 표면 비교')
    p('위쪽은 실제 색상의 표면이고, 아래쪽은 RGB 추정점에서 25cm 이상 떨어진 표면을 주황색으로 표시한 진단 그림이다. P01부터 P03은 넓은 면으로 연결되지만 그 내부에 가까운 관측점이 드물다.',size=10.2)
    image('comparison_evidence.png',6.6,'RGB point와 25cm 이상 떨어진 표면을 주황색으로 표시한 진단')
    d.table(['모델','상부 창의 면적 %','RGB 점 근처 면적 %'],[
        [f'P0{i}',f"{display[m]['top_ray_coverage_percent']:.1f}",f"{display[m]['evidence_supported_window_percent']:.1f}"] for i,m in enumerate(METHODS)
    ],[1,2.75,2.8])
    p('P04의 보수적 추가는 이 창의 면적을 25.7%에서 26.1%로 조금 늘렸다. 넓은 구멍은 남아 있다. 주황색 비율 역시 점 밀도와 문턱에 의존하는 진단값이므로 LiDAR 거리 평가와 함께 보아야 한다.',size=10.2)

    d.page('4 LiDAR 평가에서 빠졌던 영역을 찾았다')
    p('기존 평가는 각 촬영 시점의 RGB 시야 안에 투영되는 LiDAR return만 사용했다. 그 설정에서 핵심 창은 0개, 주변 context도 4개뿐이었다. 따라서 앞서 보고한 전체 Coverage로 이 구멍이 얼마나 복원됐는지 판단할 수 없었다.')
    d.table(['같은 고정 좌표 창의 검사','핵심 창','주변 context'],[
        ['RGB 시야 제한 평가','0개','4개'],
        ['모든 LiDAR 방향의 raw return',f"{audit['totals']['core_all_directions']:,}개",f"{audit['totals']['context_all_directions']:,}개"],
        ['거리 3m부터 35m로 제한 후',f"{audit['totals']['core_range3_35']:,}개",f"{audit['totals']['context_range3_35']:,}개"],
    ],[3.75,1.45,1.45])
    p('원본에 측정점이 전혀 없었던 것은 아니다. 시점 30부터 41의 옆·뒤쪽 레이저 ray에서 핵심 창의 return을 찾았다. 이번에는 RGB 시야 제한을 제거한 별도 ROI 평가를 추가했다. 모든 후보를 고정한 뒤 같은 기준으로 비교했으며 이 측정점을 복원에 넣지 않았다.',size=10.5)
    image('omni_reference_top.png',1.6,'모든 방향에서 얻은 ROI raw LiDAR3717개를 위에서 본 분포')
    p(f"위의 노란 점은 평가에만 쓴 {ref['core_returns']:,}개 return의 수평 분포이다. 반복 관측이 포함되며 10cm 격자의 {ref['core_reference_footprint_percent']:.1f}%에만 기준점이 있다. 중앙의 넓은 빈 부분에는 검증 근거가 부족하다. 따라서 새 면 전체의 정확도를 이 점들만으로 입증할 수는 없다.",size=10.3)
    p('검사한 범위는 RGB pose가 있는 44개 시점이다. 원본 48개 중 18 19 46 47 시점은 RGB pose가 없어 이 좌표 기반 검사에 포함하지 않았다. LiDAR를 RGB pose와 제공된 camera–LiDAR extrinsic으로 놓았으므로 오차에는 이 위치 추정과 calibration의 불확실성도 포함된다.',size=10.2)

    d.page('5 채워진 면의 정확도와 남은 과제')
    p('핵심 창의 모든 방향 LiDAR return 3,717개를 대상으로 실제 레이저 ray가 mesh와 처음 만나는 거리를 비교했다. MAE는 오차를 최대 1m로 제한하고 누락에도 1m를 부과했다. 앞쪽 면은 측정점보다 50cm 이상 앞에서 가로막은 ray의 비율이며 분모는 전체 3,717개이다.',size=10.5)
    d.table(['모델','MAE cm','Ray hit %','10cm 이내 %','앞쪽 면 %'],[
        [f'P0{i}',f"{omni[m]['ROI_core']['clipped_MAE_m']*100:.1f}",f"{omni[m]['ROI_core']['hit_coverage_percent']:.1f}",f"{omni[m]['ROI_core']['within_10cm_percent']:.1f}",f"{omni[m]['ROI_false_front_50cm_percent']:.1f}"] for i,m in enumerate(METHODS)
    ],[.6,1.2,1.3,1.65,1.55])
    p('P03은 누락 벌점을 포함한 MAE를 가장 많이 낮췄지만 10cm 이내인 return은 약 8%이고 앞쪽 면이 약 60%였다. 넓은 면을 만든 결과를 정밀 복원이 완료된 모델로 채택하지 않았다. P04는 작은 근거 있는 면을 보완했지만 큰 구멍을 해결하지는 못했다.',size=10.5)
    pair(['baseline_photo_gray.png','crop_pair_photo_gray.png'],['P00 RGB camera24에서 본 기존 표면','P03 RGB camera24에서 본 채움 실험 후보'])
    p('같은 RGB camera24의 crop 렌더링이다. 왼쪽은 P00, 오른쪽은 많이 채운 P03이다. 색을 빼고 보면 큰 면의 연결과 부정확한 형상을 확인할 수 있다.',size=9.5)
    h('이번에 얻은 결론')
    p('이 빈 영역은 별도 평가가 필요했고, 기존 RGB 시야 제한 지표가 놓친 공간이었다. Crop 재매칭은 관측점을 늘렸지만, 관측이 희박한 내부를 graph cut이 넓게 연결하는 문제가 남았다. 다음 실험은 사진에서 직접 지지되는 면과 추론으로 연결한 면을 구분하는 기준을 강화하고, 가려진 부분을 볼 수 있는 추가 RGB 시점의 확보 가능성을 확인하는 것이 타당하다.',size=10.5)
    p('모델, GLB, 결과 사진, 명령과 hash 및 평가 원자료는 experiments/rgb_gap_roi_20261124와 outputs/rgb_gap_roi_20261124에 별도로 보존했다. 기존 결과와 이전 Word 파일은 덮어쓰지 않았다.',size=10.2)

    target=OUT/'학생회관_왼쪽_빈영역_복원실험.docx';doc.save(target);manifest={'document':str(target),'sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'pages_planned':len(d.PAGE_TITLES),'page_titles':d.PAGE_TITLES,'inline_images':len(doc.inline_shapes),'surface_candidates':5,'new_candidates':4};(OUT/'report_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2));print(json.dumps(manifest,ensure_ascii=False,indent=2))


if __name__=='__main__':build()
