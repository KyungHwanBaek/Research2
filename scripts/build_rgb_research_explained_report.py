"""Explain each consequential experimental change with local visual evidence."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import json,hashlib
from docx import Document
from docx.shared import Pt
import build_rgb_research_core_report as c

ROOT=c.ROOT
OUT=ROOT/'outputs/rgb_research_explained_20261125'
AS=OUT/'assets'
SOURCE=ROOT/'outputs/rgb_research_core_20261125/학생회관_3D복원_연구흐름과_핵심실험.docx'
E=c.J(OUT/'evidence_manifest.json')
A=c.J(OUT/'anchor_figure_data.json')
DOC=Document(SOURCE)
for el in list(DOC.element.body):
    if el.tag!=c.qn('w:sectPr'):DOC.element.body.remove(el)
for rid,rel in list(DOC.part.rels.items()):
    if rel.reltype.endswith('/image'):del DOC.part.rels[rid]
c.DOC=DOC;c.OUT=OUT;c.PAGES=[];c.IMAGES=[]
DOC.core_properties.title='학생회관 3D 복원 단계별 수정 방법과 전후 비교'
DOC.core_properties.subject='문제와 변경 조건 및 실제 결과를 연결한 핵심 실험 기록'


def p(text,size=10.5,bold=False,after=6):return c.para(text,size,bold,after)
def h(text):return c.heading(text,2)
def page(title):return c.page(title)
def fig(file,caption,width=6.5):return c.picture(AS/file,caption,width)
def tab(head,rows,widths):return c.table(head,rows,widths)
def local(cid):return E['models'][cid]['MAE_cm']
def result(text):p('확인한 진전  '+text,10.5,True)
def nextstep(text):p('남은 문제와 다음 시도  '+text,10)
def steps(items):
    p('\n'.join(f'{i+1}  {t}' for i,t in enumerate(items)),10.3,after=7)
def cm(n,key='all_views'):return c.metric(n,key)


def build():
    title=DOC.add_paragraph(style='Title');c.font(title.add_run('학생회관 3D 복원\n단계별 수정 방법과 전후 비교'),22,True)
    c.PAGES.append('연구 흐름과 현재 결과')
    p('2026년 11월 24일과 25일 핵심 실험',10)
    p('사진으로 공간의 3D 형상을 만들고, 학생회관 LiDAR를 평가 기준으로 남기는 연구다. 초기에 RGB만으로 개선을 시도한 뒤 같은 장소의 NIR와 공개 depth prior로 범위를 넓혔다. 아래 순서는 주요 문제를 어떻게 진단하고 다음 실험으로 연결했는지를 보여 준다.')
    fig('overview.png','왼쪽 실제 입력 RGB, 오른쪽 현재 전체 경로 오차가 가장 낮은 D21의 형상. 색을 빼고 표면을 표시했다.',5.9)
    tab(['단계','문제와 바꾼 핵심','확인한 결과','쪽'],[
        ['1','불안정한 대응과 camera → RoMa와 dense BA','학생회관 63.2 → 49.0cm','3'],
        ['2','점이 과도하게 제거됨 → 추가 지지 2개를 1개로','학생회관 49.0 → 44.1cm','4'],
        ['3','왼쪽 화단 누락 → crop 재매칭과 짧은 면 추가','넓게 채워도 앞쪽의 잘못된 면 발생','5'],
        ['4','카메라 구조 재검토 → stereo 고정과 fx fy 묶기','전체 경로 46.16 → 40.21cm','6'],
        ['5','RGB 관측 부족 → NIR depth로 빈 픽셀 보충','전체 경로 39.38cm  구멍은 남음','7'],
        ['6','공개 모델 depth 불일치 → RGB anchor로 보정','RGB 내부 깊이 일치도 개선','8'],
        ['7','TSDF의 큰 누락 → graph cut과 RGB 점 통합','큰 빈 영역 합산 최저 59.22cm','9'],
        ['8','허위 면과 과도한 채움 → RGB free space 검사','면은 걸러졌으나 큰 구멍 해결 부족','10'],
        ['9','한 장소만의 개선인지 확인 → 별도 구간 적용','기본 64.0 → 45.7cm','11'],
    ],[.55,3.05,2.75,.55])
    p('전체 오차 최저는 D21, 큰 빈 영역 4곳 합산 최저는 D33이다. 모든 영역이 동시에 개선된 하나의 모델은 아직 없다. 서로 다른 평가 범위의 수치는 직접 순위로 섞지 않는다.',10,True)

    page('그림과 수치에서 무엇을 비교하는가')
    p('주 데이터는 공개 Pixel aligned RGB NIR Stereo의 학생회관 구간 01-26-15-41-24다. 원본 48개 stereo 촬영 시점 중 최근 공통 비교는 pose를 얻은 44개 시점의 RGB 88장이다. NIR 확장도 같은 시점의 88장을 사용했다. 실제 크기는 알려진 stereo baseline 13.213cm로 정했다.')
    fig('input_rgb_nir.png','같은 로봇의 같은 촬영 시점 34. RGB와 NIR는 다른 장소의 사진을 붙인 자료가 아니다.',5.8)
    h('위쪽 형상 확대와 아래쪽 색점을 함께 본다')
    p('3 4 6쪽의 위쪽은 같은 34번 촬영의 계단과 경사로를 확대한 mesh다. 아래쪽은 원본 RGB 위에 같은 LiDAR return 4,700개의 거리 오차를 표시했다. 주황 테두리는 위쪽 확대 창이다. 7쪽의 위쪽은 NIR 깊이를 추가한 pixel 위치다. LiDAR는 이 진단 그림에서도 평가에만 사용했다.')
    legend=DOC.add_paragraph();legend.paragraph_format.space_after=Pt(8)
    for text,color in [('● 초록 10cm 이하   ','26CE64'),('● 노랑 10~50cm   ','B88A00'),('● 빨강 50cm 초과   ','EE4E40'),('○ 흰색 mesh 누락','444444')]:c.font(legend.add_run(text),10,True,color)
    p('그림의 색점이 없는 곳은 해당 촬영의 이 평가에서 측정한 지점이 아니다. 초록이 늘거나 검은 구멍이 줄어도 표면 전체의 정확도를 입증하지는 못한다. 카메라 조건이 다른 형상 그림은 동일한 픽셀이 완전히 같은 3D 점을 뜻하지 않을 수 있다.',9.5)
    tab(['평가 범위','표본','쓰는 이유'],[
        ['학생회관 부분','26시점 112,408개','초기 방법과 계단 개선 비교'],
        ['전체 경로','44시점 203,269개','최근 전체 모델 비교'],
        ['좁은 빈 영역','모든 방향 3,717개','화단의 별도 누락 진단'],
        ['큰 빈 영역 4곳','61,685개','전체 모델의 큰 구멍 평가'],
    ],[2.0,2.1,2.8])
    p('MAE는 laser ray가 mesh와 처음 만나는 거리와 측정 거리의 차이를 평균한 값이다. 오차는 최대 1m로 제한하고 면을 만나지 못한 경우에도 1m 벌점을 준다. Ray hit는 면과 만난 비율이며 공간 전체 복원률이 아니다. 학생회관은 이미 관찰한 개발 장면이고 calibration과 RGB pose 오차도 평가에 포함된다.',9.5)
    fig('global_regions_locator.png','RGB 기준 전체 모델에서 고정한 큰 빈 영역 1~5의 위치다. 9쪽은 이 중 1번과 4번을 같은 좌표 창으로 확대한다.')

    page('1 사진 대응과 카메라 보정을 함께 변경했다')
    p('문제  기본 OpenMVS의 표면은 계단과 경사로에서 거칠고 실제 거리와 어긋났다. 밝기 보정이나 smoothing 및 다른 depth 모델로 바꾸는 것만으로는 충분히 개선되지 않았다.')
    h('무엇을 어떻게 바꿨는가')
    steps(['RoMa v2로 같은 시점의 좌우 사진과 1 2 4 촬영 간격의 사진 대응 164쌍을 계산했다.',
           'Cycle과 재투영 및 삼각측량 각도를 검사하고 여러 camera ray의 교차로 깊이를 계산했다.',
           'RGB dense 대응 34,886개를 기존 SIFT track과 함께 BA에 넣어 카메라와 점을 보정했다. 지지되는 점 489,720개를 graph cut으로 표면화하고 사진으로 정점을 보정했다.'])
    fig('roma_evidence.png',f'왼쪽 R01 기본 OpenMVS, 오른쪽 H09. 아래 34번 촬영의 MAE는 {local("R01"):.2f} → {local("H09"):.2f}cm다. 계단과 바닥에서 빨강이 노랑이나 초록으로 바뀐 지점을 확인한다.')
    tab(['동일 범위 비교','R01','H09'],[
        ['학생회관 MAE cm','63.2','49.0'],['계단 ROI MAE cm','58.7','24.5'],['학생회관 Ray hit %','98.3','91.8']
    ],[3.4,1.75,1.75])
    result('거리 오차는 줄었지만 Ray hit가 낮아졌다. 형상이 맞아진 부분과 제거되어 비게 된 부분이 함께 있었다.')
    nextstep('좋은 점까지 필터로 버리는지 확인하려고 추가 지지 view 수만 바꾼 실험을 진행했다. H09는 여러 구성요소를 함께 바꾼 조합이므로 BA 하나의 효과로 단정하지 않는다.')

    page('2 필요한 점을 덜 버리도록 지지 조건을 완화했다')
    p('문제  H09의 오차는 낮아졌지만 표면이 사라진 곳이 있었다. 여러 ray로 깊이를 이미 계산한 뒤 추가 depth view 검사를 강하게 요구해 필요한 점까지 제거할 가능성을 검토했다.')
    h('카메라와 깊이는 유지하고 필터 한 조건을 바꿨다')
    steps(['H09의 camera와 RoMa 깊이, 6cm 점 간격과 graph cut 설정을 그대로 유지했다.',
           '추가로 같은 깊이를 지지해야 하는 depth view 수를 2개에서 1개로 낮춘 V01을 만들었다. 3개를 요구하는 V02도 대조했다.',
           '이 숫자는 깊이를 만드는 camera ray 수가 아니다. V01도 여러 사진의 대응으로 계산한 깊이를 사용한다.'])
    fig('support_evidence.png',f'왼쪽 H09, 오른쪽 V01. 같은 34번 촬영의 MAE는 {local("H09"):.2f} → {local("V01"):.2f}cm다. 확대 형상만의 차이는 작아 아래 색점과 전체 표본 수치를 함께 본다.')
    tab(['조건','유지한 RGB 점','학생회관 cm','Ray hit %'],[
        ['H09 지지 2개','489,720','49.0','91.8'],['V01 지지 1개','556,196','44.1','99.0'],['V02 지지 3개','392,260','58.7','77.9']
    ],[2.3,1.7,1.6,1.3])
    result('V01은 66,476개 점을 더 유지했고 표면 누락이 줄었다. 다만 hit가 있는 ray의 중앙 오차는 약 30.5cm로 비슷했다. 주요 진전은 누락 감소였다.')
    nextstep('계단 이외의 큰 구멍도 해결됐는지 별도로 확인했다. 전체 수치가 좋아졌다는 이유로 큰 빈 영역의 성공을 가정하지 않았다.')

    page('3 화단의 사진을 다시 매칭했지만 넓은 면은 부정확했다')
    p('문제  왼쪽 화단의 핵심 창에는 기존 같은 시점 stereo 유효 깊이가 0개였다. 이동 시점 후보 1,046개와 multi ray 후보 324개를 거쳐 최종 입력에는 41개만 남았다. 기존 RGB 시야 제한 평가에는 이 창의 LiDAR 표본도 0개였다.')
    h('사진에서 관측을 더 얻는 경로와 기존 면을 보존하는 경로')
    steps(['원본 RGB의 화단 부분을 crop해 RoMa로 재매칭했다. 대응 좌표를 원본 pixel로 돌린 뒤 기존 RGB camera로 삼각측량했다.',
           'P03은 temporal pair를 허용하되 각도 0.5도 이상, overlap 0.8 초과, 깊이 불확실성 추정 0.6m 미만으로 검사했다.',
           'P04는 기존 mesh를 보존하고 최대 변 0.8m 이하인 새 삼각형의 7표본이 RGB 점 25cm 이내일 때만 추가했다.'])
    fig('gap_comparison.png','동일한 camera24 crop. P03은 왼쪽의 검은 구멍을 넓게 연결했지만 P04의 제한적 보완은 구멍 대부분을 남겼다.')
    fig('gap_support.png','같은 위쪽 투영 창을 둘 다 90도 돌려 확대했다. 주황은 RGB 추정점에서 25cm 넘게 떨어진 면이다. P03의 넓게 채워진 내부에 직접적인 점 근거가 드물다.',5.8)
    tab(['좁은 영역 3,717개 return','MAE cm','Ray hit %','50cm 이상 앞쪽 면 %'],[
        ['P00 기존','89.8','32.2','21.8'],['P03 crop temporal pair','65.6','100.0','59.7'],['P04 근거가 가까운 면','88.0','34.9','22.2']
    ],[2.7,1.2,1.2,1.8])
    result('옆과 뒤 방향의 return 3,717개를 찾아 평가 사각지대를 보완했다. P03의 MAE는 낮아졌지만 약 60%에서 잘못된 앞쪽 면을 만났다. P04는 큰 구멍을 해결하지 못했다.')
    nextstep('점이 부족한 곳을 큰 면으로 잇는 것보다 camera와 실제 관측을 다시 확인할 필요가 있었다.')

    page('4 카메라의 물리적 제약을 다시 고정했다')
    p('문제  1440px OpenMVS 재계산과 시점 46의 좌우 사진을 추가한 90장 복원은 전체 오차를 줄이지 못했다. 사진 사이의 작은 pixel 오차만으로 실제 크기의 카메라 구조가 맞는다고 볼 수 없었다.')
    h('C26에서 바꾼 구체적인 제약')
    steps(['4장 이상에서 확인되는 RGB track으로 카메라와 3D 점을 보정했다.',
           '공통 stereo R과 T를 제공된 관계로 고정하고 fx와 fy를 하나의 focal 값으로 묶었다. 실제 stereo 간격 13.213cm로 metre scale을 유지했다.',
           '새 카메라에서 기존 RoMa 대응을 다시 삼각측량하고 추가 지지 1개의 graph cut과 사진 기반 정점 보정을 수행했다.'])
    fig('camera_evidence.png',f'왼쪽 W02, 오른쪽 C26. 34번 촬영의 MAE는 {local("W02"):.2f} → {local("C26"):.2f}cm다. 계단과 바닥의 색점이 개선된 위치를 본다.')
    tab(['바꾼 값과 평가','W02','C26'],[
        ['가로 세로 focal 중앙값 px','1854.68 / 1826.28','1729.01 / 1729.01'],
        ['전체 44시점 MAE cm','46.16','40.21'],['학생회관 부분 MAE cm','43.98','39.06'],
    ],[3.1,1.9,1.9])
    result('이 RGB 기준 모델은 전체 오차를 줄였지만 큰 구멍은 남았다. 제약이 실제 calibration 정답이라고 입증한 결과는 아니다.')
    p('함께 확인한 실패  C02 고해상도는 전체 74.98cm, C04 90장 모델은 74.16cm였다. 추가 공개 RGB 구간도 검색했으나 합칠 수 있는 새 시점을 확보하지 못했다. 긴 촬영 간격의 temporal SGM인 C28은 좁은 구멍 61.09cm로 낮았지만 전체 69.33cm로 악화돼 빈 영역 비교의 별도 기준으로 남겼다.',9.5)

    page('5 NIR 깊이로 RGB의 빈 픽셀을 보충했다')
    p('문제  RGB에서 대응이 부족한 곳에 추가 관측이 필요했다. 같은 장소를 같은 시점에 촬영한 NIR의 밝기 반응이 RGB 누락을 보완하는지 시험했다.')
    h('형상을 만들 때 NIR를 넣은 위치')
    steps(['C26의 RGB camera pose와 K는 그대로 두고 NIR 88장의 stereo 및 이동 시점 대응을 새로 계산했다.',
           'RGB에서 유효한 depth는 유지하고 비어 있는 pixel에만 NIR depth를 넣었다. 이어 다른 depth view의 일관성을 검사했다.',
           '추가 지지 1개의 graph cut과 RGB photometric refinement로 D21을 만들었다. 지지 2개와 NIR 대비 보정도 대조했다.'])
    fig('nir_evidence.png',f'위쪽 청록은 RGB depth가 비어 있어 NIR 후보를 넣은 위치다. 두 depth는 같은 0~60m 색 범위다. 아래는 C26과 D21의 평가다. 이 34번 촬영에서는 MAE가 {local("C26"):.2f} → {local("D21"):.2f}cm로 소폭 악화됐다.')
    p('이 384×384 depth grid에서 RGB의 유효 pixel 90,273개를 유지하고 NIR 후보 10,722개를 추가했다. 이후 일관성 검사와 표면 생성을 거치므로 이 수가 정확한 최종 면의 증가량을 뜻하지는 않는다.',9.5)
    tab(['동일 범위 MAE cm','C26 RGB','D21 RGB와 NIR'],[
        ['전체 44시점','40.21','39.38'],['좁은 빈 영역','84.70','89.89'],['큰 빈 영역 4곳 합산','81.40','81.59']
    ],[3.2,1.85,1.85])
    result('전체 오차는 약 2.1% 줄었으나 핵심 구멍에는 도움이 되지 않았다. 원본 NIR의 추가 지지 2개인 D22도 전체 45.76cm로 악화됐다.')
    nextstep('다른 관측도 충분하지 않은 영역을 위해 공개 모델의 depth prior를 추가로 검토했다. NIR 결과를 위치별 LiDAR 점수로 골라 붙이지 않았다.')

    page('6 공개 모델의 깊이를 RGB sparse point로 보정했다')
    p('문제  Depth Pro 2가 예측한 metric depth를 그대로 융합하면 RGB 카메라 구조와 깊이가 맞지 않았다. L 모델의 raw depth TSDF인 D05는 전체 MAE 93.20cm였다.')
    h('이미 가진 RGB 점으로 예측 깊이의 크기와 편향을 보정')
    steps(['B L H 모델과 960px 1440px 및 한 장과 여러 장 입력을 비교했다. 모든 조건에서 RGB 88장 전체를 사용했고 여러 장 입력은 겹치는 window로 나눴다.',
           'RGB SfM 점 중 재투영 2px 이하, track 길이 3 이상, 깊이 1~60m인 점을 anchor로 사용했다.',
           '사진마다 1 / 보정깊이 = a / 예측깊이 + b를 robust하게 맞췄다. Point ID의 80%로 fitting하고 나머지 20%로 RGB 내부 일치도를 확인했다.'])
    fig('anchor_depth.png','실제 촬영 24의 예측 depth 배열. 입력 RGB와 보정 전후를 같은 색 범위로 표시했다. 새 측정값이나 생성한 사진이 아니다.')
    fig('depth_legend.png','예측 깊이의 색 범위 0~60m. 두 depth 그림에 동일하게 적용했다.',5.8)
    p(f'위 사진에서 사용한 계수는 a = {A["coefficients"][0]:.5f}, b = {A["coefficients"][1]:.5f}였다. 이 예시의 보류 RGB 점과의 상대 오차 중앙값은 {A["example_internal_raw_percent"]:.2f}%에서 {A["example_internal_corrected_percent"]:.2f}%로 낮아졌다.',10)
    tab(['확인한 범위','보정 전','보정 후'],[
        ['88장별 RGB 내부 상대 오차의 중앙값',f'{A["median88_raw_percent"]:.2f}%',f'{A["median88_corrected_percent"]:.2f}%'],
        ['L 모델 엄격 TSDF의 전체 MAE cm','93.20','69.18'],['같은 조건의 큰 빈 영역 합산 cm','96.49','96.46'],
    ],[3.9,1.5,1.5])
    result('RGB camera와 예측 깊이의 불일치는 줄었지만 큰 구멍의 거리 오차는 거의 줄지 않았다. Depth 보정만으로는 해결되지 않았다.')
    nextstep('같은 보정 깊이에서 표면 생성 방법과 RGB 점 통합을 바꿨다. RGB anchor는 실제 측량 정답이 아니며 camera 추정과도 독립된 시험 자료가 아니다.')

    page('7 같은 깊이에서 표면 생성과 RGB 점 통합을 바꿨다')
    p('문제  Depth Pro 2 L의 RGB 보정 깊이를 엄격하게 TSDF 융합한 D06은 점이 흩어진 표면과 큰 누락을 남겼다. 깊이를 예측하는 모델과 별개로 표면을 만드는 단계도 병목인지 검토했다.')
    h('D06에서 D33과 D34로 바꾼 과정')
    steps(['D06은 다른 depth view 2개 이상과 다른 촬영 시점의 지지를 요구했다. 허용 차이는 10cm + 깊이의 3%, TSDF voxel은 6cm였다.',
           '같은 L 960px 8장 계열의 보정 깊이로 visibility가 있는 점을 만들고 graph cut과 사진 기반 정점 보정을 적용한 D33을 만들었다.',
           '여기에 C26의 RGB 대응점을 함께 넣고 표면을 다시 만든 것이 D34다. Graph cut 분기에는 추가 RGB 지지 검사도 있어 순수 mesher 하나의 비교는 아니다.'])
    fig('graph_regions.png','같은 3D 좌표 창의 위쪽 투영. 위 행은 큰 빈 영역 1, 아래 행은 영역 4다. 왼쪽 D06에서 가운데 D33과 오른쪽 D34로 가며 연결된 면은 늘지만 위치 정확도는 따로 확인해야 한다.')
    tab(['MAE cm','D06 TSDF','D33 graph cut','D34 RGB 통합'],[
        ['전체 경로','69.18','49.27','43.43'],['큰 빈 영역 4곳 합산','96.46','59.22','63.17'],['영역 1','98.6','49.9','47.5'],['영역 4','99.4','97.9','88.7'],
    ],[2.3,1.5,1.55,1.55])
    result('D33은 큰 빈 영역 합산 오차를 이전 빈 영역 기준 C28의 74.75cm보다 약 20.8% 낮췄다. D34는 RGB 구조를 더해 전체 오차를 줄였으나 큰 빈 영역 합산은 D33보다 나빴다.')
    nextstep('영역 4는 그림상 면이 생겨도 D33 오차가 97.9cm로 컸다. 이전 C28의 40.1cm보다 나쁘다. C28과 새 후보는 camera도 달라 개선을 공개 모델 단독 효과로 해석하지 않는다.')

    page('8 넓게 채우기와 잘못된 새 면 제거를 비교했다')
    p('문제  구멍이 작아지는 대신 실제 공간 앞을 가리는 큰 면이 생겼다. 채움 허용 범위를 넓힌 경우와 RGB 관측을 침범한 새 면을 제거한 경우를 따로 비교했다.')
    h('Poisson에서는 근거점에서 떨어진 면의 허용 거리를 변경')
    p('같은 RGB 점과 learned prior 점에서 Poisson depth 9를 유지하고, 삼각형의 꼭짓점과 중심이 근거점에서 떨어질 수 있는 거리를 0.3m에서 1m로 넓힌 D29를 만들었다. 길이 1.5m 이상인 edge는 제외했다. 원래 큰 빈 영역의 남은 투영 면적은 2.98m²까지 줄었지만 좁은 영역 MAE는 79.53cm였다.',10)
    fig('poisson_top.png','큰 빈 영역 1~4를 포함하는 같은 좌표 창. C26과 C28의 빈 부분이 D29에서 넓게 이어져도 실제 거리 정확도가 보장되는 것은 아니다.')
    h('RGB free space 검사에서는 기존 면을 두고 새 면만 제거')
    p('H 모델의 prior 면을 붙인 D15에서, 새 삼각형의 정점이나 중심이 RGB 대응 깊이보다 20cm + 깊이의 2% 이상 앞에 있고 서로 다른 left 촬영 2개 이상이 이를 확인하면 제거했다. LiDAR ray로 거른 것이 아니다.',10)
    fig('free_space.png','왼쪽 D15, 가운데 D32. 오른쪽 주황 화소는 제거 후 앞면이 없어지거나 5cm 넘게 뒤의 면을 보게 된 위치다. 이 표시는 RGB 관찰 ray의 형상 변화이며 정확도 판정은 아니다. 전체 mesh에서 900,463개 면을 제거했다.')
    tab(['D15에서 D32로 바뀐 실제 기록','처리 전','처리 후'],[
        ['추가 prior 삼각형','5,642,761','4,742,298'],['기존 C26 삼각형','666,228','666,228 유지'],
    ],[3.2,1.85,1.85])
    result('잘못 가릴 수 있는 새 면을 제거하는 코드는 동작했지만 D32의 전체 39.84cm와 좁은 영역 84.34cm는 C26 대비 작은 변화였다. 넓은 구멍의 정확한 복원은 해결하지 못했다.')

    page('9 같은 방법을 별도 실외 구간에 적용했다')
    p('문제  학생회관의 수치를 보며 고른 조합만으로 다른 장소에서도 효과가 있다고 말할 수 없었다. 공개 실외 구간 01-26-15-34-37에 기존 조건을 옮겼다.')
    h('이번 구간에서 고정해 비교한 조건')
    steps(['전체 RGB 52장 중 가장 큰 SfM 모델에 연결된 24장으로 뒤쪽 12개 stereo 시점을 비교했다. 연결되지 않은 사진은 억지로 합치지 않았다.',
           'G01은 기본 OpenMVS, G02는 shared calibration과 dense BA 뒤 OpenMVS다. G03은 RoMa와 graph cut에 추가 지지 2개, G04는 1개를 요구했다.',
           '이 구간의 LiDAR로 설정을 다시 조정하지 않고 4개 모델을 고정한 후 동일한 return 63,462개로 비교했다.'])
    fig('generalization.png','같은 capture22의 G01과 G04. 주황 창의 바닥과 주변 구조를 비교한다. 일부 넓게 이어진 면과 거친 형상은 여전히 남았다.')
    tab(['조건','MAE cm','Ray hit %','10cm 이내 %'],[
        ['G01 기본 OpenMVS','64.0','72.5','2.2'],['G02 보정 후 OpenMVS','54.7','71.2','17.0'],['G03 graph cut 지지 2','55.8','68.4','12.5'],['G04 graph cut 지지 1','45.7','83.1','19.1']
    ],[3.0,1.3,1.3,1.3])
    result('G04는 G01보다 MAE가 18.3cm 낮았다. 둘 다 표면과 만난 같은 ray에서도 평균 제한 오차가 50.0cm에서 33.9cm로 줄어, 누락 감소만으로 설명되지는 않았다.')
    nextstep('최근의 C26 D21 D33 D34를 이 구간에서 검증한 것은 아니다. 다른 실외 구간의 초기 RoMa 분기는 OpenMVS를 넘지 못했으므로 여러 장소의 일반적인 우월성은 아직 입증하지 못했다.')

    page('현재까지의 진전과 남은 연구 질문')
    p('진전은 세 가지로 구분된다. RGB camera와 대응의 기하를 보정하면서 전체 형상 오차를 줄였고, 지지 조건을 완화하면서 관측된 표면의 누락을 줄였다. 최근에는 depth prior와 표면 생성 방식의 조합이 일부 큰 빈 영역을 개선했다. 다만 세 이득을 모두 만족하는 하나의 최종 모델은 아직 없다.')
    tab(['현재 대표 모델','전체 cm','좁은 영역 cm','큰 4곳 cm'],[
        [label,f'{cm(n):.2f}',f'{cm(n,"gap_omni"):.2f}',f'{c.void_metric(n):.2f}']
        for n,label in [('C26','C26 RGB 기준'),('C28','C28 이전 빈 영역 기준'),(c.NAMES['D21'],'D21 RGB와 NIR'),(c.NAMES['D29'],'D29 넓은 Poisson'),(c.NAMES['D33'],'D33 큰 빈 영역 합산 최저'),(c.NAMES['D34'],'D34 RGB 점 통합')]
    ],[2.8,1.25,1.45,1.4])
    h('각 결과에서 실제로 달라진 점')
    p('C26은 전체 RGB 형상의 기준이다. D21은 전체 경로 오차를 조금 더 낮췄지만 핵심 구멍은 해결하지 못했다. D33은 큰 빈 영역 합산이 가장 낮지만 다른 기존 형상을 악화시켰다. D34는 두 목적의 절충이며, 좁은 영역 하나의 이전 최저 C28보다 항상 좋은 것은 아니다.')
    tab(['큰 빈 영역','기준 C28 cm','D33 cm','D34 cm'],[
        ['1','83.7','49.9','47.5'],['2','69.1','56.8','71.5'],['3','98.1','60.4','61.9'],['4','40.1','97.9','88.7'],['5','표본 없음','판정 불가','판정 불가']
    ],[2.1,1.6,1.6,1.6])
    h('직접 구현한 부분과 다음에 확인할 것')
    p('기존 도구 위에 RGB camera 제약과 dense track BA, 여러 ray의 깊이 계산, crop 좌표 복원과 PnP, RGB anchor 깊이 보정, 점과 면의 지지 검사, 표면 결합과 RGB free space 및 평가 코드를 작성했다. 새 네트워크를 학습하거나 독창적인 방법의 우월성을 입증한 결과는 아니다.')
    p('다음에는 RGB의 시차와 반복 지지, 서로 다른 depth의 불일치로 영역별 새 면 채택 조건을 정하고 고정해야 한다. 기존 형상을 보존하면서 큰 누락을 줄이는지, 사용하지 않은 구간에서 같은 조건으로 검증하는 것이 핵심 질문이다.')
    p('공개 depth 모델은 외부 데이터의 학습 결과를 활용한 것이다. 그 사전학습 자료에는 공개 및 내부 자료가 함께 포함된다. 학생회관 LiDAR를 복원에 쓰지 않았다는 것과 모든 외부 학습 과정에서 거리 센서를 쓰지 않았다는 주장은 다르다. 추론으로 채운 면 전체가 검증됐다고 보지는 않는다.',9.2)
    path=OUT/'학생회관_3D복원_단계별_수정방법과_전후비교.docx'
    DOC.save(path)
    manifest={'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'created_kst':datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),'planned_pages':len(c.PAGES),'sections':c.PAGES,'embedded_figures':len(DOC.inline_shapes),'tables':len(DOC.tables),'source':str(SOURCE),'new_reconstruction_runs':False,'new_visual_diagnostics':'Fixed capture34 same4700 raw returns; immutable models and cameras. Depth demonstration capture24. Same-world projected region1/4 comparisons.'}
    (OUT/'report_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(manifest,ensure_ascii=False,indent=2))


if __name__=='__main__':build()
