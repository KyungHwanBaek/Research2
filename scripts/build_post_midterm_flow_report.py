"""Illustrated narrative of completed experiments after the progress report.

Only composes recorded outputs. Does not reconstruct or fit target LiDAR.
"""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import json, hashlib
from PIL import Image, ImageDraw, ImageFont, ImageOps
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
import build_rgb_research_core_report as c

ROOT = c.ROOT
OUT = ROOT / 'outputs/rgb_post_midterm_flow_20261125'
AS = OUT / 'assets'
OLD = ROOT / 'outputs/rgb_research_explained_20261125/assets'
R = ROOT / 'outputs/rgb_reconstruction_20261124'
H = ROOT / 'outputs/rgb_research_20261124'
FONT = '/System/Library/Fonts/Supplemental/AppleGothic.ttf'
DOC = Document()
c.DOC = DOC
c.PAGES = []
c.IMAGES = []
E = c.J(ROOT / 'outputs/rgb_research_explained_20261125/evidence_manifest.json')
RR = c.J(R / 'summary.json')['models']
FIGURES = []


def p(text, size=11, bold=False, after=7):
    return c.para(text, size, bold, after)


def lead(label, text):
    q = DOC.add_paragraph()
    q.paragraph_format.line_spacing = 1.15
    q.paragraph_format.space_after = Pt(7)
    c.font(q.add_run(label + '  '), 11, True)
    c.font(q.add_run(text), 11)
    return q


def page(title):
    c.page(title)


def fig(path, caption, width=6.65):
    path = Path(path)
    c.picture(path, caption, width)
    FIGURES.append({'file': str(path), 'caption': caption})


def table(head, rows, widths):
    c.table(head, rows, widths)


def panels(items, name, cols=2, tile=(780, 360), crop=None):
    w, h = tile
    rows = (len(items) + cols - 1) // cols
    canvas = Image.new('RGB', (cols * (w + 20) - 20, rows * (h + 66)), 'white')
    d = ImageDraw.Draw(canvas)
    for k, (label, source) in enumerate(items):
        im = Image.open(source).convert('RGB')
        if crop:
            im = im.crop(tuple(round(v * dim) for v, dim in zip(crop, (im.width, im.height, im.width, im.height))))
        im = ImageOps.contain(im, (w, h), Image.Resampling.LANCZOS)
        x = (k % cols) * (w + 20)
        y = (k // cols) * (h + 66)
        d.text((x + 6, y + 4), label, font=ImageFont.truetype(FONT, 29), fill='black')
        canvas.paste(im, (x + (w - im.width) // 2, y + 48 + (h - im.height) // 2))
    path = AS / name
    canvas.save(path)
    return path


def metric(n, key='all_views'):
    return c.metric(n, key)


def initialize():
    AS.mkdir(parents=True, exist_ok=True)
    sec = DOC.sections[0]
    sec.page_width, sec.page_height = Inches(8.5), Inches(11)
    sec.top_margin = sec.bottom_margin = Inches(.66)
    sec.left_margin = sec.right_margin = Inches(.8)
    sec.footer_distance = Inches(.25)
    for name in ('Normal', 'Title', 'Subtitle', 'Heading 1', 'Heading 2', 'Caption'):
        st = DOC.styles[name]
        st.font.name = 'AppleGothic'
        st.font.color.rgb = RGBColor(0, 0, 0)
        st.font.size = Pt(11)
        st.paragraph_format.space_after = Pt(7)
        rf = st.element.get_or_add_rPr().get_or_add_rFonts()
        for key in ('asciiTheme', 'hAnsiTheme', 'eastAsiaTheme', 'cstheme'):
            rf.attrib.pop(c.qn('w:' + key), None)
        for key in ('ascii', 'hAnsi', 'eastAsia', 'cs'):
            rf.set(c.qn('w:' + key), 'AppleGothic')
        for b in list(st.element.iter(c.qn('w:pBdr'))):
            b.getparent().remove(b)
    DOC.styles['Normal'].paragraph_format.line_spacing = 1.15
    footer = sec.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    field = OxmlElement('w:fldSimple')
    field.set(c.qn('w:instr'), 'PAGE')
    footer._p.append(field)
    DOC.core_properties.title = '학생회관 3D 복원 중간보고서 이후 실험 과정과 결과'
    DOC.core_properties.subject = '문제와 수정 방법 및 실제 결과 그림을 연결한 연구 과정'
    DOC.core_properties.author = '백경환'


def build():
    initialize()
    title = DOC.add_paragraph(style='Title')
    c.font(title.add_run('학생회관 3D 복원\n중간보고서 이후 실험 과정과 결과'), 23, True)
    c.PAGES.append('연구 흐름과 현재 상태')
    p('2026년 11월 25일 정리', 10)
    p('중간보고서에서는 COLMAP과 LiDAR 및 OpenMVS로 공간을 복원했다. 이후에는 LiDAR를 복원 입력에서 제외하고, 사진으로 형상 정확도와 누락을 개선하는 데 집중했다. 이 문서는 그 이후의 주요 시도와 실제 결과물을 하나의 흐름으로 정리한다.')
    p('현재 RGB 기준 모델의 전체 평가값은 낮아졌고, 학습 깊이를 활용해 큰 빈 영역을 보완하는 후보도 확보했다. 다만 전체 형상과 모든 빈 영역을 동시에 가장 잘 복원하는 하나의 모델은 아직 없다.', 11, True)
    table(['과정', '앞 단계의 문제와 다음 시도', '결과 그림'], [
        ['출발점', 'OpenMVS 형상에 거친 표면과 누락이 남음', '2쪽'],
        ['기존 방법 비교', '설정과 depth 모델을 바꿔 바로 개선되는지 확인', '3쪽'],
        ['사진 기하 개선', 'RoMa 대응과 BA로 카메라와 3D 점을 보정', '4쪽'],
        ['점 유지 조건', '과도한 필터링을 완화해 관측된 표면을 유지', '5쪽'],
        ['계단 구조 실험', '규칙적인 발판과 앞면으로 계단을 모델링', '6쪽'],
        ['RGB 기준 확정', '카메라의 물리적 제약을 재검토해 C26 생성', '7쪽'],
        ['추가 관측 활용', 'RGB 빈 픽셀에 NIR 깊이를 보충해 D21 생성', '8쪽'],
        ['예측 깊이 보정', 'Depth Pro 2를 RGB 점으로 보정하고 검증', '9쪽'],
        ['큰 빈 영역 보완', '표면 생성 변경과 RGB 점 통합으로 D33과 D34 생성', '10쪽'],
        ['과도한 채움 검사', 'Poisson 채움과 RGB free space 제거를 비교', '11쪽'],
        ['현재 결과', '전체 정확도와 빈 영역 사이의 이득과 손실 정리', '12쪽'],
    ], [1.35, 4.75, .8])
    p('각 단계는 문제 → 변경한 방법 → 실제 결과 그림 → 확인한 결과와 한계 순서로 읽는다. R H V C D 번호는 논문이나 도구의 버전이 아니라 내부 실험 식별자다.', 10)

    page('출발점 OpenMVS 이후 무엇이 부족했는가')
    lead('문제', '사진의 색상까지 입힌 모델은 확보했지만, 계단 모서리가 뭉개지고 표면이 거칠었으며 큰 빈 영역도 남았다. 색이 선명한 것과 실제 형상이 정확한 것은 구분해야 했다.')
    basefig = panels([
        ('실제 입력 RGB 34번 촬영', ROOT/'experiments/student_hall_refinement_20261027/sfm_full/images/left/000034.png'),
        ('R01 OpenMVS 기준 형상', R/'previews/mvs_baseline/geometry_34.jpg'),
    ], 'baseline.png', tile=(780, 480))
    fig(basefig, '그림 1  같은 촬영 시점의 실제 사진과 OpenMVS 기준 모델 렌더링. 색을 제거한 형상에서 계단과 경사로의 요철을 확인한다.')
    lead('데이터', '공개 Pixel aligned RGB NIR Stereo의 학생회관 구간 01-26-15-41-24를 사용했다. 최근 공통 비교는 원본 48개 촬영 시점 중 연결된 44개 시점의 좌우 RGB 88장이다. NIR 확장은 같은 44개 시점의 NIR 88장이다.')
    lead('복원과 평가 분리', '최근 실험에서는 학생회관 LiDAR 점과 LiDAR 궤적을 복원이나 깊이 보정에 넣지 않았다. 실제 크기는 알려진 좌우 카메라 간격 13.213cm를 이용했다. LiDAR와 제공된 센서 변환은 결과 평가에 사용했다.')
    lead('수치를 읽는 법', 'LiDAR 레이저 방향에서 mesh와 처음 만나는 거리와 실제 측정 거리를 비교했다. 오차는 최대 1m로 제한하고 표면이 없을 때에도 1m 벌점을 줬다. 따라서 아래 MAE는 거리 오류와 누락을 함께 반영한 값이며 공간 전체의 복원률이 아니다.')
    table(['평가 범위', '표본', '용도'], [
        ['전체 경로', '44시점 203,269개', '최근 모델 전체 비교'],
        ['학생회관 부분', '26시점 112,408개', '초기 계단과 표면 개선 비교'],
        ['큰 빈 영역 4곳', '61,685개', '누락 영역을 채운 위치가 맞는지 확인'],
    ], [1.8, 2.05, 3.05])
    p('R01은 중간보고서의 기존 접근을 후속 비교용으로 다시 실행한 OpenMVS 기준 모델이다. 중간보고서에 포함된 파일 자체의 새 평가값이라고 해석하지 않는다.', 9.5)

    page('1 기존 방법을 바꾸면 바로 좋아지는지 비교했다')
    lead('문제', 'OpenMVS가 깊이를 구하지 못한 곳을 다른 depth 방법이나 후처리로 보완할 수 있는지 먼저 확인했다.')
    lead('방법', '대비 조정과 OpenMVS 설정 변경, 표면 smoothing, RAFT Stereo의 좌우 깊이, Depth Anything 3와 MapAnything의 학습 깊이를 비교했다. 기존 도구를 바꾸는 것만으로 충분한지 보는 대조 실험이었다.')
    methods = [('OpenMVS 기준', 'mvs_baseline'), ('대비와 설정 변경', 'mvs_contrast'), ('표면 smoothing', 'mvs_taubin'), ('RAFT Stereo', 'raft'), ('Depth Anything 3', 'da3'), ('MapAnything', 'map')]
    f = panels([(label, R/'previews'/name/'geometry_34.jpg') for label, name in methods], 'method_comparison.png', cols=3, tile=(520, 300))
    fig(f, '그림 2  같은 34번 촬영 시점에서 렌더링한 실제 결과. 점이나 면이 촘촘해져도 실제 거리와 맞는지는 별도로 확인해야 한다.')
    table(['방법', '전체 경로 MAE cm', '확인한 점'], [
        ['OpenMVS 기준', '64.15', '기준 결과'],
        ['대비와 설정 변경', '63.52', '작은 변화에 그침'],
        ['Taubin smoothing', '64.02', '표면 정리만으로 큰 개선 없음'],
        ['RAFT Stereo', '88.89', '기준보다 악화'],
        ['Depth Anything 3', '62.29', '깊이를 추가해도 오류와 누락이 남음'],
        ['MapAnything 기본 후보', '90.79', '기준보다 악화'],
    ], [2.15, 1.5, 3.25])
    lead('결과', '더 새로운 모델이나 더 매끄러운 표면이 자동으로 정확한 복원을 만들지는 않았다. 위 표는 각 방법의 해당 실행 조건이며 모든 설정에서의 성능 순위를 뜻하지 않는다.')
    lead('다음 판단', '깊이 모델을 바꾸기 전에 카메라 위치와 사진 대응 관계도 함께 개선할 필요가 있었다.')

    page('2 사진 대응과 카메라를 함께 보정했다')
    lead('문제', '카메라나 대응점이 조금만 어긋나도 여러 사진의 점이 같은 표면에 모이지 않는다. 깊이만 촘촘하게 예측해도 이 오류를 해결할 수 없었다.')
    lead('방법', 'RoMa v2로 좌우 사진과 1 2 4 촬영 간격의 사진 대응 164쌍을 구했다. 왕복 대응과 재투영 및 삼각측량 각도를 검사한 뒤 여러 카메라 ray로 점의 위치를 계산했다.')
    lead('추가한 코드', 'RGB dense 대응 34,886개를 기존 SIFT track과 함께 BA에 넣었다. BA는 사진 관측과 3D 점의 투영이 맞도록 카메라와 점을 함께 조정하는 계산이다. BA solver는 COLMAP을 사용하고 대응 연결과 선택을 추가했다. 이후 관측 방향을 근거로 공간의 안과 밖을 나누는 graph cut으로 표면을 만들었다.')
    fig(OLD/'roma_evidence.png', '그림 3  왼쪽 R01 OpenMVS, 오른쪽 H09 대응과 카메라 보정 후 graph cut 결과. 위는 형상 확대, 아래는 같은 34번 촬영의 동일한 LiDAR 4,700개 평가점이다.')
    p('평가점 색상  초록은 10cm 이하, 노랑은 10~50cm, 빨강은 50cm 초과, 흰색 테두리는 표면 누락이다. 점이 없는 곳의 정확도는 이 그림으로 판정하지 않는다.', 9.5)
    table(['동일 범위 비교', 'R01', 'H09'], [
        ['학생회관 MAE cm', '63.2', '49.0'], ['계단 ROI MAE cm', '58.7', '24.5'], ['학생회관 Ray hit %', '98.3', '91.8'],
    ], [3.3, 1.8, 1.8])
    lead('결과와 한계', '오차는 줄었지만 Ray hit는 낮아졌다. 즉 맞아진 표면과 사라져 비게 된 표면이 함께 있었다. 여러 요소를 함께 바꿨으므로 이 개선을 RoMa 또는 BA 하나의 효과로 단정하지 않는다.')

    page('3 좋은 점까지 버리는 조건을 완화했다')
    lead('문제', '이전 결과는 거리 오류가 줄면서 표면 누락이 늘었다. 여러 사진으로 깊이를 계산한 뒤 추가 검사를 너무 엄격하게 요구하는지 확인했다.')
    lead('방법', 'H09의 카메라와 계산된 깊이는 유지했다. 추가로 같은 깊이를 지지해야 하는 depth view 수를 2개에서 1개로 낮춘 V01과 3개로 높인 V02를 비교했다. 이 숫자는 처음 깊이를 계산하는 사진 수가 아니라 후속 필터의 지지 수다.')
    fig(OLD/'support_evidence.png', '그림 4  왼쪽 H09 지지 2개, 오른쪽 V01 지지 1개. 같은 시점의 형상과 거리 오차를 비교한다. 육안 차이가 작아도 누락 벌점과 유지된 점 수가 달라진다.')
    table(['조건', '유지한 RGB 점', '학생회관 cm', 'Ray hit %'], [
        ['H09 지지 2개', '489,720', '49.0', '91.8'], ['V01 지지 1개', '556,196', '44.1', '99.0'], ['V02 지지 3개', '392,260', '58.7', '77.9'],
    ], [2.2, 1.8, 1.6, 1.3])
    lead('결과', 'V01에서는 점을 66,476개 더 유지했고, 표면과 만나는 ray의 비율이 높아졌다. 주요 진전은 관측된 표면이 필터로 사라지는 것을 줄인 것이었다.')
    lead('한계', '표면과 만난 ray만의 중앙 오차는 약 30.5cm로 비슷했다. 따라서 개별 점의 위치가 모두 정교해졌다고 말할 수는 없다. 관측이 원래 부족한 큰 구멍은 여전히 남았다.')
    p('Ray hit는 평가용 레이저 방향에서 어떤 면이든 만났는지의 비율이다. 높은 hit만으로 정확한 면이 생겼다고 판정하지 않는다.', 9.5)

    page('4 계단의 규칙적인 구조를 제약으로 시험했다')
    lead('문제', '복원된 계단은 각 단의 모서리가 둥글거나 물결처럼 보였다. 점만 연결하는 방식에서 벗어나 계단의 반복 구조를 이용할 수 있는지 시험했다.')
    lead('방법', 'RGB 사진의 수직선에서 위쪽 방향을 추정하고, 계단을 발판 tread와 앞면 riser의 반복으로 표현했다. 발판 폭과 단 높이가 양수가 되도록 제한하고, 투영된 계단 모서리를 사진의 수평 edge에 맞췄다.')
    f = panels([('H07 계단 구조 가정', H/'previews/stair_prior/geometry_34.jpg'), ('H08 사진 경계로 추가 조정', H/'previews/stair_structural/geometry_34.jpg')], 'stair_structure.png', tile=(780, 430), crop=(.03, .38, .75, .92))
    fig(f, '그림 5  같은 촬영 시점에서 계단 구조 가정을 적용한 실제 결과를 확대했다. 정돈된 단이 보이는 것과 실제 단의 위치가 맞는 것은 별개다.')
    table(['계단 ROI MAE cm', '오차', '해석'], [
        ['R01 OpenMVS 기준', '58.7', '초기 기준'], ['H07 계단 구조 가정', '45.3', '일부 개선이나 가정에 의존'], ['H08 사진 edge로 추가 조정', '51.3', '사진 경계 조정이 더 낮은 3D 오차로 이어지지 않음'], ['H09 대응과 BA 및 graph cut', '24.5', '별도 사진 기하 개선 경로가 더 낮음'],
    ], [2.7, .9, 3.3])
    lead('결과와 한계', '사진 경계와 비슷하게 맞춰도 3D 형상이 정확해지는 것은 아니었다. 네 구간의 22개 step과 3.2m 폭 등은 실측값이 아니라 사용한 가정이다. 이 방법을 최종 기준으로 채택하지 않고 구조 제약 실험으로 남겼다.')
    lead('다음 판단', '강한 구조 가정으로 표면을 덮기보다 사진의 기하 정보를 더 안정적으로 만드는 쪽을 이어갔다.')

    page('5 카메라 제약을 재검토해 RGB 기준을 만들었다')
    lead('문제', '더 높은 해상도로 다시 계산하거나 사진을 늘려도 전체 오차가 줄지 않았다. 사진에서의 작은 대응 오차만으로 실제 카메라 구조가 정확하다고 볼 수 없었다.')
    lead('방법', '4개 이상 사진에서 관측되는 RGB track을 구성했다. 좌우 카메라의 회전과 이동 관계는 제공된 calibration으로 고정하고, 가로와 세로 초점거리 fx와 fy를 하나로 묶는 조건을 시험했다. 알려진 stereo 간격으로 실제 크기를 유지했다.')
    lead('표면 생성', '새 카메라에서 RoMa 대응을 다시 삼각측량하고, 추가 지지 1개의 graph cut과 사진 기반 정점 보정으로 C26을 만들었다. 기존 도구 위에 track 구성과 카메라 제약 및 재계산 흐름을 추가한 것이다.')
    fig(OLD/'camera_evidence.png', '그림 6  왼쪽 이전 RGB 후보 W02, 오른쪽 카메라 제약을 바꾼 C26. 아래의 동일한 평가점에서 계단과 바닥의 오차 변화를 확인한다.')
    table(['동일 범위 비교', 'W02', 'C26'], [
        ['전체 경로 MAE cm', '46.16', '40.21'], ['학생회관 부분 MAE cm', '43.98', '39.06'], ['34번 촬영 MAE cm', '40.34', '33.26'],
    ], [3.3, 1.8, 1.8])
    lead('결과와 한계', 'C26을 이후 비교의 RGB 기준으로 삼았다. 초기 R01의 전체 64.15cm보다 낮지만, 이 차이는 여러 수정의 누적 효과다. 큰 구멍은 남았고 카메라 보정값 자체를 실제 정답으로 검증한 것도 아니다.')

    page('6 RGB가 비어 있는 픽셀에 NIR 깊이를 추가했다')
    lead('문제', 'RGB의 사진 대응이 부족한 영역에 추가 관측이 필요했다. 같은 장소의 NIR가 RGB와 다른 밝기 반응을 보여 누락을 보완할 가능성을 확인했다.')
    lead('방법', 'C26의 RGB 카메라는 유지하고 같은 시점의 NIR 88장에서 대응과 깊이를 계산했다. RGB 유효 깊이는 그대로 두고, 비어 있는 픽셀에만 NIR 깊이를 넣은 뒤 일관성 검사와 graph cut 및 RGB 정점 보정을 적용했다.')
    fig(OLD/'nir_evidence.png', '그림 7  위 가운데 청록색이 RGB 깊이가 없어서 NIR 후보를 추가한 위치다. 아래는 C26과 D21의 같은 34번 촬영 평가이며 이 시점의 MAE는 33.26cm에서 33.44cm로 소폭 악화됐다.')
    table(['동일 범위 MAE cm', 'C26 RGB', 'D21 RGB와 NIR'], [
        ['전체 경로', '40.21', '39.38'], ['좁은 빈 영역', '84.70', '89.89'], ['큰 빈 영역 4곳 합산', '81.40', '81.59'],
    ], [3.3, 1.8, 1.8])
    lead('결과', '전체 경로 평가는 약 2.1% 낮아졌지만 중요하게 보던 큰 빈 영역에는 도움이 되지 않았다. 같은 34번 depth grid에서는 RGB 유효 픽셀 90,273개에 NIR 후보 10,722개를 추가했으나, 이는 후속 검사 전 후보 수다.')
    lead('다음 판단', '추가 센서 사진에도 대응이 부족한 곳은 남았다. 직접 계산할 수 없는 부분의 깊이를 학습 모델로 예측하고 RGB 기하에 맞춰 쓰는 방향으로 넘어갔다.')

    page('7 학습 모델의 예측 깊이를 RGB로 보정했다')
    lead('문제', 'Depth Pro 2가 예측한 깊이를 그대로 합치면 기존 RGB 카메라 구조와 맞지 않았다. 큰 영역에 점이 생겨도 바닥이나 벽의 위치가 틀릴 수 있었다.')
    lead('방법', '모델 크기와 960px 및 1440px 입력, 단일 사진과 여러 사진 window를 비교했다. 전체 RGB 88장을 사용했고, 여러 장 설정은 겹치는 window로 나눴다. 새 모델을 학습하지 않고 공개 가중치로 추론했다.')
    lead('추가한 코드', 'RGB SfM 점 중 재투영 오차 2px 이하이며 track 길이 3 이상인 점을 anchor로 골랐다. 사진마다 inverse depth 즉 깊이의 역수에 크기와 편향을 보정했다. 일부 오류에 덜 민감한 robust fitting을 사용하고 기준점 80%로 맞춘 뒤 20%는 RGB 내부 검사에 남겼다.')
    fig(OLD/'anchor_depth.png', '그림 8  실제 촬영 24의 입력 사진과 보정 전후 depth. 두 depth 영상은 같은 0~60m 색 범위다. 사진을 새로 생성하거나 다른 장소의 형상을 붙인 것이 아니다.')
    fig(OLD/'depth_legend.png', '두 depth 영상에 공통으로 적용한 깊이 색 범위.', 6.1)
    table(['확인한 범위', '보정 전', '보정 후'], [
        ['88장별 RGB 내부 상대오차 중앙값', '15.25%', '3.34%'], ['L 모델 엄격 TSDF 전체 MAE cm', '93.20', '69.18'], ['같은 TSDF의 큰 빈 영역 합산 cm', '96.49', '96.46'],
    ], [3.9, 1.5, 1.5])
    lead('결과와 한계', 'RGB 점과 예측 깊이의 불일치는 줄었지만 큰 구멍의 평가값은 거의 줄지 않았다. 3.34%는 RGB 내부 일치도이지 실제 표면 오차가 아니다. 보정만으로는 부족해 다음 단계에서 표면 생성과 결합을 바꿨다.')

    page('8 표면 생성과 RGB 점 통합으로 큰 빈 영역을 보완했다')
    lead('문제', 'TSDF는 여러 깊이를 3D 격자에 누적해 표면을 만드는 방식이다. 보정한 깊이를 TSDF로 합친 D06에도 표면이 흩어지고 큰 누락이 남아, 표면 생성 단계도 병목인지 검토했다.')
    lead('방법', '다른 깊이 영상 2개 이상과 다른 촬영 시점의 지지를 요구하고, 깊이 차이 10cm + 깊이의 3% 이내를 허용했다. 같은 L 960px 8장 계열의 깊이를 바탕으로 graph cut과 사진 기반 정점 보정을 적용한 D33을 만들었다.')
    lead('추가한 결합', 'D34는 여기에 C26의 RGB 대응으로 직접 계산한 3D 점도 함께 넣어 표면을 다시 만들었다. 완성 mesh를 겹친 것이 아니다. D33도 RGB anchor 보정은 사용하지만 D34는 RGB 점을 표면 생성 입력에도 추가한다.')
    fig(OLD/'graph_regions.png', '그림 9  같은 3D 좌표의 큰 빈 영역 1과 4를 확대한 결과. D06에서 D33으로 면이 넓게 이어졌지만 영역 4는 실제 거리가 크게 틀렸다. D34도 일부 누락을 남긴다.')
    table(['MAE cm', 'D06 TSDF', 'D33 graph cut', 'D34 RGB 점 통합'], [
        ['전체 경로', '69.18', '49.27', '43.43'], ['큰 빈 영역 4곳 합산', '96.46', '59.22', '63.17'], ['영역 1', '98.6', '49.9', '47.5'], ['영역 4', '99.4', '97.9', '88.7'],
    ], [2.1, 1.5, 1.65, 1.65])
    lead('결과와 한계', '큰 빈 영역 합산은 D33이 가장 낮았다. D34는 전체 형상을 개선하는 대신 큰 빈 영역 합산은 D33보다 나빴다. C26 전체 40.21cm에는 둘 다 미치지 못했다. Graph cut 분기에는 추가 RGB 지지 검사도 있어 순수한 표면 생성 도구만의 비교는 아니다.')

    page('9 더 넓게 채우고 잘못된 면을 제거해 보았다')
    lead('문제', '구멍이 줄어드는 대신 실제 공간 앞을 가리는 면이 생겼다. 많이 채운 결과와 정확하게 채운 결과를 구분해야 했다.')
    lead('시도 A Poisson', '점과 표면 방향으로 연속적인 면을 계산했다. 근거점에서 떨어진 면의 허용 거리를 0.3m에서 1m로 늘린 D29는 빈 곳을 더 적극적으로 채웠다. 하지만 추정한 면의 위치가 맞는다는 보장은 없었다.')
    fig(OLD/'poisson_top.png', '그림 10  같은 위쪽 투영에서 C26과 C28 및 넓게 채운 D29를 비교한다. 주황 창의 검은 구멍이 줄어도 실제 표면 복원이 성공한 것은 아니다.')
    lead('시도 B RGB free space', '기존 RGB 표면은 보존하고 새 면만 검사했다. 새 면이 기존 RGB 깊이보다 20cm + 깊이의 2% 이상 앞에 있으며 다른 left 촬영 2개 이상에서 확인되면 제거했다. LiDAR를 이용해 면을 거른 것은 아니다.')
    fig(OLD/'free_space.png', '그림 11  D15에 붙인 새 면을 검사한 D32. 오른쪽 주황색은 제거로 보이는 면이 달라진 위치이며 정확도 판정 색이 아니다. 전체 mesh에서 추가 면 900,463개를 제거했다.')
    table(['추가 면 제거 실험', '결과', '의미'], [
        ['기존 C26 삼각형', '666,228개 유지', '기존 표면을 삭제하지 않음'], ['추가 prior 삼각형', '약 564만 → 474만', '충돌하는 새 면 일부 제거'], ['D32 전체 MAE', '39.84cm', 'C26 대비 작은 변화'],
    ], [2.1, 1.85, 2.95])
    lead('결과와 한계', '잘못된 면을 줄이는 코드는 동작했지만 큰 구멍을 정확하게 해결하지는 못했다. Poisson의 넓은 채움과 free space 검사를 최종 해결책으로 채택하지 않았다.')

    page('현재 결과와 남은 연구 질문')
    lead('현재 상태', '전체 형상을 개선한 RGB 기준과 큰 빈 영역을 보완한 후보를 확보했다. 그러나 전체 정확도와 모든 누락 영역을 동시에 가장 잘 개선하는 하나의 최종 모델은 아직 없다.')
    f = panels([('C26 RGB 기준', OLD/'C26_top.png'), ('D34 예측 깊이와 RGB 점 통합', OLD/'D34_top.png')], 'current_comparison.png', cols=1, tile=(1600, 300))
    fig(f, '그림 12  RGB 기준과 RGB 점 통합 후보의 같은 좌표 창 위쪽 투영. 검은 빈 부분과 새 면의 범위를 비교한다. D21과 D33의 과정별 그림은 8쪽과 10쪽에 있다.', 6.1)
    rows = []
    for name, label in [('C26', 'C26 RGB 기준'), (c.NAMES['D21'], 'D21 RGB와 NIR'), (c.NAMES['D33'], 'D33 예측 깊이 보완'), (c.NAMES['D34'], 'D34 RGB 점 통합')]:
        rows.append([label, f'{metric(name):.2f}', f'{c.void_metric(name):.2f}'])
    table(['대표 결과', '전체 경로 cm', '큰 빈 영역 4곳 cm'], rows, [3.1, 1.8, 2.0])
    lead('확인한 진전', 'RGB 사진 대응과 카메라 제약을 수정하며 기준 성능을 높였다. 예측 깊이를 RGB로 보정하고 검증해 일부 큰 빈 영역을 개선했다. NIR는 전체 지표에 소폭 도움을 줬지만 핵심 구멍의 해법은 아니었다.')
    lead('추가한 구현', '대응점 연결과 선택, dense track BA 구성, RGB anchor 깊이 보정, 다시점 일관성 검사, RGB 점과 예측 점의 통합, 새 면의 관측 충돌 검사와 평가를 코드로 구성했다. BA와 깊이 모델 및 표면 생성의 핵심 solver는 기존 공개 구현을 사용했다.')
    lead('남은 질문', '사진만으로 새 면을 신뢰할 조건을 정해, 기존에 맞던 표면을 지키면서 빈 영역을 줄일 수 있는가가 핵심이다. 영역별 시차와 반복 관측 및 깊이 불일치로 채택 조건을 고정하고 다른 구간에서도 검증해야 한다.')
    p('평가 한계  학생회관은 수치를 반복해서 확인한 개발 장면이다. 최신 C26 D21 D33 D34의 다른 장소에서의 우월성은 입증하지 못했다. LiDAR는 관측 지점의 기준이며 완전한 표면 정답이 아니다. 큰 영역 5번은 평가 표본이 없어 정확도를 판정하지 않았다.', 9.5)
    p('기록 근거  rgb_reconstruction_20261124 및 rgb_research_20261124의 요약, rgb_major_recovery_20261124와 rgb_prior_completion_20261124의 평가 JSON, 기존 전후 비교 그림을 사용했다. 그림은 저장된 실험 결과이며 이번 문서 작성에서 새 복원은 실행하지 않았다.', 8.5)

    path = OUT / '학생회관_3D복원_중간보고서이후_실험흐름과_결과그림.docx'
    DOC.save(path)
    manifest = {
        'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'created_kst': datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),
        'planned_pages': len(c.PAGES), 'sections': c.PAGES,
        'figures': FIGURES, 'embedded_images': len(DOC.inline_shapes),
        'tables': len(DOC.tables), 'new_reconstruction_runs': False,
        'basis': 'The immediately preceding narrative plus verified stored experimental evidence',
    }
    (OUT/'report_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({k:v for k,v in manifest.items() if k!='figures'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    build()
