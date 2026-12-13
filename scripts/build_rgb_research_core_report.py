"""Condense the completed reconstruction record around decisions and evidence."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib
import json
from PIL import Image
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/rgb_research_core_20261125'
NEW = ROOT / 'outputs/rgb_prior_completion_20261124/assets'
OLD = ROOT / 'outputs/rgb_complete_research_20261124/assets'
GAP = ROOT / 'outputs/rgb_gap_roi_20261124/assets'
WORK = ROOT / 'outputs/rgb_work_report_20261124/assets'
GEN = ROOT / 'outputs/rgb_generalization_20261124/assets'
BASE = ROOT / 'experiments/rgb_prior_completion_20261124'
PREV = ROOT / 'experiments/rgb_major_recovery_20261124'
DOC = Document()
IMAGES = []
PAGES = []


def J(p):
    return json.loads(p.read_text())


def font(run, size=11, bold=False, color='000000'):
    run.font.name = 'AppleGothic'
    run.font.size = Pt(size)
    run.bold = bold
    run.font.color.rgb = RGBColor.from_string(color)
    rf = run._element.get_or_add_rPr().get_or_add_rFonts()
    for key in ('ascii', 'hAnsi', 'eastAsia', 'cs'):
        rf.set(qn('w:' + key), 'AppleGothic')
    return run


def para(text, size=11, bold=False, after=7, keep=False):
    p = DOC.add_paragraph()
    p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.keep_with_next = keep
    font(p.add_run(text), size, bold)
    return p


def heading(text, level=1):
    p = DOC.add_paragraph(style=f'Heading {level}')
    p.paragraph_format.space_before = Pt(0 if level == 1 else 7)
    p.paragraph_format.space_after = Pt(8 if level == 1 else 4)
    p.paragraph_format.keep_with_next = True
    font(p.add_run(text), 18 if level == 1 else 12, True)
    return p


def page(title):
    p = heading(title)
    p.paragraph_format.page_break_before = bool(PAGES)
    PAGES.append(title)


def flow(title, problem, change, result):
    heading(title, 2)
    p = DOC.add_paragraph()
    p.paragraph_format.line_spacing = 1.17
    p.paragraph_format.space_after = Pt(10)
    for i, (label, text) in enumerate([('문제', problem), ('변경', change), ('결과', result)]):
        if i:
            p.add_run('\n')
        font(p.add_run(label + '  '), 10.5, True)
        font(p.add_run(text), 10.5)


def picture(path, caption, width=6.5):
    assert path.is_file(), path
    p = DOC.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    shape = p.add_run().add_picture(str(path), width=Inches(width))
    shape._inline.docPr.set('descr', caption)
    shape._inline.docPr.set('title', caption)
    IMAGES.append(str(path))
    para(caption, size=9, after=7)


def pair(a, b, caption):
    # One scientific comparison figure prevents Word from wrapping the panels.
    panels = []
    for path in [a, b]:
        assert path.is_file(), path
        im = Image.open(path).convert('RGB')
        h = round(im.height * 800 / im.width)
        panels.append(im.resize((800, h), Image.Resampling.LANCZOS))
    canvas = Image.new('RGB', (1624, max(p.height for p in panels)), 'white')
    for i, im in enumerate(panels):
        canvas.paste(im, (i * 824, 0))
    assets = OUT / 'assets'
    assets.mkdir(parents=True, exist_ok=True)
    composed = assets / f'comparison_{len(IMAGES):02d}.png'
    canvas.save(composed)
    p = DOC.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    shape = p.add_run().add_picture(str(composed), width=Inches(6.5))
    shape._inline.docPr.set('descr', caption)
    shape._inline.docPr.set('title', caption)
    IMAGES.extend([str(a), str(b)])
    para(caption, size=9, after=8)


def table(headers, rows, widths):
    assert abs(sum(widths) - 6.9) < .01
    t = DOC.add_table(rows=1, cols=len(headers))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for col, width in zip(t.columns, widths):
        col.width = Inches(width)
    for c, text in zip(t.rows[0].cells, headers):
        c.text = str(text)
    for row in rows:
        for c, text in zip(t.add_row().cells, row):
            c.text = str(text)
    for ri, row in enumerate(t.rows):
        trpr = row._tr.get_or_add_trPr()
        trpr.append(OxmlElement('w:cantSplit'))
        if ri == 0:
            trpr.append(OxmlElement('w:tblHeader'))
        for ci, c in enumerate(row.cells):
            c.width = Inches(widths[ci])
            c.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            pr = c._tc.get_or_add_tcPr()
            sh = OxmlElement('w:shd')
            sh.set(qn('w:fill'), '333333' if ri == 0 else ('F4F5F6' if ri % 2 == 0 else 'FFFFFF'))
            pr.append(sh)
            margins = OxmlElement('w:tcMar')
            for key, val in [('top', '85'), ('bottom', '85'), ('left', '100'), ('right', '100')]:
                e = OxmlElement('w:' + key)
                e.set(qn('w:w'), val)
                e.set(qn('w:type'), 'dxa')
                margins.append(e)
            pr.append(margins)
            for p in c.paragraphs:
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if ci == 0 else WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.line_spacing = 1.08
                for r in p.runs:
                    font(r, 9.2, ri == 0, 'FFFFFF' if ri == 0 else '000000')
    borders = OxmlElement('w:tblBorders')
    for name in ['top', 'left', 'bottom', 'right', 'insideH', 'insideV']:
        b = OxmlElement('w:' + name)
        b.set(qn('w:val'), 'single')
        b.set(qn('w:sz'), '4')
        b.set(qn('w:color'), 'D9D9D9')
        borders.append(b)
    t._tbl.tblPr.append(borders)
    para('', size=1, after=3)


def metric(name, key):
    return EVAL[name][key]['clipped_MAE_m'] * 100


def void_metric(name):
    base = PREV if name in ['C26', 'C28'] else BASE
    case = {'C26': 'isotropic_rgb_graphcut', 'C28': 'wide_sgm_s2'}.get(name, name)
    data = J(base / 'global_void_check/results' / f'{case}.json')
    rows = [r for r in data['sensor_regions'] if r['returns']]
    return sum(r['returns'] * r['clipped_MAE_m'] for r in rows) / sum(r['returns'] for r in rows) * 100


CASES = J(BASE / 'case_catalog.json')
NAMES = {cid: name for cid, name, _ in CASES}
EVAL = {name: J(BASE / 'evaluation' / f'{name}.json') for _, name, _ in CASES}
for cid, name in [('C26', 'isotropic_rgb_graphcut'), ('C28', 'wide_sgm_s2'), ('W02', 'supported_global')]:
    EVAL[cid] = J(PREV / 'evaluation' / f'{name}.json')


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    sec = DOC.sections[0]
    sec.page_width = Inches(8.5)
    sec.page_height = Inches(11)
    sec.top_margin = Inches(.68)
    sec.bottom_margin = Inches(.68)
    sec.left_margin = Inches(.8)
    sec.right_margin = Inches(.8)
    sec.footer_distance = Inches(.25)
    for s in ['Normal', 'Title', 'Subtitle', 'Heading 1', 'Heading 2', 'Caption']:
        st = DOC.styles[s]
        st.font.name = 'AppleGothic'
        st.font.color.rgb = RGBColor(0, 0, 0)
        st.font.size = Pt(11)
        st.paragraph_format.space_after = Pt(7)
        for border in list(st.element.iter(qn('w:pBdr'))):
            border.getparent().remove(border)
        rf = st.element.get_or_add_rPr().get_or_add_rFonts()
        for key in ['asciiTheme', 'hAnsiTheme', 'eastAsiaTheme', 'cstheme']:
            rf.attrib.pop(qn('w:' + key), None)
        for key in ['ascii', 'hAnsi', 'eastAsia', 'cs']:
            rf.set(qn('w:' + key), 'AppleGothic')
    DOC.styles['Normal'].paragraph_format.line_spacing = 1.15
    DOC.core_properties.title = '학생회관 3D 복원 연구 흐름과 핵심 실험'
    DOC.core_properties.author = '백경환'
    p = sec.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    f = OxmlElement('w:fldSimple')
    f.set(qn('w:instr'), 'PAGE')
    r = OxmlElement('w:r')
    rp = OxmlElement('w:rPr')
    fs = OxmlElement('w:rFonts')
    for key in ['ascii', 'hAnsi', 'eastAsia', 'cs']:
        fs.set(qn('w:' + key), 'AppleGothic')
    rp.append(fs)
    sz = OxmlElement('w:sz'); sz.set(qn('w:val'), '18'); rp.append(sz)
    r.append(rp); text = OxmlElement('w:t'); text.text = '1'; r.append(text); f.append(r); p._p.append(f)

    # The first two pages explain the reasons for each major experimental turn.
    title = DOC.add_paragraph(style='Title')
    font(title.add_run('학생회관 3D 복원 연구 흐름과 핵심 실험'), 22, True)
    PAGES.append('연구 흐름 요약 전반')
    para('2026년 11월 24일과 25일 실험을 중심으로', 10, after=9)
    para('처음에는 COLMAP과 LiDAR를 활용해 공간의 3D 형상을 만드는 데 집중했다. 이후에는 사진 기반 복원 자체의 품질을 높이고, 학생회관 LiDAR를 평가 기준으로 남기는 방향으로 바꿨다. 최근 확장 실험에서는 같은 장소의 NIR와 공개 사전학습 모델도 활용했다.')
    heading('연구 흐름 요약 전반', 1)
    flow('1 기본 도구만으로는 표면 오차와 누락이 남았다',
         'COLMAP과 OpenMVS로 표면은 만들었지만 계단과 주변 형상이 거칠고 비어 있었다.',
         '밝기 보정과 smoothing, RAFT Stereo, Depth Anything 3, MapAnything을 비교했다.',
         '교체와 후처리만으로는 큰 개선이 없었다. 카메라와 사진 대응부터 함께 검토했다.')
    flow('2 사진 대응과 카메라 보정을 함께 바꿨다',
         '좌우 13.2cm의 짧은 간격만으로는 먼 표면의 깊이가 불안정했다.',
         'RoMa v2로 이동 전후 사진도 연결하고 여러 ray로 깊이를 계산했다. Dense BA와 graph cut을 적용하고 추가 view 지지 조건도 비교했다.',
         '학생회관 26시점 평가에서 기본 OpenMVS 63.2cm가 V01 44.1cm로 줄었다. 누락 감소의 영향도 컸다.')
    flow('3 계단 밖의 큰 빈 공간을 별도로 진단했다',
         '전체 수치가 좋아져도 왼쪽 화단의 구멍은 남았다. 기존 RGB 시야 제한 평가에는 해당 영역의 측정점이 없었다.',
         '옆과 뒤의 LiDAR return 3,717개로 별도 평가를 만들고 crop 재매칭과 표면 보완을 시도했다.',
         '넓게 채운 면도 실제 거리와 어긋났다. 이후에는 채움 정도와 정확도를 함께 비교했다.')
    flow('4 카메라의 물리적 제약을 다시 검토했다',
         '고해상도 재계산과 사진 추가만으로는 전체 형상이 좋아지지 않았다.',
         '좌우 stereo 관계를 고정하고 fx와 fy를 묶은 카메라에서 RGB 대응 깊이를 다시 계산했다.',
         'C26의 전체 44시점 오차는 40.21cm였다. 이전 전역 보완 W02의 46.16cm보다 낮았지만 큰 구멍은 남았다.')

    page('연구 흐름 요약 후반')
    flow('5 실제 추가 사진을 확보하려 했지만 범위 확장에는 한계가 있었다',
         '가려진 부분을 채우려면 그곳을 보는 관측이 더 필요했다.',
         '미등록 사진의 pose를 복구하고 공개 데이터의 다른 실외 구간에서 같은 장소를 검색했다.',
         '기존 시점 46의 좌우 사진은 연결했지만 새 복원은 개선되지 않았다. 다른 구간에서는 합칠 수 있는 시점을 확보하지 못했다.')
    flow('6 같은 장소의 NIR를 추가 관측으로 활용했다',
         'RGB에서 대응이 부족한 부분을 다른 밝기 반응의 관측이 보완하는지 확인하려 했다.',
         'RGB 카메라는 고정하고 NIR 88장에서 대응과 깊이를 구했다. RGB depth의 빈 곳을 보충한 뒤 표면을 만들었다.',
         'D21의 전체 오차는 39.38cm로 소폭 개선됐다. 큰 빈 영역과 지적한 좁은 영역의 오차는 개선되지 않았다.')
    flow('7 공개 모델의 깊이와 표면 생성 방식을 함께 바꿨다',
         '실제 사진 대응만으로 넓은 빈 영역의 표면을 충분히 얻기 어려웠다.',
         'Depth Pro 2를 실행하고 RGB sparse point로 깊이를 보정했다. 여러 시점의 지지를 검사한 뒤 TSDF와 graph cut 및 RGB 점 통합을 비교했다.',
         'D33은 큰 빈 영역 4곳의 합산 오차를 이전 빈 영역 기준 C28의 74.75cm에서 59.22cm로 낮췄다. 대신 전체 오차는 C26보다 커졌다.')
    flow('8 한 결과가 모든 영역에서 우수하지는 않았다',
         '면을 많이 생성한 모델과 거리 오차가 낮은 모델의 순위가 달랐다.',
         '전체 경로와 좁은 빈 영역, 큰 빈 영역 4곳을 나눠 같은 측정값으로 비교했다.',
         'D21은 전체 오차, D33은 큰 빈 영역 합산 오차가 가장 낮았다. D34는 둘 사이의 절충 후보이며 모든 구멍을 정확히 해결한 모델은 아직 없다.')
    para('핵심 변화는 도구 교체에서 카메라와 대응의 기하 검증으로, 다시 누락 영역의 관측과 depth prior 검증으로 연구가 이어졌다는 점이다. 새 후보는 형상과 카메라를 고정한 뒤 LiDAR로 평가했으며, LiDAR 점을 표면에 넣거나 ICP로 형상을 맞추지 않았다.', 11, True)
    para('앞의 63.2cm와 44.1cm는 학생회관 26시점, 46.16cm와 40.21cm 및 39.38cm는 전체 44시점이다. 서로 다른 범위의 숫자를 하나의 성능 순위로 섞지 않는다.', 9.5)

    page('입력 자료와 평가 기준')
    para('공개 Pixel aligned RGB NIR Stereo 데이터의 학생회관 구간 01-26-15-41-24를 사용했다. 원본은 48개 stereo 촬영 시점이다. 최근 공통 비교에서는 pose를 확보한 44개 시점의 좌우 RGB 88장과 같은 시점의 NIR 88장을 사용했다. 알려진 stereo baseline 13.213cm가 실제 크기의 기준이다.')
    picture(NEW / 'nir_input_comparison.jpg', '원본 입력 예시. 위는 촬영 시점 24, 아래는 34이며 왼쪽은 RGB, 오른쪽은 NIR다.', 4.6)
    para('복원은 사진과 카메라 calibration으로 수행했다. COLMAP과 OpenMVS 및 geometry 연산은 CPU에서, 학습 모델 추론은 Mac M4 24GB의 Metal MPS에서 실행했다.')
    table(['평가 범위', '동일하게 비교한 측정 표본'], [
        ['전체 경로', '44시점 203,269개 return'],
        ['학생회관 부분', '26시점 112,408개 return'],
        ['지적한 좁은 빈 영역', '옆과 뒤 방향도 포함한 3,717개 return'],
        ['전체의 큰 빈 영역', '5곳 중 표본이 있는 4곳 61,685개 return'],
    ], [2.1, 4.8])
    para('평가는 실제 laser ray가 mesh와 처음 만나는 거리와 측정 거리를 비교한다. 오차는 1m로 제한하며 표면을 만나지 못한 ray에도 1m 벌점을 준다. 이 문서의 MAE는 이 규칙을 적용한 평균값이다. Ray hit는 면을 만난 비율이며 공간 전체의 복원률이 아니다.', 10)
    para('학생회관은 점수를 이미 관찰한 개발 장면이다. LiDAR와 calibration 및 RGB pose 오차도 평가에 포함된다. 아래 수치를 독립 시험 성능이나 정밀 측량의 절대 정확도로 해석하지 않는다.', 9.5)

    page('RGB 복원을 개선한 카메라와 사진 대응')
    para('기본 OpenMVS의 오차가 충분히 줄지 않아 사진 대응과 카메라 구조를 함께 바꿨다. RoMa v2가 예측한 2D 대응을 같은 시점의 좌우 사진과 1 2 4 촬영 간격의 사진에서 구하고, 여러 camera ray가 만나는 위치로 깊이를 계산했다.')
    para('RGB 대응을 추가한 dense bundle adjustment로 카메라와 3D 점을 보정한 뒤 visibility graph cut으로 표면을 만들었다. 마지막에는 사진 일치도를 이용해 정점을 보정했다. H09에서 추가 depth view 지지 조건을 2개에서 1개로 완화한 것이 V01이다.')
    pair(WORK / 'H09_annotated.jpg', WORK / 'V01_annotated.jpg', '왼쪽 H09, 오른쪽 V01. 같은 촬영 시점의 실제 표면이며 회색으로 형상을 비교했다.')
    table(['방법', '학생회관 MAE cm', '계단 ROI cm', 'Ray hit %'], [
        ['R01 기본 OpenMVS', '63.2', '58.7', '98.3'],
        ['H09 Dense BA와 graph cut', '49.0', '24.5', '91.8'],
        ['V01 추가 지지 조건 완화', '44.1', '24.3', '99.0'],
        ['V02 추가 지지 조건 강화', '58.7', '41.7', '77.9'],
    ], [2.9, 1.55, 1.25, 1.2])
    para('V01의 개선은 좋은 깊이를 덜 버려 누락을 줄인 영향이 컸다. 반대로 지지 조건을 강화하면 잘못된 점과 함께 필요한 점도 사라졌다. 표면이 만난 ray의 중앙 오차는 H09와 V01에서 약 30.5cm로 비슷해, 개별 면의 정밀도가 크게 좋아졌다고 단정하지 않았다.')
    heading('계단 형태를 직접 가정한 시도도 비교했다', 2)
    para('Tread와 riser를 가진 계단 모델을 만들고 RGB edge에 맞추는 최적화도 구현했다. 그러나 계단 ROI 오차가 45.3cm에서 51.3cm로 커졌다. 사진의 선을 잘 맞추는 것과 실제 3D 모서리 위치를 맞추는 것은 달랐다. Smoothing과 작은 구멍 닫기도 큰 누락을 해결하지 못했다.', 10.5)

    page('큰 빈 공간을 채웠지만 정확하지 않았던 이유')
    para('왼쪽 화단의 핵심 영역을 단계별로 확인했더니 같은 시점의 stereo 유효 깊이는 0개, 이동 시점을 쓴 wide 후보는 1,046개, 여러 ray가 일치한 후보는 324개였다. 최종 graph cut 입력에는 41개만 남았다. 깊이 계산의 어려움과 후속 필터의 제거가 함께 관여했다.')
    pair(GAP / 'baseline_photo_gray.png', GAP / 'crop_pair_photo_gray.png', '왼쪽 기존 P00, 오른쪽 사진 crop을 다시 매칭한 P03. 같은 RGB camera24 crop이다. 넓어진 면이 올바른 표면인지는 별도 검사해야 한다.')
    para('원본 RGB의 화단 부분을 잘라 더 세밀하게 재매칭하고 좌표를 원본 사진으로 되돌려 삼각측량했다. P03은 temporal pair를 허용하면서 시차 각도와 불확실성을 검사했다. P04는 기존 형상을 유지하고 실제 RGB 점에 가까운 짧은 삼각형만 추가했다.')
    table(['조건', '좁은 영역 MAE cm', 'Ray hit %', '50cm 이상 앞쪽 면 %'], [
        ['P00 기존 표면', '89.8', '32.2', '21.8'],
        ['P03 Crop temporal pair', '65.6', '100.0', '59.7'],
        ['P04 근거가 가까운 면만 추가', '88.0', '34.9', '22.2'],
    ], [2.65, 1.45, 1.1, 1.7])
    para('P03은 누락 벌점을 줄였지만 약 60%의 ray에서 실제 측정점보다 50cm 이상 앞의 면을 먼저 만났다. 표면을 넓게 잇는 것만으로는 정확한 복원이 되지 않았다. P04는 기존 형상을 덜 바꾸지만 큰 구멍이 그대로 남았다.')
    para('이 영역은 기존 RGB 시야 제한 평가에서 표본이 0개였다. 옆과 뒤의 return 3,717개를 찾은 뒤 별도 ROI 평가를 추가했다. 이후에는 전체 경로의 내부 빈 영역도 5곳으로 나눠 검사했다. 가림과 식재 뒤의 관측 부족이 의심되지만 원인을 하나로 확정하지 않았다.', 10.5)

    page('고해상도와 사진 추가보다 중요했던 카메라 구조')
    para('사진의 정보를 더 쓰면 구멍이 줄어들지 확인하려고 OpenMVS를 960px와 1440px에서 다시 실행했다. 빠진 사진의 pose를 PnP와 stereo 제약으로 복구해 시점 46의 좌우 사진을 추가한 90장 모델도 만들었다. 두 경로 모두 기존 모델보다 전체 오차가 커졌다.')
    pair(OLD / 'supported_global_34.jpg', OLD / 'isotropic_rgb_graphcut_34.jpg', '왼쪽 전역 보완 W02, 오른쪽 카메라의 물리적 제약을 바꾼 C26. 같은 촬영 시점의 실제 표면이다.')
    para('C26은 stereo R과 T를 고정하고 가로와 세로 focal인 fx와 fy를 묶어 RGB track으로 카메라를 보정했다. 같은 사진에서 RoMa multi ray 깊이를 다시 계산하고 graph cut을 적용했다.')
    table(['조건', '전체 44시점 MAE cm', '판단'], [
        ['W02 기존 전역 보완', '46.16', '이전 기준'],
        ['C02 1440px 재계산', '74.98', '고해상도만으로 개선 안 됨'],
        ['C04 사진 90장으로 재복원', '74.16', '추가 등록만으로 개선 안 됨'],
        ['C26 물리적 rig와 동일 focal', '40.21', 'RGB 전체 오차 기준 모델'],
    ], [3.0, 1.65, 2.25])
    para('또 다른 경로인 C28은 이동 전후 RGB를 가상 시점으로 rectification하고 SGBM disparity를 계산했다. 짧은 좌우 간격 대신 더 긴 촬영 간격을 활용한 temporal stereo다. 좁은 빈 영역 오차는 61.09cm로 낮았지만 전체 오차는 69.33cm로 컸다. 이후 빈 영역 비교의 이전 기준으로 남겼다.', 10.5)
    para('추가 공개 RGB 구간에서도 DINOv3로 후보를 찾고 RoMa 대응으로 같은 장소인지 검사했다. 검색한 사진 중 학생회관 모델에 신뢰할 수 있게 합칠 새 시점은 확보하지 못했다. 이는 전수 검색 결과는 아니며 다른 장소의 형상을 임의로 가져오지 않았다.', 10.5)
    para('고해상도 조건은 이웃 view 수와 반복 횟수도 함께 바뀐 탐색이다. C26도 카메라와 표면 계산이 함께 바뀌므로 특정 제약 하나의 효과를 분리해 입증한 결과는 아니다.', 9.5)

    page('NIR는 전체 오차를 조금 줄였지만 구멍을 해결하지 못했다')
    para('RGB에서 대응이 부족한 곳을 보완하려고 같은 44시점의 좌우 NIR 88장을 사용했다. C26의 RGB camera pose는 고정하고 NIR 대응을 새로 계산했다. 원본과 CLAHE 대비 보정, 추가 지지 view 1개와 2개 조건을 비교했다.')
    para('D21은 RGB depth를 유지하면서 빈 픽셀에 NIR 깊이를 추가한 후 graph cut과 RGB photometric refinement를 수행한 모델이다. NIR만으로 전체 시스템을 재구축한 결과는 아니다.')
    pair(NEW / 'C26_34.jpg', NEW / 'rgbnir_graph_s1_34.jpg', '왼쪽 RGB 기준 C26, 오른쪽 RGB와 NIR를 함께 쓴 D21. 같은 시점의 표면이다.')
    rows=[]
    for key, label in [('C26', 'C26 RGB 기준'), (NAMES['D21'], 'D21 RGB와 NIR'), (NAMES['D22'], 'D22 추가 지지 강화')]:
        rows.append([label, f"{metric(key,'all_views'):.2f}", f"{metric(key,'gap_omni'):.2f}", f"{void_metric(key):.2f}"])
    table(['조건', '전체 MAE cm', '좁은 빈 영역 cm', '큰 4곳 합산 cm'], rows, [2.35, 1.5, 1.55, 1.5])
    para('전체 오차는 40.21cm에서 39.38cm로 약 2.1% 줄었지만 좁은 빈 영역은 오히려 나빠졌다. 큰 4곳 합산도 개선되지 않았다. NIR가 추가됐다는 이유만으로 모든 영역에서 복원이 좋아지는 것은 아니었다.')
    para('이후의 큰 빈 영역 개선은 NIR 결과를 위치별로 골라 붙인 모델이 아니라, 다음 페이지의 RGB depth prior 실험에서 얻었다. 학생회관 LiDAR는 두 경로 모두에서 평가에만 사용했다.', 10.5)

    page('공개 depth prior와 graph cut으로 큰 빈 영역을 개선했다')
    para('사진 대응으로 관측점을 더 얻는 데 한계가 있어, 공개 Depth Pro 2 가중치가 추정한 깊이를 시험했다. B와 L 및 H 모델, 960px와 1440px, 한 장과 여러 장 입력을 비교했다. 모든 조건은 RGB 88장 전체를 사용하며 여러 장 입력은 겹치는 window로 나눠 처리했다.')
    para('예측 깊이를 그대로 쓰면 위치와 크기가 맞지 않았다. RGB SfM 점으로 inverse depth를 보정하고, 다른 촬영 시점에서도 깊이가 일치하는지 검사했다. L 960px 8장 window의 같은 깊이에서 TSDF 대신 graph cut을 쓰고, 기존 RGB 대응점을 함께 넣는 조건도 비교했다.')
    pair(NEW / 'dp2_l_960_w8_anchor_strict_graphcut_34.jpg', NEW / 'dp2_l_960_w8_anchor_strict_jointgraph_34.jpg', '왼쪽 D33은 보정한 prior 깊이의 graph cut, 오른쪽 D34는 RGB 대응점도 합친 graph cut이다.')
    rows=[]
    for cid, label in [('D05','D05 Raw depth와 TSDF'),('D06','D06 RGB anchor와 TSDF'),('D33','D33 검증 깊이와 graph cut'),('D34','D34 RGB 점 통합 graph cut')]:
        n=NAMES[cid];rows.append([label,f"{metric(n,'all_views'):.2f}",f"{void_metric(n):.2f}"])
    table(['같은 L 960px 8장 계열', '전체 MAE cm', '큰 4곳 합산 cm'], rows, [3.7,1.6,1.6])
    para('큰 빈 영역 4곳의 합산 오차는 이전 빈 영역 기준 C28의 74.75cm에서 D33의 59.22cm로 약 20.8% 줄었다. 다만 D33의 전체 오차는 C26의 40.21cm보다 큰 49.27cm였다. D34는 전체 43.43cm와 큰 빈 영역 63.17cm로 두 지표 사이의 절충을 보였다.')
    para('C28과 새 후보는 RGB camera도 다르고 graph cut 분기에는 RGB 지지 검사도 추가됐다. 개선을 공개 모델이나 mesher 하나의 효과로 단정할 수 없다. 공개 가중치의 사전학습에는 공개 합성 데이터와 실사 및 내부 자료가 포함된다. 보호한 평가 자료는 학생회관 LiDAR이며 모든 외부 학습 자료가 공개됐다는 의미는 아니다.', 9.5)

    page('많이 채운 결과와 정확한 결과를 구분했다')
    para('Poisson에서 허용 범위를 넓혀 넓은 면을 만드는 조건과, 기존 모델에 새 면을 붙인 뒤 RGB free space를 침범한 면을 제거하는 조건도 실행했다. Free space 검사는 LiDAR ray가 아니라 RGB 대응 깊이 앞을 잘못 가리는지 검사한 것이다.')
    pair(NEW / 'poisson_dp2_l_960_w8_anchor_loose_permissive_34.jpg', NEW / 'dp2_h_960_w4_anchor_loose_graft_free_space_34.jpg', '왼쪽 D29는 넓게 추정한 Poisson, 오른쪽 D32는 RGB free space로 새 면을 거른 결과다. D32는 기존 면을 유지하고 새 면만 거른 조건이다.')
    para('D29는 원래 큰 빈 영역의 남은 투영 면적을 2.98m²까지 줄였지만, 좁은 빈 영역 오차는 79.53cm였다. D32는 전체 39.84cm로 C26보다 조금 낮았으나 좁은 빈 영역은 84.34cm로 거의 그대로였다. 넓은 채움과 기존 형상 보존 중 어느 쪽도 큰 구멍의 정확도를 자동으로 해결하지 못했다.')
    table(['현재의 대표 결과', '전체 cm', '좁은 영역 cm', '큰 4곳 cm'], [
        [label, f"{metric(n,'all_views'):.2f}", f"{metric(n,'gap_omni'):.2f}", f"{void_metric(n):.2f}"]
        for n,label in [('C26','C26 RGB 기준'),('C28','C28 이전 빈 영역 기준'),(NAMES['D21'],'D21 RGB와 NIR'),(NAMES['D29'],'D29 넓은 Poisson'),(NAMES['D33'],'D33 큰 빈 영역 합산 최저'),(NAMES['D34'],'D34 RGB 점 통합')]
    ], [2.8,1.25,1.45,1.4])
    para('지적한 좁은 영역 하나에서는 이전 C28의 61.09cm가 D34의 63.67cm보다 낮다. 대신 D34는 전체 오차를 C28의 69.33cm에서 43.43cm로 줄였다. 어느 범위의 개선인지 밝혀야 하며, 낮은 LiDAR 점수를 얻은 영역만 골라 새 모델로 합치지는 않았다.', 10.5)

    page('전체 모델의 큰 빈 영역 다섯 곳을 함께 확인했다')
    picture(NEW / 'prior_whole_voids.jpg', '위에서부터 C26, D21, D33, D34. 같은 RGB 기준 좌표에서 본 실제 mesh이며 노란 번호는 고정한 빈 영역이다. 검은 면적의 감소만으로 정확도를 판단하지 않는다.', 5.9)
    region_data = {}
    for label, case, base in [('C26','isotropic_rgb_graphcut',PREV),('C28','wide_sgm_s2',PREV),('D33',NAMES['D33'],BASE),('D34',NAMES['D34'],BASE)]:
        region_data[label]=J(base/'global_void_check/results'/f'{case}.json')['sensor_regions']
    rows=[]
    for i in range(5):
        r=region_data['C26'][i]
        rows.append([str(i+1),f"{r['returns']:,}"]+[f"{region_data[n][i]['clipped_MAE_m']*100:.1f}" if r['returns'] else '판정 불가' for n in ['C26','C28','D33','D34']])
    table(['영역','측정 ray','C26 cm','C28 cm','D33 cm','D34 cm'],rows,[.55,1.15,1.3,1.3,1.3,1.3])
    para('D33과 D34는 1번과 3번에서 개선됐지만 4번에서는 이전 C28보다 나빴다. 5번은 측정 표본이 없어 정확도를 판정할 수 없다. 큰 빈 영역 전체가 정확히 채워졌다는 결론은 내리지 않았다.', 10)

    page('다른 구간 검증과 현재 연구의 결론')
    para('학생회관에서 고른 조합이 다른 장소에서도 통하는지 실외 구간 01-26-15-34-37에 적용했다. RGB 52장 중 가장 큰 SfM 모델에 24장만 연결돼 뒤쪽 12개 stereo 시점을 비교했다. 이 구간의 LiDAR로 설정을 다시 고르지 않았다.')
    pair(GEN / 'mvs_baseline_22_gray.png', GEN / 'graphcut_s1_22_gray.png', '왼쪽 G01 기본 OpenMVS, 오른쪽 G04 Dense BA와 RoMa 및 graph cut. 별도 구간의 같은 capture22 표면이다.')
    table(['별도 구간의 고정 조건', 'MAE cm', 'Ray hit %'],[
        ['G01 기본 OpenMVS','64.0','72.5'],
        ['G02 카메라와 track 보정 후 OpenMVS','54.7','71.2'],
        ['G03 RoMa와 graph cut 지지 2','55.8','68.4'],
        ['G04 추가 지지 조건 1','45.7','83.1'],
    ],[4.1,1.4,1.4])
    para('G04는 G01보다 18.3cm 낮았다. 그러나 최근 C26과 D21 및 D33을 이 구간에서 검증한 것은 아니다. 또 다른 실외 구간의 초기 RoMa 분기는 OpenMVS를 넘지 못했다. 한 설정이 모든 장소에서 좋다는 근거는 아직 부족하다.',10.5)
    heading('기존 도구 위에 직접 구현한 부분',2)
    para('RGB 기반 카메라 제약과 dense track BA, 여러 ray의 깊이 계산, crop 좌표 복원과 미등록 사진 PnP, RGB sparse anchor 깊이 보정, 점과 면의 신뢰도 검사, 표면 결합과 RGB free space 검사, 같은 ray를 쓰는 평가 코드를 작성했다. 공개 모델을 이용한 연구 실험이며 새 신경망이나 신규 알고리즘의 우월성을 입증한 결과는 아니다.',10.5)
    heading('현재 결론과 다음에 검증할 질문',2)
    para('전체 형상은 개선됐고 depth prior와 graph cut은 일부 큰 빈 영역에 도움이 됐다. 그러나 부족한 관측을 넓은 면으로 추정하면 다른 영역을 망칠 수 있었다. 다음에는 RGB 관측의 시차와 반복 지지 및 깊이 불일치로 새 면의 채택 조건을 정하고, 기존의 정확한 형상을 유지하면서 누락을 줄이는지 새 구간에서 검증해야 한다.',10.5)
    para('주요 도구  COLMAP  OpenMVS  RoMa v2  Depth Pro 2\n공식 구현  github.com/colmap/colmap  github.com/cdcseacave/openMVS\ngithub.com/Parskatt/RoMaV2  github.com/apple-aiml-research/ml-depth-pro-2',8.5,after=0)

    path=OUT/'학생회관_3D복원_연구흐름과_핵심실험.docx'
    DOC.save(path)
    manifest={'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'created_kst':datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),'planned_pages':len(PAGES),'sections':PAGES,'front_summary_pages':2,'source_figure_files':len(IMAGES),'embedded_figures':len(DOC.inline_shapes),'images':IMAGES,'tables':len(DOC.tables),'source_report':str(ROOT/'outputs/rgb_prior_completion_20261124/3D복원_전체실험_최종통합보고서.docx'),'new_reconstruction_experiments':False}
    (OUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'word':str(path),'planned_pages':len(PAGES),'images':len(IMAGES)},ensure_ascii=False))


if __name__=='__main__':
    build()
