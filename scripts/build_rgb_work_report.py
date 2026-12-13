#!/usr/bin/env python3
"""Build the illustrated Korean research journal using bundled python-docx."""
from pathlib import Path
import ast,json,math,hashlib,zipfile
from PIL import Image,ImageDraw,ImageFont
from docx import Document
from docx.shared import Inches,Pt,RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT,WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT=Path(__file__).resolve().parents[1]
R1=ROOT/'outputs/rgb_reconstruction_20261124'
R2=ROOT/'outputs/rgb_research_20261124'
E2=ROOT/'experiments/rgb_research_20261124'
E3=ROOT/'experiments/rgb_followup_20261124'
OUT=ROOT/'outputs/rgb_work_report_20261124'
ASSETS=OUT/'assets'
IMAGES=ROOT/'experiments/student_hall_refinement_20261027/sfm_full/images'

NOTES={
'mvs_baseline':'COLMAP의 RGB 카메라로 OpenMVS를 실행한 기준 모델이다. 사진의 깊이를 계산하고 점군을 융합한 뒤 표면과 색상을 만들었다.',
'mvs_contrast':'CLAHE로 밝기 대비를 조정하고 이웃 view와 반복 횟수를 늘렸다. 여러 조건이 함께 바뀐 탐색이므로 한 변수의 효과로 단정할 수 없다.',
'mvs_tsdf':'기존 OpenMVS depth에 RGB view consistency 검사를 적용하고 4cm TSDF로 다시 표면을 만들었다. 표면 생성 방식의 영향을 확인했다.',
'mvs_taubin':'기존 mesh에 Taubin smoothing 5회를 적용했다. 새 면을 추가하지 않고 요철을 줄이는 후처리 대조군이다.',
'mvs_bilateral':'경계는 고정하고 연결된 이웃의 표면 방향을 이용해 정점을 보정했다. 회당 이동을 1.5cm로 제한한 직접 구현 후처리다.',
'raft':'좌우 RGB 44쌍에서 RAFT-Stereo disparity를 구했다. 실제 13.2cm baseline으로 깊이를 환산하고 좌우 검사를 거쳐 융합했다.',
'raft_calibrated':'RGB 특징 대응만으로 stereo R과 T를 보정한 뒤 RAFT를 다시 실행했다. 일부 사진의 정렬 개선이 최종 표면 개선으로 이어지는지 시험했다.',
'da3':'DA3-LARGE에 RGB SfM 카메라와 88장을 입력했다. 겹치는 8-view window로 깊이를 추론하고 consistency 검사 후 TSDF로 융합했다.',
'da3_sfm':'DA3 깊이를 RGB SfM track으로 inverse-depth 보정하고 국소 residual을 전파했다. 카메라나 track의 오류도 함께 전파될 수 있다.',
'da3_photo_refine':'SfM으로 보정한 DA3 mesh의 정점을 RGB 사진의 photometric consistency로 추가 최적화했다. 사진 일치도와 거리 정확도를 구분했다.',
'da3_rig':'좌우 카메라 간격을 고정한 stereo rig BA를 적용한 뒤 DA3를 다시 실행했다. 강한 제약이 항상 좋은 형상을 만드는지는 별도 문제였다.',
'da3_detail':'DA3를 700px와 4-view window로 실행하고 4cm TSDF를 사용했다. 해상도와 window와 voxel이 함께 바뀐 탐색이다.',
'map':'MapAnything Apache weight로 전체 RGB 88장의 깊이를 추론했다. 출력 좌표와 scale을 RGB 카메라 기준으로 맞춘 뒤 융합했다.',
'map_knownK':'같은 MapAnything 예측에 모델의 intrinsics 대신 데이터셋의 calibrated K를 사용했다. 카메라 내부값의 영향을 비교했다.',
'map_research':'공식 research weight로 MapAnything을 다시 실행했다. Apache weight와 같은 RGB 입력을 사용했으며 target LiDAR는 입력하지 않았다.',
'map_research_knownK':'Research weight의 깊이를 calibrated K와 RGB-only camera pose로 융합했다. 10cm 이내 비율과 누락을 함께 확인했다.',
'rgb_complement':'OpenMVS가 비어 있는 픽셀에 다른 RGB view 두 개 이상이 지지하는 DA3 깊이를 추가했다. 겹치는 깊이는 약하게 혼합했다.',
'rgb_complement_detail':'OpenMVS 원본 해상도의 깊이를 유지하고 RGB neural depth로 빈 픽셀만 보충했다. 저해상도 변환에 따른 손실을 줄이려는 시도다.',
'rgb_graphcut':'OpenMVS 점에 RGB DA3 보충점을 추가하고 visibility graph cut과 사진 기반 refinement를 적용했다. 앞선 21개 중 전체 오차가 가장 낮았다.',
'mvs_learned_rig':'SuperPoint와 LightGlue로 SfM부터 다시 계산해 96장 중 90장을 등록했다. 고정 stereo rig 카메라로 OpenMVS를 재실행했다.',
'da3_learned_rig':'동일한 90장 카메라에 DA3를 적용했다. 사진이 더 많이 등록돼도 깊이와 metric geometry가 좋아지는 것은 아니었다.',
'selfcal_focal':'모든 시점에 공통인 stereo R과 T, focal length, 카메라와 3D track을 함께 보정했다. 보정에서 제외한 RGB track으로도 검증했다.',
'roma_stereo':'RoMa v2는 깊이 대신 사진 사이의 dense pixel 대응을 예측한다. 같은 시점의 좌우 카메라 ray 두 개로 깊이를 삼각측량했다.',
'roma_wide':'좌우 stereo와 1 2 4 촬영 간격의 사진 대응 중 깊이 불확실성 추정이 가장 작은 pair를 사용했다. 이동에 따른 긴 baseline을 활용했다.',
'roma_multi':'Cycle과 reprojection을 검사한 뒤 두 개 이상 다른 view의 consensus를 구했다. 여러 camera ray의 교차를 동시에 풀고 5cm TSDF로 표면화했다.',
'roma_multi_selfcal':'동일한 RoMa 대응을 self-calibration 카메라로 다시 삼각측량했다. 카메라 보정과 correspondence를 결합한 효과를 확인했다.',
'roma_multi_denseBA':'RoMa 대응 34886개를 SIFT track에 추가해 BA를 수행했다. 새 카메라와 같은 multi-ray 방식으로 복원해 dense track 추가 효과를 비교했다.',
'stair_prior':'RGB 수직선에서 up 방향을 구하고 상승 구간을 tread와 riser로 모델링했다. 네 구간의 22개 step과 3.2m 폭은 추론 가설이며 실측값이 아니다.',
'stair_structural':'양의 tread와 riser 간격을 제약하고 투영한 step lip을 RGB 수평 edge에 맞췄다. 사진 경계를 잘 맞추는 것과 정확한 3D 형상은 구분했다.',
'roma_denseBA_graphcut':'Dense BA 카메라에서 여러 RGB view가 지지하는 점 489720개를 사용했다. Visibility graph cut 후 사진으로 정점을 보정해 590877개 면을 얻었다.',
}

def load():
    r1=json.loads((R1/'summary.json').read_text())['models'];r2=json.loads((R2/'summary.json').read_text())['original_scene'];r3={r['method']:r for r in json.loads((E3/'evaluation/summary.json').read_text())}
    design=json.loads((E3/'design.json').read_text());a=[];b=[];v=[]
    for i,(m,row) in enumerate(r1.items(),1):a.append(dict(id=f'R{i:02d}',method=m,title=row['title'],description=NOTES[m],evaluation=row['evaluation'],image=R1/'previews'/m/'geometry_34.jpg',triangles=row['triangles']))
    keys=['selfcal_focal','roma_stereo','roma_wide','roma_multi','roma_multi_selfcal','roma_multi_denseBA','stair_prior','stair_structural','roma_denseBA_graphcut']
    titles=['Shared stereo self calibration','RoMa stereo','RoMa wide baseline','RoMa multi ray','Self calibration and multi ray','Dense track BA and multi ray','Stair structure prior','Stair structure and RGB edges','Dense BA and visibility graph cut']
    for i,(m,title) in enumerate(zip(keys,titles),1):
        info=json.loads((E2/'models'/m/'reconstruction.json').read_text());b.append(dict(id=f'H{i:02d}',method=m,title=title,description=NOTES[m],evaluation=r2[m],image=R2/'previews'/m/'geometry_34.jpg',triangles=info['triangles']))
    vnotes={
        'support1':'다른 view 지지 조건을 2개에서 1개로 완화했다. 과도하게 제거되던 점을 유지하면서 누락이 줄어 전체 지표가 개선됐다.',
        'support3':'지지 조건을 3개로 강화했다. 오히려 표면을 많이 제거해 Coverage가 낮아지고 누락 벌점을 포함한 오차가 커졌다.',
        'voxel4cm':'점 중복 제거를 6cm에서 4cm로 바꿨다. 점이 더 많아졌지만 전체 오차는 개선되지 않았고 Coverage도 낮아졌다.',
        'free0':'Graph cut의 free space support를 껐다. 전체 오차는 소폭 낮아졌지만 Coverage도 낮아져 일방적인 개선은 아니었다.',
        'no_refine':'사진 기반 정점 보정을 생략했다. 전체 오차가 거의 같아 이 설정에서 refinement 단독의 큰 개선은 확인되지 않았다.',
        'holes50':'작은 구멍 닫기 경계 기준을 10에서 50으로 늘렸다. Coverage가 약 1.2%p 늘었으나 오차 감소는 소폭이었다. 숫자는 cm가 아니다.',
    }
    for i,(m,cfg) in enumerate(design['cases'].items(),1):
        info=json.loads((E3/'models'/m/'reconstruction.json').read_text());v.append(dict(id=f'V{i:02d}',method=m,title=cfg['label'],description=vnotes[m],evaluation=r3[m],image=ASSETS/f'followup_{m}.png',triangles=info['triangles'],config=cfg,points=info['RGB_points']))
    return a,b,v,r2,design

DOC=None;FIGURES=[];PAGE_TITLES=[]

def font(run,size=None,bold=None):
    run.font.name='AppleGothic';run.font.color.rgb=RGBColor(0,0,0)
    rf=run._element.get_or_add_rPr().get_or_add_rFonts()
    for key in ['ascii','hAnsi','eastAsia','cs']:rf.set(qn('w:'+key),'AppleGothic')
    if size:run.font.size=Pt(size)
    if bold is not None:run.bold=bold
    return run

def para(text='',size=11,bold=False,after=5):
    p=DOC.add_paragraph();p.paragraph_format.space_after=Pt(after);p.paragraph_format.line_spacing=1.12;font(p.add_run(text),size,bold);return p

def heading(text,level=1):
    p=DOC.add_paragraph(text,style='Heading '+str(level));p.paragraph_format.space_before=Pt(0 if level==1 else 7);p.paragraph_format.space_after=Pt(7)
    for r in p.runs:font(r,17 if level==1 else 12,True)
    return p

def page(title):
    need_break=bool(PAGE_TITLES)
    PAGE_TITLES.append(title);p=heading(title)
    p.paragraph_format.page_break_before=need_break

def table(headers,rows,widths=None):
    t=DOC.add_table(rows=1,cols=len(headers));t.alignment=WD_TABLE_ALIGNMENT.CENTER;t.autofit=False
    if widths is None:widths=[6.9/len(headers)]*len(headers)
    for c,w in zip(t.columns,widths):c.width=Inches(w)
    for i,h in enumerate(headers):t.rows[0].cells[i].text=str(h)
    for row in rows:
        cells=t.add_row().cells
        for c,value in zip(cells,row):c.text=str(value)
    for ri,row in enumerate(t.rows):
        trpr=row._tr.get_or_add_trPr();cant=OxmlElement('w:cantSplit');trpr.append(cant)
        if ri==0:repeat=OxmlElement('w:tblHeader');trpr.append(repeat)
        for ci,c in enumerate(row.cells):
            c.width=Inches(widths[ci]);c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER;pr=c._tc.get_or_add_tcPr();shade=OxmlElement('w:shd');shade.set(qn('w:fill'),'333333' if ri==0 else ('F4F5F6' if ri%2==0 else 'FFFFFF'));pr.append(shade)
            margins=OxmlElement('w:tcMar')
            for key,val in [('top','65'),('bottom','65'),('left','85'),('right','85')]:
                el=OxmlElement('w:'+key);el.set(qn('w:w'),val);el.set(qn('w:type'),'dxa');margins.append(el)
            pr.append(margins)
            for p in c.paragraphs:
                p.alignment=WD_ALIGN_PARAGRAPH.LEFT if ci==0 else WD_ALIGN_PARAGRAPH.CENTER;p.paragraph_format.space_after=Pt(0);p.paragraph_format.line_spacing=1.08
                for r in p.runs:
                    font(r,9.5,ri==0)
                    if ri==0:r.font.color.rgb=RGBColor(255,255,255)
    borders=OxmlElement('w:tblBorders')
    for name in ['top','left','bottom','right','insideH','insideV']:
        el=OxmlElement('w:'+name);el.set(qn('w:val'),'single');el.set(qn('w:sz'),'4');el.set(qn('w:color'),'D9D9D9');borders.append(el)
    t._tbl.tblPr.append(borders)
    spacer=DOC.add_paragraph();font(spacer.add_run('\u00a0'),1)
    spacer.paragraph_format.line_spacing=Pt(1);spacer.paragraph_format.space_before=Pt(0);spacer.paragraph_format.space_after=Pt(3)
    spacer.paragraph_format.widow_control=False;spacer.paragraph_format.keep_with_next=False
    return t

def metricrows(items):
    return [[x['id'],f"{x['evaluation']['student_hall']['clipped_MAE_m']*100:.1f}",f"{x['evaluation']['stair_ROI']['clipped_MAE_m']*100:.1f}",f"{x['evaluation']['student_hall']['hit_coverage_percent']:.1f}",f"{x['evaluation']['student_hall']['within_10cm_percent']:.1f}"] for x in items]

def annotated(item):
    target=ASSETS/(item['id']+'_annotated.jpg')
    src=Image.open(item['image']).convert('RGB');src=src.resize((720,540),Image.Resampling.LANCZOS);out=Image.new('RGB',(720,582),'white');out.paste(src,(0,42));draw=ImageDraw.Draw(out)
    try:f=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',24)
    except OSError:f=ImageFont.load_default(size=24)
    metric=item['evaluation']['student_hall']
    draw.text((10,7),f"{item['id']}   MAE {metric['clipped_MAE_m']*100:.1f} cm   Coverage {metric['hit_coverage_percent']:.1f}%",fill='black',font=f)
    out.save(target,quality=92,optimize=True,subsampling=0);return target

def picture(path,width=6.4,alt=''):
    p=DOC.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.paragraph_format.space_after=Pt(3);p.paragraph_format.keep_with_next=True
    shape=p.add_run().add_picture(str(path),width=Inches(width));shape._inline.docPr.set('descr',alt);shape._inline.docPr.set('title',alt);return p

def pair(items):
    p=DOC.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.paragraph_format.space_after=Pt(2);p.paragraph_format.keep_with_next=True
    for i,x in enumerate(items):
        if i:p.add_run('  ')
        shape=p.add_run().add_picture(str(annotated(x)),width=Inches(3.18 if len(items)==2 else 3.3));shape._inline.docPr.set('descr',x['id']+' '+x['title']+' 원본 mesh frame 34');FIGURES.append(x['id'])
    para('   |   '.join(x['id']+' '+x['title'] for x in items),size=9.3,after=4)
    for x in items:para(x['id']+'  '+x['description'],size=10.5,after=4)

def gallery(title,items,lead=''):
    page(title)
    if lead:para(lead,size=10.5,after=4)
    pair(items[:2])
    if len(items)>2:pair(items[2:])
    table(['결과','전체 오차 cm','계단 ROI cm','Coverage %','10cm 이내 %'],metricrows(items),[.55,1.25,1.25,1.25,1.35])

def hyperlink(text,url):
    p=DOC.add_paragraph();p.paragraph_format.space_after=Pt(3);r=font(p.add_run(text+'  '),9.5)
    link=OxmlElement('w:hyperlink');rid=p.part.relate_to(url,'http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink',is_external=True);link.set(qn('r:id'),rid);run=OxmlElement('w:r');props=OxmlElement('w:rPr');sz=OxmlElement('w:sz');sz.set(qn('w:val'),'18');props.append(sz);run.append(props);t=OxmlElement('w:t');t.text=url;run.append(t);link.append(run);p._p.append(link)

def references(items):
    p=DOC.add_paragraph();p.paragraph_format.space_after=Pt(5)
    for i,(label,url) in enumerate(items):
        if i:font(p.add_run('   '),9.5)
        link=OxmlElement('w:hyperlink');rid=p.part.relate_to(url,'http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink',is_external=True);link.set(qn('r:id'),rid)
        run=OxmlElement('w:r');pr=OxmlElement('w:rPr');sz=OxmlElement('w:sz');sz.set(qn('w:val'),'19');pr.append(sz);run.append(pr);text=OxmlElement('w:t');text.text=label;run.append(text);link.append(run);p._p.append(link)

def build():
    global DOC
    OUT.mkdir(parents=True,exist_ok=True);ASSETS.mkdir(exist_ok=True);a,b,v,r2,design=load();DOC=Document();s=DOC.sections[0];s.page_width=Inches(8.5);s.page_height=Inches(11);s.left_margin=s.right_margin=Inches(.7);s.top_margin=Inches(.65);s.bottom_margin=Inches(.65);s.footer_distance=Inches(.25)
    for sty in ['Normal','Title','Subtitle','Heading 1','Heading 2','Heading 3','Caption']:
        st=DOC.styles[sty];st.font.name='AppleGothic';st.font.color.rgb=RGBColor(0,0,0);st._element.get_or_add_rPr().get_or_add_rFonts().set(qn('w:eastAsia'),'AppleGothic')
        pp=st._element.find(qn('w:pPr'))
        if pp is not None:
            for border in list(pp.findall(qn('w:pBdr'))):pp.remove(border)
    DOC.styles['Normal'].font.size=Pt(11);DOC.styles['Normal'].paragraph_format.line_spacing=1.12
    footer=s.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.CENTER;font(footer.add_run(''),9);field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');footer._p.append(field)
    DOC.core_properties.title='RGB 기반 3D 복원 실험 기록';DOC.core_properties.subject='최근 작업과 추가 변수 실험의 방법 결과 및 한계';DOC.core_properties.author='백경환';DOC.core_properties.keywords='RGB COLMAP OpenMVS RoMa 3D reconstruction'
    candidates=[b[-1]]+v;best=min(candidates,key=lambda x:x['evaluation']['student_hall']['clipped_MAE_m']);base=b[-1]['evaluation']['student_hall'];bm=best['evaluation']['student_hall'];newonly=min(v,key=lambda x:x['evaluation']['student_hall']['clipped_MAE_m'])
    PAGE_TITLES.append('RGB 기반 3D 복원 실험 기록')
    p=DOC.add_paragraph('RGB 기반 3D 복원 실험 기록',style='Title')
    for run in p.runs:font(run,24,True)
    p.paragraph_format.space_after=Pt(6)
    para('최근 작업 전체와 추가 변수 실험   정리일 2026년 11월 24일',size=11,after=10)
    para('목표는 RGB 사진만으로 학생회관의 3D 형상을 최대한 정확하고 빠짐없이 복원하는 것이다. LiDAR는 표면이나 카메라 위치를 만드는 데 넣지 않고, 형상을 고정한 뒤 거리 오차와 누락을 평가하는 기준으로 사용했다.')
    if bm['clipped_MAE_m']<base['clipped_MAE_m']:
        para(f"이번 추가 실험까지 포함한 최저 전체 오차는 {best['id']}의 {bm['clipped_MAE_m']*100:.1f}cm이다. 직전 최선 {base['clipped_MAE_m']*100:.1f}cm 대비 {100*(base['clipped_MAE_m']-bm['clipped_MAE_m'])/base['clipped_MAE_m']:.1f}% 감소했다. 다만 한 장소의 탐색 결과이며 절대적인 측량 정확도를 입증한 값은 아니다.",bold=True)
    else:para(f"추가 변수 6개를 실제로 시험했으나 전체 오차의 기존 기록 {base['clipped_MAE_m']*100:.1f}cm를 넘어서지는 못했다. 실패한 조건도 형상 사진과 수치로 남겨, 어떤 가정이 유효한지 확인했다.",bold=True)
    inputpic=ASSETS/'input34.png';Image.open(IMAGES/'left/000034.png').resize((720,540)).save(inputpic)
    p=DOC.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    for path,alt in [(inputpic,'입력 RGB frame 34'),(best['image'],best['id']+' 현재 최저 오차 모델 frame 34')]:
        sh=p.add_run().add_picture(str(path),width=Inches(3.18));sh._inline.docPr.set('descr',alt);p.add_run('  ')
    para('왼쪽은 입력 RGB이고 오른쪽은 현재 최저 오차 mesh의 동일 촬영 시점 렌더링이다. 색상보다 형상을 보기 위해 결과는 회색으로 표시했다.',size=9.5)
    old=a[18]['evaluation'];table(['비교 단계','전체 오차 cm','계단 ROI cm','Coverage %'],[
        ['기존 OpenMVS',f"{a[0]['evaluation']['student_hall']['clipped_MAE_m']*100:.1f}",f"{a[0]['evaluation']['stair_ROI']['clipped_MAE_m']*100:.1f}",f"{a[0]['evaluation']['student_hall']['hit_coverage_percent']:.1f}"],
        ['앞선 21개 중 최선',f"{old['student_hall']['clipped_MAE_m']*100:.1f}",f"{old['stair_ROI']['clipped_MAE_m']*100:.1f}",f"{old['student_hall']['hit_coverage_percent']:.1f}"],
        ['직전 RoMa 복합 모델 H09',f"{base['clipped_MAE_m']*100:.1f}",f"{b[-1]['evaluation']['stair_ROI']['clipped_MAE_m']*100:.1f}",f"{base['hit_coverage_percent']:.1f}"],
        ['현재 최저 오차 '+best['id'],f"{bm['clipped_MAE_m']*100:.1f}",f"{best['evaluation']['stair_ROI']['clipped_MAE_m']*100:.1f}",f"{bm['hit_coverage_percent']:.1f}"],],[2.4,1.25,1.25,1.25])
    para('읽는 순서  입력과 평가 기준을 먼저 확인하고, R은 기본 비교, H는 가설 실험, V는 이번 변수 실험으로 읽으면 된다. 각 결과 바로 옆의 조건과 같은 페이지의 표를 함께 보면 된다.',size=10.5)
    para('전체 오차는 1m clipping과 누락 벌점을 포함한 LiDAR ray 일치도다. 계단 ROI 오차는 계단 한 단의 높이를 직접 실측한 오차가 아니다. Coverage도 정확도나 전체 공간의 복원률을 뜻하지 않는다.',size=10.5)

    page('1 입력 자료와 복원 및 평가 방법')
    para('공개 Pixel aligned RGB NIR Stereo 데이터의 학생회관 구간 01-26-15-41-24를 사용했다. 원본은 48개 촬영 시점의 좌우 RGB와 NIR 및 LiDAR를 포함한다. 이번 복원의 주 입력은 RGB-only SfM에 등록된 좌우 44쌍 88장이다.')
    p=DOC.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    for eye in ['left','right']:
        sh=p.add_run().add_picture(str(IMAGES/eye/'000026.png'),width=Inches(3.18));sh._inline.docPr.set('descr',eye+' RGB frame26');p.add_run('  ')
    para('같은 시점의 left와 right RGB 예시이다. 두 카메라의 실제 간격 13.213cm를 크기 기준으로 사용했다.',size=9.5)
    table(['입력 또는 환경','이번 실험에서의 역할'],[
        ['RGB 사진','카메라 위치와 방향 추정 및 correspondence와 depth와 표면 생성'],
        ['Camera calibration','Intrinsics K와 stereo baseline으로 투영과 metre scale 계산'],
        ['NIR','이번 RGB-only 복원에서는 제외'],
        ['LiDAR','모델을 고정한 뒤 평가에만 사용  위치 보정과 ICP와 scale fitting에 미사용'],
        ['Mac M4 24GB','COLMAP과 OpenMVS 및 BA는 CPU  Neural inference는 PyTorch MPS Metal'],
    ],[1.5,5.3])
    heading('복원 흐름',2)
    para('RGB 사진 → COLMAP SfM → 깊이 또는 dense correspondence → RGB view 일관성 검사 → 표면 생성과 정점 보정 → 형상 고정 → LiDAR 평가',size=11,bold=True)
    para('SfM은 카메라와 sparse point cloud를 구한다. OpenMVS와 학습 depth는 더 많은 픽셀의 깊이를 구한다. RoMa는 2D 대응점을 구하고 우리가 카메라 ray로 깊이를 계산한다. Graph cut과 TSDF는 점이나 깊이에서 연속적인 mesh를 만드는 방식이다.',size=10.5)
    heading('수치 해석',2)
    para('학생회관 26개 시점의 공통 LiDAR return 112408개를 비교했다. 3~35m의 측정 중 RGB 시야 안에서 laser ray와 mesh의 첫 교차 거리를 비교한다. 오차는 최대 1m로 제한하고 면이 없는 ray에도 1m를 반영한다. 10cm 이내 비율은 누락까지 포함한 전체 return 중의 비율이다.',size=10.5)
    para('LiDAR extrinsics와 RGB camera pose에도 오차가 있다. 원래 장소의 점수는 앞선 실험에서 이미 보았으므로 독립 test라고 부르지 않는다. 대부분 88장을 쓰지만 학습 특징으로 SfM을 재구축한 R20과 R21은 원본 96장 중 등록된 90장을 사용했다.',size=10.5)

    groups=[('2 기본 복원과 표면 후처리',a[:4],'기본 OpenMVS와 깊이 융합 및 smoothing이 주는 차이를 먼저 확인했다.'),
            ('3 경계 보정과 stereo 및 학습 depth',a[4:8],'표면의 색상 선명도가 아닌 거리와 누락을 기준으로 방법을 비교했다.'),
            ('4 학습 depth 보정과 해상도 변경',a[8:12],'SfM으로 보정하거나 해상도를 높여도 형상 오차가 자동으로 줄지는 않았다.'),
            ('5 MapAnything weight와 intrinsics 비교',a[12:16],'같은 계열의 weight와 calibrated K 선택이 결과에 미치는 영향을 비교했다.'),
            ('6 RGB 정보 보충과 SfM 재구축',a[16:20],'사진 정보를 보충하고 표면 생성 방식을 바꿨으며, 미등록 사진도 다시 연결하려고 했다.')]
    for title,items,lead in groups:gallery(title,items,lead)

    page('7 카메라 재구축 결과와 표면 생성 실패')
    pair([a[20]])
    one=a[20]['evaluation'];para(f"R21  전체 {one['student_hall']['clipped_MAE_m']*100:.1f}cm  계단 ROI {one['stair_ROI']['clipped_MAE_m']*100:.1f}cm  Coverage {one['student_hall']['hit_coverage_percent']:.1f}%",size=10,after=5)
    para('추가 등록 자체보다 metric camera geometry가 중요한 문제였다. Free pose 모델은 알려진 13.2cm stereo 간격을 크게 어겼고 DA3 깊이가 대부분 1m 아래로 붕괴했다. LiDAR를 보기 전 RGB 카메라 구조 검사로 제외했다.',size=10.5)
    picture(R1/'RGB_camera_validation.png',6.4,'RGB-only stereo baseline validation 실제 측정된 추정 카메라 간격')
    para('빨간 선은 free pose 모델의 stereo 간격이다. 작은 RGB 재투영 오차만으로 실제 크기의 3D가 맞다고 판단할 수 없었다.',size=9.5)
    table(['실패 또는 중단한 시도','확인한 현상과 처리'],[
        ['Free pose SfM과 DA3','Metric depth 붕괴로 TSDF가 삼각형 0개를 반환  표면 순위에서 제외'],
        ['Free pose SfM과 OpenMVS','RGB 카메라 구조 검사 실패 후 dense stage 중단  고정 rig 분기로 교체'],
        ['RGB 점과 Poisson 3회','Depth 11과 10 및 법선 재추정 모두 iso surface loop 추출 실패  표면 파일 미생성'],
    ],[2.0,4.8])
    para('Poisson 실패는 사용한 backend와 입력 조건에서의 실행 실패다. Poisson 방법 자체가 열등하다는 결론으로 해석하지 않았다.',size=10.5)

    gallery('8 카메라와 baseline을 바꾼 가설 실험',b[:4],'기존 설정의 미세 조정보다 카메라와 correspondence의 추정 방식을 바꿔 보았다.')
    gallery('9 Dense BA와 계단 구조 가설',b[4:8],'공통 stereo 관계와 dense track을 함께 보정하고, 계단의 tread와 riser를 직접 모델링했다.')

    page('10 직전 최선이 나온 조합과 그 해석')
    pair([a[18],b[-1]])
    table(['결과','전체 오차 cm','계단 ROI cm','Coverage %','10cm 이내 %'],metricrows([a[18],b[-1]]),[.55,1.25,1.25,1.25,1.35])
    heading('어떤 과정을 거쳤는가',2)
    para('Shared stereo self-calibration으로 모든 시점에 공통인 좌우 R과 T 및 focal length를 보정했다. RoMa v2로 같은 시점의 stereo와 1 2 4 촬영 간격의 dense 대응 164 pair를 구했다. Cycle과 reprojection 및 triangulation angle을 검사하고 여러 ray를 함께 맞춰 깊이를 계산했다.',size=10.5)
    para('RoMa 대응 34886개를 SIFT track과 함께 BA에 추가했다. 이 카메라에서 다른 RGB view가 지지하는 점 489720개를 유지한 뒤 visibility graph cut과 photometric refinement로 590877개 삼각형을 만들었다. 새 네트워크를 학습한 실험은 아니다.',size=10.5)
    heading('성공과 실패를 구분한 이유',2)
    para('H09는 앞선 최선 R19보다 전체 오차를 19.8% 줄이고 계단 ROI를 56.3cm에서 24.5cm로 낮췄다. 동시에 Coverage는 97.7%에서 91.8%로 낮아졌다. 오차 감소를 누락 해결과 같은 의미로 해석할 수 없다.',size=10.5)
    para('H07의 계단 prior보다 H08의 RGB edge 최적화가 거리 오차는 더 컸다. 그림에서 경계가 잘 맞아 보여도 실제 표면 위치가 좋아진다는 보장은 없었다. 단 수 22개와 riser 가정도 독립적으로 검증된 치수는 아니다.',size=10.5)
    para('보정에 쓰지 않은 RGB track의 median reprojection은 원래 COLMAP 1.235px와 shared focal BA 1.331px 및 dense BA 1.374px였다. RGB 재투영과 sensor 거리 오차는 서로 다른 지표다. H09의 개선을 dense BA 단독의 기여로 단정하지 않았다.',size=10.5)

    gallery('11 추가 변수 실험의 지지 조건과 표면 생성',v[:4],'H09의 RGB 입력과 dense BA 카메라 및 depth는 유지하고 한 조건씩 바꿨다. 기존 결과를 덮어쓰지 않았다.')
    page('12 추가 변수 실험의 보정과 구멍 처리')
    pair(v[4:])
    table(['조건','지지 view','Voxel cm','Free space','Hole 크기','Photo refine'],[
        ['기준 H09','2','6','1','10','사용'],
        *[[x['id'],str(x['config']['support']),str(round(x['config']['voxel']*100)),str(x['config']['free']),str(x['config']['holes']),'사용' if x['config']['refine'] else '제외'] for x in v]
    ],[1.2,.9,.9,1.0,1.0,1.4])
    table(['결과','전체 오차 cm','계단 ROI cm','Coverage %','10cm 이내 %'],metricrows(v[4:]),[.55,1.25,1.25,1.25,1.35])
    nv=newonly['evaluation']['student_hall'];delta=100*(base['clipped_MAE_m']-nv['clipped_MAE_m'])/base['clipped_MAE_m']
    para(f"이번 6개 중 전체 오차가 가장 낮은 것은 {newonly['id']}이며 {nv['clipped_MAE_m']*100:.1f}cm이다. H09 대비 {abs(delta):.1f}% "+('감소했다.' if delta>=0 else '증가했다.')+' V01의 Coverage는 91.8%에서 99.0%로 올랐지만 hit가 있는 ray의 중앙 오차는 약 30.5cm로 거의 같았다. 개선의 중심은 누락 감소이며 개별 표면의 정밀도가 크게 높아졌다는 뜻은 아니다.',size=10.5)
    para('지지 view는 depth를 만든 ray 수가 아니라 graph cut 입력점의 추가적인 다른 view 확인 조건이다. Voxel은 3D 점 중복 제거 간격이다. Hole 크기 10과 50은 작은 mesh 경계의 크기 기준이며 cm나 복원 거리의 뜻이 아니다.',size=10.5)
    para('모든 변형 모델을 생성한 뒤 mesh와 카메라 SHA256을 고정하고 LiDAR를 평가했다. 이 결과도 이미 관찰한 학생회관 장소의 탐색이며 blind test가 아니다.',size=10.5)

    page('13 별도 구간에서의 고정 조건 검증')
    para('RGB contact sheet에서 밝은 실외 구간 01-26-15-36-18을 골랐다. RGB 32장 중 30장이 SfM에 등록됐다. 이 구간의 LiDAR를 개발이나 방법 선택에 넣지 않고 초기 H2의 세 분기를 같은 조건으로 실행했다.',size=10.5)
    hold=json.loads((E2/'holdout/evaluation/summary.json').read_text());hm={x['method']:x for x in hold};holdnames=[('T01','mvs_baseline','OpenMVS'),('T02','roma_stereo','RoMa stereo'),('T03','roma_wide','RoMa wide'),('T04','roma_multi','RoMa multi ray')]
    for start in [0,2]:
        p=DOC.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.paragraph_format.keep_with_next=True
        for ident,m,title in holdnames[start:start+2]:
            sh=p.add_run().add_picture(str(ASSETS/f'holdout_{m}.png'),width=Inches(3.18));sh._inline.docPr.set('descr',ident+' '+title+' 별도 구간 frame8');p.add_run('  ');FIGURES.append(ident)
        para('   |   '.join(ident+' '+title for ident,m,title in holdnames[start:start+2]),size=9.5,after=5)
    table(['결과','방법','전체 오차 cm','Coverage %','10cm 이내 %'],[[ident,title,f"{hm[m]['all_views']['clipped_MAE_m']*100:.1f}",f"{hm[m]['all_views']['hit_coverage_percent']:.1f}",f"{hm[m]['all_views']['within_10cm_percent']:.1f}"] for ident,m,title in holdnames],[.6,2.2,1.3,1.25,1.35])
    para('이 구간에서는 RoMa 초기 분기들이 기존 OpenMVS를 넘어서지 못했다. 여러 ray의 일관성 조건을 강화하는 것만으로 모든 장면에서 표면이 좋아지지는 않았다. 처음 평가한 후 이 구간의 설정을 다시 맞추지 않았다.',size=10.5)
    para('이 표는 최종 H09나 V01~V06의 다른 장소 성능을 검증한 결과가 아니다. 최종 조합의 일반화 여부는 새 구간에서 조건을 고정한 별도 시험이 필요하다.',size=10.5,bold=True)

    page('14 종합 결과와 다음 연구에서 확인할 것')
    allitems=a+b+v;ranked=sorted(allitems,key=lambda x:x['evaluation']['student_hall']['clipped_MAE_m'])[:7]
    table(['결과','방법','전체 cm','계단 cm','Coverage %'],[[x['id'],x['title'],f"{x['evaluation']['student_hall']['clipped_MAE_m']*100:.1f}",f"{x['evaluation']['stair_ROI']['clipped_MAE_m']*100:.1f}",f"{x['evaluation']['student_hall']['hit_coverage_percent']:.1f}"] for x in ranked],[.55,3.0,.85,.85,1.25])
    heading('이번 작업에서 확인한 것',2)
    para('사진을 더 선명하게 처리하거나 사진 수와 해상도를 늘리는 것만으로는 정밀한 표면을 보장하지 않았다. 카메라의 metric geometry와 여러 view의 대응을 함께 다루고, 같은 점에서도 표면 생성 방식을 비교할 필요가 있었다.',size=10.5)
    para('직접 구현한 부분은 RGB-only self-calibration과 held-out track 검사, uncertainty를 이용한 ray consensus, dense correspondence를 넣은 BA, 계단의 constrained inverse graphics, 변수 실험과 freeze 및 ray 평가 기록이다. COLMAP과 RoMa 및 OpenMVS의 공식 알고리즘과 weight를 기반으로 했다.',size=10.5)
    heading('현실적인 다음 연구 방향',2)
    para('첫째, 최저 오차 조합의 조건을 고정해 다른 구간에서 재검증해야 한다. 둘째, 오차가 낮은 표면을 유지하며 누락을 줄이는 confidence 기반 점 선택을 비교한다. 셋째, 계단의 색 경계와 실제 모서리를 구분해, 단 수와 riser prior가 맞는지 여러 시점에서 검증한다.',size=10.5)
    para('현재 결과는 자체 가설과 대조군 및 실패 기록을 가진 연구 실험이다. 새 neural network나 논문 수준의 독창성을 입증한 결과는 아니다. RGB 사진과 calibration만으로 geometry를 개선한 후보를 확보했으며, 독립적인 정량 검증과 원인별 ablation이 남아 있다.',size=10.5)
    heading('재현 가능한 기록',2)
    table(['기록','주요 위치 또는 코드'],[
        ['기본 비교','experiments/student_hall_rgb_20261124  rgb_quality_inference.py와 geometry.py'],
        ['가설 실험','experiments/rgb_research_20261124  selfcal과 triangulate 및 dense_ba와 stairs'],
        ['추가 변수','experiments/rgb_followup_20261124  rgb_followup_variables.py'],
        ['원본 결과','각 models 폴더의 surface.ply와 reconstruction.json  evaluation과 logs 폴더'],
    ],[1.35,5.5])
    para('각 실행은 조건과 실제 명령 및 종료 상태와 소요 시간, 모델 hash와 평가 JSON을 남겼다. Word 사진은 각 전체 mesh를 실제 RGB 카메라 시점에서 렌더링한 결과이며 AI로 생성한 재구성 그림이 아니다.',size=10.5)
    heading('사용한 공식 구현',2)
    references([('COLMAP','https://github.com/colmap/colmap'),('OpenMVS','https://github.com/cdcseacave/openMVS'),('RoMa v2','https://github.com/Parskatt/RoMaV2'),('DA3','https://github.com/ByteDance-Seed/Depth-Anything-3'),('MapAnything','https://github.com/facebookresearch/map-anything'),('RAFT Stereo','https://github.com/princeton-vl/RAFT-Stereo')])
    para('RoMa Omega와 VGGT Omega도 검토했으나 backbone weight 접근이 제한되어 실행하지 않았다. 공식 구현을 실행하지 않은 방법을 성능 결과에 포함하지 않았다.',size=9.5)

    path=OUT/'RGB_3D복원_전체실험기록.docx';DOC.save(path)
    expected=[x['id'] for x in a+b+v]+['T01','T02','T03','T04']
    assert set(FIGURES)==set(expected),(set(expected)-set(FIGURES))
    save_data={'planned_pages':len(PAGE_TITLES),'page_titles':PAGE_TITLES,'result_image_ids':FIGURES,'distinct_result_images':len(set(FIGURES)),'result_image_placements':len(FIGURES),'distinct_student_hall_results':len(a+b+v),'best_id':best['id'],'best_method':best['method'],'best_metrics':bm,'all_results':[{k:(str(value) if isinstance(value,Path) else value) for k,value in x.items() if k not in ['evaluation']}|{'metrics':x['evaluation']['student_hall']} for x in allitems]}
    (OUT/'report_manifest.json').write_text(json.dumps(save_data,ensure_ascii=False,indent=2));print(path);print('PLANNED_PAGES',len(PAGE_TITLES),'RESULT_IMAGES',len(FIGURES),'BEST',best['id'])

if __name__=='__main__':build()
