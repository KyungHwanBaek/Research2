"""Assemble complete prior reports with image relationships and new experiments.

Runs with bundled document Python. Original report files are never overwritten.
"""
from pathlib import Path
from copy import deepcopy
from io import BytesIO
import json,hashlib,sys
from docx import Document
from docx.shared import Inches,Pt,RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
import build_rgb_work_report as d

ROOT=Path(__file__).resolve().parents[1];EXP=ROOT/'experiments/rgb_major_recovery_20261124';OUT=ROOT/'outputs/rgb_complete_research_20261124';AS=OUT/'assets'
SOURCES=[ROOT/'outputs/rgb_work_report_20261124/RGB_3D복원_전체실험기록.docx',ROOT/'outputs/rgb_generalization_20261124/RGB_3D복원_새구간_추가실험기록.docx',ROOT/'outputs/rgb_gap_roi_20261124/학생회관_왼쪽_빈영역_복원실험.docx']
OLDGLOBAL=ROOT/'outputs/rgb_consolidated_20261124/RGB_3D복원_어제부터현재_통합보고서.docx'
CASES=[('C01','dense960','Dense BA와 원본 RGB 960'),('C02','dense_native','Dense BA와 고해상도 RGB 1440'),('C03','original_native','기존 SfM과 고해상도 RGB 1440'),('C04','recovered90','미등록 사진 복구와 RGB 90장'),('C05','track_fixed','4장 이상 track과 고정 stereo BA'),('C06','track_shared','4장 이상 track과 shared stereo BA'),('C07','plane_strict','고정 평면과 엄격한 사진 검사'),('C08','plane_relaxed','고정 평면과 완화한 사진 검사'),('C09','sweep_strict','평면 높이 검색과 엄격한 사진 검사'),('C10','sweep_relaxed','평면 높이 검색과 완화한 사진 검사'),('C11','dense960_joint','960 MVS와 learned RGB 점 통합'),('C12','dense960_graft','960 MVS의 근거가 있는 면 추가'),('C13','dense_native_joint','1440 MVS와 learned RGB 점 통합'),('C14','dense_native_graft','1440 MVS의 근거가 있는 면 추가')]
CASES += [('C15','vggt_scaled','VGGT 336과 RGB camera scale'),('C16','vggt_anchor','VGGT 336과 RGB SfM anchor'),('C17','vggt_high_scaled','VGGT 518과 RGB camera scale'),('C18','vggt_high_anchor','VGGT 518과 RGB SfM anchor'),('C19','vggt_long_scaled','VGGT 16장 window와 RGB scale'),('C20','vggt_long_anchor','VGGT 16장 window와 RGB anchor'),('C21','vggt_high_anchor_graft','VGGT 518의 근거 있는 면 추가'),('C22','vggt_long_anchor_graft','VGGT 긴 window의 근거 있는 면 추가')]
CASES += [('C23','factory960','Factory RGB calibration과 MVS'),('C24','factory_rgb_graphcut','Factory RGB calibration과 multi ray'),('C25','vggt_predcamera','VGGT 자체 camera와 깊이 유지'),('C26','isotropic_rgb_graphcut','동일한 fx fy 제약과 multi ray')]
CASES += [('C27','wide_sgm_s1','긴 baseline SGM과 support1'),('C28','wide_sgm_s2','긴 baseline SGM과 support2'),('C29','wide_sgm_s1_graft','긴 baseline SGM의 면 보완')]
def J(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def p(t,**kw):return d.para(t,**kw)
def pic(path,w=6.4):
 if Path(path).exists():d.picture(path,width=w,alt=Path(path).stem)
def pair(a,b,caption):
 if not Path(a).exists() or not Path(b).exists():return
 q=d.DOC.add_paragraph();q.alignment=WD_ALIGN_PARAGRAPH.CENTER;q.paragraph_format.keep_with_next=True
 for f in [a,b]:
  im=q.add_run().add_picture(str(f),width=Inches(3.18));im._inline.docPr.set('descr',Path(f).stem);q.add_run('  ')
 p(caption,size=9.5,after=4)
def rawtext(elements):return [''.join(t.text or '' for t in e.iter(qn('w:t'))) for e in elements]
def import_body(target,source,elements=None,label=''):
 src=Document(source);body=list(src.element.body) if elements is None else list(src.element.body)[elements[0]:elements[1]];body=[e for e in body if e.tag!=qn('w:sectPr')];relmap={};copied=[]
 for e in body:
  z=deepcopy(e)
  for el in z.iter():
   for key in [qn('r:embed'),qn('r:id'),qn('r:link')]:
    old=el.get(key)
    if old is None:continue
    if old not in relmap:
     rel=src.part.rels[old]
     if rel.reltype.endswith('/image'):relmap[old]=target.part.get_or_add_image(BytesIO(rel.target_part.blob))[0]
     elif rel.is_external:relmap[old]=target.part.relate_to(rel.target_ref,rel.reltype,is_external=True)
     else:raise ValueError(('Unsupported internal body relationship',source,old,rel.reltype))
    el.set(key,relmap[old])
  target.element.body.insert(-1,z);copied.append(z)
 if copied and copied[0].tag==qn('w:p'):
  pr=copied[0].find(qn('w:pPr'))
  if pr is None:pr=OxmlElement('w:pPr');copied[0].insert(0,pr)
  old=pr.find(qn('w:pageBreakBefore'))
  if old is None:old=OxmlElement('w:pageBreakBefore');pr.append(old)
  old.set(qn('w:val'),'1')
 assert rawtext(body)==rawtext(copied),'Source text changed during import'
 old_images=[src.part.rels[e.get(qn('r:embed'))].target_part.blob for b in body for e in b.iter(qn('a:blip')) if e.get(qn('r:embed'))]
 new_images=[target.part.rels[e.get(qn('r:embed'))].target_part.blob for b in copied for e in b.iter(qn('a:blip')) if e.get(qn('r:embed'))]
 assert [hashlib.sha256(x).hexdigest() for x in old_images]==[hashlib.sha256(x).hexdigest() for x in new_images]
 return {'label':label,'source':str(source),'source_sha256':sha(source),'source_range':elements,'body_elements':len(body),'text_characters':sum(map(len,rawtext(body))),'images_preserved':len(old_images),'text_preserved':True,'images_preserved_by_sha256':True}
def footer(doc):
 f=doc.sections[0].footer.paragraphs[0];f.clear();f.alignment=WD_ALIGN_PARAGRAPH.CENTER;field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');run=OxmlElement('w:r');pr=OxmlElement('w:rPr');rf=OxmlElement('w:rFonts')
 for key in ['ascii','hAnsi','eastAsia','cs']:rf.set(qn('w:'+key),'AppleGothic')
 pr.append(rf);size=OxmlElement('w:sz');size.set(qn('w:val'),'18');pr.append(size);run.append(pr);tx=OxmlElement('w:t');tx.text='1';run.append(tx);field.append(run);f._p.append(field)
def build(draft=False):
 OUT.mkdir(exist_ok=True);AS.mkdir(exist_ok=True);evaluations={x.stem:J(x) for x in (EXP/'evaluation').glob('*.json')};prior_global=J(ROOT/'experiments/rgb_whole_20261124/summary.json');base=evaluations.get('baseline',prior_global[0]);evaluations['baseline']=base;evaluations.setdefault('supported_global',next(r for r in prior_global if r['method']=='supported_global'))
 for _,name,_ in CASES:
  info=EXP/'models'/name/'reconstruction.json'
  if info.exists() and J(info).get('added_triangles')==0:evaluations[name]=base
 if not draft:
  missing=[name for _,name,_ in CASES if name not in evaluations];assert not missing,missing
  for _,name,_ in CASES:
   if name in ['plane_strict','plane_relaxed']:continue
   assert (AS/f'{name}_34.jpg').exists(),('Missing completed model figure',name)
   assert (EXP/'global_void_check/results'/f'{name}.json').exists(),('Missing whole-void audit',name)
 ranked=[(name,row) for name,row in evaluations.items() if 'all_views' in row and name not in ['plane_strict','plane_relaxed']];bestname,best=min(ranked,key=lambda r:r[1]['all_views']['clipped_MAE_m']);bestlabel=next((title for _,name,title in CASES if name==bestname),'기존 전역 보완 W02' if bestname=='supported_global' else '기존 RGB 기준')
 d.DOC=Document(SOURCES[0]);doc=d.DOC
 for el in list(doc.element.body):
  if el.tag!=qn('w:sectPr'):doc.element.body.remove(el)
 d.OUT=OUT;d.ASSETS=AS;d.PAGE_TITLES=[];footer(doc);doc.core_properties.title='RGB 3D 복원 전체 실험과 큰 빈 영역 검증';doc.core_properties.author='백경환';doc.core_properties.subject='RGB 복원과 LiDAR 평가를 분리한 전체 실험 기록'
 for name in ['Normal','Title','Subtitle','Heading 1','Heading 2','Heading 3','Caption']:
  st=doc.styles[name];st.font.name='AppleGothic';st.font.color.rgb=RGBColor(0,0,0)
 d.PAGE_TITLES.append('RGB 3D 복원 전체 실험과 큰 빈 영역 검증');t=doc.add_paragraph(d.PAGE_TITLES[-1],style='Title')
 for r in t.runs:d.font(r,23,True)
 p('학생회관 RGB 복원 개선과 전체 실험 기록   2026년 11월 24일',size=11)
 p('목표는 RGB 사진으로 실제 공간의 3D 표면을 최대한 정확하고 빠짐없이 만드는 것이다. LiDAR 점이나 LiDAR로 계산한 위치를 복원에 넣지 않고, 완성된 형상을 고정한 뒤 실제 측정과의 거리 차이와 누락을 평가한다.')
 p(f"이번 비교에서 전체 경로의 1m 제한 MAE가 가장 낮은 조건은 {bestlabel}이다. 전체 경로 {best['all_views']['clipped_MAE_m']*100:.2f}cm, 학생회관 {best['student_hall']['clipped_MAE_m']*100:.2f}cm이며, 큰 빈 영역의 별도 지표는 {best['gap_omni']['clipped_MAE_m']*100:.2f}cm이다. 학생회관 일부와 전체 경로의 수치를 구분했다.",bold=True)
 pair(AS/'supported_global_34.jpg',AS/f'{bestname}_34.jpg','동일한 원본 사진 시점의 표면이다. 왼쪽은 이전 최선 W02, 오른쪽은 이번 전체 경로 지표가 가장 낮은 조건이다. 실제 전체 mesh를 회색으로 렌더링했다.')
 p('큰 빈 공간을 모두 정확하게 채운 단계는 아니다. 전체 지표가 좋아진 조건도 빈 영역별 결과가 엇갈렸다. 사진 일치도를 통과하거나 삼각형이 늘었다는 이유만으로 성공으로 판단하지 않고, 각 영역의 거리 오차와 누락을 함께 확인했다.',size=10.5)
 priorbest=evaluations['supported_global']
 d.table(['동일 평가 범위','이전 최선 W02','이번 전체 경로 최저 조건'],[['전체 경로 MAE cm',f"{priorbest['all_views']['clipped_MAE_m']*100:.2f}",f"{best['all_views']['clipped_MAE_m']*100:.2f}"],['학생회관 MAE cm',f"{priorbest['student_hall']['clipped_MAE_m']*100:.2f}",f"{best['student_hall']['clipped_MAE_m']*100:.2f}"],['왼쪽 빈 영역 MAE cm',f"{priorbest['gap_omni']['clipped_MAE_m']*100:.2f}",f"{best['gap_omni']['clipped_MAE_m']*100:.2f}"]],[2.65,2,2])
 p('MAE는 1m clipping과 미관측 표면 벌점을 포함한다. cm 단위로 표시한 평균 지표이며 이 수치 이내로 모든 면이 정확하다는 뜻은 아니다. LiDAR에도 센서와 calibration 오차가 있어 절대적인 정답으로 취급하지 않는다.',size=10)

 d.page('실험의 흐름과 기록을 읽는 순서')
 p('먼저 RGB-only 복원의 방법과 카메라 보정을 비교했고, 별도 구간에서 재실험했다. 그다음 계단만이 아니라 왼쪽 화단과 전체 경로의 빈 영역을 검사했다. 이번에는 미등록 사진의 위치 복구, 고해상도 MVS 재계산, 더 긴 RGB track, 사진으로 검증하는 표면 가설, 서로 다른 RGB 복원 결과의 보완까지 진행했다.')
 d.table(['기록','포함한 작업','읽을 때의 구분'],[['앞선 전체 실험 기록','기본 방법과 가설 및 변수 실험 15페이지','원래 본문과 결과 그림 전체 보존'],['새 구간 추가 실험','별도 실외 구간과 camera 등록 실험 8페이지','학생회관과 다른 평가 구간'],['왼쪽 빈 영역 실험','사용자가 지적한 큰 빈 영역 6페이지','RGB 시야 밖 LiDAR도 별도 평가'],['기존 전역 점검','44시점 점검과 전역 보완 4개 절','아래 고해상도 추가 실험 이전 기록'],['이번 추가 실험','C01부터 C29 조건과 실제 결과','각 방법의 사진과 수치 및 실패 포함']],[1.55,2.85,2.25])
 p('앞선 세 문서는 합계 29페이지였다. 아래에는 이 세 문서의 본문과 표 및 그림을 생략하지 않고 가져왔다. 통합하면서 페이지 번호는 이어 붙였으며, 뒤쪽의 새 실험 결과가 현재 결론이다. 이전 절의 현재 최선이나 다음 단계라는 표현은 해당 실험 시점의 기록으로 읽으면 된다.',size=10.5)
 p('먼저 1~2쪽에서 현재 결론과 흐름을 읽으면 된다. 3~31쪽은 이전 29페이지 원문이며, 32쪽부터 전역 점검, 36쪽부터 이번 추가 실험을 확인할 수 있다.',size=10.5)
 d.heading('재구성과 평가에서 사용하는 자료',2)
 p('48개 stereo 시점의 RGB 96장 가운데 기존 camera 모델에 등록된 44쌍 88장을 주 비교 입력으로 쓴다. 이번 pose 복구 분기는 46번 시점의 좌우 사진을 추가해 45쌍 90장을 사용한다. 크기는 알려진 RGB stereo baseline 13.213cm로 정하며 NIR는 이번 입력에서 제외한다.')
 p('LiDAR로 ICP를 수행하거나 mesh의 정점 및 scale을 맞추지 않는다. 비교 지표가 알려진 학생회관은 개발 장면이므로, 각 후보를 hash로 고정했더라도 최종 독립 test라고 부르지 않는다. 새 후보의 카메라가 달라지면 그 후보의 RGB pose로 같은 raw LiDAR return을 투영한다.',size=10.5)
 imports=[]
 for i,source in enumerate(SOURCES,1):imports.append(import_body(doc,source,label=f'original_report_{i}'))
 src=Document(OLDGLOBAL);elements=list(src.element.body);start=next(i for i,e in enumerate(elements) if ''.join(t.text or '' for t in e.iter(qn('w:t'))).startswith('6 이번에는'));end=next(i for i,e in enumerate(elements) if ''.join(t.text or '' for t in e.iter(qn('w:t'))).startswith('부록 1 '));imports.append(import_body(doc,OLDGLOBAL,(start,end),'prior_global_audit_chapters6to9'))

 d.page('추가 실험 1 큰 빈 영역을 위한 새로운 조건')
 p('기존 보완은 RGB 관측이 있는 작은 면의 추가에 그쳐 큰 구멍을 해결하지 못했다. 이번에는 기존 mesh의 hole filling 수치만 바꾸는 대신, 원본 사진의 깊이부터 다시 계산하고 카메라와 관측 시점도 바꾸었다. 별도로 주변 RGB 점에서 가정한 표면을 실제 여러 사진으로 검증했다.')
 d.table(['ID','조건','새로 시험한 부분'],[[cid,title,{'dense960':'기준 RGB와 dense BA camera로 MVS 재계산','dense_native':'1440px 원본 해상도와 밝기 대비 보정','original_native':'이전 SfM camera에서 고해상도 재계산','recovered90':'새로 등록한 stereo46의 실제 사진 추가','track_fixed':'4장 이상 RGB 대응과 고정 stereo 제약','track_shared':'동일 track과 stereo R T 및 focal 보정','plane_strict':'주변 점의 평면을 여러 사진으로 검증','plane_relaxed':'사진 검사의 문턱을 완화한 대조 조건','sweep_strict':'평면 높이를 31개 가설로 검색','sweep_relaxed':'동일 검색에서 사진 지지 조건 완화','dense960_joint':'MVS 깊이와 learned multi ray 점의 통합','dense960_graft':'RGB 근거가 있는 새 MVS 면만 추가','dense_native_joint':'원본 해상도 MVS와 multi ray 점 통합','dense_native_graft':'원본 해상도 MVS의 근거 있는 면 추가','vggt_scaled':'사전학습 multi view 모델과 RGB 기반 크기','vggt_anchor':'RGB sparse track으로 깊이 추가 보정','vggt_high_scaled':'동일88장과518px 모델 추론','vggt_high_anchor':'고해상도 추론과RGB anchor 보정','vggt_long_scaled':'16장을 함께 추론하는 긴 구간 모델','vggt_long_anchor':'긴 구간 모델과 RGB sparse anchor','vggt_high_anchor_graft':'기존 mesh에 RGB neural 표면을 보완','vggt_long_anchor_graft':'긴 구간 neural 표면의 근거 제한 보완','factory960':'제공된 RGB K와 stereo R T를 고정','factory_rgb_graphcut':'Factory camera로 correspondence 재삼각측량','vggt_predcamera':'Network가 예측한 K와 pose 및 depth 유지','isotropic_rgb_graphcut':'Fx와 fy를 묶고 stereo R T는 고정','wide_sgm_s1':'가상시점 rectification과 temporal SGBM','wide_sgm_s2':'같은 SGM 깊이에서 지지 조건 강화','wide_sgm_s1_graft':'기존 RGB 표면에 SGM 근거 면 추가'}[name]] for cid,name,title in CASES],[.5,2.8,3.35])
 p('여러 설정이 함께 바뀐 고해상도 및 90장 조건은 탐색 비교이다. 해상도 하나만의 효과나 사진 2장만의 효과로 단정하지 않는다. C05와 C06은 C01과 동일한 MVS 설정에서 camera와 track 조건을 바꾼 비교이다.',size=10.2)

 d.page('추가 실험 2 미등록 사진과 다른 촬영 구간')
 p('기존 모델에서 빠진 18 19 46 47 시점에 대해 RoMa v2 dense correspondence를 구하고, 이미 RGB로 복원한 3D 점과 새 사진의 2D 위치를 연결해 PnP RANSAC으로 pose를 추정했다. 좌우 카메라가 같은 stereo rig에 속한다는 제약으로 두 pose를 함께 보정했다.')
 pic(AS/'unregistered.jpg',6.3)
 p('원래 빠져 있던 시점의 실제 RGB 사진이다. 사진이 존재하는 것과 기존 모델에 안정적으로 연결되는 것은 다르다.',size=9.5)
 d.table(['시점','결과','판정 근거'],[['18 19','미채택','기존 등록 구간과 신뢰할 dense 2D 3D 대응 확보 실패'],['46','좌우 2장 추가','248개와220개 inlier  보류 대응 중앙 오차2.53px와3.18px'],['47','미채택','보류 대응 약9.6px와 낮은 inlier 비율']],[.65,1.55,4.45])
 p('이 px 값은 RGB 대응의 내부 진단이며 독립적인 거리 정확도 검증이 아니다. 기존 88장 pose는 유지하고 RGB anchor track 468개와 새 좌우 camera를 추가했다. 최종 90장 전체를 OpenMVS에 넣어 표면까지 새로 계산했다.',size=10.5)
 p('다른 공개 RGB 4구간 15 34 37  15 36 18  15 47 20  15 53 03에서도 DINOv3 특징으로 후보를 검색했다. 검색된 사진과 학생회관 사이의 실제 RoMa 대응 및 cycle 검사를 확인했으나, 통합할 수 있는 새 시점을 확보하지 못했다. 비슷해 보인다는 이유만으로 다른 장소를 합치지 않았다.',size=10.2)

 d.page('추가 실험 3 사진 깊이를 원본 해상도로 다시 계산')
 p('기존에 만든 점을 약간 늘리는 대신 OpenMVS PatchMatch depth estimation부터 재실행했다. C01은 원본 RGB 960px에서 8개 view와 깊이 반복4회 및 geometric 반복2회를 사용한다. C02와 C03은 1440px 원본 해상도, 12개 view, 깊이 반복6회와 geometric 반복3회로 계산한다.')
 pair(AS/'dense960_34.jpg',AS/'dense_native_34.jpg','C01과 C02의 동일한 촬영 시점 렌더링이다. 밝기와 texture를 빼고 표면의 연결과 굴곡을 비교한다.')
 pair(AS/'original_native_34.jpg',AS/'recovered90_34.jpg','C03 기존 SfM camera의 고해상도 결과와 C04 새 사진을 포함한 90장 결과이다. camera 조건이 달라 형상도 달라질 수 있다.')
 p('밝기 보정은 LAB luminance에 CLAHE clip1.5와8×8 tile을 적용했다. 원본 사진은 보존했다. 모든 조건은 depth fusion 후 free space를 고려한 mesh 생성과 RGB 사진 기반 정점 보정을 수행했다. CUDA 없이 CPU에서 실행했으며 실제 명령과 단계별 실행 시간을 남겼다.',size=10.2)

 d.page('추가 실험 4 여러 사진에서 확인된 track으로 camera 보정')
 p('이전 dense BA에 더한 2-view 점 34,886개를 빼고 4장 이상에서 확인되는 9,886개 점을 넣었다. 총 관측은 46,340개이며 track 길이 중앙값은4장이다. 두 개 이상의 left 촬영 시점과 하나 이상의 right camera 관측을 요구하고 cycle과 reprojection 검사를 적용했다.')
 d.table(['조건','Stereo R T와 focal','보류 SIFT 진단 중앙 오차 px'],[['기존 dense BA','앞선 공통 보정값','1.374'],['C05 fixed','보정값 고정  pose와 점 최적화','1.385'],['C06 shared','공통 R T와 focal도 최적화','1.387']],[1.55,3.25,1.85])
 pair(AS/'track_fixed_34.jpg',AS/'track_shared_34.jpg','C05와 C06의 실제 mesh이다. RGB 재투영 진단만으로 선택하지 않고 동일한 센서 return의 형상 지표도 확인했다.')
 p('Bundle adjustment는 robust SOFT L1 loss와 최대180회 반복을 두 번 적용했다. 큰 reprojection error 점을 제거하고 알려진 RGB stereo 간격으로 metre scale을 다시 고정했다. 원래 SIFT track 진단은 소폭 나빠졌다. 더 긴 track이 자동으로 더 정확한 결과를 보장하지 않는다는 반례도 포함한 실험이다.',size=10.5)
 p('이 진단에서 제외한 대응도 위치 추정이나 모델 구조와 완전히 독립된 시험 자료는 아니다. 최종 오차의 판단에는 다른 조건과 동일한 LiDAR ray 평가를 사용했다.',size=10.2)

 d.page('추가 실험 5 물리적 RGB calibration을 다시 검토')
 p('낮은 RGB 재투영 오차를 얻은 self calibration은 factory 값에 비해 focal과 stereo 회전도 바꿨다. 짧은13cm baseline에서는 작은 회전이나 focal 차이가 먼 표면의 깊이에 크게 작용할 수 있다. 그래서 provided RGB calibration을 강하게 유지하는 조건을 별도로 구성했다.')
 p('C23과 C24는 factory K와 stereo R T를 고정하고4장 이상 RGB track으로 pose와 점을 보정했다. C23은 같은960px MVS, C24는 기존 RoMa 대응을 새 camera로 다시 삼각측량하고 support1 graphcut을 수행했다. C26은 stereo R T를 고정하면서 사진의 가로 세로 focal 값인 fx와 fy를 하나로 묶어 보정했다.',size=10.5)
 pair(AS/'factory960_34.jpg',AS/'factory_rgb_graphcut_34.jpg','C23과 C24의 실제 mesh이다. 왼쪽은 MVS, 오른쪽은 같은 factory camera에서 RGB multi ray를 재계산한 표면이다.')
 pair(AS/'track_fixed_34.jpg',AS/'isotropic_rgb_graphcut_34.jpg','C05의 추정 calibration 고정 조건과 C26의 물리적 rig 및 동일 focal 제약 조건이다. 표면 생성 방법도 달라 한 변수만의 비교로 해석하지 않는다.')
 p('Factory 조건의 RGB track 진단 중앙 오차는1.37px에서2.19px로 나빠졌다. 이 결과도 제외하지 않고 실제 거리 지표와 함께 비교했다. C05의 fixed는 앞서 추정한 calibration을 고정했다는 뜻이며, C23 C24의 factory 고정과 구분한다.',size=10.2)

 d.page('추가 실험 5 큰 빈 영역의 평면 가설과 사진 검증')
 p('전역 투영에서 찾은 큰 내부 빈 영역3곳의 주변 RGB 점으로 바닥과 비슷한 평면을 RANSAC으로 찾았다. 주변1.5m, 점 오차12cm, 최소30개 inlier, 수평면에 가까운 방향을 요구했다. 이 평면을 바로 면으로 채우지 않고 여러 원본 RGB 사진에 투영해 patch NCC를 비교했다.')
 d.table(['영역','주변 평면 inlier','검사 grid 점','고정 평면 새 면','높이 검색 새 면 엄격 완화'],[['상부 빈 영역','2,661','628','0 / 0','28 / 46'],['중간 빈 영역','924','1,116','0 / 0','116 / 194'],['사용자가 표시한 왼쪽 영역','640','745','0 / 0','2 / 4']],[2.1,1,1,1.2,1.35])
 pair(AS/'sweep_strict_34.jpg',AS/'sweep_relaxed_34.jpg','C09와 C10의 실제 전체 mesh이다. 추가된 면이 작아 이 전체 시점에서는 차이가 작다. 큰 구멍이 해결된 모습으로 과장하지 않았다.')
 p('C07과 C08은 각각3-view NCC0.7과2-view NCC0.55 조건을 시험했지만 연속적인 면을 만들지 못했다. 두 출력은 원래 mesh와 같은 형상이므로 새로운 성공 모델로 세지 않는다. C09와 C10은 평면 높이를 ±1.5m에서10cm 간격31개로 검색하고, 최소3개 사진과 다른 높이보다 뚜렷한 score 차이를 요구했다.')
 p('높이 검색으로 엄격 조건146면과 완화 조건244면이 생겼다. 그러나 왼쪽 큰 빈 영역에는2면과4면만 생겼고 이 영역의 센서 지표도 개선하지 못했다. 반복 무늬나 식재가 만드는 높은 사진 일치도만으로 실제 바닥의 위치를 확정하기 어렵다.',size=10.5)

 d.page('추가 실험 6 서로 다른 RGB 복원 근거를 함께 활용')
 p('RoMa multi ray로 만든 기존 기준과 이번 OpenMVS는 모두 RGB만 쓰지만 깊이를 구하는 방식이 다르다. 한 방법에서 빠진 면을 다른 방법의 실제 사진 근거로 보완할 수 있는지 두 경로를 시험했다. LiDAR 표면은 어느 경로에도 합치지 않는다.')
 p('Joint 경로는 기존 learned RGB 점에 새 MVS depth 점을 합친다. 다른 depth map2개 이상이10cm+깊이3% 이내에서 지지하고, 그중 다른 촬영 시점도 있어야 한다. 6cm voxel로 중복을 줄인 뒤 visibility graph cut과 사진 기반 refinement를 다시 수행한다.',size=10.5)
 pair(AS/'dense960_joint_34.jpg',AS/'dense_native_joint_34.jpg','C11과 C13의 RGB 점 통합 결과이다. 각각960px와1440px에서 새로 계산한 MVS 깊이를 사용했다.')
 p('Graft 경로는 기준 표면을 유지하면서 새 MVS 면을 제한적으로 추가한다. 가장 긴 변80cm 이하, 삼각형 내부와 변의 중점 등7표본이 실제 MVS 융합점20cm 이내, 기존 표면에서 중심이12cm 이상 떨어진 면만 사용한다. 큰 경계 전체를 임의의 평면으로 막는 방법은 쓰지 않았다.',size=10.5)
 pair(AS/'dense960_graft_34.jpg',AS/'dense_native_graft_34.jpg','C12와 C14의 근거 제한 면 추가 결과이다. 추가된 면도 잘못된 MVS 깊이를 따를 수 있으므로 센서 평가와 별도 누락 영역을 함께 확인했다.')

 d.page('추가 실험 7 VGGT로 깊이를 추정하는 새로운 경로')
 p('고전적인 MVS와 사진 사이의 learned correspondence 외에 VGGT의 공개 VGGT 1B 모델을 새로 실행했다. 이전에 weight 접근이 제한됐던 VGGT Omega와는 다른 공개 모델이다. RGB 88장을 모두 사용하되 Mac 메모리를 고려해8장씩 겹치는21개 window로 나눴다.')
 p('C15와 C16은336×252, C17과 C18은518×392에서 추론했다. 예측 camera와 RGB SfM camera의 방향 및 이동을 비교해 RGB만으로 metre scale을 정했다. 그 깊이를 기존 RGB camera pose와 calibration으로 투영했다. C16과 C18은 추가로 RGB sparse track을 이용해 inverse depth를 robust하게 보정했다.',size=10.5)
 pair(AS/'vggt_scaled_34.jpg',AS/'vggt_anchor_34.jpg','C15와 C16의 전체 mesh이다. 왼쪽은 RGB camera 기반 scale만 적용했고 오른쪽은 RGB sparse anchor로 깊이도 보정했다.')
 pair(AS/'vggt_high_scaled_34.jpg',AS/'vggt_high_anchor_34.jpg','C17과 C18은 같은88장을518px에서 추론한 결과이다. 촘촘하게 면이 생겨도 실제 거리 오차가 작다는 보장은 없다.')
 p('Neural inference는 Metal MPS에서 수행했다. 여러 window의 깊이를 중앙값으로 합치고 confidence 하위35%를 제외했다. 다른 RGB view의 깊이 지지1개 이상을 요구한 뒤6cm TSDF와18cm truncation으로 표면을 만들었다. 이 confidence는 모델 내부 신뢰도이며 실측 정확도 확률은 아니다.',size=10.2)
 d.references([('VGGT 공식 구현','https://github.com/facebookresearch/vggt')])

 d.page('추가 실험 8 더 긴 사진 구간과 RGB 표면 보완')
 p('단4개 stereo 시점만 함께 보는 한계를 줄이기 위해 C19와 C20에서는16장 즉8개 stereo 시점을518px에서 함께 추론했다. Window 간에8장을 겹쳐10개 구간으로 전체88장을 처리했다. 짧은 window와 같은 RGB camera를 이용하므로 더 긴 관측 문맥이 깊이에 주는 영향을 비교할 수 있다.')
 pair(AS/'vggt_long_scaled_34.jpg',AS/'vggt_long_anchor_34.jpg','C19는 긴 window와 RGB camera scale, C20은 여기에 RGB anchor 보정을 추가한 결과이다.')
 p('추가로 C21과 C22는 C18 및 C20의 표면에서 RGB 깊이 융합점이 지지하는 면만 기존 기준에 더했다. 앞선 MVS graft와 같은 삼각형 근거 조건을 사용했다. 서로 다른 예측을 통합할 때 생길 수 있는 누락 감소와 잘못된 앞쪽 면 증가를 함께 비교했다.',size=10.5)
 pair(AS/'vggt_high_anchor_graft_34.jpg',AS/'vggt_long_anchor_graft_34.jpg','C21과 C22의 실제 면 추가 결과이다. LiDAR 점으로 채운 영역은 없다.')
 p('Sparse anchor 보정은 point ID 기준80%로 fitting하고20%로 내부 진단했다. 다만 이 track들이 camera 추정에도 관여했으므로 완전히 독립된 검증은 아니다. 새 신경망을 학습하거나 VGGT의 공식 성능을 재현했다고 주장하는 실험도 아니다.',size=10.2)

 d.page('추가 실험 9 VGGT가 예측한 camera 구조를 유지한 대조군')
 p('앞선 VGGT 조건에서는 깊이를 RGB SfM camera와 known K로 투영했다. 이 과정이 network가 함께 예측한 pose 및 intrinsic과 depth 사이의 일관성을 깨뜨릴 가능성도 검토했다. C25는 예측한 K와 상대 pose 및 depth를 함께 유지했다.')
 pair(AS/'vggt_high_anchor_34.jpg',AS/'vggt_predcamera_34.jpg','C18의 RGB SfM camera 기반 결과와 C25의 network 내부 camera 구조를 유지한 결과이다. 같은 RGB 기준 camera에서 전체 mesh를 렌더링했다.')
 p('각8장 window 전체에 하나의 rotation translation scale을 적용해 RGB SfM camera의 이동 및 방향과 좌표를 맞췄다. 개별 정점을 LiDAR에 맞추지는 않았다. 여러 window를 합치고 confidence와 다른 view의 depth 검사를 거쳐6cm TSDF로 표면을 만들었다.',size=10.5)
 p('이 조건의 센서 평가는 공통 RGB master trajectory를 좌표 기준으로 사용한다. Window 사이의 pose 불일치도 복원 오차에 포함된다. 내부 구조를 유지했다는 이유만으로 정확도가 좋아졌다고 가정하지 않았다.',size=10.5)

 d.page('추가 실험 9 더 긴 RGB baseline을 이용한 temporal SGM')
 p('짧은 stereo 간격과512px learned 대응의 깊이 정밀도 한계를 줄이려고, 다른 촬영 시점의 RGB 사이에서960px SGBM disparity를 계산하는 경로도 구현했다. 원래 camera88장을 모두 고려하고 같은 eye의 인접 시점을86쌍 만들었다.')
 p('로봇이 주로 전진해 일반적인 전체 사진 rectification에서는 유효한 focal을 얻지 못했다. 대신 두 camera에서 함께 보이는 ray 범위로 virtual camera를 구성하고 두 방향의 부분 rectification을 수행했다. Disparity padding으로 SGBM의 검색 폭 때문에 사진 왼쪽이 인위적으로 잘리는 문제도 막았다.',size=10.5)
 pair(AS/'wide_sgm_s1_34.jpg',AS/'wide_sgm_s2_34.jpg','C27과 C28의 temporal SGM 결과이다. 같은 깊이에서 다른 view의 지지를1개 또는2개 요구했다.')
 p('159개 부분 view에서88장 모두에 유효 깊이를 얻었다. 원래 사진 좌표384 격자의 유효 깊이는 총1,849,062개였다. Left right disparity 차이1.5px, 두 camera의 양의 깊이1~60m, 최소 triangulation angle1도를 검사하고 RGB world로 돌려보냈다.',size=10.5)
 pair(AS/'baseline_34.jpg',AS/'wide_sgm_s1_graft_34.jpg','기존 기준과 C29의 SGM 기반 면 보완이다. 근거가 있는 면을 기존 모델에 제한해 더했다.')
 p('이 경로는 GPU 없이 OpenCV와 CPU geometry로 실행했다. SGM의 subpixel disparity가 실제 거리 정밀도로 이어지는지는 camera pose와 rectification 오차에도 좌우되므로 sensor 평가를 통과한 값과 구분했다.',size=10.2)

 d.page('추가 실험 9 추가 공개 RGB에서 새로운 시점을 검색')
 p('큰 빈 공간에 실제 관측을 더하기 위해, 기존에 확인한4구간 외에 공개 데이터의 다른 주간 실외4구간도 가져왔다. Archive에서 RGB와 camera calibration만 추출하고 LiDAR와 NIR는 복원 입력으로 추출하지 않았다. 기존 장거리 RGB 경로도 함께 검색했다.')
 pic(AS/'extra_all_sequences.jpg',6.4)
 p('왼쪽 위가 학생회관 입력이며 나머지는 각 추가 구간의 검색 후보 예시다. 비슷한 건물이나 무늬가 있다고 같은 공간이라고 판단하지 않았다.',size=9.5)
 d.table(['추가 구간','전체 촬영 시점','검색 sample'],[['01 26 15 57 57','759','95'],['01 26 16 12 52','160','20'],['01 26 16 19 13','85','11'],['01 26 16 24 35','129','17'],['09 05 17 34 36','1,823','152']],[2.9,1.85,1.9])
 p('총295개 새 query와44개 등록 RGB reference를 DINOv3 특징으로 검색하고, 후보의 RoMa dense 대응 및 reverse cycle을 실제 검사했다. 추가 구간에서 정합 가능한 새 사진은 확보하지 못했다. Main47의 대응은 앞선 PnP에서 기각된 같은 자료이므로 추가 관측으로 세지 않았다.',size=10.5)
 p('이 검색으로 공개 메타데이터의 밝은 실외 및 복잡한 실외8개 구간 중 학생회관을 제외한7개 구간을 모두 검토했다. 검색은 sampling 기반이며 모든 사진 쌍을 전수 검사한 것은 아니다. 사용할 수 있는 새 camera pose를 확보하지 못한 자료를 억지로 최종 mesh에 합치지 않았다.',size=10.2)

 d.page('추가 실험 9 동일한 LiDAR return에서의 정량 결과')
 p('전체 경로는 같은44시점의 raw return203,269개, 학생회관 부분은112,408개이다. 모든 조건에서 factory RGB 시야와 같은 측정 표본을 사용했다. mesh와 camera의 SHA256을 저장한 뒤 센서를 열었고, 후보별 RGB camera pose에서 laser ray의 첫 mesh 교차와 측정 거리를 비교했다.')
 rows=[]
 for cid,name,title in [('기준','baseline','기존 RGB 기준'),('W02','supported_global','기존 전역 보완')]+CASES:
  if name not in evaluations:continue
  row=evaluations[name];rows.append([cid,f"{row['all_views']['clipped_MAE_m']*100:.2f}",f"{row['student_hall']['clipped_MAE_m']*100:.2f}",f"{row['all_views']['hit_coverage_percent']:.1f}",f"{row['all_views']['within_10cm_percent']:.1f}"])
 first=[r for r in rows if r[0] in ['기준','W02'] or int(r[0][1:])<=14]
 later=[r for r in rows if r[0] in ['기준','W02'] or int(r[0][1:])>=15]
 d.table(['조건','전체 MAE cm','학생회관 cm','전체 Hit %','10cm 이내 %'],first,[.65,1.45,1.45,1.5,1.6])
 p('C07 C08은 새 면0개이므로 동일 형상의 기준 지표를 재사용했다. 나머지 행은 실제 완성된 원본 mesh를 평가했다. Ray hit가 높아도 잘못 연결된 면을 먼저 만나면 오차가 클 수 있다. 별도 장소와 이 표의 숫자를 직접 순위로 섞지 않는다.',size=10.2)
 d.page('추가 실험 9 Neural 및 calibration과 temporal stereo의 정량 결과')
 p('앞쪽 표와 같은 44시점 및 같은 raw return을 사용했다. 비교하기 쉽도록 기존 기준과 W02를 다시 표시했다. MAE는 미교차 1m 벌점과 오차 1m clipping을 포함하며, 낮을수록 좋다. Hit와 10cm 이내 비율은 높을수록 좋다.')
 d.table(['조건','전체 MAE cm','학생회관 cm','전체 Hit %','10cm 이내 %'],later,[.65,1.45,1.45,1.5,1.6])
 p('C26은 전체 경로에서 가장 낮은 오차를 얻은 조건이다. 학습 모델의 해상도나 window를 늘리는 것보다 camera의 기하 제약을 바꾼 효과가 컸다. 다만 이 비교는 개발 장면의 탐색 결과이므로 별도 장면의 우수성이나 새로운 알고리즘의 일반적인 성능을 입증한 결과는 아니다.',size=10.5)

 d.page('추가 실험 10 사용자가 표시한 큰 빈 영역의 결과')
 p('이 영역은 같은 시점의 RGB 시야 안으로 제한한 LiDAR 평가에는 표본이 없었다. 따라서 옆과 뒤에서 관측한3,717개 raw return을 별도 고정해 사용한다. 새 카메라 조건에서는 같은 raw return과 해당 후보의 pose로 ray를 만들었다. LiDAR를 넣어 구멍의 면을 만들거나 후보별로 유리한 표본을 다시 고르지 않았다.')
 rows=[]
 for cid,name,title in [('기준','baseline','기존 RGB 기준'),('W02','supported_global','기존 전역 보완')]+CASES:
  if name not in evaluations:continue
  row=evaluations[name];m=row['gap_omni'];rows.append([cid,f"{m['clipped_MAE_m']*100:.2f}",f"{m['hit_coverage_percent']:.1f}",f"{m['within_20cm_percent']:.1f}",f"{row.get('gap_false_front_percent',21.764864137745494):.1f}"])
 first=[r for r in rows if r[0] in ['기준','W02'] or int(r[0][1:])<=14]
 later=[r for r in rows if r[0] in ['기준','W02'] or int(r[0][1:])>=15]
 d.table(['조건','영역 MAE cm','Ray hit %','20cm 이내 %','50cm 이상 앞쪽 %'],first,[.55,1.4,1.3,1.5,1.9])
 p('이 측정들도10cm 수평 격자 기준14.9%에만 분포한다. 이 영역 전체의 완전한 ground truth가 아니다. 높은 hit와 낮은 오차가 함께 필요하며, 억지로 연결한 넓은 면이 빈 공간보다 더 큰 잘못된 표면을 만들 수 있다.',size=10.2)
 d.page('추가 실험 10 큰 빈 영역의 neural 및 temporal stereo 결과')
 p('동일한 3,717개 raw return의 후반 조건 비교이다. 전체 경로의 순위와 이 좁은 영역의 순위는 다르다. 한 영역에서 유리한 수치를 얻었다는 이유만으로 그 모델을 전체의 최선으로 선택하지 않았다.')
 d.table(['조건','영역 MAE cm','Ray hit %','20cm 이내 %','50cm 이상 앞쪽 %'],later,[.55,1.4,1.3,1.5,1.9])
 p('C27은 모든 ray가 면에 닿아도 오차가 1m clipping에 걸렸다. C28은 이 좁은 영역의 MAE가 개선됐지만 전체 경로에서는 악화됐다. 두 조건은 표면이 생기는 것과 정확한 위치에 복원되는 것을 구분해야 한다는 사례다.',size=10.5)
 d.page('추가 실험 11 큰 빈 영역의 사진과 모델 및 평가')
 pair(d.IMAGES/'left/000024.png',d.IMAGES/'left/000034.png','입력 RGB24와34이다. 이 사진들에서 관측되는 구조를 바탕으로 표면을 계산했다.')
 pic(AS/'final_gap_comparison.jpg',6.4)
 p('위 비교는 실제 원본 mesh를 RGB camera26 기준으로만 정렬해 같은 observer에서 렌더링한 것이다. 색을 빼서 형상을 비교했다. C21은 많은 면을 추가한 대조 조건이며 정확한 복원이 완료된 예시가 아니다.',size=9.5)
 pic(AS/'gap_accuracy_coverage.png',6.4)
 p('가로축의 ray hit가 높아도 잘못된 위치의 면에 닿으면 오차가 크다. 큰 빈 영역은 면의 존재와 거리 정확도를 함께 확인해야 한다.',size=9.5)

 d.page('추가 실험 12 전체 모델의 큰 빈 영역 다섯 곳을 검증')
 p('등록된 전체 경로의 RGB 점 범위 약38×182m를10cm 격자로 검사했다. 높이20m의 top projection에서는0.5m² 이상 내부 빈 영역5곳을 찾았다. 높이6m에서는2곳이었다. 서로 겹치는 검사이므로 개수를 합산하지 않으며, 실제 열린 공간도 포함될 수 있다.')
 pic(AS/'whole_void_comparison.jpg',6.4)
 p('노란 번호는 RGB 기준으로 고정한 영역이다. 위는 이전 W02, 가운데는 전체 경로 최저 조건, 아래는 많은 neural 면을 보완한 C21이다. 표시에는 RGB camera26만으로 rigid alignment를 적용했으며 LiDAR 정합은 사용하지 않았다.',size=9.5)
 va=J(EXP/'global_void_check/results/supported_global.json');vb=J(EXP/'global_void_check/results'/f'{bestname}.json');definition=J(EXP/'global_void_check/design.json');defs=next(r for r in definition['regions'] if r['height']==20)['regions'];by0={r['region']:r for r in va['sensor_regions']};by1={r['region']:r for r in vb['sensor_regions']}
 d.table(['영역','빈 투영 면적 m²','측정 return','W02 MAE cm','최저 전체 조건 cm'],[[r['region'],f"{r['area_m2']:.2f}",f"{by0[r['region']]['returns']:,}",f"{by0[r['region']]['clipped_MAE_m']*100:.1f}" if by0[r['region']]['returns'] else '판정 불가',f"{by1[r['region']]['clipped_MAE_m']*100:.1f}" if by1[r['region']]['returns'] else '판정 불가'] for r in defs],[.5,1.5,1.5,1.5,1.65])
 p('5곳 중4곳에서 총61,685개 raw LiDAR return을 별도로 확인했다. 5번은 표본0개이므로 정확도를 판정하지 않았다. 여기의4번은 투영 component 전체와 높이−6~20m를 검사해, 기존의 더 좁은3,717개 표본 평가와 범위가 다르다.',size=10.2)

 d.page('추가 실험 12 빈 면적 감소와 형상 정확도는 구분')
 p('큰 빈 영역의 mask는 RGB 모델에서 먼저 고정했다. 각 후보의 mesh 및 camera hash를 확인한 뒤, 같은 raw LiDAR 표본에 후보별 RGB pose를 적용했다. 표본에 맞춰 정점을 이동하거나 scale을 재조정하지 않았다.')
 pic(AS/'whole_void_accuracy.png',6.4)
 p('가로축은 기준의 큰 빈 영역 중 top projection에 여전히 면이 없는 넓이이고 세로축은61,685개 ray의 오차이다. 투영 면적이 줄었어도 부정확한 면이 생기면 정확도는 좋아지지 않는다. 이 넓이는 실제 공간의 완전한 복원률이 아니다.',size=10.2)
 pic(AS/'per_frame_improvement.png',6.4)
 if (EXP/'per_frame_comparison.json').exists():
  stats=J(EXP/'per_frame_comparison.json');p(f"현재 전체 최저 조건은44개 공통 시점 중 {stats['frames_improved']}개에서 MAE를 줄였다. 이 그림은 같은 장소에서의 개발 결과이며 독립적인 장면에서의 일반화를 보여주는 결과는 아니다.",size=10.5)
 p('현재 개선의 주된 성과는 전체 거리 일치도의 향상이다. 큰 빈 영역에서는 개선과 악화가 함께 남았다. 모든 영역이 정확히 채워졌다는 결론을 내리지 않고, 각 위치의 표본 수와 오차 및 남은 빈 면적을 함께 보존했다.',size=10.5)

 d.page('추가 실험 12 재현 가능한 결과와 해석의 범위')
 p('이번 실험에서 새로 작성한 코드는 미등록 사진의 dense PnP와 stereo pose 복구, 다른 구간의 검색과 기하 검증,4장 이상 track 구성과 robust BA, 큰 빈 영역의 RGB plane sweep, MVS와 learned RGB 점의 통합, 삼각형 내부 근거 검사 및 동일 센서 return 평가이다. 공개 도구의 실행과 별도로 입력 선택과 검증 및 결합 코드를 구현했다.')
 d.table(['코드','역할'],[['rgb_major_recovery.py','해상도와 camera 조건별 전체 OpenMVS 재실행'],['rgb_dense_pose_recovery.py','새 RGB 사진의 PnP와 stereo pose 추정'],['rgb_multitrack_bundle.py와 rgb_factory_geometry.py','4-view track과 BA 및 calibration 제약 비교'],['rgb_photo_plane_fill.py와 rgb_photo_plane_sweep.py','빈 영역의 평면 및 높이 가설을 사진으로 검사'],['rgb_mvs_complement.py','RGB MVS와 learned 점 및 표면 보완'],['rgb_vggt_recovery.py','VGGT 전체88장 추론과 RGB scale 및 깊이 보정'],['rgb_temporal_sgm_virtual.py','긴 baseline의 가상시점과 disparity 깊이 복원'],['rgb_cross_sequence_retrieval_new.py','추가 공개 RGB의 검색과 실제 대응 검사'],['rgb_major_evaluate.py와 rgb_global_void_check.py','형상 고정 후 공통 ray 및 전역 빈 영역 평가']],[3.25,3.4])
 p('실험 조건과 단계별 명령 및 종료 상태는 experiments/rgb_major_recovery_20261124에, 전체 해상도의 PLY와 camera는 해당 실험 models 및 하위 폴더에 있다. 전달용 GLB와 결과 이미지는 outputs/rgb_complete_research_20261124에 보존했다. 기존 보고서와 원본 사진은 덮어쓰지 않았다.',size=10.5)
 p('큰 빈 영역의 정확한 복원이 검증됐다는 결론은 아직 낼 수 없다. 사진에서 가려진 면, 식재와 그림자, 부족한 시차와 camera 오차가 남는다. 이번에 가장 낮은 지표를 얻은 후보도 이 개발 장면에서의 결과이다. 새 장면이나 사전에 고정한 test 구간에서 같은 이득이 있는지는 별도 검증이 필요하다.',size=10.5)
 p('후속 실험에서는 RGB 관측이 실제로 있는 누락과 관측 자체가 없는 면을 나누고, 여러 시점의 사진 지지와 depth 불확실도를 반영해 새 면을 채택하는 조건을 고정하는 것이 타당하다. 추정에 의존한 완성 면은 실측 근거가 있는 표면과 구분해 제공해야 한다.',size=10.5)
 # Number added chapter headings in appearance order while preserving all old text.
 import re
 number=0
 for par in doc.paragraphs:
  if par.style.name=='Heading 1' and par.text.startswith('추가 실험 '):
   number+=1;par.text=re.sub(r'^추가 실험 \d+',f'추가 실험 {number}',par.text)
   for run in par.runs:d.font(run,17,True)
 # IDs must be globally unique after importing multiple documents.
 for i,el in enumerate(doc.element.body.iter(qn('wp:docPr')),1):el.set('id',str(i))
 path=OUT/('RGB_3D복원_전체기록_검토용.docx' if draft else 'RGB_3D복원_전체실험과_빈영역_검증보고서.docx');doc.save(path);manifest={'path':str(path),'sha256':sha(path),'source_imports':imports,'original_total_pages':29,'original_images_preserved':sum(r['images_preserved'] for r in imports[:3]),'all_inline_images':len(doc.inline_shapes),'tables':len(doc.tables),'best_all_views_case':bestname,'new_cases_requested':len(CASES),'evaluated_or_geometry_identical':len([n for _,n,_ in CASES if n in evaluations]),'draft':draft};savefile=OUT/('manifest_draft.json' if draft else 'manifest.json');savefile.write_text(json.dumps(manifest,ensure_ascii=False,indent=2));print(json.dumps(manifest,ensure_ascii=False),flush=True)
if __name__=='__main__':build('--draft' in sys.argv)
