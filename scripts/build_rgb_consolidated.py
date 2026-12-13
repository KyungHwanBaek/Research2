from pathlib import Path
import json,hashlib
from docx import Document
from docx.shared import Inches,Pt,RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
import build_rgb_work_report as d
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/rgb_consolidated_20261124';AS=OUT/'assets';E=ROOT/'experiments/rgb_whole_20261124'
def J(p):return json.loads(Path(p).read_text())
def p(t,**kw):return d.para(t,**kw)
def pic(path,w=6.4):return d.picture(path,width=w,alt=Path(path).stem)
def pair(a,b,caption):
 q=d.DOC.add_paragraph();q.alignment=WD_ALIGN_PARAGRAPH.CENTER;q.paragraph_format.keep_with_next=True
 for f in [a,b]:
  sh=q.add_run().add_picture(str(f),width=Inches(3.18));sh._inline.docPr.set('descr',Path(f).stem);q.add_run('  ')
 p(caption,size=9.5,after=4)
def table_results(rows,field='student_hall'):
 d.table(['조건','MAE cm','Ray hit %','10cm 이내 %'],[[label,f"{r[field]['clipped_MAE_m']*100:.2f}",f"{r[field]['hit_coverage_percent']:.1f}",f"{r[field]['within_10cm_percent']:.1f}"] for label,r in rows],[2.7,1.2,1.2,1.4])
def build():
 a,b,v,old,_=d.load();new=J(E/'summary.json');nm={r['method']:r for r in new};gen=J(ROOT/'outputs/rgb_generalization_20261124/summary.json')['results'];gap=J(ROOT/'outputs/rgb_gap_roi_20261124/summary.json');aud=J(E/'whole_audit.json');hold=J(ROOT/'experiments/rgb_research_20261124/holdout/evaluation/summary.json');before=nm['baseline'];after=nm['supported_global']
 d.DOC=Document();d.OUT=OUT;d.ASSETS=AS;d.PAGE_TITLES=[];doc=d.DOC;s=doc.sections[0];s.page_width=Inches(8.5);s.page_height=Inches(11);s.left_margin=s.right_margin=Inches(.7);s.top_margin=s.bottom_margin=Inches(.65);s.footer_distance=Inches(.25)
 for n in ['Normal','Title','Subtitle','Heading 1','Heading 2','Heading 3','Caption']:
  st=doc.styles[n];st.font.name='AppleGothic';st.font.color.rgb=RGBColor(0,0,0);st._element.get_or_add_rPr().get_or_add_rFonts().set(qn('w:eastAsia'),'AppleGothic')
  pp=st._element.find(qn('w:pPr'))
  if pp is not None:
   for z in list(pp.findall(qn('w:pBdr'))):pp.remove(z)
 doc.styles['Normal'].font.size=Pt(11);doc.styles['Normal'].paragraph_format.line_spacing=1.12
 foot=s.footer.paragraphs[0];foot.alignment=WD_ALIGN_PARAGRAPH.CENTER;fld=OxmlElement('w:fldSimple');fld.set(qn('w:instr'),'PAGE');rr=OxmlElement('w:r');rp=OxmlElement('w:rPr');rf=OxmlElement('w:rFonts')
 for key in ['ascii','hAnsi','eastAsia','cs']:rf.set(qn('w:'+key),'AppleGothic')
 rp.append(rf);sz=OxmlElement('w:sz');sz.set(qn('w:val'),'18');rp.append(sz);rr.append(rp);tx=OxmlElement('w:t');tx.text='1';rr.append(tx);fld.append(rr);foot._p.append(fld)
 doc.core_properties.title='RGB 기반 3D 복원 통합 실험 보고서';doc.core_properties.author='백경환'
 d.PAGE_TITLES.append('RGB 기반 3D 복원 통합 실험 보고서');t=doc.add_paragraph('RGB 기반 3D 복원 통합 실험 보고서',style='Title')
 for r in t.runs:d.font(r,23,True)
 p('최근 작업 전체와 전역 누락 점검   2026년 11월 24일 정리',size=11)
 p('어제부터 이어진 RGB 복원 개선 작업과 이번 전체 모델 점검을 한 문서로 정리했다. 이전에 생성한 기준 결과의 재사용도 구분했다. 목표는 RGB만으로 표면을 복원하고 LiDAR는 평가에만 사용해 오차와 누락을 줄이는 것이다.')
 p('학생회관에서 여러 방법을 비교한 뒤, 별도 실외 구간과 왼쪽 화단을 검사하고 이번에는 등록된 전체 경로 44개 RGB 시점까지 다시 점검했다. 마지막 보수적 보완 후보는 누락 후보를 줄였지만 큰 빈 공간의 정확한 복원은 아직 완료하지 못했다.',bold=True)
 pair(AS/'baseline_34.jpg',AS/'supported_global_34.jpg','왼쪽은 이번 전역 실험의 기준이고 오른쪽은 RGB 근거를 제한해 보완한 후보이다. 같은 camera34에서 실제 mesh를 렌더링했다.')
 d.table(['이번 전역 결과','기준','보수적 보완'],[['전체 경로 MAE cm','46.43','46.16'],['학생회관 부분 MAE cm','44.08','43.98'],['RGB 깊이가 있으나 mesh가 없는 픽셀','23,937','18,683'],['왼쪽 빈 영역의 별도 MAE cm','89.75','89.63']],[3.8,1.4,1.4])
 p('MAE는 1m clipping과 누락 벌점을 포함한다. RGB 픽셀 수에는 여러 시점의 중복이 있으며 실제 공간의 구멍 개수나 복원률이 아니다. 왼쪽 빈 영역은 옆·뒤쪽 LiDAR ray를 포함한 별도 평가이다.',size=10.2)

 d.page('1 데이터와 복원 및 평가의 흐름')
 p('주 대상은 공개 RGB NIR Stereo 데이터의 학생회관 시퀀스 01-26-15-41-24이다. 원본 48개 stereo 시점 중 RGB-only SfM에 등록된 44쌍 88장을 기본 입력으로 사용했다. 18 19 46 47 시점은 이 camera 모델에 등록되지 않았다. 전체 모델이라는 표현은 이 등록 경로의 모델을 뜻한다.')
 pair(d.IMAGES/'left/000026.png',d.IMAGES/'right/000026.png','같은 시점의 실제 좌우 RGB 사진이다. 알려진 stereo baseline 13.213cm로 metre scale을 정했다.')
 p('RGB 사진 → COLMAP SfM → camera와 sparse track → OpenMVS depth 또는 학습 correspondence → 여러 시점의 검사 → mesh 생성과 보정 → 모델 hash 고정 → LiDAR 평가',bold=True)
 d.table(['자료 또는 방법','역할'],[['RGB와 calibration','camera pose  correspondence  depth  surface  색상 계산'],['NIR','이번 RGB-only 개선의 입력에서는 제외'],['LiDAR','완성된 모델의 거리와 누락 평가  ICP와 scale fitting에 미사용'],['COLMAP과 BA','camera와 3D track을 최적화  낮은 RGB pixel 오차가 metric 정확도를 보장하지 않음'],['RoMa v2','사진 간 dense 대응을 예측  우리가 ray 교차로 깊이를 계산'],['Mac 실행','COLMAP OpenMVS와 geometry는 CPU  neural inference는 Metal MPS']],[1.4,5.3])
 p('기존 COLMAP+LiDAR 모델은 연구의 출발점과 시각적 비교 배경이다. 최근 RGB-only 후보는 LiDAR 표면을 수정한 결과가 아니다. 다른 오픈 모델의 사전학습 weight는 이용했지만 대상 LiDAR의 점을 표면에 추가하지 않았다.',size=10.5)

 d.page('2 초기 방법 비교와 새로운 가설')
 p('처음 21개 표면을 비교했다. OpenMVS 설정과 smoothing, RAFT-Stereo, Depth Anything 3, MapAnything, RGB depth 보충, 학습 특징 기반 SfM 등을 시험했다. 도구를 바꾸거나 사진 수를 늘린다고 항상 좋아지지는 않았다.')
 pair(a[0]['image'],a[18]['image'],'기존 OpenMVS와 초기 RGB 보충 및 graph cut 후보의 실제 표면이다.')
 table_results([('기존 OpenMVS',a[0]['evaluation']),('초기 21개 중 최선',a[18]['evaluation']),('Dense BA와 graph cut',old['roma_denseBA_graphcut'])])
 d.heading('그다음 시험한 세 가지 가설',2)
 p('Shared stereo R T와 focal을 함께 보정해 scale과 pose의 흔들림을 줄일 수 있는지 확인했다. RoMa의 좌우 및 1 2 4 시점 간 대응으로 긴 baseline과 multi ray를 비교했다. 별도로 RGB edge에 맞추는 계단 구조 prior도 시험했다.')
 pair(b[6]['image'],b[8]['image'],'왼쪽은 계단 구조 가설이고 오른쪽은 dense track BA와 visibility graph cut이다. 구조 prior가 자동으로 가장 정확해지지는 않았다.')
 p('계단의 22개 step과 높이 등은 RGB 기반 가설이지 실측값이 아니다. 초기 자유로운 learned SfM의 scale 붕괴, 일부 Poisson 출력 실패도 기록했다. 실패한 분기를 성공 모델로 계산하지 않았다.',size=10.2)

 d.page('3 변수 실험에서 무엇이 달라졌는가')
 p('직전 graph cut 후보를 기준으로 다른 view의 지지 수, 점 voxel, free-space support, 사진 refinement와 구멍 닫기 경계를 바꿨다. close-holes의 숫자는 cm가 아니라 mesh 경계 edge 수 기준이다.')
 table_results([(x['id']+' '+x['method'],x['evaluation']) for x in v])
 pair(b[8]['image'],ROOT/'outputs/rgb_work_report_20261124/assets/followup_support1.png','Support2 기준과 support1 후보이다. 다른 view의 추가 depth 지지를 완화하면 과도하게 제거되던 점과 면을 유지할 수 있었다.')
 p('학생회관 MAE는 약 49.0cm에서 44.1cm로 낮아졌고 Ray hit는 91.8%에서 99.0%로 늘었다. 그러나 hit-only 중앙 오차는 약 30.5cm로 거의 같아 이 단계의 주된 효과는 누락 감소였다.')
 p('Support3는 표면을 지나치게 줄였고, voxel을 4cm로 세밀하게 하거나 구멍 경계를 늘리는 것만으로 확실한 전체 개선을 얻지는 못했다. 사진 기반 refinement를 제외해도 차이가 작았던 조건이 있었다.',size=10.5)

 d.page('4 다른 구간에도 같은 방법을 적용했다')
 p('새 구간 01-26-15-34-37의 RGB 52장을 SfM에 넣었지만 가장 큰 연결 모델에는 24장만 등록됐다. 같은 설정으로 4개 표면을 고정한 뒤 LiDAR를 평가에만 열었다. 비교 범위는 뒤쪽 12개 stereo 시점이다.')
 pair(ROOT/'outputs/rgb_generalization_20261124/assets/mvs_baseline_16_gray.png',ROOT/'outputs/rgb_generalization_20261124/assets/graphcut_s1_16_gray.png','새 구간의 OpenMVS 기준과 crop이 아닌 전역 RoMa support1 이전 실험이다.')
 table_results([(k,r) for k,r in gen.items()],field='all_views')
 p('이 구간에서는 MAE가 64.0cm에서 45.7cm로 낮아졌다. 두 모델이 모두 표면을 가진 같은 ray 45,333개에서도 clipped 평균 오차가 50.0cm에서 33.9cm로 줄었다. 하지만 나무 주변에 잘못 연결된 넓은 면이 남았다.')
 p('SfM 초기 angle과 고정 stereo rig도 세 조건 더 시험했다. 자유 pose에서 28장까지 늘린 조건은 stereo baseline P90/P10이 3.12로 흔들려 더 정확한 결과로 채택하지 않았다. Shared BA 후 RGB track 오차는 나빠졌지만 LiDAR 지표는 좋아져 pixel 오차 하나로 모델을 고르기 어렵다는 점도 확인했다.',size=10.5)
 p('이보다 앞선 별도 구간 01-26-15-36-18에서는 OpenMVS 67.4cm 대비 RoMa 초기 3분기가 70.5~75.4cm로 좋지 않았다. 이 실패도 포함했으며 서로 다른 구간의 숫자를 직접 순위로 섞지 않았다.',size=10.2)

 d.page('5 왼쪽 빈 영역을 따로 검사했다')
 p('사용자가 표시한 왼쪽 화단에 대응하는 창을 RGB 좌표에서 정했다. 좌우 stereo의 유효 깊이는 0개였고, wide 후보 1,046개가 multi ray 검사 후 324개로 줄었다. 샘플링과 voxel 및 추가 depth 검사까지 거친 기존 입력 점은 41개였다.')
 pic(ROOT/'outputs/rgb_gap_roi_20261124/assets/comparison_top.png',6.6)
 p('P00은 기준, P01은 원래 대응의 visibility 활용, P02는 crop multi ray, P03은 crop temporal pair, P04는 RGB 점 근처의 짧은 patch만 추가한 결과이다. 많이 채운 후보는 근거가 드문 넓은 삼각형으로 연결되는 문제를 보였다.',size=10.2)
 d.table(['후보','이 영역 MAE cm','Ray hit %','50cm 이상 앞쪽 면 %'],[[f'P0{i}',f"{r['ROI_core']['clipped_MAE_m']*100:.1f}",f"{r['ROI_core']['hit_coverage_percent']:.1f}",f"{r['ROI_false_front_50cm_percent']:.1f}"] for i,r in enumerate(gap['omni_ROI_evaluation'])],[1,1.65,1.55,2.5])
 p('기존 same-view RGB 시야 제한 평가에는 이 창의 LiDAR 표본이 0개였다. 모든 방향을 확인하자 옆·뒤쪽 ray에서 3,717개 return을 찾았다. 모델을 고정한 뒤 이 평가를 추가했고 복원에는 사용하지 않았다.')
 p('이 return도 10cm 수평 격자의 14.9%에만 분포해 빈 부분 전체의 정답은 아니다. 보수적 P04는 625면을 추가했지만 큰 구멍을 해결하지 못했다. 그럴듯하게 면을 채웠다는 이유로 복원이 완료됐다고 하지 않았다.',size=10.5)

 d.page('6 이번에는 등록된 전체 경로를 다시 점검했다')
 p('44개 left view의 RGB 깊이를 모두 기존 mesh와 비교했다. 유효 depth가 있으나 ray가 mesh와 만나지 않으면 누락 후보, mesh가 RGB depth보다 50cm 이상 뒤에 있으면 불일치 후보로 표시했다. RGB depth도 오차가 있으므로 빨간 곳 전부가 확정된 실제 구멍은 아니다.',size=10.5)
 pic(AS/'whole_audit_atlas.jpg',6.35)
 p('경로에 고르게 분포한 시점과 불일치가 큰 시점의 실제 RGB이다. 44개 원본 점검 이미지는 별도로 보존했다. 하늘과 사진 깊이가 없는 곳은 물리적인 빈 공간으로 자동 판정하지 않았다.',size=10.2)

 d.page('7 3D 모델의 내부 빈 영역도 확인했다')
 p('사진의 깊이가 없는 곳도 확인하기 위해 주요 RGB 점 범위 전체를 위에서 투영했다. 높이6m와20m에서 내려다본 두 검사에서 0.5m² 이상 내부 빈 영역 후보가 각각3개와5개였다. 서로 겹치는 후보이므로 합산하지 않는다. 실제 열린 공간도 포함될 수 있다.',size=10.3)
 q=doc.add_paragraph();q.alignment=WD_ALIGN_PARAGRAPH.CENTER
 for fn in ['top_void_scale_6.png','top_void_scale_20.png']:
  sh=q.add_run().add_picture(str(AS/fn),width=Inches(1.55));sh._inline.docPr.set('descr',fn);q.add_run('    ')
 p('왼쪽은6m, 오른쪽은20m 높이의 검사이다. 노란 상자는 투영된 면 안에 둘러싸인 빈 부분의 후보다. RGB 점0.5~99.5 percentile 범위를 사용했으며 사진44시점 검사와 함께 검토했다. 면이 없는 모든 위치를 자동으로 복원 대상 바닥이라고 판정하지 않았다.',size=9.5)

 d.page('8 전체 범위로 보완 실험을 다시 실행했다')
 p('W01은 기존 multi ray에서 원래 RGB 대응 2개 이상이 지지하는 점을 전역으로 추가했다. 추가 점은 27,226개였다. W02는 W01에서 RGB 점 25cm 이내의 짧은 삼각형만 골라 기존 mesh에 21,382면을 추가했다. W03은 6cm TSDF와 35cm truncation으로 다시 융합했다.',size=10.5)
 pair(AS/'baseline_26.jpg',AS/'global_visibility_26.jpg','기준과 전역 visibility 확대 후보의 같은 camera26 표면이다.')
 pair(AS/'supported_global_34.jpg',AS/'tsdf35_34.jpg','전역 근거 제한 patch와 TSDF 변경 후보의 같은 camera34 결과이다.')
 table_results([(r['method'],r) for r in new],field='all_views')
 p('이 표는 등록 경로 전체 44시점의 같은-view FoV LiDAR return203,269개 기준이다. 학생회관 부분 26시점의112,408개 지표와 구분했다. 모든 후보의 geometry를 고정한 뒤 평가했고 LiDAR로 pose나 scale을 맞추지 않았다.',size=10.2)

 d.page('9 현재 결과와 남은 한계')
 d.table(['전역 비교','기준','W02 근거 제한'],[['전체 경로 MAE cm','46.43','46.16'],['학생회관 부분 MAE cm','44.08','43.98'],['사진 깊이는 있지만 mesh가 없는 픽셀','23,937','18,683'],['mesh가 사진 깊이보다50cm 이상 뒤인 픽셀','146,726','135,091']],[3.8,1.4,1.4])
 p('W02는 RGB-supported 누락 픽셀을 약 22% 줄였고 전체 MAE를 약 0.27cm 낮췄다. 큰 정밀도 향상으로 해석할 정도의 변화는 아니다. 점을 더 넓게 넣은 W01은 내부 누락이 줄었어도 학생회관 MAE가 나빠졌고, TSDF35는 오히려 누락이 많아졌다.')
 pair(AS/'baseline_42.jpg',AS/'supported_global_42.jpg','기준과 W02의 상부 camera42이다. 이번 최종 보완은 원래 형상을 유지하며 관측 근거가 있는 작은 면을 더하는 방식이다.')
 p('이 작업에서 비교한 표면은 기준 재사용을 포함해 51종이다. 기존 도구의 사용 외에 RGB 기반 scale 보정과 track 선택, correspondence의 좌표 변환, multi ray 융합, visibility 전달, 표면 근거 제한과 센서 평가 코드를 구현했다. 아직 새 알고리즘의 독창성이나 여러 장소에서의 일반적인 우월성을 입증한 것은 아니다.')
 p('남은 큰 빈 공간은 가림, 적은 시차, 어두운 식재, camera 오차와 보수적인 필터가 함께 관여한다. 현재 RGB에서 관측되지 않은 면은 정확한 형상을 보장하며 채울 수 없다. 다음에는 불확실한 면의 표시와 사진에서 직접 지지되는 면의 구분, 미등록 사진의 pose 복구 및 다른 방향의 RGB 관측을 검토하는 것이 타당하다.',size=10.5)
 p('코드와 조건, 실행 로그, 모델 hash 및 전체44장 점검은 experiments/rgb_whole_20261124에, GLB와 이 통합 문서는 outputs/rgb_consolidated_20261124에 보존했다. 이전 보고서는 덮어쓰지 않았다.',size=10.2)

 records=[]
 for x in a+b+v:records.append([x['id'],x['method'],'학생회관',x['evaluation']['student_hall']])
 for i,r in enumerate(hold,1):records.append([f'Q{i:02d}',r['method'],'별도36-18',r['all_views']])
 for i,(k,r) in enumerate(gen.items(),1):records.append([f'G{i:02d}',k,'별도34-37',r['all_views']])
 for i,r in enumerate(gap['omni_ROI_evaluation'][1:],1):records.append([f'P{i:02d}',r['method'],'화단 omni',r['ROI_core']])
 for i,r in enumerate(new[1:],1):records.append([f'W{i:02d}',r['method'],'전체 경로',r['all_views']])
 assert len(records)==51,len(records)
 for no,part in enumerate([records[:26],records[26:]],1):
  d.page(f'부록 {no} 전체 비교 기록')
  p('지표 정의와 장소가 다른 행끼리 직접 순위를 매기지 않는다. MAE는1m clipping과 누락 벌점을 포함하며 Ray hit는 정확도나 실제 공간 복원률이 아니다. 본문에서 반복한 기준 모델은 한 번만 계산했다.',size=10.2)
  d.table(['ID','방법','평가 범위','MAE cm','Hit %'],[[i,m,scene,f"{r['clipped_MAE_m']*100:.1f}",f"{r['hit_coverage_percent']:.1f}"] for i,m,scene,r in part],[.5,3.15,1.15,.9,.9])
 path=OUT/'RGB_3D복원_어제부터현재_통합보고서.docx';doc.save(path);save={'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'planned_pages':len(d.PAGE_TITLES),'compared_surfaces':len(records),'images':len(doc.inline_shapes)};(OUT/'manifest.json').write_text(json.dumps(save,ensure_ascii=False,indent=2));print(save)
if __name__=='__main__':build()
