"""Short Korean research note. Run with bundled document Python."""
from pathlib import Path
import json
from docx import Document
from docx.shared import Inches,Pt,RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'experiments/metric_calibration_20261204';DEST=BASE/'deliverables';IMG=DEST/'images'
def run():
 result=json.loads((BASE/'evaluation/common_summary.json').read_text());labels=json.loads((DEST/'labels.json').read_text());mesh=result['mesh'];depth=result['single_view_depth'];best=min(depth,key=lambda c:mesh[c]['all']['clipped_MAE_cm']);b=mesh['previous_RGB_mesh']['all'];win=mesh[best]['all'];doc=Document();sec=doc.sections[0];sec.page_width=Inches(8.5);sec.page_height=Inches(11);sec.top_margin=sec.bottom_margin=sec.left_margin=sec.right_margin=Inches(1)
 for name in ['Normal','Title','Heading 1','Heading 2','Caption']:
  s=doc.styles[name];s.font.name='Times New Roman';s.font.color.rgb=RGBColor(0,0,0);rf=s.element.get_or_add_rPr().get_or_add_rFonts()
  for key in ['asciiTheme','hAnsiTheme','eastAsiaTheme','cstheme','csTheme']:rf.attrib.pop(qn('w:'+key),None)
  rf.set(qn('w:eastAsia'),'AppleGothic');s.paragraph_format.space_after=Pt(6)
 doc.styles['Normal'].font.size=Pt(12);doc.styles['Normal'].paragraph_format.line_spacing=1.1;doc.styles['Title'].font.size=Pt(18);doc.styles['Heading 1'].font.size=Pt(15)
 doc.styles['Caption'].font.size=Pt(10);doc.styles['Caption'].font.bold=False;doc.styles['Caption'].font.italic=False
 for border in doc.styles['Title'].element.xpath('./w:pPr/w:pBdr/w:bottom'):border.set(qn('w:val'),'nil')
 footer=sec.footer.paragraphs[0];footer.alignment=1;field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');footer._p.append(field)
 def p(text):return doc.add_paragraph(text)
 def heading(text):doc.add_heading(text,level=1)
 def figure(name,caption,width=6.4):doc.add_picture(str(IMG/name),width=Inches(width));x=p(caption);x.style='Caption';x.paragraph_format.space_after=Pt(8)
 def table(headers,rows):
  t=doc.add_table(rows=1,cols=len(headers));t.autofit=False;t.style='Table Grid'
  for c,text in zip(t.rows[0].cells,headers):c.text=text
  repeat=OxmlElement('w:tblHeader');t.rows[0]._tr.get_or_add_trPr().append(repeat)
  for row in rows:
   cells=t.add_row().cells
   for c,text in zip(cells,row):c.text=str(text)
  for row in t.rows:
   for cell in row.cells:
    for para in cell.paragraphs:
     para.paragraph_format.space_after=Pt(4)
     for r in para.runs:r.font.size=Pt(10)
  for row in t.rows:
   row.cells[0].width=Inches(3.3)
   for cell in row.cells[1:]:cell.width=Inches((6.5-3.3)/(len(headers)-1))
  return t
 def link(text,url):
  para=p('');rid=para.part.relate_to(url,'http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink',is_external=True);h=OxmlElement('w:hyperlink');h.set(qn('r:id'),rid);r=OxmlElement('w:r');v=OxmlElement('w:t');v.text=text;r.append(v);h.append(r);para._p.append(h)
 doc.add_paragraph('RAFT-Stereo와 MapAnything 보정 실험',style='Title');p('2026. 12. 04.  백경환 담당 범위')
 improvement=b['clipped_MAE_cm']-win['clipped_MAE_cm']
 if improvement>0:p(f'이번 후보 중 전체 표면 오차가 가장 작은 것은 {labels[best]}임. 같은 평가 표본에서 기존 RGB 복원의 {b["clipped_MAE_cm"]:.2f}cm가 {win["clipped_MAE_cm"]:.2f}cm로 줄었음. 다만 이 수치는 누락 벌점을 포함하며, 모든 면의 실제 위치 오차가 이 정도라는 뜻은 아님.')
 else:p(f'이번 조건 중 가장 낮은 전체 표면 오차는 {win["clipped_MAE_cm"]:.2f}cm였으며, 기존 RGB 복원의 {b["clipped_MAE_cm"]:.2f}cm를 개선하지 못함. Calibration을 바로잡는 것과 실제 표면 정확도가 좋아지는 것은 구분해야 함.')
 p('사수님의 피드백에 따라 빈 공간을 먼저 채우기보다, 관측된 구조의 실제 크기와 위치가 맞는지 확인하는 실험을 진행함. RAFT-Stereo와 MapAnything을 실행하고 calibration 입력 및 크기 보정의 효과를 비교함. 친구가 맡은 PatchMatch는 수정하거나 실행하지 않음.')
 heading('데이터와 공통 조건')
 p('RGB-NIR 공개 데이터셋의 학생회관 구간(01-26-15-41-24)을 사용함. 등록된 44개 촬영 시점의 좌우 RGB 88장과 제공된 카메라 보정값을 사용했으며, NIR은 이번 실험에서 사용하지 않음. LiDAR 점, 깊이, LiDAR 기반 지도나 위치는 복원에 입력하지 않음.')
 p('좌우 카메라의 실제 간격은 0.132133m임. RAFT는 960×720 해상도와 20회 업데이트를 사용함. MapAnything은 긴 변 518px, 8장씩 11개 묶음으로 88장 전체를 처리함. 공개 pretrained weight로 추론했으며 새 모델 학습은 수행하지 않음.')
 p('깊이 영상은 각 픽셀까지의 거리를 표현한 2D 결과임. 이를 여러 시점에서 모아 TSDF로 3D 표면을 만듦. TSDF는 작은 공간 격자에 표면까지의 거리를 누적하는 방식임. 이번에는 모든 후보에 6cm 격자와 같은 표면 생성 조건을 적용하고, 비교를 위해 왼쪽 카메라 깊이 44장만 융합함.')
 figure('input_rgb.jpg','입력 예시: 학생회관 34번 촬영 시점의 실제 RGB 사진. 모든 형상 비교 그림도 이 시점에서 봄.',3.7)
 doc.add_page_break();heading('1. RAFT-Stereo: calibration을 바꿔 비교함')
 p('RAFT-Stereo는 좌우 사진에서 같은 지점이 수평으로 얼마나 이동했는지(disparity)를 구함. 카메라 focal length와 실제 좌우 간격을 사용해 disparity를 미터 단위 깊이로 환산함. 거리를 직접 예측하는 단안 모델과 달리 스테레오 기하를 사용하는 방식임.')
 p('원래 calibration을 쓰는 조건과, 기존에 RGB 특징점 대응만으로 좌우 회전·이동 방향을 조정한 calibration을 쓰는 조건을 실행함. 좌우 간격은 두 조건 모두 13.2cm로 유지함. 사진을 rectification한 뒤 왼쪽→오른쪽과 오른쪽→왼쪽 대응이 1.5px 이내로 일치하는 깊이만 사용함. Calibration 조정에 LiDAR는 사용하지 않음.')
 figure('raft_comparison.jpg','같은 카메라에서 본 실제 mesh. 왼쪽 위: 기존 RGB, 오른쪽 위: RAFT 원래 calibration, 왼쪽 아래: RAFT 조정 calibration. 검은 부분은 해당 시점에서 보이는 면이 없는 부분임.',5.5)
 table(['RAFT 조건','깊이 오차 cm','표면 오차 cm'],[[labels[c],f'{depth[c]["all"]["clipped_MAE_cm"]:.2f}',f'{mesh[c]["all"]["clipped_MAE_cm"]:.2f}'] for c in ['raft_factory','raft_rgb_calibrated']])
 p('깊이 오차는 사진 한 장에서의 카메라 앞뒤 방향 차이이고, 표면 오차는 실제 LiDAR ray를 따라 비교한 거리 차이임. 서로 다른 지표이므로 두 열의 숫자를 직접 비교해 개선량으로 해석하지 않음.')
 doc.add_page_break();heading('2. MapAnything: 입력 정보와 크기 환산을 분리함')
 p('MapAnything은 여러 사진에서 깊이와 카메라 정보를 함께 예측하는 모델임. 내부 보정값만 입력한 조건과, 여기에 RGB SfM으로 구한 미터 단위 카메라 위치·방향까지 입력한 조건을 비교함. 카메라 내부 보정값은 렌즈의 focal length와 이미지 중심점 등을 뜻함.')
 p('알려진 값을 입력해도 모델 출력이 이를 정확히 고정하지는 않았음. 실제 13.2cm인 좌우 간격과 예측 간격이 달랐고, 출력 내부 보정값도 입력과 차이가 있었음. 출력 깊이와 예측 카메라를 한 세트로 유지해 융합함. 다만 TSDF에는 모델의 ray에서 회복한 pinhole 카메라 근사를 사용하므로 원시 3D 점을 그대로 연결한 결과는 아님.')
 p('추가로 각 묶음에서 예측한 좌우 간격의 중앙값을 실제 13.2cm와 비교해 크기 배율을 구함. 같은 배율을 깊이와 카메라 간 이동 거리에 함께 적용함. 예를 들어 예측 간격이 20cm라면 둘을 약 0.66배로 줄이는 방식임. LiDAR로 배율을 맞추거나 개별 카메라 위치를 교체하지 않음.')
 figure('map_comparison.jpg','좌: 모델 출력 크기 유지. 우: 실제 스테레오 간격으로 크기 환산. 위: 내부 보정값만 입력. 아래: RGB 촬영 위치·방향까지 입력.',4.9)
 p('별도 조건으로, 여러 RGB 사진에서 확인된 SfM 점에 맞춰 예측 깊이를 보정하고 실제 카메라 보정값과 RGB 촬영 위치로 다시 표면을 구성함. 깊이의 역수에 배율과 편향을 맞추되 RGB 기준점 80%로 보정하고 20%로 내부 검사함. 이 내부 검사는 실제 표면 정확도 검증과 다름. 묶음별 크기 환산만으로는 잘못된 상대 형상을 모두 고칠 수 없기 때문에 비교한 조건임.')
 doc.add_page_break();heading('3. 같은 LiDAR 측정으로 표면을 평가함')
 p(f'전체 경로의 공통 측정점 {b["returns"]:,}개를 사용함. LiDAR ray가 mesh와 처음 만나는 거리와 실제 측정 거리를 비교함. 오차는 최대 1m로 제한하고, 면을 만나지 못하면 1m를 부여함. 따라서 아래 값은 순수 평균 거리 오차와 누락 벌점을 합친 지표임. 낮을수록 좋음.')
 table(['표면 생성 조건','오차 cm ↓','교차율 %','10cm 이내 %'],[[labels[c],f'{v["all"]["clipped_MAE_cm"]:.2f}',f'{v["all"]["hit_coverage_percent"]:.1f}',f'{v["all"]["within_10cm_percent"]:.1f}'] for c,v in mesh.items()])
 p(f'촬영 위치까지 입력한 MapAnything의 표면 오차는 {mesh["map_intrinsics_pose"]["all"]["clipped_MAE_cm"]:.2f}cm였음. RGB 점으로 깊이를 보정하면 {mesh["map_rgb_anchors"]["all"]["clipped_MAE_cm"]:.2f}cm로 줄었지만 기존 모델에는 미치지 못함. 예측 스테레오 간격으로만 크기를 환산한 조건은 {mesh["map_intrinsics_pose_stereo_scale"]["all"]["clipped_MAE_cm"]:.2f}cm로 오히려 나빠졌음. 짧은 좌우 간격의 예측 오차를 곧바로 전체 깊이 배율로 쓰는 방법은 이번 장면에서 신뢰하기 어려웠음.')
 p('교차율은 ray가 어딘가의 면을 만난 비율임. 잘못된 면을 많이 만들어도 높아질 수 있으므로 정확도나 복원률로 부르지 않음. 모든 후보와 기존 RGB 모델을 같은 측정점, 같은 좌표계로 다시 평가함. 과거 보고서와 표본 범위가 달라 이전 수치를 그대로 옮기지 않음.')
 heading('확인할 결과와 재현 자료')
 p('RGB_3D_비교.html에서 기존 결과와 아홉 후보를 회전해 볼 수 있음. 두 실험 폴더에 원본 PLY·GLB, 설정, 평가 수치, 고정 기록을 보관함.')
 link('RAFT-Stereo 공식 구현', 'https://github.com/princeton-vl/RAFT-Stereo');link('MapAnything 공식 구현','https://github.com/facebookresearch/map-anything')
 doc.add_page_break();heading('4. 제공 calibration을 고정한 추가 대조 실험')
 control=json.loads((ROOT/'experiments/metric_calibration_factory_20261204/evaluation/summary.json').read_text())['results']
 p('앞선 촬영 위치는 focal length를 조정한 RGB SfM 결과였으며 제공값보다 약 3.6% 작았음. 제공 calibration과 RGB 촬영 위치의 일관성을 확인하기 위해, 제공 focal length를 고정한 SfM 위치로 대조 실험을 추가함. RAFT 깊이는 그대로 두고 융합 위치만 바꿨으며, MapAnything은 촬영 위치 입력부터 다시 추론함. 첫 평가를 본 뒤 추가한 개발 실험으로 독립 검증은 아님.')
 figure('factory_control_pair.jpg','같은 34번 시점을 각 방법의 RGB 카메라로 본 결과. 좌: RAFT 대조 실험, 우: MapAnything 대조 실험. LiDAR로 정렬하지 않음.',5.9)
 table(['제공 calibration 일치 조건','표면 오차 cm','10cm 이내 %'],[[c,f'{control[k]["mesh_all"]["clipped_MAE_cm"]:.2f}',f'{control[k]["mesh_all"]["within_10cm_percent"]:.1f}'] for c,k in [('RAFT-Stereo','raft_factory'),('MapAnything','map_intrinsics_pose')]])
 p(f'MapAnything은 {mesh["map_intrinsics_pose"]["all"]["clipped_MAE_cm"]:.2f}cm에서 {control["map_intrinsics_pose"]["mesh_all"]["clipped_MAE_cm"]:.2f}cm로 조금 줄었으나 기존 RGB 결과를 넘지 못함. Calibration 일관성만으로 전체 오류를 해결하지 못했으며, 깊이 자체의 오류와 다시점 융합의 영향을 더 분리해 볼 필요가 있음.')
 heading('이번에 구현한 부분과 남은 문제')
 p('공개 모델의 추론을 사용하되, 왜곡 보정과 calibration 변환, 미터 환산, 좌우 일관성 검사, RGB 기반 크기·깊이 보정, TSDF와 공통 평가를 연결하는 코드를 작성함. 입력 조건과 보정 효과를 나눠 확인한 것이 이번 작업임.')
 p('이미 사용한 장면의 개발 실험이므로 독립 검증은 아님. LiDAR와 카메라 보정·촬영 위치의 불확실성도 남음. 결과 hash를 평가 전에 고정했으며 LiDAR로 형상을 보정하지 않음. 기존 결과는 graph cut, 이번 후보는 TSDF이므로 전체 파이프라인의 비교임.')
 p('빈 공간을 모두 채우지는 못함. 다음에는 깊이 자체의 오류와 다시점 융합의 오류를 나누어 개선해야 함. 친구의 PatchMatch 결과도 같은 평가 조건으로 비교할 수 있음.')
 path=DEST/'RAFT_MapAnything_실험정리.docx';doc.save(path);print(path)
if __name__=='__main__':run()
