"""Concise meeting notes in plain Korean with selected experimental evidence."""
from pathlib import Path
import hashlib,json
from docx.shared import Pt
from PIL import Image,ImageDraw,ImageFont
import build_post_midterm_flow_report as f

R=f.ROOT
OUT=R/'outputs/mentor_brief_named_20261126'
AS=OUT/'assets'
OLD=R/'outputs/rgb_research_explained_20261125/assets'
f.OUT=OUT;f.AS=AS;f.FIGURES=[]
DOC=f.DOC;c=f.c

def p(t,size=11):
 q=f.p(t,size,False,9);q.paragraph_format.line_spacing=1.18;return q
def h(t):
 q=DOC.add_paragraph(style='Heading 2');q.paragraph_format.space_before=Pt(10);q.paragraph_format.space_after=Pt(7);q.paragraph_format.keep_with_next=True;c.font(q.add_run(t),13,False)
def page(t):
 q=DOC.add_paragraph(style='Heading 1');q.paragraph_format.page_break_before=True;q.paragraph_format.space_after=Pt(12);c.font(q.add_run(t),17,False);c.PAGES.append(t)
def pic(path,cap,width=6.4):f.fig(path,cap,width)
def relabel(source,target,labels,rows=1):
 im=Image.open(source).convert('RGB');d=ImageDraw.Draw(im)
 font=ImageFont.truetype('/System/Library/Fonts/Supplemental/AppleGothic.ttf',26)
 for row in range(rows):
  y=0 if row==0 else 315
  d.rectangle((0,y,im.width,y+44),fill='white')
  for col,t in enumerate(labels):d.text((col*580+6,y+4),t,font=font,fill='black')
 im.save(target)

def build():
 f.initialize();DOC.core_properties.title='3D 복원 진행 내용과 향후 연구 계획'
 for name in ['Title','Heading 1','Heading 2']:DOC.styles[name].font.bold=False
 q=DOC.add_paragraph(style='Title');c.font(q.add_run('3D 복원 진행 내용과 향후 연구 계획'),20,False)
 c.PAGES.append('OpenMVS 이후 복원 정확도 개선')
 p('멘토 미팅 자료  2026년 11월 26일',10)
 p('중간보고서에서 OpenMVS로 사진 기반 3D 모델을 만든 뒤, 거친 표면과 빈 공간을 줄이는 작업을 진행함. 학생회관의 좌우 RGB 88장을 주로 사용했으며, 후속 실험에서는 LiDAR를 복원에 넣지 않고 완성된 모델을 평가하는 데 사용함.')
 p('처음에는 OpenMVS 설정을 바꾸거나 RAFT Stereo, Depth Anything 3, MapAnything을 적용해 봄. 계단 모양이 더 뚜렷해지는 경우도 있었지만, 실제 거리 오차와 누락까지 함께 줄이는 데는 한계가 있었음. 이후 깊이 모델만 바꾸기보다 사진 대응과 카메라 정보를 개선하는 쪽으로 진행함.')
 h('사진 대응과 카메라 보정')
 p('RoMa v2로 사진 사이의 대응점을 추가하고, 카메라와 3D 점을 함께 조정하는 Bundle Adjustment를 적용함. 계산한 점을 지나치게 제거하지 않도록 필터를 조정하고, 좌우 카메라 관계와 초점거리 제약도 비교함. 바뀐 카메라에서 깊이를 다시 계산한 뒤, 관측 방향으로 공간의 안과 밖을 나누는 graph cut으로 표면을 생성함.')
 # Use the same capture and the recorded before and after error maps.
 f.panels([('기본 OpenMVS 복원',OLD/'R01_error34.png'),('사진 대응과 카메라 보정 후',OLD/'C26_error34.png')],'rgb_error_comparison.png',cols=2,tile=(780,500))
 pic(AS/'rgb_error_comparison.png','같은 촬영 시점의 LiDAR 거리 평가. 초록 10cm 이하, 노랑 10~50cm, 빨강 50cm 초과. 이 시점의 평가값은 67.46 → 33.26cm로 낮아짐.')
 p('이 과정을 거친 RGB 복원의 전체 경로 평가값은 초기 OpenMVS의 64.15cm에서 40.21cm로 낮아짐. 여러 조건을 함께 수정한 결과이므로 특정 모델 하나의 효과로 보기는 어려움. 전체 형상은 개선됐지만 큰 빈 공간은 여전히 남았음.')
 p('아래의 cm 수치는 LiDAR 레이저 방향에서의 거리 차이를 평균한 값임. 오차는 최대 1m로 제한하고 표면이 없을 때에도 1m 벌점을 줌. 따라서 누락이 포함된 평가값이며 공간 전체의 복원률을 뜻하지 않음.',10)

 page('빈 공간을 보완하기 위해 진행한 작업')
 p('RGB 깊이가 없는 곳에 같은 시점의 NIR(근적외선) 사진에서 구한 깊이를 추가해 봄. 전체 평가는 40.21cm에서 39.38cm로 소폭 낮아졌으나 큰 빈 공간은 개선되지 않았음.')
 p('사진 대응 자체를 얻기 어려운 곳도 보완하기 위해 Depth Pro 2로 깊이를 예측함. 예측 깊이가 기존 RGB 형상과 어긋나 RGB 3D 점을 기준으로 보정함. 이후 여러 시점에서 맞는 깊이를 골라, 3D 격자에 깊이를 누적하는 TSDF 방식으로 표면을 생성함. 보정 전보다 전체 오차는 줄었지만 큰 빈 영역의 평가는 약 96cm로 거의 그대로였음.')
 relabel(OLD/'anchor_depth.png',AS/'anchor_named.png',['입력 RGB 사진','보정 전 예측 깊이','RGB 기준으로 보정한 깊이'])
 pic(AS/'anchor_named.png','왼쪽 입력 RGB, 가운데 Depth Pro 2 예측, 오른쪽 RGB 기준으로 보정한 깊이. 색은 거리를 나타내며 정확도 표시는 아님.',6.3)
 p('거리 예측을 얻어도 연속적인 면으로 이어지지 않는 문제가 있어, graph cut으로 표면을 다시 만드는 방법과 여기에 RGB 3D 점도 직접 추가하는 방법을 비교함. 일부 빈 영역은 개선됐지만, 다른 영역에는 실제 위치와 맞지 않는 면이 생김. 구멍이 줄어드는 것과 정확하게 복원되는 것이 다름을 확인함.')
 relabel(OLD/'graph_regions.png',AS/'surfaces_named.png',['깊이 누적 방식 TSDF','표면 생성 방식 변경','RGB 점도 추가해 표면 생성'],rows=2)
 pic(AS/'surfaces_named.png','위아래는 서로 다른 두 누락 구간임. 각 행에서 같은 위치를 비교함. 아래 구간은 면이 생겨도 실제 거리 오차가 크게 남았음.',5.7)
 c.table(['평가값 cm','기존 RGB 복원','표면 생성 변경','RGB 점 추가'],[
 ['전체 경로','40.21','49.27','43.43'],['큰 빈 영역 4곳 평균','81.40','59.22','63.17'],
 ],[2.25,1.45,1.6,1.6])
 p('큰 빈 영역 수치는 미리 정한 네 곳의 평가 표본 전체를 모아 평균한 것임. 일부 누락은 개선했지만 큰 빈 공간을 모두 정확하게 메우지는 못함. 이후에는 주변 형상을 이용한 예측과 그 검증에 집중하고자 함.',10.5)

 page('향후 연구 방향')
 h('주변의 반복 구조를 이용한 빈 공간 예측')
 p('계단, 바닥, 벽처럼 인접한 부분에서 구조가 비슷하게 반복되는 경우를 대상으로, 주변 형상에서 빈 영역의 높이와 모양을 예측하고자 함. 다만 현재 구멍의 원인이 모두 데이터 부재라고 확정된 것은 아니므로, 관측 부족과 사진 대응 또는 표면 생성 과정의 실패를 먼저 구분할 필요가 있음.')
 p('우선 관측과 LiDAR 표본이 있는 구간 일부를 의도적으로 가리고, 남은 주변 정보만으로 복원한 결과를 LiDAR와 비교하고자 함. 가린 부분의 정보가 예측 입력이나 보정에 다시 들어가지 않도록 하고, 위치와 크기가 다른 구멍에서도 평가할 예정임. 개발에 쓰지 않은 구간에서도 효과가 확인되면 실제 누락 영역으로 확장하고자 함.')
 p('단순 보간과 반복 구조 모델을 기준으로 비교하고, Bayesian regression이나 Gaussian process처럼 예측의 불확실성도 다루는 방법을 후보로 검토 중임. 구체적인 방법은 아직 정하지 않았으며, 실제 미관측 영역에서도 같은 가정이 성립하는지는 별도로 확인해야 함.')
 h('LiDAR로 학습한 RGB 복원 방법을 다른 공간에서 평가')
 p('두 번째는 학생회관의 RGB와 LiDAR를 이용해 사전학습된 깊이 모델을 추가 학습하거나 깊이 보정 모듈을 학습하는 방향임. RGB에서 계산하거나 예측한 깊이가 유효한 LiDAR 측정값에 가까워지도록 학습하고, 그 결과가 다른 공간에서도 유효한지 확인하고자 함.')
 p('지금까지 LiDAR를 평가에만 사용한 것과 달리, 이 방향에서는 학습 구간의 LiDAR를 학습의 기준값으로 사용함. 학습과 설정 선택을 마친 뒤에는 모델을 고정하고, 다른 공간에서 RGB만으로 복원한 결과를 해당 공간의 LiDAR로 평가할 예정임. 최종 평가 구간의 LiDAR는 학습이나 카메라 및 스케일 보정에 사용하지 않을 계획임.')
 p('두 방향을 먼저 별도로 시험해 효과를 확인하고자 함. 남은 기간에 어느 방향을 우선하는 것이 적절한지, 주변 구조를 활용하는 가정과 인위적 누락 실험이 타당한지, 학습 대상과 별도 평가 공간을 어떻게 선정하면 좋을지 의견을 부탁드림.')
 path=OUT/'멘토미팅_3D복원_진행내용과_향후계획_기호정리본.docx';DOC.save(path)
 (OUT/'manifest.json').write_text(json.dumps({'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'planned_pages':3,'figures':len(DOC.inline_shapes),'body_bold':False,'style':'Korean meeting notes ending in 함 and 음','new_experiments':False},ensure_ascii=False,indent=2));print(path)

if __name__=='__main__':build()
