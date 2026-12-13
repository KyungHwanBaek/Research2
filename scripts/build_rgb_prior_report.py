"""Final illustrated report; preserve prior55page report in its entirety."""
from pathlib import Path
from docx import Document
from docx.shared import Pt,Inches
from docx.oxml.ns import qn
import json,sys,re
import build_rgb_work_report as d
import build_rgb_complete_report as helpers
from rgb_prior_catalog import CASES
from rgb_prior_common import BASE,PREVIOUS,OUTPUT,ROOT,sha,save
OLD=ROOT/'outputs/rgb_complete_research_20261124/RGB_3D복원_전체실험과_빈영역_검증보고서.docx';AS=OUTPUT/'assets'
def J(p):return json.loads(Path(p).read_text())
def p(t,**kw):return d.para(t,**kw)
def pair(a,b,caption):helpers.pair(a,b,caption)
def pic(a,w=6.4):helpers.pic(a,w)
def page(title):d.page(title)
def build(draft=False):
 OUTPUT.mkdir(exist_ok=True);AS.mkdir(exist_ok=True);ev={f.stem:J(f) for f in (BASE/'evaluation').glob('*.json')};ev['C26']=J(PREVIOUS/'evaluation/isotropic_rgb_graphcut.json');ev['W02']=J(PREVIOUS/'evaluation/supported_global.json');ids={n:cid for cid,n,_ in CASES};titles={n:title for _,n,title in CASES};ids.update(C26='C26',W02='W02');titles.update(C26='이전 RGB 최선 C26',W02='이전 전역 보완 W02');best=min(ev,key=lambda n:ev[n]['all_views']['clipped_MAE_m']);b=ev[best];newbest=min([n for _,n,_ in CASES if n in ev],key=lambda n:ev[n]['all_views']['clipped_MAE_m']) if any(n in ev for _,n,_ in CASES) else best;done=[(cid,n,t) for cid,n,t in CASES if n in ev]
 if not draft:assert (BASE/'EVALUATION_COMPLETE.json').exists()
 sel=J(OUTPUT/'selection.json');gapbest=sel['bestgap'];voidbest=sel.get('bestvoid',gapbest)
 ev['C28']=J(PREVIOUS/'evaluation/wide_sgm_s2.json');ids['C28']='C28';titles['C28']='이전 빈 영역 기준 긴 baseline SGM'
 prior_void=J(PREVIOUS/'global_void_check/results/wide_sgm_s2.json');prior_valid=[r for r in prior_void['sensor_regions'] if r['returns']];prior_void_mae=sum(r['returns']*r['clipped_MAE_m'] for r in prior_valid)/sum(r['returns'] for r in prior_valid)*100
 doc=Document(OLD);d.DOC=doc;d.OUT=OUTPUT;d.ASSETS=AS;d.PAGE_TITLES=[]
 for e in list(doc.element.body):
  if e.tag!=qn('w:sectPr'):doc.element.body.remove(e)
 helpers.footer(doc);doc.core_properties.title='3D 복원 전체 실험과 빈 영역 보완 최종 보고서';doc.core_properties.author='백경환';doc.core_properties.subject='RGB 및 NIR와 공개 사전학습 모델을 사용한 표면 복원과 분리된 LiDAR 평가'
 title=doc.add_paragraph('3D 복원 전체 실험과 빈 영역 보완',style='Title')
 for r in title.runs:d.font(r,23,True)
 d.PAGE_TITLES.append(title.text);p('최종 통합 실험 기록   2026년 11월 24일부터 25일까지',size=11)
 p('RGB 사진에서 시작한 학생회관 복원의 큰 누락 영역을 개선하기 위해, 공개 사전학습 모델의 형태 추정 능력과 같은 장소의 NIR 관측을 추가로 시험했다. 학생회관 LiDAR 점과 깊이 및 LiDAR로 계산한 위치는 복원에 넣지 않았다. 새 후보 전체를 고정한 뒤 기존과 같은 LiDAR ray로 평가했다.')
 p(f"전체 경로 지표가 가장 낮은 조건은 {ids[best]} {titles[best]}로 MAE {b['all_views']['clipped_MAE_m']*100:.2f}cm이다. 전체 경로와 큰 빈 영역 및 지적한 왼쪽 영역은 같은 순위가 아니므로 따로 평가했다.",bold=True)
 p(f"지적한 왼쪽 영역은 새 후보 {ids[gapbest]}에서 {ev[gapbest]['gap_omni']['clipped_MAE_m']*100:.2f}cm로, 전체 경로 기준 모델 C26의 {ev['C26']['gap_omni']['clipped_MAE_m']*100:.2f}cm보다 낮았다. 이 영역의 이전 최저 C28은 {ev['C28']['gap_omni']['clipped_MAE_m']*100:.2f}cm로 더 낮았다. 대신 전체 경로 오차는 C28의 {ev['C28']['all_views']['clipped_MAE_m']*100:.2f}cm에서 {ev[gapbest]['all_views']['clipped_MAE_m']*100:.2f}cm로 줄었다.",size=11)
 void_rows={r['case']:r for r in J(OUTPUT/'whole_void_summary.json')}
 p(f"큰 빈 영역 중 측정값이 있는 네 곳의 합산 MAE는 {ids[voidbest]}가 {void_rows[voidbest]['global_void_MAE_cm']:.2f}cm였다. 이전 전체 경로 기준 C26은 {void_rows['C26']['global_void_MAE_cm']:.2f}cm, 이전 빈 영역 기준 C28은 {prior_void_mae:.2f}cm였다. 다만 이 후보의 전체 경로 오차 {ev[voidbest]['all_views']['clipped_MAE_m']*100:.2f}cm는 C26보다 크다.",size=11)
 pair(AS/'C26_34.jpg',AS/f'{gapbest}_34.jpg',f'왼쪽은 이전 전체 경로 최선 C26, 오른쪽은 새 후보 중 왼쪽 빈 영역 오차가 가장 낮은 {ids[gapbest]}이다. 실제 전체 mesh를 같은 촬영 시점에서 렌더링했다.')
 d.table(['같은 평가 표본','이전 C26',f'전체 최저 {ids[best]}',f'새 후보 왼쪽 {ids[gapbest]}'],[[label,f"{ev['C26'][key]['clipped_MAE_m']*100:.2f}",f"{b[key]['clipped_MAE_m']*100:.2f}",f"{ev[gapbest][key]['clipped_MAE_m']*100:.2f}"] for label,key in [('전체 경로 MAE cm','all_views'),('학생회관 MAE cm','student_hall'),('왼쪽 빈 영역 MAE cm','gap_omni')]],[2.25,1.15,1.6,1.65])
 p('이 지표는 오차 1m clipping과 표면이 없는 ray의 1m 벌점을 포함한다. 작은 수치나 넓어진 면만으로 정확한 빈 공간 복원이 완료됐다고 판단하지 않는다. 뒤의 영역별 평가에는 개선과 악화 및 측정 표본이 없는 곳을 모두 표시했다.',size=10.5)
 p('앞부분은 새 실험과 현재 결론이며, 뒷부분에는 직전 55페이지 보고서의 본문과 그림을 모두 보존했다. 과거 절의 현재 최선과 다음 단계라는 표현은 해당 실험 시점의 기록이다.',size=10)
 page('1 이번에 확장한 연구 범위')
 p('다른 장소의 공개 모델을 학생회관의 실제 형상처럼 이어 붙일 수는 없다. 이번에는 공개 데이터에서 학습한 depth prior를 학생회관 사진에 적용하고, 그 예측이 기존 사진 관측을 설명하는지 검사하는 경로를 사용했다. NIR는 외부 장소가 아니라 같은 로봇의 같은 시점 관측으로 추가했다.')
 d.table(['입력','사용 방법','해석'],[['RGB 88장','기존 C26 camera 및 실제 RGB 대응과 색상','직접 관측 근거와 camera 좌표 기준'],['같은 장소의 NIR 88장','NIR stereo 및 이동 시점 대응과 RGB 누락 보완','밝기 반응이 다른 실제 추가 관측'],['Depth Pro 2 공개 가중치','사진 1장 또는 여러 장에서 metric depth 예측','외부 학습 데이터에서 가져온 형태 prior'],['학생회관 LiDAR','새 후보를 전부 고정한 뒤 평가','복원 입력과 보정값 fitting에 미사용']],[1.55,2.65,2.45])
 p('Depth Pro 2 논문의 학습 자료에는 Hypersim, MatrixCity, TartanAir, Virtual KITTI 2 등 공개 합성 데이터와 공개 실사 및 내부 데이터가 함께 포함된다. 따라서 공개 가중치를 사용했지만 모든 사전학습 자료가 공개됐거나 외부 센서 깊이가 전혀 쓰이지 않았다고 주장하지 않는다. 이번 실험에서 보호하는 것은 평가 대상 학생회관 LiDAR이다.',size=10.5)
 d.references([('Depth Pro 2 논문과 학습 자료 표','https://arxiv.org/html/2611.26603v1'),('공식 구현과 Mac 실행 안내','https://github.com/apple-aiml-research/ml-depth-pro-2')])
 p('새 네트워크를 학습한 실험은 아니다. 공개 가중치의 추론, RGB sparse anchor 보정, 다시점 일관성 검사, 표면 가설 생성과 RGB free space 검증을 직접 연결하고 대조 조건을 구성했다.',size=10.5)
 page('2 전체 실험 흐름과 평가 분리')
 p('RGB SfM 및 calibration 검토 → 공개 모델 또는 RGB NIR 대응으로 depth 계산 → RGB anchor와 여러 시점으로 검증 → TSDF 또는 graph cut 및 Poisson으로 표면 생성 → 새 mesh 전체 hash 고정 → LiDAR 평가 순으로 진행했다.',bold=True)
 p('C26에서 연결된 44개 촬영 시점의 좌우 RGB 88장과 알려진 stereo baseline 13.213cm를 고정했다. 전체 48개 시점 중 camera pose를 확보하지 못한 4개는 이번 공통 비교에서 제외했다. NIR도 동일한 44개 시점의 좌우 88장이다. NIR가 추가돼도 LiDAR odometry나 ICP로 camera 위치와 크기를 맞추지 않았다. 공개 모델에는 RGB camera의 focal을 입력했고, anchor 보정은 RGB SfM track만 사용했다.')
 d.table(['검사','표본과 기준'],[['전체 경로','44시점의 동일한 raw return 203,269개'],['학생회관 부분','그중 112,408개'],['사용자가 지적한 좁은 빈 영역','같은 3,717개 all direction return'],['전체 큰 빈 영역','RGB 기준으로 고정한 5곳  그중 4곳에 61,685개 return'],['오차 계산','laser ray의 첫 mesh 교차 거리  오차 1m 제한과 누락 1m 벌점']],[1.7,4.95])
 p('원래 장면의 점수를 이미 확인하며 연구한 개발 실험이다. 새 후보를 모두 미리 고정했더라도 독립 blind test가 되지는 않는다. RGB anchor에서 일부 점을 fitting에서 제외한 검사도 camera 추정과 완전히 독립된 시험은 아니다.',size=10.5)
 p('동일한 mesh에 면을 더한 결과와 전체 형상을 다시 만든 결과를 구분했다. 면의 개수와 ray hit, top projection의 빈 면적은 형상 정확도와 함께 해석했다. LiDAR 표본이 0개인 5번 영역은 정확도를 판정하지 않는다.',size=10.5)
 page('3 공개 학습 모델의 크기와 해상도 및 시점 수')
 p('2026년 11월 19일 공개된 Depth Pro 2의 공식 가중치를 새 독립 환경에서 실행했다. B와 L 및 H 모델을 비교하고 단일 사진과 여러 사진 입력, 원본 1440px 입력을 시험했다. 실제 사진을 묶어 처리했으며 영상을 새로 촬영하거나 프레임을 생성하지 않았다.')
 d.table(['모델','너비 px','함께 보는 사진','전체 입력','대조 목적'],[['B','960','8','88장','기본 multi frame prior'],['L','960','8','88장','같은 설정에서 모델 용량 확대'],['B','960','1','88장','사진 간 정보 공유의 효과'],['H','960','4','88장','큰 모델을 Mac에서 실행'],['B','1440','4','88장','원본 해상도의 세부 형상']],[.55,1,1.35,1,2.75])
 p('여러 사진 조건은 절반이 겹치는 window로 전체 88장을 처리하고, 같은 사진의 여러 예측은 중앙값으로 합쳤다. 고정한 RGB camera 모델의 focal을 입력해 별도 focal 추정기는 사용하지 않았다. 이 focal도 RGB로 추정한 값이므로 정확한 calibration의 정답으로 취급하지 않는다. 모델 실행과 해상도 변경을 공식 benchmark 성능의 그대로 재현이라고 해석하지 않는다.',size=10.5)
 pair(AS/'dp2_b_960_w8_raw_strict_34.jpg',AS/'dp2_l_960_w8_raw_strict_34.jpg','B와 L의 raw metric 예측으로 만든 실제 표면이다. 원본 photo texture를 제외해 형상 차이를 비교했다.')
 page('4 RGB anchor 보정과 표면 융합의 대조 조건')
 p('공개 모델이 예측한 크기를 그대로 쓰는 raw 조건과 RGB SfM point의 깊이에 inverse depth를 맞춘 anchor 조건을 비교했다. Point ID 기준 80%로 robust fitting하고 나머지 20%는 내부 진단으로 남겼다. Target LiDAR의 깊이와 위치를 fitting하지 않았다.')
 d.table(['조건','다른 view 지지','깊이 차이 허용','TSDF voxel truncation'],[['엄격','2개 이상과 다른 촬영 시점','10cm와 깊이의 3%','6cm 18cm'],['완화','1개 이상과 다른 촬영 시점','20cm와 깊이의 8%','6cm 24cm']],[.8,2,2,1.85])
 p('대조 조건은 raw 엄격, anchor 엄격, anchor 완화이다. 일관성 문턱을 낮추면 빈 면이 늘 수 있지만 잘못된 깊이도 통과한다. 원본 예측과 보정 계수 및 사진별 남은 depth 수를 모두 남겼다.',size=10.5)
 pair(AS/'dp2_b_960_w8_anchor_strict_34.jpg',AS/'dp2_b_960_w8_anchor_loose_34.jpg','같은 B 모델에서 anchor 보정 후 엄격한 융합과 완화한 융합을 비교했다.')
 pair(AS/'dp2_b_960_w1_anchor_strict_34.jpg',AS/'dp2_b_1440_w4_anchor_strict_34.jpg','단일 사진 조건과 원본 해상도 조건이다. 여러 설정이 다른 행을 한 변수의 효과로 단정하지 않는다.')
 page('5 같은 장소의 NIR를 실제 추가 관측으로 사용')
 pic(AS/'nir_input_comparison.jpg',6.4)
 p('RGB와 NIR의 동일 시점 사진이다. NIR는 색을 위한 입력이 아니라 사진 사이의 대응과 깊이를 얻는 추가 관측으로 사용했다. 데이터셋의 pixel aligned 구조를 이용하고 동일한 factory pixel 보정 및 고정 RGB camera를 사용했다.',size=10.5)
 p('NIR 88장에 대해 같은 시점 좌우와 이동 시점 간 RoMa v2 대응을 계산했다. Reverse cycle, triangulation angle, RGB camera에서의 reprojection과 여러 ray 일관성을 검사해 깊이를 만들었다. 원본 NIR와 CLAHE 대비 보정 NIR를 각각 전체 처리했다.')
 p('학생회관 자료가 공개 RGB NIR stereo checkpoint의 학습에 포함됐을 가능성을 배제하지 못하므로 그 checkpoint는 사용하지 않았다. 외부 공개 RoMa v2 가중치를 고정해 NIR 관측에 적용했다. 이 선택도 학습 당시의 모든 자료 중복을 완전히 증명한다는 뜻은 아니다.',size=10.5)
 d.references([('데이터셋 원 논문','https://openaccess.thecvf.com/content/CVPR2025/papers/Kim_Pixel-aligned_RGB-NIR_Stereo_Imaging_and_Dataset_for_Robot_Vision_CVPR_2025_paper.pdf')])
 page('6 NIR 깊이와 RGB NIR 결합 표면')
 p('NIR depth로 초기화하는 조건과 기존에 신뢰할 RGB depth를 유지하고 RGB가 비어 있는 pixel에 NIR depth를 넣는 조건을 비교했다. 그 뒤 추가 depth view 지지를 1개 또는 2개 요구해 graph cut과 RGB 사진 기반 정점 보정을 수행했다. 앞의 조건도 camera 위치와 최종 정점 보정에는 RGB를 사용하므로 완전한 NIR only 시스템은 아니다.')
 pair(AS/'nir_graph_s1_34.jpg',AS/'rgbnir_graph_s1_34.jpg','NIR 깊이로 초기화한 형상과 RGB 누락 pixel을 NIR로 보완한 형상이다. 색과 최종 사진 기반 정점 보정에는 RGB를 사용했다.')
 pair(AS/'nir_clahe_graph_s1_34.jpg',AS/'rgbnir_clahe_graph_s1_34.jpg','같은 비교를 대비 보정 NIR에서 반복했다. 어두운 원본의 밝기 반응이 대응에 주는 영향을 확인했다.')
 p('새 NIR 점이 기존 RGB 점과 일치한다고 해서 실측 정확도가 입증되는 것은 아니다. 반대로 NIR가 밝게 보여도 반복 무늬나 식재에서는 잘못 대응할 수 있다. 이 조건들도 같은 frozen batch에 포함해 평가했다.',size=10.5)
 page('7 빈 영역에 남은 사진 대응과 learned prior의 근거')
 p('빈 영역이 사진 자료 부족 때문인지 확인하기 위해, 기존 RGB 점과 새 NIR 점 및 learned prior 점이 같은 다섯 footprint 안에 얼마나 있는지 별도로 계산했다. 이 검사는 LiDAR를 열지 않고 RGB에서 고정한 mask와 camera만 사용한다.')
 if (BASE/'hole_evidence.json').exists():
  evidence=J(BASE/'hole_evidence.json');lookup={(r['source'],r['region']):r for r in evidence['rows']};sources=['C26_RGB_matches','NIR_raw_matches','NIR_CLAHE_matches','DepthPro2_L_prior'];rows=[]
  for region in range(1,6):
   row=[region]
   for source in sources:
    r=lookup.get((source,region));row.append(f"{r['points']:,} / {r['horizontal_evidence_percent']:.1f}%" if r else '자료 없음')
   rows.append(row)
  d.table(['영역','RGB 대응','NIR 원본 대응','NIR 보정 대응','Learned prior'],rows,[.5,1.5,1.55,1.55,1.55])
 p('각 칸은 point 수와 수평 10cm 격자의 점유 비율이다. 높이 −6~20m 안의 모든 점을 세므로 위쪽 벽과 식재도 포함될 수 있다. 이 비율은 바닥의 실제 복원률이나 정확도, 독립적인 관측 횟수가 아니다.',size=10.5)
 p('RGB 및 NIR 대응점은 여러 사진으로 계산한 기하 근거이고, learned prior 점은 외부 학습에서 유추한 깊이이다. 후자가 많아지는 것은 새로운 실측이 추가됐다는 뜻이 아니다. 대응점이 부족한 영역에서는 추정의 비중이 커진다는 점을 확인하기 위한 표이다.')
 pair(AS/'C26_34.jpg',AS/'dp2_l_960_w8_anchor_loose_34.jpg','기존 RGB 표면과 learned prior가 만든 표면이다. 이 사진 시점 하나만으로 보이지 않는 내부 면까지 정확하다고 판단하지 않는다.')
 page('7 Learned prior로 기존 표면을 보완한 가설')
 p('기존 C26 표면을 유지하면서 Depth Pro 2의 새로운 면을 제한적으로 더하는 경로도 시험했다. 삼각형의 최대 변 80cm, 정점과 중점 및 중심의 7표본이 learned depth 융합점 20cm 이내, 기존 표면에서 중심이 12cm 이상 떨어지는 조건을 사용했다.')
 pair(AS/'dp2_l_960_w8_anchor_loose_34.jpg',AS/'dp2_l_960_w8_anchor_loose_graft_34.jpg','L 모델의 자체 TSDF 표면과 기존 C26에 근거를 제한해 면을 추가한 결과이다.')
 p('별도로 RGB 점만 사용한 Poisson 대조군과 RGB 점에 learned prior의 점 및 normal을 더한 Poisson 조건을 만들었다. Octree depth 9와 하위 density 1% 제거를 적용하고, 표면 표본이 입력점에서 30cm 또는 1m 안에 있는 조건을 비교했다. 넓은 추정은 관측된 면과 구분되는 가설이다.',size=10.5)
 pair(AS/'poisson_rgb_supported_34.jpg',AS/'poisson_dp2_l_960_w8_anchor_loose_permissive_34.jpg','RGB 점 Poisson 대조군과 learned prior를 포함해 넓게 추정한 표면이다. 면이 매끄럽게 이어진다는 이유로 정확한 복원으로 취급하지 않았다.')
 page('8 같은 깊이에서 표면 생성 방식을 바꾼 대조군')
 p('Learned depth를 TSDF로 합치면 서로 어긋난 얇은 표면과 작은 구멍이 남을 수 있다. 같은 L 모델의 엄격 또는 완화 depth에서 다시점 지지를 확인한 점과 visibility를 만들어 graph cut 및 RGB 정점 보정으로 표면을 다시 만들었다.')
 pair(AS/'dp2_l_960_w8_anchor_strict_graphcut_34.jpg',AS/'dp2_l_960_w8_anchor_loose_graphcut_34.jpg','엄격한 depth와 완화한 depth에서 각각 graph cut으로 만든 표면이다.')
 p('또한 기존 C26의 RGB 대응점과 새 learned depth 점을 함께 넣은 joint 조건을 비교했다. 두 점군의 camera와 metre scale은 동일하다. 점의 위치를 LiDAR에 맞추거나 다른 장소의 실측 형상을 붙이지 않았다.',size=10.5)
 pair(AS/'dp2_l_960_w8_anchor_strict_jointgraph_34.jpg',AS/'dp2_l_960_w8_anchor_loose_jointgraph_34.jpg','기존 RGB 점을 함께 사용한 두 joint 표면이다. 추가 point consistency도 적용하므로 TSDF와의 차이를 mesher 하나의 순수 효과로만 해석하지 않는다.')
 page('8 사진이 알려 주는 빈 공간과 충돌하는 면을 제거')
 p('공개 모델의 예측은 서로 일관되게 틀릴 수도 있다. 따라서 learned depth만으로 면을 채택하지 않고, 실제 RGB correspondence가 알려 주는 free space와 충돌하는지 추가 검증하는 코드를 작성했다.')
 p('어떤 RGB pixel의 대응에서 표면이 10m에 있다고 추정됐다면, camera와 그 표면 사이의 구간에는 앞을 막는 새 면이 없어야 한다. 기존 C26의 모든 면은 보존하고 새 면의 정점 또는 중심이 RGB multi ray depth보다 20cm와 깊이의 2% 이상 앞에 있는 현상이 서로 다른 두 촬영 시점에서 확인되면 제거했다.')
 pair(AS/'dp2_l_960_w8_anchor_loose_graft_34.jpg',AS/'dp2_l_960_w8_anchor_loose_graft_free_space_34.jpg','검사 전과 RGB free space 검사를 적용한 learned patch이다. LiDAR ray는 이 선별 과정에 사용하지 않았다.')
 filter_rows=[]
 for size in ['b','l','h']:
  fn=BASE/'models'/f'dp2_{size}_960_w{8 if size in ["b","l"] else 4}_anchor_loose_graft_free_space'/'reconstruction.json'
  if fn.exists():
   rr=J(fn);filter_rows.append([size.upper(),f"{rr['prior_patch_before']:,}",f"{rr['removed_for_RGB_free_space']:,}",f"{rr['prior_patch_after']:,}"])
 d.table(['모델','검사 전 추가 면','충돌로 제거한 면','검사 후 추가 면'],filter_rows,[.7,1.95,2,2])
 p('이 검사는 RGB가 관측한 빈 구간과 충돌하는 면을 줄이는 규칙이다. RGB 깊이 자체가 틀렸거나 구멍 내부에 관측이 없으면 판단이 어려울 수 있다. 검사할 RGB depth가 전혀 없는 새 면의 수는 metadata에 따로 기록했다.',size=10.5)
 page('9 새 실험 조건과 전체 경로 정량 결과')
 rows=[]
 for cid,n,t in [('C26','C26','이전 전체 경로 최선'),('C28','C28','이전 빈 영역 기준 긴 baseline SGM')]+CASES:
  if n not in ev:continue
  r=ev[n];rows.append([cid,t,f"{r['all_views']['clipped_MAE_m']*100:.2f}",f"{r['student_hall']['clipped_MAE_m']*100:.2f}"])
 for block in range(2):
  if block:page('10 새 실험 조건과 전체 경로 정량 결과 계속')
  rr=rows[:17] if block==0 else rows[17:];d.table(['ID','방법과 조건','전체 MAE cm','학생회관 MAE cm'],rr,[.5,3.65,1.2,1.3])
 p('MAE는 모든 평가 ray를 분모로 하며 누락 벌점을 포함한다. 다른 장소의 학습 데이터가 가진 실제 구조를 이 장소의 측정값으로 합친 결과는 없다. 사용한 자료는 학생회관 RGB NIR와 공개 모델의 고정된 가중치이다.',size=10.5)
 page('11 사용자가 지적한 큰 빈 영역의 결과')
 rows=[]
 for cid,n,t in [('C26','C26','이전 전체 경로 최선'),('C28','C28','이전 빈 영역 기준 긴 baseline SGM')]+CASES:
  if n not in ev:continue
  r=ev[n]['gap_omni'];rows.append([cid,f"{r['clipped_MAE_m']*100:.2f}",f"{r['hit_coverage_percent']:.1f}",f"{r['within_20cm_percent']:.1f}"])
 d.table(['조건','영역 MAE cm','Ray hit %','20cm 이내 %'],rows[:18],[.7,1.9,1.95,2.1])
 page('11 큰 빈 영역의 NIR 및 표면 보완 결과')
 p('앞쪽 표와 같은 3,717개 raw return의 후반 조건이다. Ray hit는 실제 전체 공간의 복원률이 아니며, 잘못된 앞쪽 면에도 ray가 닿을 수 있다.')
 d.table(['조건','영역 MAE cm','Ray hit %','20cm 이내 %'],rows[18:],[.7,1.9,1.95,2.1])
 p('이 3,717개 ray도 영역 전체의 ground truth가 아니다. 면이 생겨 hit가 늘어도 잘못된 위치의 면이면 오차가 커질 수 있다. 정확하게 채웠다는 주장은 거리 오차와 누락을 함께 만족해야 한다.',size=10.2)
 page('12 빈 영역의 실제 모델 비교')
 pic(AS/'prior_gap_comparison.jpg',6.4);p('모든 그림은 같은 RGB camera 기준으로 정렬한 원본 mesh의 동일 observer 시점이다. 위에서 검게 보이는 부분은 이 시점에서 교차하는 면이 없는 곳이다. 그 자리에 새 면이 생겨도 실제 위치가 맞는지는 아래 평가와 함께 확인한다.',size=10.5)
 pic(AS/'prior_gap_tradeoff.png',6.4)
 page('13 전체 모델의 큰 빈 영역 다섯 곳')
 pic(AS/'prior_whole_voids.jpg',5.9);p(f"위에서부터 이전 C26, 전체 경로 최저 {ids[best]}, 큰 빈 영역 합산 최저 {ids[voidbest]}, 새 후보 중 좁은 빈 영역 최저 {ids[gapbest]}이다. 노란 번호와 평가 영역은 기존 RGB 모델에서 고정한 동일한 다섯 곳이다.",size=10.2)
 vv={n:J(BASE/'global_void_check/results'/f'{n}.json') for n in ev if (BASE/'global_void_check/results'/f'{n}.json').exists()};old=J(PREVIOUS/'global_void_check/results/isotropic_rgb_graphcut.json');current=vv.get(best,old);a={r['region']:r for r in old['sensor_regions']};bb={r['region']:r for r in current['sensor_regions']}
 cc={r['region']:r for r in vv[voidbest]['sensor_regions']};dd={r['region']:r for r in vv[gapbest]['sensor_regions']}
 pp={r['region']:r for r in prior_void['sensor_regions']}
 d.table(['영역','측정 ray','C26 cm','C28 cm',f'{ids[voidbest]} cm',f'{ids[gapbest]} cm'],[[i,a[i]['returns']]+[f"{record[i]['clipped_MAE_m']*100:.1f}" if record[i]['returns'] else '판정 불가' for record in [a,pp,cc,dd]] for i in a],[.5,1.15,1.25,1.25,1.25,1.25])
 p('4곳의 측정 ray 합계는 61,685개이다. 5번은 표본 0개라 정확도를 판정하지 않았다. Top projection에서 빈 면적이 줄어드는 것과 실제 공간이 정확해지는 것은 다른 검사이다. 이 보조 평가는 RGB에서 보이지 않는 방향의 return도 포함한다.',size=10.2)
 page('14 정확도와 채움 정도를 함께 해석')
 pic(AS/'prior_whole_tradeoff.png',6.4)
 p('가로축은 원래 큰 빈 영역 중 여전히 면이 없는 투영 넓이이고 세로축은 같은 61,685개 LiDAR ray의 오차이다. 왼쪽 아래로 갈수록 두 지표가 함께 유리하다. 투영 넓이는 실제 복원률이나 정확한 바닥 면적의 측정이 아니다.',size=10.5)
 if (OUTPUT/'batch_summary.json').exists():
  summary=J(OUTPUT/'batch_summary.json');p(summary['interpretation'],size=11,bold=True)
 p('이번 결과만으로 모든 빈 영역이 정확히 복원됐다고 일반화할 수 없다. RGB 및 NIR의 부족한 시차와 가림, camera 오차, 외부 학습 데이터와 실제 장면의 차이가 함께 영향을 준다. 추정으로 완성한 표면은 관측으로 검증된 표면과 구분해 제공해야 한다.',size=10.5)
 for start in range(0,len(done),4):
  group=done[start:start+4]
  page(f'15 새 실험 모델별 사진 {start//4+1}')
  p('모두 동일한 RGB 촬영 시점 34에서 원본 mesh를 렌더링했다. Texture의 선명도와 형상 품질이 섞이지 않도록 회색으로 표시했다. 각 ID는 앞의 정량 비교 표와 같다.',size=10.5)
  for offset in range(0,len(group),2):
   items=group[offset:offset+2]
   for cid,n,t in items:
    r=ev[n];p(f"{cid}  {t}  전체 {r['all_views']['clipped_MAE_m']*100:.2f}cm  빈 영역 {r['gap_omni']['clipped_MAE_m']*100:.2f}cm",size=10)
   if len(items)==2:
    pair(AS/f'{items[0][1]}_34.jpg',AS/f'{items[1][1]}_34.jpg',f'{items[0][0]} 왼쪽  {items[1][0]} 오른쪽')
   else:pic(AS/f'{items[0][1]}_34.jpg',3.15)
 page('15 실패 기록과 재현 자료')
 failures=[]
 for fn in ['gpu_results.json','cpu_results.json','contrast_results.json']:
  f=BASE/fn
  if not f.exists():continue
  data=J(f);rr=data.get('failed',[]) if isinstance(data,dict) else [r for r in data if r.get('exit',0)]
  failures.extend([[r.get('case',r.get('label',r.get('stage',''))),str(r.get('exit',''))] for r in rr])
 p('실행 중에는 새 독립 환경의 이미지 로더 의존성 누락을 수정했다. 이는 복원 알고리즘의 성능 실패와 구분했다. 아래에는 완료되지 않은 계산과 사용하지 않은 방법을 함께 남겼다.')
 if failures:d.table(['실행 조건','종료 상태'],failures,[4.5,2.15])
 else:p('최종 실행 대기열에 기록된 실패 조건은 없다. 이것은 모든 모델의 정확도가 개선됐다는 뜻이 아니며, 악화된 모델도 위의 정량 표에 그대로 포함했다.')
 p('Fast FoundationStereo도 검토했지만 공식 실행 경로는 CUDA와 Triton 의존성이 있어 이번 Mac 실험에 실행 결과로 포함하지 않았다. 실제로 실행한 방법과 문헌 검토만 한 방법을 구분했다.',size=10.5)
 d.table(['코드','역할'],[['rgb_prior_depthpro.py','공식 Depth Pro 2와 RGB focal 입력'],['rgb_prior_nir.py','NIR 준비와 대응 및 triangulation'],['rgb_prior_fuse.py','RGB sparse anchor와 다시점 TSDF 및 graft'],['rgb_prior_nir_geometry.py','NIR 깊이 및 RGB NIR graph cut'],['rgb_prior_poisson.py 및 rgb_prior_depth_graph.py','RGB와 learned prior의 표면 가설과 graph cut'],['rgb_prior_free_space.py','RGB correspondence free space 선별'],['rgb_prior_evaluate.py','전체 후보 hash 고정 후 동일 LiDAR 평가']],[3.1,3.55])
 p('모델과 raw depth, 보정 계수, 실행 명령 및 로그와 frozen batch는 experiments/rgb_prior_completion_20261124에 보존했다. 전달용 GLB와 사진은 outputs/rgb_prior_completion_20261124에 있다. 이전 55페이지 보고서와 기존 모델은 덮어쓰지 않았다.',size=10.5)
 p('같은 outputs 폴더의 3D_복원결과_최종비교.html을 열면 모델을 선택해 회전하고 빈 영역을 확대할 수 있다. 뷰어는 표시 속도를 위해 mesh를 축소하며, GLB 다운로드에는 축소하지 않은 전체 지표 최저 모델을 넣었다.',size=10.5)
 d.heading('이전 실험 전체 기록',2)
 p('다음부터 직전 55페이지 보고서의 모든 본문과 표 및 그림을 원문 그대로 보존했다. RGB-only 기본 비교와 가설 및 변수 실험, 별도 구간, 왼쪽 빈 영역과 전체 경로 검사, C01부터 C29까지의 추가 실험이 포함된다. 이 부록의 현재와 다음이라는 표현은 이번 공개 prior 및 NIR 확장 이전 시점을 가리킨다. 부록 본문의 쪽수 안내는 원문 기준이므로 통합본에서는 28쪽을 더해 읽으면 된다.')
 number=0
 for par in doc.paragraphs:
  if par.style.name=='Heading 1' and re.match(r'^\d+ ',par.text):
   number+=1;par.text=re.sub(r'^\d+',str(number),par.text)
   for run in par.runs:d.font(run,17,True)
 imported=helpers.import_body(doc,OLD,label='previous_full55page_report')
 for i,el in enumerate(doc.element.body.iter(qn('wp:docPr')),1):el.set('id',str(i))
 path=OUTPUT/('최종보고서_검토용.docx' if draft else '3D복원_전체실험_최종통합보고서.docx');doc.save(path);save(OUTPUT/'report_manifest.json',{'path':str(path),'sha256':sha(path),'previous_report_preserved':imported,'new_conditions_planned':len(CASES),'new_conditions_evaluated':len(done),'all_inline_images':len(doc.inline_shapes),'tables':len(doc.tables),'best_overall':best,'draft':draft});print('REPORT_READY',path,flush=True)
if __name__=='__main__':build('--draft' in sys.argv)
