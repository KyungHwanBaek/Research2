"""Package existing results into a lazy loaded nine stage 3D viewer."""
from pathlib import Path
import json,re,base64,gzip,hashlib,shutil
import numpy as np
import open3d as o
R=Path(__file__).resolve().parents[1]
OUT=R/'sites/student-hall-experiments-1-9/dist'
OUT.mkdir(exist_ok=True,parents=True)
(OUT/'models').mkdir(exist_ok=True)
models={}
def add(cid,model,title=None):
    m={k:v for k,v in model.items() if k in ['binary','triangles','display_triangles','evaluation']}
    m['title']=title or model['title'];m['id']=cid
    render=model.get('render') or model.get('renders',{}).get('geometry')
    if render:
        (OUT/'models'/f'{cid}.jpg').write_bytes(base64.b64decode(render.split(',',1)[1]))
        m['render']=f'models/{cid}.jpg'
    (OUT/'models'/f'{cid}.json').write_text(json.dumps(m,separators=(',',':'),ensure_ascii=False))
    models[cid]={k:v for k,v in m.items() if k!='binary'}
def extract(path):
    s=path.read_text();return json.loads(re.search(r'<script[^>]*type="application/json"[^>]*>(.*?)</script>',s,re.S)[1])
def run():
    old=extract(R/'outputs/rgb_reconstruction_20261124/RGB_3D_결과_비교.html')['models']
    for cid,n,t in [('R01','mvs_baseline','기본 OpenMVS'),('R02','mvs_contrast','대비와 OpenMVS 설정 변경'),('R04','mvs_taubin','표면 smoothing'),('R06','raft','RAFT Stereo'),('R08','da3','Depth Anything 3'),('R14','map','MapAnything 기본 후보')]:add(cid,old[n],t)
    old=extract(R/'outputs/rgb_research_20261124/추가연구_3D_결과비교.html')['models']
    for cid,n,t in [('H09','roma_denseBA_graphcut','RoMa 대응과 BA 및 graph cut'),('H07','stair_prior','계단 구조 가정'),('H08','stair_structural','사진 경계로 계단 추가 조정')]:add(cid,old[n],t)
    for cid,fn,t in [('W02','W02','이전 RGB 후보'),('C26','C26','카메라 제약을 바꾼 RGB 기준'),('D21','rgbnir_graph_s1','RGB 빈 픽셀에 NIR 깊이 추가'),('D05','dp2_l_960_w8_raw_strict','Depth Pro 2 원래 깊이와 TSDF'),('D06','dp2_l_960_w8_anchor_strict','RGB로 보정한 깊이와 TSDF'),('D33','dp2_l_960_w8_anchor_strict_graphcut','보정 깊이와 graph cut'),('D34','dp2_l_960_w8_anchor_strict_jointgraph','예측 깊이와 RGB 점 통합'),('D29','poisson_dp2_l_960_w8_anchor_loose_permissive','Poisson 넓은 채움'),('D15','dp2_h_960_w4_anchor_loose_graft','기존 RGB에 예측 표면 추가'),('D32','dp2_h_960_w4_anchor_loose_graft_free_space','추가 면의 RGB 관측 충돌 검사')]:
        add(cid,json.loads((R/'outputs/rgb_prior_completion_20261124/viewer_cache'/f'{fn}.json').read_text())['model'],t)
    add('C28',json.loads((R/'outputs/rgb_complete_research_20261124/viewer_cache/wide_sgm_s2.json').read_text())['model'],'이동 시점 stereo 빈 영역 후보')
    frozen=json.loads((R/'experiments/rgb_followup_20261124/frozen_models.json').read_text())['models'];ev=json.loads((R/'experiments/rgb_followup_20261124/evaluation/summary.json').read_text())
    for cid,name,title in [('V01','support1','추가 depth 지지 1개'),('V02','support3','추가 depth 지지 3개')]:
        f=next(x for x in frozen if x['method']==name);mesh=Path(f['mesh']);assert hashlib.sha256(mesh.read_bytes()).hexdigest()==f['sha256']
        m=o.io.read_triangle_mesh(str(mesh));full=len(m.triangles)
        if full>120000:m=m.simplify_quadric_decimation(120000)
        m.compute_vertex_normals();cam=np.load(f['camera']);p=cam['poses'][cam['names'].tolist().index('left/000026.png')];v=(np.asarray(m.vertices)-p[:3,3])@p[:3,:3];n=np.asarray(m.vertex_normals)@p[:3,:3];color=np.asarray(m.vertex_colors) if m.has_vertex_colors() else np.full_like(v,.7)
        arrays={'position':((v-[0,-4,22])/32).astype('<f4'),'normal':np.rint(np.clip(n,-1,1)*127).astype('int8'),'color':np.rint(np.clip(color,0,1)*255).astype('uint8'),'index':np.asarray(m.triangles).astype('<u4')}
        binary={k:base64.b64encode(gzip.compress(x.tobytes(),mtime=0)).decode() for k,x in arrays.items()}
        add(cid,{'title':title,'triangles':full,'display_triangles':len(m.triangles),'evaluation':next(x for x in ev if x['method']==name),'binary':binary})
    stages=[
      dict(n=1,title='기존 방법 비교',problem='기본 OpenMVS의 거친 표면과 누락을 다른 설정이나 depth 모델로 개선할 수 있는가?',change='동일 구간에서 대비 조정, smoothing, RAFT Stereo, Depth Anything 3, MapAnything을 비교했다.',finding='계단 모양이 더 뚜렷해져도 거리 정확도와 누락이 함께 개선되지는 않았다.',left='R01',right='R08',choices=['R01','R02','R04','R06','R08','R14']),
      dict(n=2,title='사진 대응과 카메라 보정',problem='사진 대응과 카메라의 작은 오차가 3D 표면에 누적됐다.',change='RoMa v2 대응을 추가하고 BA로 카메라와 점을 함께 보정한 뒤 graph cut으로 표면을 만들었다.',finding='학생회관 오차는 줄었으나 일부 표면이 제거되어 누락이 늘었다. 여러 요소를 함께 바꾼 결과다.',left='R01',right='H09',choices=['R01','H09']),
      dict(n=3,title='점 유지 조건 완화',problem='추가 검사가 좋은 점까지 과도하게 제거할 가능성이 있었다.',change='같은 카메라와 깊이에서 추가 depth 지지 수를 2개에서 1개로 낮췄다. 지지 3개 조건도 비교한다.',finding='V01은 관측된 표면의 누락을 줄였다. 원래 정보가 부족한 큰 구멍을 해결한 결과는 아니다.',left='H09',right='V01',choices=['H09','V01','V02']),
      dict(n=4,title='계단 구조 가정',problem='계단 모서리가 둥글거나 물결처럼 나타났다.',change='계단을 발판과 앞면의 반복으로 표현하고 사진 경계에 맞추는 구조 제약을 시험했다.',finding='단의 수와 폭 등에 가정이 들어간 후보다. 정돈된 모습이 실제 위치의 정확성을 보장하지 않아 최종 기준으로 채택하지 않았다.',left='R01',right='H08',choices=['R01','H07','H08','H09']),
      dict(n=5,title='카메라 제약 재검토',problem='해상도와 사진 수를 늘리는 것만으로 정확도가 좋아지지 않았다.',change='다시점 track을 구성하고 stereo 회전·이동을 고정하며 가로·세로 초점거리를 묶었다. 새 카메라로 깊이와 표면을 다시 계산했다.',finding='C26을 이후 RGB 기준으로 사용했다. 전체 형상은 개선됐지만 큰 빈 영역은 남았다.',left='W02',right='C26',choices=['W02','C26']),
      dict(n=6,title='NIR로 RGB 빈 깊이 보충',problem='RGB에서 대응을 얻기 어려운 곳에 추가 관측이 필요했다.',change='같은 장소 NIR 사진에서 깊이를 구해 RGB 깊이가 없는 픽셀에만 추가하고 표면을 다시 만들었다.',finding='전체 지표는 소폭 개선됐으나 핵심 큰 빈 영역은 개선되지 않았다. 깊이 후보 수와 정확한 최종 표면 수는 다르다.',left='C26',right='D21',choices=['C26','D21']),
      dict(n=7,title='Depth Pro 2 깊이 보정',problem='빈 영역 보완을 위해 예측한 깊이가 RGB로 계산한 구조와 어긋났다.',change='Depth Pro 2 원래 예측과 RGB 점으로 보정한 예측을 각각 TSDF로 합쳤다. 양쪽 모두 Depth Pro 2 결과다.',finding='전체 오차는 93.20에서 69.18cm로 줄었으나 큰 빈 영역 평가는 96.49에서 96.46cm로 거의 그대로였다. 목표 달성에 부족했던 실험이다.',left='D05',right='D06',choices=['D05','D06','C26']),
      dict(n=8,title='표면 생성 변경과 RGB 점 통합',problem='Depth Pro 2의 보정 깊이를 TSDF로 합친 D06에 큰 누락이 남았다.',change='D33은 graph cut과 사진 기반 표면 보정을 적용했다. D34는 RGB로 직접 계산한 점도 표면 생성 입력에 추가했다.',finding='D33은 큰 빈 영역 통합 평가가 낮고 D34는 전체 평가가 더 낮다. 일부 영역에는 잘못된 면이 남아 있다. 검증 조건도 달라 순수한 mesher 하나의 비교는 아니다.',left='D06',right='D34',choices=['D06','D33','D34','C26']),
      dict(n=9,title='넓은 채움과 새 면 제거',problem='검은 구멍을 줄여도 실제 위치가 틀린 면이 생겼다.',change='A는 Poisson에서 근거점과 떨어진 면을 더 허용한 실험이다. B는 별도 후보 D15에서 기존 RGB 관측과 충돌하는 새 면을 제거한 실험이다.',finding='두 가지 별도 실험이다. D34에서 순서대로 이어진 과정이 아니다. 면은 추가·제거됐지만 큰 구멍을 정확히 복원하는 문제는 해결하지 못했다.',left='C26',right='D29',choices=['C26','C28','D29','D15','D32'])
    ]
    data={'models':models,'stages':stages}
    (OUT/'manifest.json').write_text(json.dumps(data,ensure_ascii=False,separators=(',',':')))
    original=(R/'outputs/rgb_final_viewer/index.html').read_text();start=original.index('class Viewer{');end=original.index('const viewers=',start);viewer=original[start:end]
    viewer=viewer.replace('const model=data.models[method];','await ensureModel(method);const model=data.models[method];')
    (OUT/'viewer.js').write_text(viewer)
    print(json.dumps({'models':len(models),'stages':len(stages),'total_MB':sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file())/1e6}))
if __name__=='__main__':run()
