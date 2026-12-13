"""Summarize actual completed experiments and render geometry evidence. No Word."""
import json,gc,numpy as np,cv2,open3d as o
from PIL import Image,ImageDraw,ImageFont
from rgb_expansion_common import ROOT,OUT,PREV,C,NAMES,CAL,IMAGES,OLD_CAM,save,sha
from rgb_improve_eval_20261204 import metrics
from rgb_quality_evaluate import STAIR_BOXES
def run():
 results={};locations={};frozen=[]
 for file in sorted((OUT/'evaluation').glob('*/results.json')):
  rows=json.loads(file.read_text());results.update(rows)
  for name in rows:locations[name]=file.parent
  frozen.extend(json.loads((file.parent/'frozen.json').read_text())['records'])
 assert len(results)>=14,len(results)
 old=json.loads((PREV/'research_record.json').read_text());oldname='rgb_measured_plus_map_weighted_t80';oldpath=PREV/'models'/oldname/'surface.ply';oldscore=36.756089;oldbatch=PREV/'evaluation/range_weighted'
 oldres=json.loads((oldbatch/'results.json').read_text())[oldname];oldscore=oldres['all']['clipped_MAE_cm'];previous_freeze=json.loads((oldbatch/'frozen.json').read_text());previous_hash=next(r['mesh_sha256'] for r in previous_freeze['records'] if r['method']==oldname);assert sha(oldpath)==previous_hash,'Previous best changed';ref=np.load(PREV/'evaluation/reference.npz');frame=ref['frame'];q=ref['raw']@ref['L2C'][:3,:3].T+ref['L2C'][:3,3];K=CAL['mtx_left'];uv=q[:,:2]/q[:,2:]*[K[0,0],K[1,1]]+K[:2,2];stair=np.zeros(len(frame),bool)
 for fr,(x0,y0,x1,y1) in STAIR_BOXES.items():stair|=(frame==fr)&(uv[:,0]>=x0*1440)&(uv[:,0]<x1*1440)&(uv[:,1]>=y0*1080)&(uv[:,1]<y1*1080)
 assert stair.sum()==1932,int(stair.sum())
 for name,value in results.items():
  err=np.load(locations[name]/(name+'_errors.npz'))['error'];value['fixed_RGB_stair_ROI']=metrics(err[stair])
 best=min(results,key=lambda x:results[x]['all']['clipped_MAE_cm']);improved=results[best]['all']['clipped_MAE_cm']<oldscore
 selected=OUT/'models'/best/'surface.ply' if improved else oldpath;cam=json.loads((OUT/'models'/best/'reconstruction.json').read_text())['camera'] if improved else str(OLD_CAM);selected_error=locations[best]/(best+'_errors.npz') if improved else oldbatch/(oldname+'_errors.npz')
 record={'date_KST':'2026-12-04','RGB_only':True,'LiDAR_evaluation_only':True,'PatchMatch_used':False,'Word_created':False,'evaluation_returns':len(frame),'metric':'Absolute sensor-ray range difference capped at1m; missing surface costs1m. Not uncapped physical MAE or percentage reconstructed.','previous_best':oldres,'new_results':results,'best_new_candidate':best,'new_candidate_improves_previous':improved,'selected_mesh':str(selected),'selected_camera':str(cam),'selected_mesh_sha256':sha(selected),'baseline_before_previous_work_cm':40.8195,'previous_best_cm':oldscore,'new_best_cm':results[best]['all']['clipped_MAE_cm'],'limits':['Same development scene and repeated sensor evaluation, not a blind or independent scene test.','Surface coverage along sampled rays is not proof of correct completion of large holes.','Stereo right views projected from left predictions in mixed source variants are not independent depth observations.','Camera variants evaluated using their own RGB poses with the same raw returns; no sensor alignment fitting.'],'design':json.loads((OUT/'design.json').read_text()),'frozen_records':frozen,'code_files':[str(p) for p in sorted((ROOT/'scripts').glob('rgb_expansion*.py'))]}
 record['camera_RGB_screening']={p.parent.name:json.loads(p.read_text()) for p in (OUT/'cameras').glob('*_validated/report.json')}
 save(OUT/'research_record.json',record)
 labels={'depth_consensus1_weighted_t80':'여러 시점의 깊이 보정','photo_consensus1_weighted_t80':'사진 밝기 일치까지 확인','camera_long_fixed_weighted_t80':'카메라 위치 재최적화','camera_long_prior_weighted_t80':'기존 RGB 위치를 제약으로 사용','foundation_raw_weighted_t80':'FoundationStereo 그대로','foundation_guided_weighted_t80':'FoundationStereo + RGB 기준점','foundation_map_near12_weighted_t80':'기존 모델에 새 stereo 깊이 결합','foundation960_map_near12_weighted_t80':'대표 8시점 stereo 해상도 향상','direct_RGB_photofit_r5':'완성 표면을 사진에 직접 맞춤'}
 labels.update({'depth_consensus2_weighted_t80':'여러 시점의 깊이 보정 2회','photo_consensus2_weighted_t80':'사진 밝기 일치 확인과 깊이 보정 2회','foundation_map_near20_weighted_t80':'20m 이내 새 stereo 깊이 결합','foundation960_map_near20_weighted_t80':'대표8시점 해상도 향상 후20m 이내 결합','direct_RGB_photofit_r20':'사진으로 표면을 직접 조정하되 더 강하게 형상을 유지'})
 lines=['method,clipped_MAE_cm,within20_percent,stair_clipped_MAE_cm']
 for name,v in results.items():lines.append(f'{name},{v["all"]["clipped_MAE_cm"]:.5f},{v["all"]["within20_percent"]:.5f},{v["fixed_RGB_stair_ROI"]["clipped_MAE_cm"]:.5f}')
 (OUT/'comparison.csv').write_text('\n'.join(lines)+'\n')
 notes=[f'RGB 3D 복원 추가 실험 결과 (2026-12-04)',f'표면까지 생성하고 평가한 추가 후보: {len(results)}개.',f'이전 최선: {oldscore:.2f}cm. 이번 후보 중 최선: {results[best]["all"]["clipped_MAE_cm"]:.2f}cm.',('이번 결과로 최종 선택을 갱신함.' if improved else '이번 추가 후보들은 이전 최선을 넘지 못해 기존 최선 모델을 유지함.'),'','1. 여러 사진의 깊이를 서로 보정함. 직접 계산된 RGB 점은 고정하고, 나머지 예측 깊이만 여러 시점의 일치 정도에 따라 조정함. 밝기 패턴을 확인하는 경우도 비교함.','2. 오래 추적되고 시차가 충분한 RGB 점으로 카메라 위치를 다시 최적화함. 실제 stereo 간격을 유지함. 사진상 대응 오차는 작아졌지만 실제 거리 평가는 나빠져 채택하지 않음.','3. FoundationStereo를 Mac에서 실행함. 전체44쌍의 RGB 사진을 사용함. 원래 예측, RGB 측정점 기반 보정, 기존 MapAnything 표면의 빈 부분에 결합하는 방식을 비교함.','4. 대표8개 시점을960px로 다시 추론함. 다른36쌍은640px 결과를 유지함. 선택 기준은 촬영 구간의 분포이며 LiDAR의 좋은 결과만 보고 고른 시점이 아님.','5. 완성된 표면을88장 RGB 사진의 밝기 패턴에 다시 맞춰 정점 위치를 조정함. 기존 모델의 복사본으로 실행함. 이 단계는 RefineMesh이며 PatchMatch 깊이 계산은 실행하지 않음.','','같은155,754개 LiDAR 측정점으로 평가함. 표면까지의 거리 차이를1m에서 제한하고 표면이 없으면1m 벌점을 주는 지표임. 실제 거리 오차를 제한 없이 평균한 값이나 전체 공간의 복원률이 아님. 같은 장소에서 반복 비교한 개발 결과이며 독립된 새 장소의 평가가 아님.','큰 빈 공간과 계단 단별 형상을 모두 해결한 것으로 해석하지 않음. LiDAR는 평가에만 사용함.','','대표 수치 (작을수록 좋음):']
 for name,v in results.items():notes.append(f'{labels.get(name,name)}: {v["all"]["clipped_MAE_cm"]:.2f}cm;20cm 이내 {v["all"]["within20_percent"]:.2f}%; 고정 계단 영역 {v["fixed_RGB_stair_ROI"]["clipped_MAE_cm"]:.2f}cm.')
 notes+=['',f'선택한 모델: {selected}','비교 그림: evidence/comparison_26.jpg, evidence/comparison_34.jpg','실험 코드: scripts/rgb_expansion_*.py. 전체 수치와 모델 해시는 research_record.json에 보존함. Word는 생성하지 않음.'];(OUT/'experiment_notes.txt').write_text('\n'.join(notes)+'\n')
 evidence=OUT/'evidence';evidence.mkdir(exist_ok=True);font=ImageFont.truetype('/System/Library/Fonts/Supplemental/AppleGothic.ttf',22);small=ImageFont.truetype('/System/Library/Fonts/Supplemental/AppleGothic.ttf',17)
 for fr in [26,34]:
  j=NAMES.index(f'left/{fr:06d}.png');cases=[('이전 최선',oldpath,OLD_CAM,oldbatch/(oldname+'_errors.npz')),('이번 추가 실험 중 최선',OUT/'models'/best/'surface.ply',OUT/'models'/best/'reconstruction.json',locations[best]/(best+'_errors.npz'))];panels=[]
  for title,path,cp,ep in cases:
   cp=ROOT.__class__(cp)
   if cp.suffix=='.json':cp=ROOT.__class__(json.loads(cp.read_text())['camera'])
   P=np.load(cp)['poses'][j];k=K.copy();k[:2]*=.5;rays=o.t.geometry.RaycastingScene.create_rays_pinhole(o.core.Tensor(k),o.core.Tensor(np.linalg.inv(P)),720,540);mesh=o.io.read_triangle_mesh(str(path));scene=o.t.geometry.RaycastingScene(nthreads=3);scene.add_triangles(o.t.geometry.TriangleMesh.from_legacy(mesh));hit=scene.cast_rays(rays,nthreads=3);valid=np.isfinite(hit['t_hit'].numpy());norm=hit['primitive_normals'].numpy();light=.3+.7*np.abs(norm@np.array([.3,-.5,-.8])/np.linalg.norm([.3,-.5,-.8]));im=np.full((540,720,3),[17,26,22],'uint8');im[valid]=np.clip(light[valid,None]*205,0,255).astype('uint8');overlay=cv2.resize(cv2.cvtColor(cv2.imread(str(IMAGES/NAMES[j])),cv2.COLOR_BGR2RGB),(720,540));error=np.load(ep)['error'];take=frame==fr
   for (x,y),e in zip(np.rint(uv[take]*.5).astype(int),error[take]):
    color=(180,180,180) if not np.isfinite(e) else ((int(e/.2*255),210,40) if e<=.2 else (255,int(max(0,1-(e-.2)/.8)*210),40));cv2.circle(overlay,(int(x),int(y)),2,color,-1,cv2.LINE_AA)
   panel=Image.new('RGB',(720,1160),'white');draw=ImageDraw.Draw(panel);draw.text((12,8),title,font=font,fill='black');panel.paste(Image.fromarray(im),(0,40));panel.paste(Image.fromarray(overlay),(0,600));panels.append(panel);del mesh,scene;gc.collect()
  canvas=Image.new('RGB',(1440,1200),'white');canvas.paste(panels[0],(0,0));canvas.paste(panels[1],(720,0));ImageDraw.Draw(canvas).text((12,1165),'같은 촬영 시점의 실제 메시. 아래 점: 초록 20cm 이내, 노랑·빨강 큰 오차, 회색 면 미검출.',font=small,fill='black');canvas.save(evidence/f'comparison_{fr}.jpg',quality=93)
 print('FINALIZED',best,results[best]['all']['clipped_MAE_cm'],'improves_previous',improved,flush=True)
if __name__=='__main__':run()
