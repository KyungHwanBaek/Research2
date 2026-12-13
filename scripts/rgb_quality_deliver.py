#!/usr/bin/env python3
"""Create evidence renders and a portable, offline WebGL comparison artifact."""
from pathlib import Path
import argparse, base64, csv, gzip, json, shutil, struct, subprocess, sys, time

import cv2
import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parents[1]
EXP=ROOT/'experiments/student_hall_rgb_20261124'
OUT=ROOT/'outputs/rgb_reconstruction_20261124'
IMAGES=ROOT/'experiments/student_hall_refinement_20261027/sfm_full/images'

METHODS={
 'mvs_baseline':('OpenMVS · 기존 RGB 88장','기준','RGB SfM → OpenMVS PatchMatch 깊이 → 융합 → mesh refinement. 기존 RGB-only 모델을 그대로 비교 기준으로 사용.'),
 'mvs_contrast':('OpenMVS · contrast·매칭 확대','MVS 설정 변경','RGB 밝기 채널 CLAHE, 이웃 view 12개, 깊이 반복 5회·기하 반복 3회. 새로 계산한 깊이로 mesh 생성 및 refinement.'),
 'mvs_tsdf':('OpenMVS depth → TSDF 4cm','표면 생성 변경','기존 RGB-only OpenMVS 깊이에 여러 RGB view의 일관성 검사를 적용하고, 4cm voxel TSDF로 표면을 다시 생성.'),
 'mvs_taubin':('OpenMVS + Taubin smoothing','표면 잡음 완화','기존 RGB OpenMVS 표면의 정점에만 Taubin smoothing 5회를 적용. 일반 Laplacian smoothing의 수축을 완화하면서 국소 요철을 줄이는 후처리 기준.'),
 'mvs_bilateral':('OpenMVS + 경계 보존 bilateral 정제','직접 구현 실험','기존 mesh의 연결된 이웃만 사용하고 표면 방향이 비슷한 정점끼리 보정. 경계는 고정하고 법선 방향 이동을 회당 1.5cm 이내로 제한해, 새 면을 만들지 않고 요철을 완화하는 실험.'),
 'raft':('RAFT-Stereo · factory calibration','Stereo','좌우 RGB 44쌍에서 disparity를 계산하고 실제 stereo baseline으로 깊이를 산출. 좌우 consistency 검사 후 TSDF 융합.'),
 'raft_calibrated':('RAFT-Stereo · RGB calibration 보정','Stereo 보정','LiDAR 없이 RGB 특징 대응으로 stereo extrinsics를 보정. 별도 RGB 시점에서 확인한 후 44쌍의 disparity와 표면을 다시 계산.'),
 'da3':('Depth Anything 3 · 88장','Neural multi-view','RGB-only SfM 카메라로 DA3-LARGE를 조건화. 8-view 겹침 window, 504×378 깊이, RGB view consistency와 6cm TSDF.'),
 'da3_sfm':('DA3 + RGB SfM anchor 보정','직접 구현 실험','DA3 깊이를 신뢰할 수 있는 RGB SfM track의 깊이로 robust inverse-depth 보정. RGB 색·거리로 국소 residual을 전파한 뒤 표면 생성.'),
 'da3_photo_refine':('DA3 + SfM + 사진 기반 mesh refinement','직접 구현 실험','SfM으로 보정한 DA3 표면을 90만 삼각형으로 줄인 뒤, RGB 88장의 photometric consistency로 OpenMVS RefineMesh를 실행. 사진이 지지하는 방향으로 정점 위치를 추가 최적화.'),
 'da3_rig':('DA3 + 고정 stereo rig BA','카메라 보정','실제 stereo 간격을 고정한 RGB-only bundle adjustment를 먼저 수행하고 그 카메라로 DA3를 재실행. 재투영 오차 증가도 기록.'),
 'da3_detail':('DA3 · 700px·4cm TSDF','해상도 변경','전체 RGB 88장을 700×518 해상도·4-view window로 추론. 4cm TSDF로 세부 구조 표현을 시험. 해상도와 window가 함께 바뀐 탐색 후보.'),
 'map':('MapAnything · Apache weights','Neural multi-view','전체 RGB 88장, 공개 Apache checkpoint, 8-view window. RGB 카메라 좌표계로 출력 gauge를 맞춰 깊이를 융합.'),
 'map_knownK':('MapAnything Apache + calibrated K','Intrinsics 보정','같은 예측 깊이에서 모델이 예측한 intrinsics 대신 데이터셋의 RGB camera intrinsics를 사용해 표면을 생성.'),
 'map_research':('MapAnything · research weights','공개 weight 비교','공식 facebook/map-anything research checkpoint를 내려받아 동일한 88장과 RGB camera priors로 재실행.'),
 'map_research_knownK':('MapAnything research + calibrated K','Intrinsics 보정','Research checkpoint의 깊이를 calibrated RGB intrinsics와 RGB-only SfM poses로 융합.'),
 'rgb_complement':('OpenMVS + SfM 보정 DA3','직접 구현 실험','OpenMVS 깊이를 유지하고, 두 개 이상 다른 RGB view에서 지지되는 DA3 깊이를 MVS 누락 픽셀에 추가. 일치 영역만 약하게 혼합.'),
 'rgb_complement_detail':('OpenMVS native depth + DA3 보충','직접 구현 실험','원본 해상도의 OpenMVS 깊이를 변경하지 않고 유지. 두 개 이상 다른 RGB view에서 지지되는 DA3 깊이만 MVS 누락 픽셀에 추가하고 4cm TSDF로 융합.'),
 'rgb_graphcut':('OpenMVS + RGB 보충점 → graph cut','직접 구현 실험','기존 MVS 점군에 RGB SfM으로 보정한 DA3 보충점을 추가. 다른 RGB view 2개 이상이 지지하고 기존 MVS에서 8cm–1.5m 이내인 점만 사용. visibility-aware graph cut 후 RGB 사진으로 정점 위치를 최적화.'),
 'mvs_learned_rig':('SuperPoint·LightGlue + stereo rig → OpenMVS','SfM 재구축','학습 기반 특징 매칭으로 RGB 90장을 등록하고 실제 stereo baseline을 고정해 OpenMVS를 실행. Free-pose 분기는 알려진 좌우 카메라 구조 검사에서 실패하여 중단했으며, 이 모델은 그 문제를 피한 고정 rig 분기.'),
 'da3_learned_rig':('SuperPoint·LightGlue + stereo rig → DA3','SfM 재구축','RGB 96장의 학습 기반 매칭으로 SfM부터 다시 계산. 실제 stereo 간격을 고정한 RGB-only 카메라 90장을 DA3-LARGE에 입력. 자유로운 카메라 추정의 metric 퇴화를 발견한 후 LiDAR 없이 수정한 분기.'),
}


def source_camera(method):
    filename='cameras_learned_rig.npz' if 'learned_rig' in method else ('cameras_learned.npz' if 'learned_sfm' in method else ('cameras_rig.npz' if method=='da3_rig' else 'cameras.npz'))
    return np.load(EXP/filename)


def write_glb(mesh,path):
    """Write a self-contained GLB; verify using an independent mesh importer."""
    mesh.compute_vertex_normals()
    position=np.asarray(mesh.vertices).astype('<f4')
    normal=np.asarray(mesh.vertex_normals).astype('<f4')
    rgb=np.asarray(mesh.vertex_colors) if mesh.has_vertex_colors() else np.full_like(position,.7)
    color=np.column_stack((np.rint(np.clip(rgb,0,1)*255).astype('uint8'),np.full(len(position),255,'uint8')))
    index=np.asarray(mesh.triangles).astype('<u4').ravel()
    arrays=[position,normal,color,index];views=[];parts=[];offset=0
    for i,array in enumerate(arrays):
        payload=array.tobytes();views.append({'buffer':0,'byteOffset':offset,'byteLength':len(payload),'target':34963 if i==3 else 34962});parts.append(payload);offset+=len(payload)
    accessors=[{'bufferView':0,'componentType':5126,'count':len(position),'type':'VEC3','min':position.min(0).tolist(),'max':position.max(0).tolist()},
               {'bufferView':1,'componentType':5126,'count':len(normal),'type':'VEC3'},
               {'bufferView':2,'componentType':5121,'normalized':True,'count':len(color),'type':'VEC4'},
               {'bufferView':3,'componentType':5125,'count':len(index),'type':'SCALAR'}]
    doc={'asset':{'version':'2.0','generator':'RGB reconstruction experiment'},'buffers':[{'byteLength':offset}],
         'bufferViews':views,'accessors':accessors,'materials':[{'doubleSided':True,'pbrMetallicRoughness':{'metallicFactor':0,'roughnessFactor':.9}}],
         'meshes':[{'primitives':[{'attributes':{'POSITION':0,'NORMAL':1,'COLOR_0':2},'indices':3,'material':0}]}],
         'nodes':[{'mesh':0}],'scenes':[{'nodes':[0]}],'scene':0}
    text=json.dumps(doc,separators=(',',':')).encode();text+=b' '*((-len(text))%4)
    binary=b''.join(parts);binary+=b'\0'*((-len(binary))%4)
    with Path(path).open('wb') as file:
        file.write(struct.pack('<4sII',b'glTF',2,12+8+len(text)+8+len(binary)))
        file.write(struct.pack('<II',len(text),0x4e4f534a));file.write(text)
        file.write(struct.pack('<II',len(binary),0x004e4942));file.write(binary)


def render(mesh, P, K, width=720, height=540, gray=False):
    scene=o3d.t.geometry.RaycastingScene(nthreads=3)
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    k=K.copy();k[0]*=width/1440;k[1]*=height/1080
    yy,xx=np.indices((height,width))
    d=np.stack(((xx-k[0,2])/k[0,0],(yy-k[1,2])/k[1,1],np.ones_like(xx)),axis=-1)
    rays=np.concatenate((np.broadcast_to(P[:3,3],d.shape),d@P[:3,:3].T),axis=-1).astype('float32')
    hit=scene.cast_rays(o3d.core.Tensor(rays),nthreads=3)
    valid=np.isfinite(hit['t_hit'].numpy());ids=hit['primitive_ids'].numpy()[valid]
    uv=hit['primitive_uvs'].numpy()[valid];weights=np.column_stack((1-uv.sum(1),uv))
    triangles=np.asarray(mesh.triangles)
    mesh.compute_triangle_normals()
    colors=np.asarray(mesh.vertex_colors)
    im=np.full((height,width,3),[19,26,24],np.uint8)
    color=np.full((len(ids),3),.72)
    if len(colors) and not gray:
        color=np.sum(colors[triangles[ids]]*weights[:,:,None],axis=1)
    normals=np.asarray(mesh.triangle_normals)[ids]
    light=.6+.4*np.abs(normals@(P[:3,:3]@np.array([.3,-.6,-.74])))
    im[valid]=np.uint8(np.clip(color*light[:,None],0,1)*255)
    return im,valid


def prepare_reference():
    folder=EXP/'models/mvs_baseline';folder.mkdir(parents=True,exist_ok=True)
    target=folder/'surface.ply'
    if not target.exists():shutil.copyfile(ROOT/'experiments/student_hall_imageonly_20261106/mvs88_surface.ply',target)
    (folder/'reconstruction.json').write_text(json.dumps({'method':'mvs_baseline','input_RGB_images':88,
        'source':'Existing independent RGB-only OpenMVS full88; already metric from stereo baseline.'},indent=2))


def preview(method):
    OUT.mkdir(parents=True,exist_ok=True)
    dest=OUT/'previews'/method;dest.mkdir(parents=True,exist_ok=True)
    mesh=o3d.io.read_triangle_mesh(str(EXP/'models'/method/'surface.ply'))
    cameras=source_camera(method);names=cameras['names'].tolist()
    old_info=json.loads((dest/'preview.json').read_text()) if (dest/'preview.json').exists() else {}
    evidence=[]
    for frame in [26,34,42]:
        previous=next((r for r in old_info.get('view_evidence',[]) if r['frame']==frame),None)
        if previous and (dest/f'view_{frame}.jpg').exists() and (dest/f'geometry_{frame}.jpg').exists():
            evidence.append(previous);continue
        j=names.index(f'left/{frame:06d}.png')
        image,valid=render(mesh,cameras['poses'][j],cameras['K'][j])
        Image.fromarray(image).save(dest/f'view_{frame}.jpg',quality=90)
        image,_=render(mesh,cameras['poses'][j],cameras['K'][j],gray=True)
        Image.fromarray(image).save(dest/f'geometry_{frame}.jpg',quality=90)
        evidence.append({'frame':frame,'training_view_render_coverage':float(valid.mean())})
    j=names.index('left/000026.png');P=cameras['poses'][j]
    # Display crop only. Full-resolution geometry is preserved and evaluated.
    q=(np.asarray(mesh.vertices)-P[:3,3])@P[:3,:3]
    t=np.asarray(mesh.triangles);centroids=q[t].mean(1)
    # Retain the entire visible hall including its far facade. A 55 m crop
    # created an artificial black opening in that facade in the preview only.
    keep=(np.abs(centroids[:,0])<60)&(centroids[:,1]>-60)&(centroids[:,1]<20)&(centroids[:,2]>.5)&(centroids[:,2]<120)
    mesh.remove_triangles_by_mask(~keep);mesh.remove_unreferenced_vertices()
    full_triangles=len(mesh.triangles)
    if full_triangles>120000:mesh=mesh.simplify_quadric_decimation(120000)
    mesh.compute_vertex_normals()
    if not mesh.has_vertex_colors():mesh.paint_uniform_color([.68,.7,.72])
    q=(np.asarray(mesh.vertices)-P[:3,3])@P[:3,:3]
    n=np.asarray(mesh.vertex_normals)@P[:3,:3]
    compact={'position':((q-[0,-4,22])/32).astype('<f4'),
             'normal':np.rint(np.clip(n,-1,1)*127).astype('int8'),
             'color':np.rint(np.clip(np.asarray(mesh.vertex_colors),0,1)*255).astype('uint8'),
             'index':np.asarray(mesh.triangles).astype('<u4')}
    packed={k:base64.b64encode(gzip.compress(v.tobytes(),compresslevel=6,mtime=0)).decode() for k,v in compact.items()}
    (dest/'model.json').write_text(json.dumps(packed))
    o3d.io.write_triangle_mesh(str(dest/'display_surface.ply'),mesh)
    info={'method':method,'display_triangles':len(mesh.triangles),'display_crop_triangles_before_decimation':full_triangles,
          'display_only_crop':True,'display_camera_bounds_m':{'x':[-60,60],'y':[-60,20],'z':[.5,120]},'view_evidence':evidence}
    (dest/'preview.json').write_text(json.dumps(info,indent=2))
    print('PREVIEW',method,len(mesh.triangles),flush=True)


def evidence():
    OUT.mkdir(exist_ok=True,parents=True)
    folders=sorted((OUT/'previews').glob('*/view_26.jpg'))
    rows=[]
    cameras=source_camera('mvs_baseline')
    im=Image.open(IMAGES/'left/000026.png').convert('RGB').resize((480,360))
    rows.append(('Input RGB · frame 26',im))
    for path in folders:
        rows.append((path.parent.name,Image.open(path).resize((480,360))))
    sheet=Image.new('RGB',(480*3,400*((len(rows)+2)//3)),(245,246,247))
    draw=ImageDraw.Draw(sheet)
    for i,(label,im) in enumerate(rows):
        x=(i%3)*480;y=(i//3)*400
        draw.text((x+12,y+12),label,fill=(20,25,27));sheet.paste(im,(x,y+40))
    sheet.save(OUT/'comparison.jpg',quality=92)


def assemble():
    import html,zipfile
    subprocess.run([sys.executable,str(ROOT/'scripts/rgb_quality_figures.py')],check=True,cwd=ROOT)
    evaluations=json.loads((EXP/'evaluation/summary.json').read_text())
    evaluated={r['method']:r for r in evaluations}
    baseline=evaluated['mvs_baseline']['student_hall']
    protocol=json.loads((EXP/'protocol.json').read_text())
    common_hall=[i for i in protocol['evaluation_common_frames'] if 20<=i<=45]
    models={};records=[];notes=[]
    for method,(title,family,description) in METHODS.items():
        if method not in evaluated:continue
        folder=OUT/'previews'/method
        preview_info=json.loads((folder/'preview.json').read_text())
        camera=source_camera(method);j=camera['names'].tolist().index('left/000026.png')
        with (EXP/'models'/method/'surface.ply').open('rb') as f:
            header=f.read(4096).split(b'end_header')[0].decode('ascii',errors='ignore')
        triangles=int(next(line.split()[-1] for line in header.splitlines() if line.startswith('element face ')))
        ev=evaluated[method];m=ev['student_hall'];delta=100*(baseline['clipped_MAE_m']-m['clipped_MAE_m'])/baseline['clipped_MAE_m']
        finding=f"기존 OpenMVS 대비 clipped MAE {abs(delta):.1f}% {'감소' if delta>=0 else '증가'}. Hit coverage {m['hit_coverage_percent']:.1f}%, 10cm 이내 {m['within_10cm_percent']:.1f}%. 이 비교는 같은 학생회관 자료에 대한 센서 일치도이며 다른 장면의 우위를 입증하지 않습니다."
        renders={key:'data:image/jpeg;base64,'+base64.b64encode((folder/f'{key}_34.jpg').read_bytes()).decode() for key in ['view','geometry']}
        models[method]={'title':title,'family':family,'description':description,'finding':finding,
                        'input_RGB_registered':len(camera['names']),
                        'RGB_considered':96 if 'learned' in method else 88,
                        'triangles':triangles,'display_triangles':preview_info['display_triangles'],
                        'display_pose':camera['poses'][j].tolist(),'evaluation':ev,
                        'binary':json.loads((folder/'model.json').read_text()),'renders':renders}
        for subset in ['all_views','student_hall','RGB_central_region','stair_ROI']:
            records.append({'method':method,'subset':subset,**ev[subset]})
        notes.append(f'{title}\n{description}\n{finding}\n전체 mesh: experiments/student_hall_rgb_20261124/models/{method}/surface.ply\n')
    best=min(models,key=lambda key:models[key]['evaluation']['student_hall']['clipped_MAE_m'])
    b=models[best];e=b['evaluation']['student_hall']
    improvement=100*(baseline['clipped_MAE_m']-e['clipped_MAE_m'])/baseline['clipped_MAE_m']
    input_image='data:image/jpeg;base64,'+base64.b64encode((OUT/'previews/mvs_baseline/view_26.jpg').read_bytes()).decode()
    import io
    rgb=Image.open(IMAGES/'left/000026.png').convert('RGB');rgb.thumbnail((720,540))
    stream=io.BytesIO();rgb.save(stream,format='JPEG',quality=88)
    input_image='data:image/jpeg;base64,'+base64.b64encode(stream.getvalue()).decode()
    process_html='''<ol><li><b>입력 준비</b>: Pixel-aligned RGB-NIR Stereo 공개 데이터의 학생회관 시퀀스 01-26-15-41-24. 기본 비교는 RGB-only SfM에 등록된 88장을 사용했습니다. 학습 기반 SfM 확장에는 원본 RGB 96장을 모두 입력했습니다. NIR와 LiDAR는 복원에서 제외했습니다.</li><li><b>카메라와 크기</b>: RGB COLMAP SfM으로 얻은 카메라 위치·방향과 camera intrinsics를 사용했습니다. 실제 stereo baseline 13.213cm로 metre 단위를 맞췄습니다.</li><li><b>깊이와 표면</b>: OpenMVS, RAFT-Stereo, DA3, MapAnything을 실제 실행했습니다. SfM anchor 보정·여러 RGB view consistency·TSDF·사진 기반 mesh refinement 조합도 직접 구현하거나 연결했습니다.</li><li><b>평가 분리</b>: 모든 mesh와 카메라 파일의 SHA256을 먼저 확정했습니다. 이후에만 원시 LiDAR ray를 열어 전체 해상도 mesh와 비교했습니다. ICP나 LiDAR에 맞춘 scale fitting은 수행하지 않았습니다.</li></ol>'''
    limits_html='''<ul><li><b>입력 수 구분</b>: 기본 비교는 동일한 RGB 88장입니다. SuperPoint·LightGlue SfM을 새로 만드는 확장 실험에는 96장을 모두 넣었고, 등록에 성공한 사진 수를 별도로 표시했습니다. 수치 평가는 모든 모델에 공통으로 등록된 촬영 시점으로 제한했습니다.</li><li><b>표면의 존재와 정확도</b>: 빈 곳에 면이 생겨도 그 면이 맞다는 뜻은 아닙니다. Hit coverage와 거리 오차를 함께 확인해야 합니다.</li><li><b>독립된 센서 평가의 범위</b>: LiDAR는 복원·위치 추정·형상 보정에 쓰지 않았습니다. 다만 평가 좌표는 RGB로 추정한 카메라에 의존하며, 원시 LiDAR와 factory extrinsics에도 오차가 있습니다. 별도 측량 정답이나 새로운 장면에서의 성능 검증은 아닙니다.</li><li><b>방법 간 완전한 통제 실험은 아님</b>: 실제로 가능한 조합을 탐색한 결과입니다. DA3 detail은 해상도·window 크기·voxel이 함께 달라지므로 개선 원인을 한 변수로 단정할 수 없습니다.</li><li><b>최신 논문 참고</b>: <a href="https://github.com/cvlab-kaist/Refin3R">Refin3R</a>의 SfM 기반 기하 안내 방향을 참고했습니다. 확인 당시 공식 code·weights가 공개되지 않아 재현했다고 표시하지 않았습니다. 본 실험의 inverse-depth 보정은 별도로 구현한 간단한 방법입니다.</li><li><b>실행한 공식 구현</b>: <a href="https://github.com/cdcseacave/openMVS">OpenMVS</a>, <a href="https://github.com/princeton-vl/RAFT-Stereo">RAFT-Stereo</a>, <a href="https://github.com/ByteDance-Seed/Depth-Anything-3">Depth Anything 3</a>, <a href="https://github.com/facebookresearch/map-anything">MapAnything</a>, <a href="https://github.com/cvg/LightGlue">LightGlue</a>. 공개 pretrained weights를 사용했으며 새 network를 학습한 실험은 아닙니다. MapAnything research weights는 CC-BY-NC 4.0입니다.</li></ul>'''
    failed=json.loads((EXP/'failed_trials.json').read_text())['failed_trials']
    limits_html+='<details><summary>표면을 얻지 못했거나 중단한 시도</summary><p>실제 고정된 stereo baseline 13.2cm가 추정 결과에서 약 1.1–31.3cm로 흔들렸고, 좌우 상대 회전도 알려진 보정값과 크게 달랐습니다. LiDAR를 보기 전에 RGB 카메라 구조 검사로 이 분기를 제외했습니다. 낮은 RGB reprojection error만으로 metric 3D가 올바르다고 판단할 수 없었습니다.</p><ul>'+''.join('<li>'+html.escape(r['method'])+': '+html.escape(r['outcome'])+'</li>' for r in failed)+'</ul></details>'
    payload={'roi_image':'data:image/jpeg;base64,'+base64.b64encode((OUT/'stair_ROIs.jpg').read_bytes()).decode(),'metric_image':'data:image/png;base64,'+base64.b64encode((OUT/'geometry_metrics.png').read_bytes()).decode(),'models':models,'initial_method':best,'input_image':input_image,
             'overview':f'{len(models)}개 표면 결과를 같은 기준으로 비교했습니다. 학생회관 구간의 clipped MAE가 가장 낮은 후보는 {b["title"]}입니다. 기존 OpenMVS 대비 {improvement:.1f}% 감소했습니다. 개선은 소폭이며, 정밀도 확보나 누락 해결을 뜻하지는 않습니다.' if improvement>0 else f'{len(models)}개 표면 결과를 비교했습니다. 이번 설정에서는 기존 OpenMVS보다 clipped MAE가 낮은 새 후보를 얻지 못했습니다. 세부 결과와 실패한 시도도 함께 기록했습니다.',
             'process_html':process_html,'limits_html':limits_html,
             'evaluation_note':f'모든 모델에 공통으로 등록된 학생회관 {len(common_hall)}개 촬영 시점, RGB camera FOV 안의 3–35m 원시 LiDAR {baseline["returns"]:,}개 관측. 공통 frame: {common_hall}. 모든 모델·설정 확정 후 평가. 화면용 crop·decimation은 평가에 사용하지 않았습니다.'}
    template=(ROOT/'scripts/rgb_quality_viewer.html').read_text()
    (OUT/'RGB_3D_결과_비교.html').write_text(template.replace('__EXPERIMENT_DATA__',json.dumps(payload,ensure_ascii=False)))
    with (OUT/'metrics.csv').open('w',encoding='utf-8-sig',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    report=['RGB-only 3D reconstruction · 2026-11-24',payload['overview'],'',
      '입력: Pixel-aligned RGB-NIR Stereo (CVPR2025), 01-26-15-41-24. RGB 좌우 44쌍, 총 88장. 원본 1440×1080.',
      '복원 제외: NIR, target LiDAR points/depth, LiDAR-derived poses, 과거 결합 표면. 공개 pretrained model의 학습 데이터 자체는 통제하지 않음.',
      '크기 기준: factory RGB stereo baseline 0.132133214m. 기존 RGB-only SfM scale factor 12.1999564921.',
      '평가: mesh·카메라 SHA256 freeze 후 원시 LiDAR만 사용. 3–35m, 카메라 FOV, closest return/RGB pixel, 실제 laser ray 첫 교차. missing 1m penalty, 1m clipped MAE.',
      'LiDAR와의 ICP·scale fitting 없음. 센서 extrinsics와 RGB camera pose 불확실성 포함. 별도 측량 정답의 절대 정확도로 해석하지 않음.','',*notes,
      '추가 카메라 복구 시도와 RGB 진단',
      '기존 image_registrator 재시도: 88→88장. CLAHE SIFT→2D-3D PnP: 추가 0장. SuperPoint+LightGlue 결과는 sfm_extended/lightglue_recovery.json 참고.',
      'RGB-only stereo calibration 검증: 별도 8개 시점 중 6개에서 수직 정렬 오차 감소, 2개에서 증가.',
      '고정 stereo rig BA: 평균 RGB reprojection error 0.807→1.286px. 엄격한 baseline 제약을 넣는 것이 사진 일치도를 자동으로 개선하지 않음.',
      '코드 실행의 OpenMP 충돌은 PyCOLMAP과 Torch 프로세스를 분리해 해결. duplicate-runtime 허용 우회는 쓰지 않음.','',
      '기존 도구와 직접 구현한 부분',
      '기존: COLMAP/OpenMVS/RAFT-Stereo/DA3/MapAnything/LightGlue의 공식 공개 알고리즘과 pretrained weights.',
      '직접 구현/수정: 동일 RGB 88장 입력 통일, 겹침 window 결합·RGB 좌표계 변환, RGB SfM anchor inverse-depth 보정·국소 residual 전파, cross-view consistency, 누락 픽셀 선택적 보충, TSDF 융합, RGB-only stereo calibration·고정 rig BA, LiDAR ray 평가·freeze·offline viewer.',
      '새로운 neural network나 논문 수준 novelty를 입증한 결과는 아님. 현재는 성능·실패 조건을 수치로 검증한 조합 실험.','',
      '주요 파일',
      'scripts/rgb_quality_inference.py: DA3, MapAnything, RAFT 추론',
      'scripts/rgb_quality_geometry.py: RGB SfM anchor 보정, consistency, TSDF, MVS 보충',
      'scripts/rgb_quality_stereo_calibration.py: RGB-only stereo 보정',
      'scripts/rgb_quality_rig.py: 고정 stereo rig bundle adjustment',
      'scripts/rgb_quality_lightglue.py: 미등록 사진의 학습 기반 매칭/PnP',
      'scripts/rgb_quality_evaluate.py: geometry freeze와 분리된 raw LiDAR 평가',
      'experiments/student_hall_rgb_20261124/logs: 실제 stdout/stderr 로그',
      'experiments/student_hall_rgb_20261124/frozen_models.json: 평가 전 model/camera hash',
      'experiments/student_hall_rgb_20261124/models/*/surface.ply: 전체 원본 표면',
      'outputs/rgb_reconstruction_20261124/previews/*/display_surface.ply: 화면용 축소 mesh','',
      '참고한 공식 자료',
      'Dataset: https://divisonofficer.github.io/project_page_Pixel_aligned_RGB_NIR_Stereo/',
      'DA3: https://github.com/ByteDance-Seed/Depth-Anything-3',
      'MapAnything: https://github.com/facebookresearch/map-anything',
      'RAFT-Stereo: https://github.com/princeton-vl/RAFT-Stereo',
      'Refin3R: https://github.com/cvlab-kaist/Refin3R (공식 code/weights 미공개 확인; 공식 재현 아님)',
      'LightGlue: https://github.com/cvg/LightGlue']
    (OUT/'작업과정_및_결과.txt').write_text('\n'.join(report))
    with (OUT/'작업과정_및_결과.txt').open('a') as file:
        file.write('\n\n실패한 분기와 RGB만으로 확인한 원인\n')
        for row in failed:file.write(row['method']+'\n'+row['outcome']+'\n'+row.get('RGB_camera_diagnostic','')+'\n')
        file.write('\n추가 등록: SuperPoint-LightGlue SfM 90장. 실제 stereo 간격을 고정한 camera solution으로 최종 확장 표면을 생성.\n')
    (OUT/'summary.json').write_text(json.dumps({k:v for k,v in payload.items() if k not in ['models','input_image','process_html','limits_html','roi_image','metric_image']}|{'models':{k:{a:b for a,b in m.items() if a not in ['binary','renders']} for k,m in models.items()}},ensure_ascii=False,indent=2))
    for name,source in [('best_full.glb',EXP/'models'/best/'surface.ply'),('best_display.glb',OUT/'previews'/best/'display_surface.ply')]:
        mesh=o3d.io.read_triangle_mesh(str(source));camera=source_camera(best);j=camera['names'].tolist().index('left/000026.png');P=camera['poses'][j]
        q=(np.asarray(mesh.vertices)-P[:3,3])@P[:3,:3]-[0,-4,22];q*=np.array([1,-1,-1])
        mesh.vertices=o3d.utility.Vector3dVector(q);write_glb(mesh,OUT/name)
        check=o3d.io.read_triangle_mesh(str(OUT/name));assert len(check.triangles)==len(mesh.triangles), 'GLB roundtrip changed geometry'
        del mesh,check
    with zipfile.ZipFile(OUT/'실험기록_코드.zip','w',compression=zipfile.ZIP_DEFLATED) as zip:
        for path in list((ROOT/'scripts').glob('rgb_quality_*'))+list(EXP.glob('run_*.py'))+list(EXP.glob('*.json'))+list(EXP.glob('cameras*.npz'))+list((EXP/'evaluation').glob('*.json'))+list((EXP/'sfm_extended').glob('*.json'))+list(EXP.glob('models/*/reconstruction.json'))+list(EXP.glob('learned_sfm/*.json'))+list(EXP.glob('learned_rig_mvs/*.json'))+list(EXP.glob('mvs_contrast/run.json'))+list(EXP.glob('sfm_rig/report.json'))+list(EXP.glob('logs/*.log')):
            if path.is_file():zip.write(path,path.relative_to(ROOT))
        for name in ['metrics.csv','작업과정_및_결과.txt','summary.json']:
            zip.write(OUT/name,name)
    print('ASSEMBLED',len(models),best,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['reference','preview','evidence','assemble'])
    parser.add_argument('--method');args=parser.parse_args()
    if args.stage=='reference':prepare_reference()
    elif args.stage=='preview':preview(args.method)
    elif args.stage=='evidence':evidence()
    else:assemble()
