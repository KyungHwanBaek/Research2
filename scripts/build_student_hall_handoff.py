#!/usr/bin/env python3
"""Package retained student-hall RGB geometry and its exact cameras for a teammate.

Run with the project .venv (numpy, scipy, Pillow, pycolmap, Open3D).
Only exports are written; source geometry, cameras and photos are never modified.
"""
from pathlib import Path
import csv
import hashlib
import json
import os
import shutil
import struct
import sys
import zipfile

import numpy as np
import open3d as o3d
import pycolmap
from PIL import Image
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'exports/student_hall_handoff_20261213'
BUNDLE = OUT / 'student_hall_rgb_handoff'
CAM = ROOT / 'experiments/rgb_major_recovery_20261124/multitrack/isotropic'
IMAGE_ROOT = ROOT / 'experiments/student_hall_refinement_20261027/sfm_full/images'
RAW = ROOT / 'data/extracted/01-26-15-41-24'
FINAL = ROOT / 'experiments/rgb_surface_recovery_20261204/models/precise_full_edge_50/surface.ply'
GLB = ROOT / 'experiments/rgb_surface_recovery_20261204/deliverables/RGB_reconstruction_balanced.glb'
BASE = ROOT / 'experiments/rgb_major_recovery_20261124/models/isotropic_rgb_graphcut/surface.ply'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def link_copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        assert sha(src) == sha(dst), str(dst)
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def export_classic_colmap(rec, names):
    """Write classic 3-file binary format, flattening rig poses for old GS loaders."""
    dest = BUNDLE / 'scene/sparse/0'
    dest.mkdir(parents=True, exist_ok=True)
    used = sorted({im.camera_id for im in rec.images.values()})
    with (dest / 'cameras.bin').open('wb') as f:
        f.write(struct.pack('<Q', len(used)))
        for cid in used:
            c = rec.cameras[cid]
            model_id = {'SIMPLE_PINHOLE': 0, 'PINHOLE': 1}[c.model_name]
            f.write(struct.pack('<iiQQ', cid, model_id, c.width, c.height))
            f.write(np.asarray(c.params, dtype='<f8').tobytes())
    with (dest / 'images.bin').open('wb') as f:
        f.write(struct.pack('<Q', rec.num_reg_images()))
        for iid, im in sorted(rec.images.items()):
            E = im.cam_from_world().matrix()
            qxyzw = Rotation.from_matrix(E[:3, :3]).as_quat()
            qwxyz = qxyzw[[3, 0, 1, 2]]
            f.write(struct.pack('<i7di', iid, *qwxyz, *E[:3, 3], im.camera_id))
            f.write(names[im.name].encode() + b'\0')
            f.write(struct.pack('<Q', len(im.points2D)))
            data = np.empty(len(im.points2D), dtype=[('x', '<f8'), ('y', '<f8'), ('id', '<q')])
            for j, p in enumerate(im.points2D):
                data[j] = (p.xy[0], p.xy[1], int(p.point3D_id) if p.has_point3D() else -1)
            f.write(data.tobytes())
    with (dest / 'points3D.bin').open('wb') as f:
        f.write(struct.pack('<Q', rec.num_points3D()))
        for pid, p in sorted(rec.points3D.items()):
            f.write(struct.pack('<Q3d3BdQ', pid, *p.xyz, *p.color, p.error, len(p.track.elements)))
            for el in p.track.elements:
                f.write(struct.pack('<ii', el.image_id, el.point2D_idx))
    # Read back independently through COLMAP, checking the exported per-image poses.
    r = pycolmap.Reconstruction(dest)
    actual = {im.name: im for im in r.images.values()}
    pose_error = 0.
    for im in rec.images.values():
        restored = actual[names[im.name]]
        pose_error = max(pose_error, float(np.max(np.abs(
            im.cam_from_world().matrix() - restored.cam_from_world().matrix()))))
    assert pose_error < 1e-10
    assert r.num_points3D() == rec.num_points3D()
    assert r.num_reg_images() == 88
    return pose_error


README = '''# 학생회관 RGB 복원 모델 — 2DGS 후속 작업용

친구에게는 이 ZIP 전체를 전달하면 됨. 먼저 `previews/current_RGB_model_detail.png`를 보고,
실제 작업에는 `models/final_rgb_surface.ply`와 `scene/`을 사용하면 됨.

## 들어 있는 결과

| 파일 | 용도 |
|---|---|
| `models/final_rgb_surface.ply` | 현재 채택한 RGB 기반 mesh. 13,252,670 triangles. geometry·normal·vertex color 포함 |
| `models/final_rgb_surface.glb` | 같은 최종 geometry와 vertex color를 담은 GLB. 축·좌표 변환 없이 export한 파일 |
| `models/baseline_rgb_graphcut.ply` | 비교용 이전 RGB mesh. 666,228 triangles. 최종 모델과 같은 camera/world 좌표계 |
| `scene/images/` | 실제 사용한 undistorted RGB 88장, 1440×1080. 44 capture times × 좌우 카메라 |
| `scene/sparse/0/` | 고전 COLMAP 3-file binary 형식. 카메라 2개, 이미지 88개, sparse points 63,426개 |
| `scene/cameras.npz`, `scene/cameras.json` | 동일 카메라의 K, camera-to-world와 world-to-camera. JSON에는 좌표 규칙도 명시 |
| `scene/image_mapping.csv` | 새 파일명 ↔ 원래 left/right 이름 ↔ 원 데이터 timestamp 대응 |
| `initialization/mesh_seed_200k.ply` | 최종 mesh에서 uniform sampling한 RGB point cloud. 2DGS 초기화 후보이며 학습된 Gaussian 파일은 아님 |
| `tools/prepare_2dgs_scene.py` | 원래 sparse 초기화 또는 mesh point 초기화로 별도 학습 폴더 생성 |
| `tools/render_mesh_targets.py` | mesh에서 depth/normal guidance를 렌더링하는 선택 도구. LiDAR를 읽지 않음 |
| `tools/validate_bundle.py` | SHA256, 사진 크기, camera 변환 및 파일 누락 검사 |
| `records/` | 최종 모델 구성·평가 요약·export 검증 기록 |

마지막 날짜의 모든 실험을 넣은 것이 아니라 실제로 유지한 최종 모델과 비교할 모델을 넣었음.
큰 빈 영역을 모두 정확하게 복원한 상태는 아님. 새로 학습한 2DGS 결과도 아님.

## 이 모델은 어떻게 만든 것인가

같은 학생회관 sequence `01-26-15-41-24`의 RGB 사진으로 camera/SfM을 구성함.
RoMa correspondence와 multi-view tracks를 사용해 RGB geometry를 보완하고,
MapAnything 예측을 RGB에서 계산한 depth에 맞춰 보정한 뒤 weighted TSDF로 융합함.
최종적으로 신뢰할 수 있는 RGB 모서리 구조를 일부 보존한 mesh를 채택함.
같은 scene의 후속 RAFT·MapAnything conditioning·GP·hole completion 후보들은
최종 모델을 확실히 개선하지 못하여 교체하지 않았음.

최종 geometry와 카메라에 LiDAR로 구한 형상·위치·scale을 넣지 않았음.
단위는 stereo baseline 0.1321332142413074m를 기준으로 한 meter임.
LiDAR는 반복적인 개발 평가에만 사용했으므로 독립 test 결과로 주장하면 안 됨.
현재 모델은 RGB vertex color가 이미 있음. UV texture atlas는 없음.

## 2DGS에 넘기는 순서

1. ZIP을 풀고 아래 검사를 먼저 수행함.

```bash
python -m pip install numpy Pillow
python tools/validate_bundle.py
```

2. 친구가 기존 2DGS code를 사용한다면 `scene/`을 COLMAP scene으로 읽을 수 있음.
   좌우 이미지 이름이 충돌하지 않도록 `left_000000.png`, `right_000000.png`처럼
   이름만 바꿨고 COLMAP image name도 동시에 바꿨음. 사진 pixel·pose·K는 그대로임.
   기존 mesh를 친구의 별도 reconstruction 좌표계에 바로 겹치면 안 됨.
   가장 간단한 방법은 이 패키지의 RGB와 camera를 그대로 사용하는 것임.

3. 선택한 초기화로 학습용 폴더를 만듦. 원본 scene은 덮어쓰지 않음.

```bash
python tools/prepare_2dgs_scene.py --output work/colmap_init --initialization sparse
python tools/prepare_2dgs_scene.py --output work/mesh_init --initialization mesh
```

첫 번째는 sparse 63,426개 점을, 두 번째는 mesh에서 샘플링한 200,000개 점을 초기값으로 사용함.
둘 중 어느 쪽이 더 좋은지는 아직 학습·비교하지 않았음.
표준 hbb1/2d-gaussian-splatting에서는 대략 아래 형태로 실행함.
친구의 fork와 메모리 용량에 따라 옵션은 조정해야 함.

```bash
python train.py -s /absolute/path/to/work/mesh_init -m /absolute/path/to/runs/hall_mesh_init -r 2
```

이 명령은 CUDA가 가능한 친구 환경에서 실행할 예시이며 여기서 학습 완료한 결과가 아님.
처음에는 sparse 초기화와 mesh 초기화를 같은 조건으로 비교하는 것을 권장함.
mesh point로 초기화하는 것만으로 학습 중 표면이 유지되는 것은 아님.
geometry를 유지하려면 친구 code의 depth/normal loss 등에 맞춰 아래 target을 별도로 연결해야 함.

4. 필요한 경우 RGB camera에서 기존 mesh의 depth·normal을 생성함.

```bash
python -m pip install open3d
python tools/render_mesh_targets.py --output work/mesh_targets --width 720
```

`depth_z`는 camera optical axis의 z-depth(m)이고 Euclidean ray range가 아님.
normal은 OpenCV camera 좌표계이며 camera를 향하도록 부호를 맞춤.
invalid/missing pixel은 depth 0, normal 0, `valid=False`임.
이 target은 기존 RGB mesh에서 만든 pseudo label이므로 실제 정답이 아님.
기존 구멍·잘못된 면도 그대로 반영될 수 있으므로 유효 영역과 loss weight를 구분해야 함.

## 좌표와 사진에 관한 주의

- `camera_to_world`/NPZ `poses`는 OpenCV camera-to-world 4×4임. camera의 +x는 오른쪽,
  +y는 아래, +z는 앞임. world 좌표의 위쪽을 임의로 +z로 가정하지 말 것.
- 투영은 `X_camera = world_to_camera @ X_world`, `pixel ~ K @ X_camera`임.
- 좌표계 중심 이동, unit scale 변경, OpenGL 변환을 할 때는 mesh와 모든 camera를 같이 변환해야 함.
- 입력 RGB는 이미 undistorted임. 원래 distortion을 다시 적용하거나 다시 undistort하지 말 것.
- `final_rgb_surface.glb`도 PLY와 같은 좌표 숫자를 유지함. 일부 viewer가 축을 바꿔 보여도
  display용 변환을 geometry에만 bake하면 camera와 맞지 않게 됨.
- 44개 시점 중 geometry 작성에 사용하지 않은 완전한 test 시점은 이 패키지에 따로 없음.
  렌더링 평가를 할 때는 좌우 한 쌍을 같은 split에 넣고, geometry에 이미 사용한 사진이라는 한계도 밝힐 것.

## 현재 평가와 한계

동일한 LiDAR 관측 155,754개에 대한 development score는 36.587cm임.
이는 ray 방향 거리 오차에 1m cap을 두고 mesh가 없는 경우 1m penalty를 주는 지표임.
무제한 평균 오차나 복원률이 아님. mesh-hit 관측의 median은 19.554cm,
무제한 mean은 158.033cm이며 전체 관측의 50.417%가 20cm 이내임.
친구의 5% relative-depth recall, 다른 공간, scale 보정된 점수와 직접 비교하지 말 것.
반복 평가에 쓰인 개발 장면이고 pose/synchronization/calibration 오차도 포함함.

LiDAR point cloud, LiDAR extrinsic, 평가 ray 및 학습 가중치는 이 패키지에 포함하지 않았음.
친구의 후속 결과를 같은 기준으로 평가하려면 camera/scale을 유지한 geometry를 별도 저장한 뒤
기존 evaluator에서 평가하면 됨. LiDAR로 shape를 보정한 결과와 구분해야 함.

## 출처와 공개 저장소에 올리는 범위

원 데이터: Jinnyeong Kim, Seung-Hwan Baek,
*Pixel-aligned RGB-NIR Stereo Imaging and Dataset for Robot Vision*, CVPR 2025.

- https://divisonofficer.github.io/project_page_Pixel_aligned_RGB_NIR_Stereo/
- https://huggingface.co/datasets/DivisonOfficer/Pixel-aligned_RGB-NIR_stereo_dataset
- 2DGS loader 참고: https://github.com/hbb1/2d-gaussian-splatting/blob/main/scene/dataset_readers.py

이 ZIP은 공동 연구자에게 전달하는 작업용 묶음임.
공개 GitHub에는 우선 설명·작성 코드·camera/결과 정보를 올리고,
원본에서 가져온 RGB의 공개 재배포는 원 데이터 조건을 확인한 뒤 결정할 것.
큰 mesh는 일반 Git commit보다 Release asset 또는 별도 artifact 저장소로 전달하는 편이 적합함.
이 ZIP에 포함된 데이터·도구의 저작권을 새로 주장하거나 일괄 라이선스를 부여하지 않음.
'''


PREPARE_TOOL = '''#!/usr/bin/env python3
"""Create a COLMAP input directory for an existing 2DGS implementation."""
from pathlib import Path
import argparse, shutil, os, json
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--output',required=True,type=Path)
p.add_argument('--initialization',choices=['sparse','mesh'],default='sparse');a=p.parse_args()
if a.output.exists():raise SystemExit('Output exists; choose a new directory to preserve existing files.')
def copy(src,dst):
 dst.parent.mkdir(parents=True,exist_ok=True)
 try:os.link(src,dst)
 except OSError:shutil.copyfile(src,dst)
for src in (ROOT/'scene/images').glob('*.png'):copy(src,a.output/'images'/src.name)
for src in (ROOT/'scene/sparse/0').glob('*.bin'):copy(src,a.output/'sparse/0'/src.name)
if a.initialization=='mesh':copy(ROOT/'initialization/mesh_seed_200k.ply',a.output/'sparse/0/points3D.ply')
(a.output/'handoff_initialization.json').write_text(json.dumps({'initialization':a.initialization,'geometry_and_camera_transform':'identity','trained':False},indent=2)+'\\n')
print('Created',a.output.resolve(),'with',a.initialization,'initialization. No training was run.')
'''


VALIDATE_TOOL = '''#!/usr/bin/env python3
"""Check the portable package without any model inference or LiDAR access."""
from pathlib import Path
import hashlib,json
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for x in iter(lambda:f.read(8*1024*1024),b''):h.update(x)
 return h.hexdigest()
count=0
for line in (ROOT/'checksums.sha256').read_text().splitlines():
 expected,rel=line.split('  ',1);path=ROOT/rel
 assert path.is_file(),str(path)
 assert digest(path)==expected,'Checksum mismatch: '+rel
 count+=1
z=np.load(ROOT/'scene/cameras.npz');j=json.loads((ROOT/'scene/cameras.json').read_text())
assert len(z['names'])==len(j['views'])==88
for k,v in enumerate(j['views']):
 assert z['names'][k]==v['name']
 assert Image.open(ROOT/'scene/images'/v['name']).size==(1440,1080)
 assert np.allclose(np.array(v['world_to_camera'])@np.array(v['camera_to_world']),np.eye(4),atol=1e-10)
 assert np.allclose(z['poses'][k],v['camera_to_world'])
 assert np.allclose(z['K'][k],v['K'])
 assert np.allclose(np.linalg.det(z['poses'][k,:3,:3]),1.,atol=1e-8)
print('PASS:',count,'checksums; 88 RGB photos; camera inverses, rotations and intrinsics.')
'''


RENDER_TOOL = '''#!/usr/bin/env python3
"""Render existing RGB mesh to depth_z/normal targets, never reading LiDAR."""
from pathlib import Path
import argparse,json
import numpy as np
import open3d as o
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--output',required=True,type=Path)
p.add_argument('--width',type=int,default=720);p.add_argument('--names',help='Comma-separated flat image names; default all 88')
a=p.parse_args()
if a.width<=0:raise SystemExit('Width must be positive')
if a.output.exists():raise SystemExit('Output exists; choose a new directory.')
z=np.load(ROOT/'scene/cameras.npz');names=z['names'].tolist();selection=set(a.names.split(',')) if a.names else set(names)
if not selection.issubset(names):raise SystemExit('Unknown image name')
a.output.mkdir(parents=True)
mesh=o.io.read_triangle_mesh(str(ROOT/'models/final_rgb_surface.ply'))
scene=o.t.geometry.RaycastingScene(nthreads=3)
scene.add_triangles(o.t.geometry.TriangleMesh.from_legacy(mesh))
w=a.width;h=round(w*1080/1440);yy,xx=np.indices((h,w));pix=np.stack([xx,yy,np.ones_like(xx)],-1).astype('float64')
for i,name in enumerate(names):
 if name not in selection:continue
 K=z['K'][i].copy();sx=w/1440;sy=h/1080
 K[0,0]*=sx;K[1,1]*=sy;K[0,2]=(K[0,2]+.5)*sx-.5;K[1,2]=(K[1,2]+.5)*sy-.5
 P=z['poses'][i];dc=pix@np.linalg.inv(K).T;dw=dc@P[:3,:3].T
 origins=np.broadcast_to(P[:3,3],dw.shape);rays=np.concatenate([origins,dw],axis=-1).astype('float32')
 hit=scene.cast_rays(o.core.Tensor(rays),nthreads=3);depth=hit['t_hit'].numpy();valid=np.isfinite(depth)&(depth>0)
 normals=hit['primitive_normals'].numpy()@P[:3,:3]
 flip=(normals*dc).sum(-1)>0;normals[flip]*=-1
 depth[~valid]=0;normals[~valid]=0
 np.savez_compressed(a.output/(Path(name).stem+'.npz'),depth_z=depth.astype('float32'),normal_camera=normals.astype('float32'),valid=valid,K=K,camera_to_world=P,image_name=name)
 print(name,int(valid.sum()),flush=True)
(a.output/'convention.json').write_text(json.dumps({'source':'Existing RGB mesh, not LiDAR or ground truth','depth':'camera optical-axis z in meters; not ray range','normal':'unit normal in OpenCV camera coordinates, facing the camera','invalid':'depth 0, normal 0, valid False','width':w,'height':h,'geometry_modified':False},indent=2)+'\\n')
'''


def main():
    BUNDLE.mkdir(parents=True, exist_ok=True)
    assert sha(FINAL) == '89e44b1712189c003d7e430542911278b84b26086f0effe2451b67f67eeb0e19'
    c = dict(np.load(CAM / 'cameras.npz'))
    names = {str(n): str(n).replace('/', '_') for n in c['names']}
    assert len(set(names.values())) == 88
    rec = pycolmap.Reconstruction(CAM / 'sparse')
    ims = {im.name: im for im in rec.images.values()}
    frames = sorted(p for p in RAW.iterdir() if (p / 'rgb').exists())
    mapping = []
    views = []
    pose_error = 0.
    k_error = 0.
    for i, n in enumerate(c['names']):
        n = str(n)
        src = IMAGE_ROOT / n
        assert Image.open(src).size == (1440, 1080)
        E = np.eye(4)
        E[:3] = ims[n].cam_from_world().matrix()
        pose_error = max(pose_error, float(np.max(np.abs(np.linalg.inv(E) - c['poses'][i]))))
        k_error = max(k_error, float(np.max(np.abs(rec.cameras[ims[n].camera_id].calibration_matrix() - c['K'][i]))))
        assert pose_error == k_error == 0.
        link_copy(src, BUNDLE / 'scene/images' / names[n])
        idx = int(Path(n).stem)
        mapping.append({'image_index': i, 'name': names[n], 'source_image_name': n,
                        'capture_index': idx, 'side': n.split('/')[0], 'timestamp': frames[idx].name,
                        'sha256': sha(src)})
        views.append({'name': names[n], 'source_image_name': n, 'capture_index': idx,
                      'width': 1440, 'height': 1080, 'K': c['K'][i].tolist(),
                      'camera_to_world': c['poses'][i].tolist(), 'world_to_camera': E.tolist()})
    with (BUNDLE / 'scene/image_mapping.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(mapping[0]))
        writer.writeheader()
        writer.writerows(mapping)
    np.savez_compressed(BUNDLE / 'scene/cameras.npz', names=np.array(list(names.values())),
                        source_names=c['names'], poses=c['poses'], K=c['K'], scale=c['scale'])
    write_json(BUNDLE / 'scene/cameras.json', {
        'sequence': '01-26-15-41-24', 'units': 'meters', 'convention': 'OpenCV +x right, +y down, +z forward',
        'poses': 'camera_to_world', 'images': 'Already undistorted, no additional distortion',
        'flat_names_only': True, 'views': views})
    binary_error = export_classic_colmap(rec, names)
    print('CAMERAS_VERIFIED', pose_error, k_error, binary_error, flush=True)

    for src, dst in [(FINAL, 'models/final_rgb_surface.ply'), (GLB, 'models/final_rgb_surface.glb'),
                     (BASE, 'models/baseline_rgb_graphcut.ply')]:
        link_copy(src, BUNDLE / dst)
    for name in ['current_RGB_model_3views.png', 'current_RGB_model_detail.png']:
        link_copy(ROOT / 'reports/mentor_summary_20261212' / name, BUNDLE / 'previews' / name)

    seed_path = BUNDLE / 'initialization/mesh_seed_200k.ply'
    seed_path.parent.mkdir(parents=True, exist_ok=True)
    if not seed_path.exists():
        mesh = o3d.io.read_triangle_mesh(str(FINAL))
        assert len(mesh.triangles) == 13252670
        assert mesh.has_vertex_colors()
        o3d.utility.random.seed(20261213)
        mesh.compute_triangle_normals()
        cloud = mesh.sample_points_uniformly(number_of_points=200000, use_triangle_normal=True)
        assert cloud.has_colors() and cloud.has_normals()
        assert o3d.io.write_point_cloud(str(seed_path), cloud, write_ascii=False)
        print('MESH_SEED_WRITTEN', len(cloud.points), flush=True)
    cloud = o3d.io.read_point_cloud(str(seed_path))
    assert len(cloud.points) == 200000 and cloud.has_colors() and cloud.has_normals()

    (BUNDLE / 'README_KO.md').write_text(README)
    (BUNDLE / 'tools').mkdir(exist_ok=True)
    for name, content in [('validate_bundle.py', VALIDATE_TOOL), ('prepare_2dgs_scene.py', PREPARE_TOOL),
                          ('render_mesh_targets.py', RENDER_TOOL)]:
        compile(content, name, 'exec')
        (BUNDLE / 'tools' / name).write_text(content)
    r = json.loads((ROOT / 'experiments/rgb_hole_revisit_20261211/final_record.json').read_text())
    write_json(BUNDLE / 'records/evaluation_summary.json', {
        'method': 'Retained RGB-only mesh; LiDAR evaluation only',
        'common_evaluation': r['FoV_results']['baseline']['all'],
        'metric_note': 'clipped1m_missing1m_cm is a capped ray score, not uncapped MAE or completeness',
        'independent_test': False, 'LiDAR_provided_in_bundle': False,
        'status': 'Large missing areas not all accurately recovered; earlier retained model remains selected'})
    for src, out in [(ROOT / 'experiments/rgb_surface_recovery_20261204/models/precise_full_edge_50/reconstruction.json', 'final_construction.json'),
                     (ROOT / 'experiments/rgb_major_recovery_20261124/models/isotropic_rgb_graphcut/reconstruction.json', 'baseline_construction.json')]:
        value = json.loads(src.read_text())
        # Keep provenance, replace this computer's absolute project path with a relative reference.
        value = json.loads(json.dumps(value).replace(str(ROOT) + '/', 'project:/'))
        write_json(BUNDLE / 'records' / out, value)
    write_json(BUNDLE / 'records/package_validation.json', {
        'image_count': 88, 'capture_count': 44, 'image_width': 1440, 'image_height': 1080,
        'camera_count': 2, 'sparse_point_count': rec.num_points3D(),
        'max_source_pose_difference': pose_error, 'max_source_K_difference': k_error,
        'max_classic_colmap_roundtrip_pose_difference': binary_error,
        'original_mesh_transformed': False, 'image_pixels_changed': False,
        'mesh_seed_points': 200000, 'mesh_seed_is_trained_2dgs': False,
        'LiDAR_or_weights_included': False})
    write_json(BUNDLE / 'manifest.json', {
        'created_KST': '2026-12-13', 'sequence': '01-26-15-41-24', 'purpose': 'Student hall RGB geometry handoff for teammate 2DGS experiments',
        'selected_model': 'models/final_rgb_surface.ply', 'triangles': 13252670,
        'source_sha256': sha(FINAL), 'mesh_GLB_sha256': sha(GLB),
        'source_model_unchanged': True, 'camera_gauge_unchanged': True,
        'included_RGB': 88, 'capture_times': 44, 'undistorted': True,
        'reconstruction_LiDAR_input': False, 'LiDAR_files_included': False,
        '2dgs_training_performed_in_this_handoff': False,
        'reference': 'Kim and Baek, Pixel-aligned RGB-NIR Stereo Imaging and Dataset for Robot Vision, CVPR 2025',
        'repository': 'https://github.com/KyungHwanBaek/Research2',
        'publication_note': 'Working collaborator bundle; original dataset RGB not automatically authorized for public redistribution'})
    files = sorted(p for p in BUNDLE.rglob('*') if p.is_file() and p.name != 'checksums.sha256')
    (BUNDLE / 'checksums.sha256').write_text(''.join(f'{sha(p)}  {p.relative_to(BUNDLE).as_posix()}\n' for p in files))
    print('FILES_PREPARED', len(files) + 1, flush=True)
    # A single downloadable archive; large payloads remain outside normal Git commits.
    dest = OUT / 'student_hall_RGB_2DGS_handoff.zip'
    with zipfile.ZipFile(dest, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=3, allowZip64=True) as z:
        for p in sorted(BUNDLE.rglob('*')):
            if p.is_file():
                z.write(p, 'student_hall_rgb_handoff/' + p.relative_to(BUNDLE).as_posix())
    with zipfile.ZipFile(dest) as z:
        assert z.testzip() is None
    write_json(OUT / 'archive_manifest.json', {'archive': dest.name, 'bytes': dest.stat().st_size,
               'sha256': sha(dest), 'zip_CRC_check': 'passed', 'files': len(files) + 1})
    print('ARCHIVE_VERIFIED', dest, dest.stat().st_size, flush=True)


if __name__ == '__main__':
    main()
