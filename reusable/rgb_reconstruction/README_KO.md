# 새 공간의 RGB 사진으로 실행하는 복원 코드

학생회관 완성 모델을 다른 장소에 끼워 넣는 패키지가 아님.
새 공간의 RGB를 입력하고 그 공간의 카메라·depth·색상 있는 mesh를 새로 계산하는 실행 코드임.
그 결과를 친구의 2DGS code에 넘길 수 있게 COLMAP 형식도 export함.

## 무엇을 옮겼는가

```
새 RGB 사진
  → COLMAP camera/SfM
  → MapAnything depth (RGB camera를 이용해 window 좌표 정렬)
  → RGB SfM anchors로 depth 보정
  → weighted TSDF로 RGB 색상이 있는 mesh 생성
  → COLMAP scene + mesh point initialization을 친구의 2DGS에 전달
```

이 중 RGB anchor 보정, 중첩 window 정렬·융합, 거리·RGB 관측에 따른 TSDF 가중,
선택적인 RGB 모서리 보존이 학생회관에서 직접 작성했던 후처리의 핵심임.
MapAnything·COLMAP·TSDF 자체를 새로 발명하거나 새 network를 학습한 것은 아님.

이 실행본은 기존 연구 코드를 새 scene에도 넣을 수 있게 정리한 adaptation임.
학생회관의 모든 실험을 자동 재현하거나 같은 성능을 보장하는 프로그램은 아님.
특히 당시의 RoMa dense correspondence → multi-track BA → dense RGB scaffold 생성은
여러 실험에 연결되어 있어 이 간단 실행본에서는 자동 실행하지 않음.
기본 실행본의 anchor는 COLMAP의 신뢰할 수 있는 sparse observations임.
별도 RGB-only dense scaffold가 있다면 `preserve_edges.py`에서 마지막 모서리 보존을 적용할 수 있음.
당시 실행한 원본 코드는 저장소의 `../../scripts/`에 보존했음.
그 원본은 학생회관 고정 경로를 포함한 연구 기록이므로 직접 실행 entry point로 사용하지 말 것.

## 준비

Python 3.12 환경을 권장함. Windows/Linux CUDA 환경에서는 친구가 사용하는 PyTorch 환경에
아래 dependencies와 MapAnything를 추가하는 방법이 가장 간단함.

```bash
python -m pip install -r requirements.txt
git clone https://github.com/facebookresearch/map-anything.git external/map-anything
git -C external/map-anything checkout 3d10cf7a3016fc0f9bb13a071ee66c47b10be0d9
python -m pip install -e external/map-anything
```

torch·torchvision은 실행 장치에 맞게 먼저 설치해야 함. 외부 가중치는 이 ZIP에 없음.
MapAnything의 research weights를 사용하려면 접근·license 조건을 확인하고 내려받아야 함.
`--weights`에는 로컬 checkpoint 폴더 또는 사용 권한이 있는 Hugging Face model ID를 넣음.
다른 model ID·revision은 예측과 dependencies가 달라질 수 있음.
COLMAP CLI는 사진에서 SfM을 새로 하거나 distorted camera를 undistort할 때 필요함.
이미 PINHOLE/SIMPLE_PINHOLE COLMAP model과 matching undistorted 사진이 있으면 prepare에서 CLI를 호출하지 않음.

## 1. 다른 공간의 COLMAP camera 준비

친구가 이미 그 공간의 COLMAP을 실행했다면 그 결과를 바로 사용함.
없으면 새 RGB로 아래를 실행함. 아래 path들은 예시이므로 자기 사진 경로로 바꿔야 함.

```bash
python run.py sfm --images /data/new_place/photos --output /data/new_place/sfm
```

`sfm/selection.json`에서 가장 많이 연결된 component의 경로를 확인함.
여러 component가 생겨도 자동으로 같은 공간에 합치지 않음.
한 folder에 동일한 장면을 여러 방향에서 촬영한, 겹치는 영역이 충분한 사진이 필요함.
흐리거나 시점 이동이 거의 없는 사진은 SfM 자체가 실패할 수 있음.
기본 COLMAP automatic reconstruction은 capture rig의 알려진 baseline을 자동 고정하지 않음.
정확한 stereo meter-scale이 필요하면 친구의 calibrated stereo SfM 결과를 사용하는 것이 좋음.

```bash
python run.py prepare --model /data/new_place/sfm/sparse/0 --images /data/new_place/photos --work /data/new_place/work
```

model의 카메라가 distorted면 COLMAP image_undistorter로 사진과 camera를 함께 바꿈.
그 후 이미 등록된 사진만 가져오고, 이름이 겹치지 않는 flat file name으로 정리함.
source 이미지·model은 수정하지 않음. 기존 output이 있으면 덮어쓰지 않고 중단함.

### 실제 meter 단위가 확보된 경우

calibrated stereo 등 RGB 쪽 근거로 이미 meter 단위가 확보된 model만 `--metric`을 지정함.
필요한 known scale이 있을 때만 `--world-scale`을 지정함. camera translation과 sparse points를 같이 바꿈.
평가용 LiDAR로 scale을 맞추는 용도로 사용하지 말 것.

```bash
python run.py prepare --model /data/new_place/metric_sparse --images /data/new_place/undistorted --work /data/new_place/work --metric
```

일반 monocular SfM만 실행했다면 실제 meter 단위가 보장되지 않음.
아래 fusion 거리는 그 경우 모두 COLMAP scene units로 해석해야 함.
MapAnything가 metric depth를 예측하더라도 이 실행본은 RGB COLMAP gauge에 정렬하므로
최종 결과가 자동으로 실제 meter가 된다고 주장하지 않음.

## 2. 새 사진에서 MapAnything depth 계산

```bash
python run.py map --work /data/new_place/work --map-repo external/map-anything --weights /models/map-anything --device auto --window 8 --stride 4
```

여러 사진을 중첩 window로 추론하고, window 전체에 하나의 Sim(3)를 적용해
RGB COLMAP camera 좌표로 옮김. 개별 사진의 pose만 따로 바꿔 points를 섞지 않음.
그 뒤 해당 camera로 depth를 다시 투영하고 중복 window의 예측을 median으로 합침.
camera center가 거의 같은 경우 scale을 계산할 수 없어 명시적으로 중단함.
image name 순서가 촬영 경로 순서와 비슷할수록 window 구성이 자연스러움.
메모리가 부족하면 `--window 4 --stride 2`로 줄여볼 수 있음.
CUDA, MPS, CPU 중 사용 가능한 장치를 선택하며 CPU는 매우 느릴 수 있음.
이 MapAnything fp32 checkpoint는 4GB GPU에는 크므로 `auto`는 CUDA 총 메모리 10GB 미만이면
CPU 또는 MPS를 선택함. 작은 GPU에서 2DGS가 실행된다고 MapAnything도 같은 메모리로 실행되는 것은 아님.
장치 선택을 바꾸려면 `--device cpu/cuda/mps`를 직접 지정할 수 있음.

RGB sparse depth를 model 입력에도 넣는 실험을 하려면 새 work에서
`--condition sparse`를 추가함. 이는 선택 실험이며 기본 설정은 `none`임.
같은 work에서 inference 설정을 바꿔 덮어쓰는 방식은 지원하지 않음.

## 3. RGB 기준으로 depth 보정

```bash
python run.py correct --work /data/new_place/work
```

COLMAP 점 중 reprojection error 1.5px 이하·track observations 4개 이상인 점만 기본 anchor로 사용함.
inverse-depth의 scale/offset을 robust fitting하고, 사진 색상과 pixel 거리를 고려한 local correction을 시험함.
RGB point-ID로 나눈 내부 확인 점에서 local correction이 더 나쁠 때는 global correction만 사용함.
실제로 RGB 관측이 있는 pixel에서는 그 depth를 우선함.
anchor가 부족한 사진에서는 보정했다고 처리하지 않고 원래 예측을 유지하며 기록을 남김.

이 내부 relative residual은 실제 표면 오차나 독립 test 정확도가 아님.
model이 RGB camera와 얼마나 일관되는지 확인하는 개발용 진단임.
기본 실행에서는 LiDAR·다른 센서 depth·학생회관 데이터에 접근하지 않음.

## 4. 색상이 있는 mesh 생성

다음 값은 meter 단위인 수십 m 규모 실외 공간의 출발점 예시임.
새 공간의 크기와 좌표 단위에 따라 직접 조정해야 하며 최적값이 아님.

```bash
python run.py fuse --work /data/new_place/work --output /data/new_place/uniform_mesh --depth-source raw --voxel 0.06 --trunc 0.8 --near 6 --far 12 --max-depth 45
python run.py fuse --work /data/new_place/work --output /data/new_place/weighted_mesh --depth-source corrected --weighted --voxel 0.06 --trunc 0.8 --near 6 --far 12 --max-depth 45
```

`surface.ply`가 geometry·normal·RGB vertex color를 포함한 결과임.
weighted 설정은 가까운 예측과 직접 계산한 RGB 관측을 TSDF에 더 높은 횟수로 적분함.
가중을 연속적인 학습 confidence로 예측한 것은 아님.
TSDF는 같은 3D voxel의 signed distance를 통합하므로 camera마다 다른 거리값을 그대로 평균내는 연산과 다름.
면이 매끈해져도 계단 edge가 둥글어지거나 틀린 면이 이어질 수 있음.

위 두 명령은 depth 보정과 가중의 효과가 같이 달라지는 종합 before/after임.
변수별 효과를 보려면 `raw+weighted`, `corrected+uniform`도 같은 거리 설정으로 실행해
4가지 조합을 비교해야 함. output folder는 각각 다르게 지정함.

## 5. 친구의 2DGS에 전달

```bash
python run.py export-2dgs --work /data/new_place/work --mesh /data/new_place/weighted_mesh/surface.ply --output /data/new_place/2dgs_mesh_init
```

결과에는 새 공간의 `images/`와 `sparse/0/{cameras.bin,images.bin,points3D.bin,points3D.ply}`가 들어감.
`points3D.ply`는 새 mesh에서 샘플링한 200,000개의 RGB 초기화 점임.
mesh를 빼고 실행하면 원래 sparse 초기화로 비교할 수 있음.
기존 2DGS code에 이 folder를 scene path로 넘기면 됨.

```bash
python train.py -s /data/new_place/2dgs_mesh_init -m /data/new_place/2dgs_run -r 2
```

위 train.py는 친구의 2DGS 저장소 안에서 실행할 예시임. 이 패키지 자체에는 Gaussian 학습 code가 없음.
mesh seed는 초기값일 뿐 학습 중 geometry를 고정하는 constraint는 아님.
친구가 추가한 depth/normal loss나 color optimization은 친구 code에서 별도로 연결해야 함.
mesh와 camera가 다른 좌표계를 사용하면 초기화가 틀어지므로 함께 변환해야 함.
RGB split을 나눌 때는 같은 촬영의 좌우 사진을 함께 나누고,
geometry 계산에 평가 사진이 포함되었는지도 따로 기록해야 함.

## 선택: RGB scaffold에 근거한 모서리 보존

아래는 dense RGB points와 별도 RGB-only scaffold mesh가 있을 때만 사용할 수 있음.
단순 sparse point cloud를 dense scaffold인 것처럼 사용하면 의도와 달라짐.
모든 입력은 동일 좌표계여야 함.

```bash
python preserve_edges.py --mesh /data/new_place/weighted_mesh/surface.ply --rgb-scaffold /data/new_place/rgb_scaffold.ply --rgb-points /data/new_place/dense_rgb_points.ply --output /data/new_place/edge_mesh --sample-voxel 0.1 --density-radius 0.4 --point-radius 0.2 --scaffold-radius 0.35 --strength 0.5
```

PCA curvature·점 밀도로 RGB 관측이 충분한 edge 주변만 선택하고 scaffold 쪽으로 약하게 이동시킴.
계단 template를 임의로 삽입하거나 LiDAR에 맞추는 기능이 아님.
새 공간에서는 이 변경이 더 좋은지 반드시 원본 mesh와 비교해야 함.

## 재현·검증 범위

`VALIDATION.json`에 실제 수행한 검사를 기록함.
이 패키지는 학생회관에서 사용한 기존 RGB camera·cached predictions로 scene import,
depth 보정, fusion, 2DGS export를 확인하는 방식으로 검증함.
새 공간의 사진은 아직 제공받지 않았으므로 다른 공간의 복원 성능이 검증되었다고 말할 수 없음.
새 wrapper의 fresh MapAnything inference·raw-photo SfM·친구 GPU 2DGS 학습은 실행 여부를
검증 기록에서 따로 확인해야 함. 외부 도구 설치와 실제 장치 compatibility는 실행 환경에 따라 달라짐.

빈 영역 완전 복원, photorealistic texture atlas, 실제 meter 정확도 향상을 보장하지 않음.
학생회관의 36.59cm development score는 이 패키지를 다른 공간에서 실행한 결과가 아님.
실패 시 `logs/`, 각 단계 JSON, model hash를 함께 남겨야 비교가 가능함.

## 출처

- COLMAP: https://github.com/colmap/colmap
- MapAnything: https://github.com/facebookresearch/map-anything
- Open3D TSDF: https://www.open3d.org/docs/release/tutorial/pipelines/rgbd_integration.html
- 2DGS loader 참고: https://github.com/hbb1/2d-gaussian-splatting
- 기존 학생회관 연구: https://github.com/KyungHwanBaek/Research2

이 코드 폴더에는 원 데이터·학생회관 완성 mesh·외부 source checkout·network weights를 넣지 않았음.
작성한 wrapper와 후처리 코드, 실행 설명, 관련 원본 연구 스크립트만 포함함.
외부 데이터·모델·코드는 각 원저작자의 license와 인용 조건을 따름.
