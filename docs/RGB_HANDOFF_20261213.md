# RGB 복원 연구 코드 인계 — 2026-12-13

새 공간의 RGB로 실행할 때는 [reusable/rgb_reconstruction/START_HERE.md](../reusable/rgb_reconstruction/START_HERE.md)부터 읽으면 됨.
학생회관 완성 mesh를 다른 장소에 사용하는 것이 아니라, 새 사진에서 camera와 geometry를 새로 계산하는 코드임.

## 친구가 먼저 받을 것

```bash
git clone https://github.com/KyungHwanBaek/Research2.git
cd Research2
```

- **새 공간 실행:** `reusable/rgb_reconstruction/`의 `run.py`, `common.py`, `preserve_edges.py`, requirements와 설명서.
- **실제 연구 원본:** `scripts/rgb_*.py`, `scripts/mentor_metric_*.py`, `scripts/final_rgb_*.py` 등. 원래 학생회관 폴더 구조를 가정하는 파일이 많으므로 새 공간에 바로 실행할 entry point와 구분해야 함.
- **실험 결과·설정:** `reports/rgb_experiments/`의 시기별 JSON·요약과 `reports/rgb_research_figures/`의 비교 그림.
- **완성 모델·camera·RGB scaffold:** [Release 다운로드](https://github.com/KyungHwanBaek/Research2/releases/tag/rgb-handoff-20261213)의 `student_hall_rgb_artifacts_20261213.zip`.

## 새 공간에서 실행하는 흐름

`새 RGB → COLMAP → MapAnything → RGB anchor depth 보정 → weighted TSDF → RGB vertex-color mesh → 친구 2DGS 초기화`

scene 경로와 사진 수를 인자로 받을 수 있게 정리했음. 기본 anchor는 sparse COLMAP observations임.
원래 최종 모델의 RoMa dense-track BA와 dense scaffold 생성 전체를 한 명령으로 옮긴 완전 재현본은 아님.
별도 RGB-only dense scaffold가 있으면 선택적인 edge preservation을 적용할 수 있음.
외부 모델 가중치·MapAnything source·COLMAP binary는 직접 설치해야 함.
실제로 수행한 portability 검증과 미실행 항목은 `reusable/rgb_reconstruction/VALIDATION.json`에 명시함.
다른 장소에서 더 정확해진다는 결과를 얻은 상태는 아님.

## 기존 학생회관 결과를 확인하거나 이어서 작업할 때

Release ZIP은 **이 저장소 root에서** 풀면 `experiments/` 아래의 기존 상대 경로로 파일이 복원됨.
기존 파일이 있다면 덮어쓰지 말고 먼저 SHA256을 비교할 것.

| 내용 | 저장소 root 기준 경로 |
|---|---|
| 현재 유지한 최종 mesh | `experiments/rgb_surface_recovery_20261204/models/precise_full_edge_50/surface.ply` |
| 같은 geometry의 GLB | `experiments/rgb_surface_recovery_20261204/deliverables/RGB_reconstruction_balanced.glb` |
| 비교용 이전 RGB scaffold | `experiments/rgb_major_recovery_20261124/models/isotropic_rgb_graphcut/surface.ply` |
| RGB에서 직접 구한 dense points | `experiments/rgb_major_recovery_20261124/isotropic_geometry/points_s1_v0.06.ply` |
| 이 모델과 같은 좌표의 camera | `experiments/rgb_major_recovery_20261124/multitrack/isotropic/cameras.npz` |
| 원래 RGB COLMAP model | 같은 폴더의 `sparse/` |

최종 mesh는 13,252,670 triangles이며 RGB vertex color가 있음. UV texture atlas나 학습된 2DGS 파일은 아님.
meter-scale은 RGB stereo baseline에서 얻었고 LiDAR는 개발 평가에만 사용함.
평가 점수 36.587cm는 1m cap·누락 벌점을 포함한 ray score이며 실제 무제한 평균 오차가 아님.
큰 빈 영역을 모두 정확히 복원한 상태도 아님.

원본 RGB는 저장소·Release에 재배포하지 않았음. 공식 공개 sequence `01-26-15-41-24`를 별도로 받음.

- https://huggingface.co/datasets/DivisonOfficer/Pixel-aligned_RGB-NIR_stereo_dataset
- https://divisonofficer.github.io/project_page_Pixel_aligned_RGB_NIR_Stereo/

공식 archive를 추출해 timestamp 폴더와 `calibration.npz`를 준비한 뒤 아래 명령으로 당시 입력 RGB 96장을 복원할 수 있음.
그중 최종 camera에 연결된 88장이 최종 복원에 사용되었음. 이 명령은 LiDAR를 읽지 않음.

```bash
python scripts/restore_student_hall_inputs.py --dataset data/extracted/01-26-15-41-24
```

`docs/student_hall_rgb_input_manifest.json`의 decoded-pixel SHA256과 일치하는지 확인함.
이후 camera file의 이름과 `sfm_full/images/left, right`를 대응시키면 됨.

## 올리지 않은 중간 자료

원본 데이터 전체, 외부 pretrained weights, 가상환경, 수십 GB의 depth/matching 중간 cache,
문서 render 중복본·cleanup inventory는 포함하지 않았음.
과거 모든 실험을 clone 한 번으로 재현하는 bundle은 아니며 필요한 자료·경로는 각 원본 script와 기록에 남겼음.
새 공간의 실행 경로는 별도의 `reusable/` 설명을 따르고, 연구 결과를 비교할 때는 동일 scene·camera·metric 조건을 유지해야 함.
