# 학생회관 빈 영역 보완 모델 — 2026년 11월 24~25일

RGB graph-cut 모델의 빈 영역을 보완했던 두 후보를 내려받아 회전·확대해 볼 수 있음.
11월 24일 실험에서 생성하고 25일 새벽에 정리한 결과이며, 2026년 12월 14일에 GitHub Release에 추가했음.
폴더와 파일명의 `20261124`는 실험 묶음의 날짜임.

## 친구에게 전달할 파일

**[모델 3개와 비교 뷰어 ZIP 받기 — 약 101MB](https://github.com/KyungHwanBaek/Research2/releases/download/rgb-handoff-20261213/student_hall_hole_completion_comparison.zip)**

압축을 풀면 `hole_completion/` 폴더가 생김. 다음 HTML을 Chrome 또는 Safari에서 열면 됨.
별도 설치나 서버 실행 없이 작동하며, 모델 데이터와 뷰어 코드가 HTML에 포함되어 있음.

- `compare_holes.html`: 왼쪽은 기준 RGB graph-cut, 오른쪽은 기존 RGB 점까지 통합한 빈 영역 보완 후보.
- `compare_large_holes.html`: 왼쪽은 같은 기준 모델, 오른쪽은 큰 빈 영역용 보완 후보.

드래그로 회전, 휠로 확대, 오른쪽 드래그로 이동함. 회전·확대 연동과 회색 형상 표시를 지원함.
표시용 축소나 파편 제거 없이 전체 삼각형을 표시함.
각 모델을 개별 중심과 크기에 맞춰 보여주므로, 이 화면은 형태 비교용이며 좌표 정합·오차 측정 도구는 아님.
GLB 파일은 Blender 등에서도 직접 열 수 있음.

## 모델 이름과 출처

| 모델 | 다운로드 | 삼각형 | 당시 원래 이름 |
|---|---|---:|---|
| 큰 빈 영역용 보완 후보 | [04_large_void_completion_2026-11-24.glb](https://github.com/KyungHwanBaek/Research2/releases/download/rgb-handoff-20261213/04_large_void_completion_2026-11-24.glb) | 933,107 | `dp2_l_960_w8_anchor_strict_graphcut.glb` |
| RGB 점 통합·빈 영역 보완 후보 | [05_local_gap_completion_2026-11-24.glb](https://github.com/KyungHwanBaek/Research2/releases/download/rgb-handoff-20261213/05_local_gap_completion_2026-11-24.glb) | 969,856 | `dp2_l_960_w8_anchor_strict_jointgraph.glb` |
| 비교 기준 RGB graph-cut | ZIP 안의 `02_RGB_graphcut_2026-11-24.glb` | 666,228 | `isotropic_rgb_graphcut/surface.ply`에서 전체 geometry를 GLB로 변환 |

두 보완 GLB는 당시 파일을 이름만 바꿔 공유한 사본임. geometry·vertex color·node transform을 변경하지 않았음.
이번 공유 과정에서 reconstruction을 다시 실행하지 않았음.

원래 프로젝트의 결과 경로는 다음과 같음. 아래 두 GLB·PLY 경로는 당시 로컬 결과의 출처를 설명하며,
Git clone 시 해당 대형 파일이 자동으로 포함되는 경로는 아님. 실제 파일은 위 Release에서 받음.

```text
outputs/rgb_prior_completion_20261124/dp2_l_960_w8_anchor_strict_graphcut.glb
outputs/rgb_prior_completion_20261124/dp2_l_960_w8_anchor_strict_jointgraph.glb

experiments/rgb_prior_completion_20261124/models/dp2_l_960_w8_anchor_strict_graphcut/surface.ply
experiments/rgb_prior_completion_20261124/models/dp2_l_960_w8_anchor_strict_jointgraph/surface.ply
```

## 어떤 보완을 했나

Depth Pro 2 L의 RGB 예측 깊이를 RGB anchor에 맞춰 보정한 뒤 graph-cut으로 표면을 생성했음.
두 번째 후보는 기존 RGB 점도 함께 통합했음. 관련 연구 코드는
[`rgb_prior_fuse.py`](../../scripts/rgb_prior_fuse.py),
[`rgb_prior_depth_graph.py`](../../scripts/rgb_prior_depth_graph.py),
[`rgb_prior_catalog.py`](../../scripts/rgb_prior_catalog.py)에 있음.

이 두 후보의 복원에는 RGB와 pretrained RGB prior를 사용했음. NIR·LiDAR는 복원 입력으로 사용하지 않았으며,
LiDAR는 동일 장면의 개발 평가에만 사용했음.
구멍 일부가 줄었지만 다른 곳의 오차가 커지는 절충이 있어 현재 최종 유지 모델로 채택하지 않았음.
큰 빈 영역을 모두 정확히 복원한 결과나 다른 장소에서 검증된 성능으로 해석하면 안 됨.

이 모델들은 12월 4일 TSDF 모델인 `student_hall_final_RGB.glb`와 별도 결과임.
현재 모델을 같은 화면에서 보려면 [기존 최종 GLB](https://github.com/KyungHwanBaek/Research2/releases/download/rgb-handoff-20261213/student_hall_final_RGB.glb)를 별도로 받고,
비교 화면의 GLB 열기로 선택하면 됨. 현재 TSDF 모델은 이 추가 ZIP에 중복 포함하지 않았음.

파일 무결성은 [SHA256 목록](https://github.com/KyungHwanBaek/Research2/releases/download/rgb-handoff-20261213/hole_completion_SHA256SUMS.txt)과
[`hole_completion_downloads.json`](hole_completion_downloads.json)에서 확인할 수 있음.

[전체 결과물 안내로 돌아가기](README.md)
