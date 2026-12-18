# 학생회관 RGB 복원 결과물

**최종 공동 제출본 및 추가 실험 기록:** [2026-12-18 완료 아카이브](../FINAL_ARCHIVE_20261218.md) · [Release](https://github.com/KyungHwanBaek/Research2/releases/tag/research-complete-20261218)

최종 모델, 작업용 원본, 결과 사진과 실험 보고서를 아래에서 받을 수 있음.
큰 파일은 GitHub Release에 있고 비교 그림은 이 저장소에서 바로 확인할 수 있음.

| 필요한 자료 | 다운로드 | 내용 |
|---|---|---|
| 최종 3D 모델만 | [student_hall_final_RGB.glb](https://github.com/KyungHwanBaek/Research2/releases/download/rgb-handoff-20261213/student_hall_final_RGB.glb) | 현재 채택한 RGB 모델. 사진에서 가져온 vertex color 포함. 약 280MB |
| 모델을 이어서 수정할 자료 | [mesh·camera·RGB scaffold ZIP](https://github.com/KyungHwanBaek/Research2/releases/download/rgb-handoff-20261213/student_hall_rgb_artifacts_20261213.zip) | 원본 PLY, 같은 geometry의 GLB, 이전 RGB mesh, dense RGB points, 동일 좌표의 camera/COLMAP. 약 495MB |
| 각 시도의 결과 사진 | [RGB_reconstruction_result_images.zip](https://github.com/KyungHwanBaek/Research2/releases/download/rgb-handoff-20261213/RGB_reconstruction_result_images.zip) | 실제 3D render·확대 비교·거리 오차 그림 62개와 설명. 약 36MB |
| 실험 과정과 결과 설명 | [RGB_reconstruction_report_20261213.docx](https://github.com/KyungHwanBaek/Research2/releases/download/rgb-handoff-20261213/RGB_reconstruction_report_20261213.docx) | 실험 흐름·결과 그림·방법·한계를 정리한 9페이지 Word. 약 20MB |
| 11월 24~25일 빈 영역 보완 모델 | [보완 모델·회전 비교 ZIP](https://github.com/KyungHwanBaek/Research2/releases/download/rgb-handoff-20261213/student_hall_hole_completion_comparison.zip) | 당시 보완 후보 2개와 기준 RGB 모델, 브라우저 비교 뷰어. 약 101MB · [파일명·사용 안내](HOLE_COMPLETION_20261124.md) |

GLB는 Blender 등에서 열어 회전·확대해 확인할 수 있음. 이 GLB는 학습된 Gaussian 파일이 아니라 triangle mesh임.
현재 최종 모델의 원본 PLY와 GLB는 같은 geometry이며 13,252,670 triangles를 포함함.
mesh·camera·RGB scaffold ZIP은 저장소 root에서 상대 경로를 유지해 추출함. 기존 파일이 있으면 먼저 hash를 비교할 것.

## 11월 24~25일 빈 영역 보완 후보

당시 RGB graph-cut의 빈 영역을 줄이려 만든 두 후보도 별도로 공유함.
위 ZIP을 풀고 `compare_holes.html` 또는 `compare_large_holes.html`을 브라우저에서 열면
기준 모델과 보완 후보의 전체 geometry를 나란히 회전해 볼 수 있음.
일부 구멍이 줄었지만 다른 곳의 오차가 커져 최종 모델로 유지하지 않은 비교 후보임.
실험 날짜, 원래 파일명과 개별 GLB 다운로드는 [빈 영역 보완 모델 안내](HOLE_COMPLETION_20261124.md)에 정리했음.

## 현재 유지한 최종 모델

실제 파일을 렌더링한 전체 형상과 촬영 시점임.

![최종 RGB 모델의 전체 형상과 실제 촬영 시점](../../reports/rgb_research_figures/current_RGB_model_3views.png)

왼쪽은 RGB vertex color, 오른쪽은 같은 모델에서 색을 뺀 geometry임.

![같은 최종 모델의 색상과 geometry 비교](../../reports/rgb_research_figures/current_RGB_model_detail.png)

## 개선 과정과 비교 결과

RGB 기준 depth 보정과 weighted TSDF를 적용했던 단계의 비교 예시임.
위 최종 모델의 그림과는 별도의 중간 실험 그림임.

![기존 RGB 표면과 보정·weighted TSDF 실험 비교](../../reports/rgb_research_figures/RGB_surface_before_after.png)

여러 depth source와 fusion 조건도 비교했음. 모든 후보를 최종 결과로 채택한 것은 아님.

![Fusion 조건 비교](../../reports/rgb_research_figures/fusion_geometry.png)

빈 영역의 boundary 기반 보완도 시험했으나 큰 빈 영역을 모두 정확히 복원하는 데에는 이르지 못했음.

![빈 영역 보완 실험 비교](../../reports/rgb_research_figures/void_surface_comparison.png)

## 결과 해석과 재실행

최종 모델의 동일 장면 development ray score는 36.587cm임. 거리 오차에 1m cap을 두고
표면이 없는 관측에는 1m penalty를 주는 값이며, 무제한 평균 오차나 복원률은 아님.
기존 장면에서 반복 확인한 값이므로 다른 공간의 성능을 뜻하지 않음.
결과 사진 ZIP에는 채택하지 않은 후보와 실패한 시도도 포함되어 있음.

- [새 공간의 RGB로 실행할 코드](../../reusable/rgb_reconstruction/START_HERE.md)
- [학생회관 입력 복원·artifact 사용 안내](../RGB_HANDOFF_20261213.md)
- [시기별 실험 기록](../../reports/rgb_experiments/)
- [Release의 모든 다운로드](https://github.com/KyungHwanBaek/Research2/releases/tag/rgb-handoff-20261213)

원본 RGB와 외부 pretrained weights는 이 결과 다운로드에 포함하지 않았음. 위 실행 안내에 별도 준비 방법을 기록했음.
