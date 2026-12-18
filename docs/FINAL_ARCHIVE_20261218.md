# 연구 완료 아카이브 — 2026-12-18

학생회관 사진 기반 3D 복원 과제의 최종 제출본과 실험 기록을 보존했습니다.
업로드 날짜이며, 개별 실험 날짜는 원래 파일명과 실험 기록을 따릅니다.

## 최종 제출본과 추가 보존 자료

[완료 Release](https://github.com/KyungHwanBaek/Research2/releases/tag/research-complete-20261218)

| 내용 | 파일 | 크기 |
|---|---|---|
| 최종 공동 제출 보고서 · Word | [Research2_Final_Report_20261218.docx](https://github.com/KyungHwanBaek/Research2/releases/download/research-complete-20261218/Research2_Final_Report_20261218.docx) | 8.7 MB |
| 최종 공동 제출 보고서 · PDF | [Research2_Final_Report_20261218.pdf](https://github.com/KyungHwanBaek/Research2/releases/download/research-complete-20261218/Research2_Final_Report_20261218.pdf) | 1.2 MB |
| 실험 설정·평가 수치·결과 그림·코드·환경 버전 | [Research2_experiment_records_20261218.zip](https://github.com/KyungHwanBaek/Research2/releases/download/research-complete-20261218/Research2_experiment_records_20261218.zip) | 721.7 MB |
| 초기 OpenMVS GLB 및 과거 GLB·Splat | [Research2_historical_models_20261218.zip](https://github.com/KyungHwanBaek/Research2/releases/download/research-complete-20261218/Research2_historical_models_20261218.zip) | 17.6 MB |
| 보고서 원본 그림·작성 코드·초안·공유 뷰어 제작 코드 | [Research2_report_materials_20261218.zip](https://github.com/KyungHwanBaek/Research2/releases/download/research-complete-20261218/Research2_report_materials_20261218.zip) | 112.3 MB |
| 시기별 RGB 모델 3개와 브라우저 비교 뷰어 | [student_hall_models_comparison.zip](https://github.com/KyungHwanBaek/Research2/releases/download/research-complete-20261218/student_hall_models_comparison.zip) | 179.4 MB |

Release의 `SHA256SUMS.txt`와 [파일별 SHA-256·크기 목록](results/final_archive_20261218.json)으로 다운로드를 확인할 수 있습니다.
완성된 제출 보고서는 별도 DOCX/PDF입니다. 보고서 자료 ZIP의 초안은 최종 제출본과 구분합니다.

## 3D 모델

- [최종 RGB mesh · student_hall_final_RGB.glb](https://github.com/KyungHwanBaek/Research2/releases/download/rgb-handoff-20261213/student_hall_final_RGB.glb)
- [원본 mesh·camera·RGB scaffold](https://github.com/KyungHwanBaek/Research2/releases/download/rgb-handoff-20261213/student_hall_rgb_artifacts_20261213.zip)
- [11월 24~25일 빈 영역 보완 후보와 회전 비교 뷰어](https://github.com/KyungHwanBaek/Research2/releases/download/rgb-handoff-20261213/student_hall_hole_completion_comparison.zip)
- [모델별 방법·날짜·채택 여부](results/README.md)

기존 Release는 그대로 유지합니다. 모델 공유 과정에서 geometry를 변경하지 않았습니다.
일부 구멍 감소가 전체 형상 정확도의 개선을 뜻하지 않으며, 채택하지 않은 후보도 비교 기록에 포함됩니다.

## 보존 범위와 재실행

Git 저장소에는 연구 코드와 주요 실험 기록이 있습니다. 추가 실험 기록 ZIP에는 평가 수치·설정·결과 그림·작성 코드와 삭제 전 파일 목록을 넣었습니다.
외부 코드의 커밋 및 Python 패키지 버전은 [환경 기록](archive/environment_20261218/)에 있습니다.
Metal 구현 변경은 ZIP의 `project/experiments/student_hall_research_20261027/native_changes.patch`에 있습니다.

원본 데이터셋, 외부 pretrained weights, 실행 환경, 대용량 depth 배열·후보 mesh 등 재생성 가능한 중간 산출물은 업로드하지 않았습니다.
따라서 이것은 전체 작업 디스크의 백업이 아니라 코드·핵심 결과·실험 근거의 아카이브입니다.
입력 데이터와 weights를 다시 준비하는 방법은 [재현 안내](REPRODUCIBILITY.md) 및 [RGB 실행 안내](../reusable/rgb_reconstruction/START_HERE.md)를 참고하세요.

2026-12-18 업로드 파일의 서버 SHA-256과 크기를 확인한 다음, 사용자 요청에 따라 로컬 `3d_reconstruction` 전체와 연결된 게시용 checkout·공유용 복사본을 삭제했습니다.
GitHub 저장소와 Releases, 이미 배포된 웹 뷰어는 유지합니다.

[로컬 정리 완료 기록](results/cleanup_20261218.json): 원본 데이터셋·실행 환경·외부 weights·중간 산출물과 중복 복사본을 제거했고, 수업 폴더의 최종 제출본은 유지했습니다.
