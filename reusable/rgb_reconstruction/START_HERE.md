# 친구에게 전달하는 실행 코드

새 공간의 RGB에서 mesh를 만들고, 그 결과로 2DGS를 시작하기 위한 코드임.
학생회관 완성 모델·사진을 재사용하는 것이 아님. 학생회관에서 작성했던 후처리의 핵심을
scene path와 사진 수에 의존하지 않도록 분리했음.

먼저 [README_KO.md](README_KO.md)의 설치·scale 설명을 확인하면 됨.
친구가 새 공간의 COLMAP을 이미 만들었다면 아래 순서로 실행함.

1. `run.py prepare`: 새 공간의 RGB 사진과 COLMAP camera 가져오기
2. `run.py map`: MapAnything depth 추론
3. `run.py correct`: RGB anchor에 맞춰 depth 보정
4. `run.py fuse --weighted`: 가중 TSDF로 RGB 색상 있는 mesh 만들기
5. `run.py export-2dgs --mesh ...`: 친구의 2DGS가 읽을 초기화 자료 만들기

처음부터 camera가 없으면 `run.py sfm`부터 실행하면 됨.
2DGS 학습 자체는 친구가 사용하던 2DGS code에서 실행함.

`common.py`, `run.py`, `preserve_edges.py`가 새 scene용 실행 파일임.
저장소의 `../../scripts/`에는 당시 연구 원본이 있으며 학생회관 고정 경로를 사용하는 파일이 많음.
기본 실행본은 sparse RGB anchors를 사용하며, 원본의 RoMa dense-track BA까지 자동화한 완전 재현본은 아님.

이 코드 폴더에는 LiDAR·원 데이터·network 가중치가 없음.
새 장소에서 더 좋아진다는 성능 검증은 아직 하지 않았고, 큰 빈 영역의 완전 복원도 보장하지 않음.
실제로 확인한 범위는 `VALIDATION.json`에 기록했음.
