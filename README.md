# 컴퓨터비전 텀 프로젝트: 스마트폰 영상 파노라마

2026-2 컴퓨터비전 텀 프로젝트 저장소다. 갤럭시 S24 울트라로 찍은 영상에서 프레임을 뽑고, NumPy로 직접 구현한 파이프라인으로 파노라마를 만든다. 파이프라인은 Harris·SIFT 검출, SIFT 기술자, ratio test 매칭, DLT + RANSAC 호모그래피, 체이닝, 역방향 워핑, α 블렌딩으로 이루어진다. 실험 E1a–E9는 모두 명령 한 줄로 다시 만들 수 있다.

![최종 파노라마](results/panorama_set1_final.jpg)

최종 파노라마는 Set 1의 프레임 4장으로 만들었고, 크기는 5657 × 2161 px다. 설정은 Harris, ratio 0.75, RANSAC 500번·3 px, 가운데 프레임 기준, 역방향 쌍선형 워핑, 블렌딩 폭 50 px다.

## 1. 설치

Python 3.11과 가상환경에서 확인했다. Windows PowerShell 기준이다.

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt`에는 확인한 버전인 numpy 2.4.6, opencv-python 5.1.0.95, matplotlib 3.11.2를 고정해 두었다. OpenCV는 이미지·영상 입출력, 색 변환, 그리기, 그리고 결과 교차 검증에만 쓴다. 파이프라인의 각 단계는 NumPy와 `numpy.linalg`로만 구현했다.

경로에 한글이 없는 폴더에서 실행한다. 한글 경로에서는 OpenCV가 파일을 열지 못하는 경우가 있다. 모든 명령은 저장소 최상위 폴더에서 실행한다.

## 2. 데이터

| 데이터 | 위치 |
|---|---|
| 원본 영상 2개, Set 1과 Set 2 | 클라우드 링크: https://drive.google.com/drive/folders/1ZN7XfzPXzPzNzA87VR6zmYXuV9eUg0-a?usp=sharing |
| Set 1 추출 프레임 4장 + summary.json | `frames/set1/` |
| Set 2 추출 프레임 2장 + summary.json | `frames/set2/` |
| E7용 프레임 간격별 프레임, E7 실행 시 생성 | `frames/E7/every<N>/` |
| 체크포인트 3쌍 × 5점 | `checkpoints/check_point_set1.json` |
| Set 2 체크포인트 1쌍 × 5점, E9용 | `checkpoints/check_point_set2.json` |
| 실험 통계와 그림 | `results/E1a/` … `results/E9/` |
| 최종 파노라마 | Set 1: `results/panorama_set1_final.jpg`, Set 2: `results/panorama_set2_final.jpg`, 설정과 H 행렬은 같은 이름의 `.json` |

원본 영상은 GitHub의 파일 크기 제한인 100 MB를 넘어서 저장소에 넣지 않고 `.gitignore`로 제외했다. Set 1은 `20261213_161149.mp4`, Set 2는 `20261213_161321.mp4`다. 예비로 찍은 영상 2개는 실험에 쓰지 않아 올리지 않았다.

E7만 원본 영상이 필요하다. 클라우드에서 Set 1 영상을 받아 저장소 최상위 폴더에 `set1.mp4`라는 이름으로 둔다. 다른 위치에 두었다면 `--video <경로>`로 지정한다.

프레임은 제공된 `extract_frames.py`로 뽑았고 경고 없이 통과했다. Set 1은 회전 73.7°, 회전 속도 중앙값 2.41°/s다.

## 3. 실행

### 파노라마

```
python run.py --panorama --band 50 --name set1_final
```

결과는 `results/panorama_set1_final.jpg`와 `results/panorama_set1_final.json`이다. 정상이면 쌍별 inlier가 46 / 27 / 272로 출력되고, 캔버스는 5657 × 2161이다.

Set 2로 같은 파이프라인을 돌리면 실패하는 것이 정상이다. 원인 분석은 E9에 있다. 결과는 `results/panorama_set2_final.jpg`와 `.json`이다.

```
python run.py --panorama --frames frames/set2 --band 50 --name set2_final
```

Set 2 체크포인트로 E9의 H 오차를 재려면 다음을 실행한다. 결과는 `results/E9/E9_checkpoints_*`에 저장된다.

```
python tests/check_e9_checkpoints.py
```

### 실험 E1a–E9

실험 하나는 플래그 하나로 실행한다. 결과는 `results/<실험>/`에 저장된다. `<실험>_table.csv`는 표, `<실험>_stats.json`은 설정과 전체 수치이고, 그림이 함께 저장된다.

```
python run.py --exp all     # E1a–E9 전부, 약 3분
python run.py --exp E3      # 실험 하나만
```

| 실험 | 명령 | 비교하는 것 | 주요 결과 파일 |
|---|---|---|---|
| E1a | `--exp E1a` | Harris vs SIFT 검출기, 축소본 1.5×/2×/3×와 인접 프레임 | `E1a_plot.png` |
| E1b | `--exp E1b` | 강의 버전 SIFT에 개선 5개를 하나씩 추가, 최종 버전에서 하나씩 빼기 | `E1b_plot.png` |
| E2 | `--exp E2` | ratio test off / 0.6 / 0.75 / 0.9 | `E2_plot.png`, 매칭 그림 |
| E3 | `--exp E3` | 4점 모델 vs inlier 전체 재계산, 좌표 정규화 유무 | `E3_plot.png` |
| E4 | `--exp E4` | RANSAC 반복 20/100/500 × 기준 1/3/10 px, 시드 0–9 | `E4_plot.png` |
| E5 | `--exp E5` | 순방향 vs 역방향, 최근접 vs 쌍선형 | `E5_crops_frame0.png` |
| E6 | `--exp E6` | 블렌딩 폭 0 / 10 / 50 / 200 px / 겹침 전체 | `E6_seams.png`, 폭별 파노라마 |
| E7 | `--exp E7` | 프레임 간격 5 / 15 / 30 / 60, `set1.mp4` 필요 | `E7_plot.png` |
| E8 | `--exp E8` | 기준 프레임 첫 프레임 vs 가운데 | 기준별 파노라마와 미리보기 |
| E9 | `--exp E9` | 시차가 있는 Set 2에 Harris, SIFT | 매칭 그림, 겹침 그림 |

E1a와 E1b의 축소본·회전본 채점에는 제공된 `test_pairs.py`를 쓴다. 인접 프레임은 정답 변환을 모르므로 RANSAC inlier와 체크포인트 재투영 오차로 잰다.

### 설정 옵션

`--panorama`와 함께 쓰는 옵션이다. 기본값이 최종 파노라마의 설정이고, `--band`만 기본값이 `full`이다.

| 옵션 | 기본값 | 바꿀 수 있는 값 | 관련 실험 |
|---|---|---|---|
| `--frames` | frames/set1 | frames/set2 | E9 |
| `--name` | set1 | 결과 파일 이름 | |
| `--detector` | harris | sift | E1a |
| `--ratio` | 0.75 | 0.6, 0.9 | E2 |
| `--iters` | 500 | 20, 100 | E4 |
| `--tau` | 3.0 | 1, 10 | E4 |
| `--seed` | 0 | 정수 | E4 |
| `--ref` | middle | first, 프레임 번호 | E8 |
| `--warp` | inverse | forward | E5 |
| `--interp` | bilinear | nearest | E5 |
| `--band` | full | 0, 10, 50, 200 | E6 |

예: `python run.py --panorama --ref first --name set1_first`

### 재현성

RANSAC은 시드를 고정했다. 기본 시드는 0이고, E4는 시드 0–9로 10번 돌린다. 같은 프레임과 같은 명령이면 보고서와 같은 숫자가 나온다.

새로 받은 저장소에서 3절의 명령을 모두 돌린 뒤 `python tests/check_reproduce.py`를 실행하면 커밋된 결과와 비교한다. 12/15에 새 폴더와 새 가상환경에서 확인했고 모든 결과 파일이 같았다.

## 4. 코드 구성: 단계마다 파일 하나

```
run.py              명령줄 진입점 (--panorama, --exp)
experiments.py      실험 E1a–E9
extract_frames.py   제공 스크립트: 프레임 추출
test_pairs.py       제공 스크립트: 축소·회전 쌍 생성과 채점
pano/               파이프라인
tests/              단계별 확인 스크립트
checkpoints/        손으로 찍은 체크포인트
frames/             추출 프레임
results/            결과 (실행 시 생성)
report/             예측과 결과 비교
archive/            첫 버전 코드와 첫 강의 범위 문서 (제출 대상 아님, 기록용)
```

| 단계 | 파일 · 함수 | 하는 일 | 강의 |
|---|---|---|---|
| 0. 기본 필터 | `pano/filters.py` | 흑백 읽기, 가우시안 블러, Sobel 미분, NMS용 최댓값 필터 | L4, L5 |
| 1. Harris 검출 | `pano/harris.py` `detect_harris` | M 행렬 → R = det − α·trace² → 임계값 → NMS | L6 |
| 1. SIFT 검출 | `pano/sift_detect.py` `detect_sift` | 가우시안 스케일 공간 4옥타브 → DoG → 26-이웃 극값 → 대비 임계값 0.03 | L6 |
| 2. SIFT 기술자 | `pano/sift_desc.py` `describe_sift` | 36칸 주방향 → 16×16 창 회전 → 4×4 셀 × 8칸 = 128차원 → 길이 1 | L6 |
| 2. E1b용 개선 SIFT | `pano/sift_improved.py` `features` | Lowe 2004의 개선 5개를 스위치로. 모두 끄면 강의 버전과 같음 | 강의 밖 |
| 3. 매칭 | `pano/match.py` `match_ratio` | 최근접 + ratio test | L6 |
| 4. 호모그래피 | `pano/homography.py` `ransac` | 좌표 정규화 → DLT → RANSAC → inlier 전체로 재계산 | L7 |
| 5. 체이닝 | `pano/chain.py` `chain_homographies` | 인접 H를 곱해 기준 프레임 좌표계로, 캔버스 크기 결정 | L7 |
| 6. 워핑 | `pano/warp.py` `warp_inverse`, `warp_forward` | 역방향 + 쌍선형 보간, 비교용 순방향 | L7, L3 |
| 7. 블렌딩 | `pano/blend.py` `blend_alpha` | α·I₁ + (1−α)·I₂, 겹침 가운데에서 밴드 폭만큼 1 → 0 | L7 |
| 전체 연결 | `pano/pipeline.py` | 위 단계를 순서대로 호출 | |

### 단계별 확인

코드를 고쳤을 때 해당 단계가 그대로 동작하는지 확인하는 스크립트다.

| 명령 | 확인하는 것 |
|---|---|
| `python tests/check_step1.py` | 필터가 OpenCV와 같은지, Harris 특징점 수 |
| `python tests/check_step2.py` | 기술자 길이 1, 회전·축소 채점 |
| `python tests/check_step4.py` | 가짜 데이터에서 H 복원 오차 0.33 px, 세 쌍의 inlier 46/27/272 |
| `python tests/check_step8.py` | SIFT 검출기 키포인트, Harris와 비교 |
| `python tests/check_e1b.py` | 개선 SIFT의 스위치를 모두 끄면 강의 버전과 같은지 |
| `python tests/check_checkpoints.py checkpoints/check_point_set1.json` | 체크포인트 형식과 점별 오차 |
| `python tests/check_e9_checkpoints.py` | Set 2 체크포인트로 E9의 H 오차와 5점에 직접 맞춘 H의 오차 |
| `python tests/check_reproduce.py` | 다시 만든 `results/`가 Git에 커밋된 결과와 같은지, 실행 시간만 빼고 비교 |

## 5. 강의 밖에서 들어간 것

자세한 근거는 `LECTURE_SCOPE_v2.md`와 보고서 4.3절에 있다.

- 과제가 요구하거나 힌트로 준 것: Hartley 1997의 좌표 정규화, inlier 전체로 재계산, 여러 장 체이닝과 기준 프레임 선택, Lowe 2004의 대비 임계값 0.03, Fischler & Bolles 1981의 RANSAC 필요 반복 수 공식, Lowe 2004에서 가져온 E1b의 SIFT 개선.
- 구현 중 문제가 생겨 넣은 것: w′ ≤ 0인 카메라 뒤쪽 점 제거, 캔버스 크기 제한, 가운데 기준 프레임 = (n−1)//2.

## 6. 문서

| 파일 | 내용 |
|---|---|
| `report/results_comparison.md` | 실험마다 실행 전에 쓴 예측과 결과 비교 |
| `LECTURE_SCOPE_v2.md` | 강의 범위 기준과 강의 밖 항목 |
| `archive/` | 첫 버전 코드와 첫 강의 범위 문서 |

보고서는 PDF로 따로 제출했다. AI 사용 기록과 날짜별 실패·수정 로그는 보고서 5, 6절에 있다.
