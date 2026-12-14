# 컴퓨터비전 텀 프로젝트: 파노라마 파이프라인 (README v4)

스마트폰 영상에서 뽑은 프레임들을 **NumPy로 직접 구현한 단계들**로 이어 붙여 파노라마 한 장을 만든다.

```
프레임 4장 → ① 특징점 찾기 → ② 특징점 설명(128개 숫자) → ③ 짝 찾기
          → ④ 호모그래피(두 장을 겹치는 변환) → ⑤ 여러 장 연결 → ⑥ 워핑 → ⑦ 블렌딩 → 파노라마
```

### v4에서 바뀐 것
- **8단계 SIFT 검출기** 추가: `pano/sift_detect.py` (새 파일), 확인 스크립트 `tests/check_step8.py` (새 파일)
- `pipeline.py`: `--detector sift`일 때 SIFT 키포인트를 검출된 스케일의 가우시안 이미지에서 기술
- `run.py`: `--detector`에 `sift` 선택 추가
- `sift_desc.py` 버그 수정: 키포인트가 가장자리에 가까워 윈도우가 이미지 밖으로 나가면 멈추던 문제
- `tests/check_checkpoints.py`: 기본 파일 이름을 `checkpoints/check_point_set1.json`으로
- 체크포인트 추가: `checkpoints/check_point_set1.json` (3쌍 × 5점, 직접 클릭)

### v3에서 바뀐 것
- 5–7단계 추가: `chain.py`, `warp.py`, `blend.py`, 전체를 잇는 `pipeline.py`, 실행 파일 `run.py`
- `homography.py`에 `apply_h_w` 추가 (카메라 뒤쪽 점 판별용)
- **첫 파노라마 완성**: `python run.py --panorama`

---

## 1. 폴더 구성

```
cv_project\
├── run.py                 ← ★ 실행은 이 파일 하나로 (파노라마, 나중에 실험 E1–E9)
├── extract_frames.py      ← 교수님 제공 (프레임 추출)
├── test_pairs.py          ← 교수님 제공 (E1 채점용)
├── README_v4.md, LECTURE_SCOPE.md, requirements.txt
├── checkpoints\check_point_set1.json   ← 손으로 찍은 대응점 (E3 정답지)
├── frames\set1\  frame_000.jpg ~ frame_003.jpg, summary.json
├── frames\set2\  frame_000.jpg ~ frame_001.jpg, summary.json
├── pano\                  ← 파이프라인 코드 (단계마다 파일 하나)
│   ├── __init__.py        빈 파일 (pano를 패키지로 묶는 표시)
│   ├── filters.py         0단계: 기본 필터
│   ├── harris.py          1단계: Harris 특징점
│   ├── sift_desc.py       2단계: SIFT 기술자
│   ├── match.py           3단계: 매칭
│   ├── homography.py      4단계: 호모그래피 (DLT + RANSAC)
│   ├── sift_detect.py     8단계: SIFT 검출기 (스케일 공간, DoG, 26-이웃)
│   ├── chain.py           5단계: 기준 프레임으로 H 연결, 캔버스 크기
│   ├── warp.py            6단계: 워핑 (역방향/순방향)
│   ├── blend.py           7단계: α 블렌딩
│   └── pipeline.py        1–7단계를 순서대로 연결
├── tests\                 ← 단계별 확인 스크립트 (제출 코드의 일부지만 실험은 아님)
│   ├── check_step1.py, check_step2.py, check_step4.py, check_step8.py
│   ├── check_checkpoints.py     체크포인트 클릭 실수 확인
└── results\               ← 결과 (자동 생성)
```

## 2. 처음 한 번만 하는 준비

```
pip install -r requirements.txt
```

## 3. 실행

**모든 명령은 `cv_project` 폴더에서 실행한다.**

### 파노라마 만들기 (메인)
```
python run.py --panorama
```
정상 출력:
```
  pair 0-1: 927/1022 key-points, 67 matches, 46 inliers (69%)
  pair 1-2: 1022/1503 key-points, 49 matches, 27 inliers (55%)
  pair 2-3: 1503/1886 key-points, 398 matches, 272 inliers (68%)
reference frame 1, canvas 5657 x 2161, 4.8 s -> results/panorama_set1.jpg
```
결과: `results\panorama_set1.jpg` (그림), `results\panorama_set1.json` (설정, 짝 수, H 행렬 등 기록)

### SIFT 검출기로 파노라마
```
python run.py --panorama --detector sift --name set1_sift
```
정상 출력: 쌍별 inlier 13 / 12 / 82, `results\panorama_set1_sift.jpg`

### Set 2 (실패가 정상)
```
python run.py --panorama --frames frames/set2 --name set2
```
짝이 7개, inlier가 4개뿐이라 제대로 붙지 않는다. E9에서 분석한다.

### 설정 바꿔보기 (나중에 실험에서 쓰는 옵션)
| 옵션 | 기본값 | 바꿀 수 있는 값 | 관련 실험 |
|---|---|---|---|
| `--detector` | harris | sift | E1a |
| `--ratio` | 0.75 | 0.6, 0.9 | E2 |
| `--iters` | 500 | 20, 100 | E4 |
| `--tau` | 3 | 1, 10 | E4 |
| `--ref` | middle | first, 또는 프레임 번호 | E8 |
| `--warp` | inverse | forward | E5 |
| `--interp` | bilinear | nearest | E5 |
| `--band` | full | 0, 10, 50, 200 | E6 |

예: `python run.py --panorama --ref first --name set1_first`

### 단계별 확인 (코드를 고쳤을 때)
| 명령 | 확인하는 것 |
|---|---|
| `python tests\check_step1.py` | 필터가 OpenCV와 같은지, Harris 특징점 개수 (938점) |
| `python tests\check_step2.py` | 기술자 길이 1, 회전·축소 채점, 프레임 0–1 짝 67개 |
| `python tests\check_step4.py` | 가짜 데이터에서 H 복원 (오차 0.33 px), 세 쌍의 inlier 46/27/272 |
| `python tests\check_step8.py` | SIFT 키포인트 339개, 축소·회전 채점에서 Harris와 비교 |
| `python tests\check_checkpoints.py` | 체크포인트 형식, 점별 오차 (15 px 넘으면 클릭 실수 의심) |

## 4. 각 파일이 하는 일

| 파일 | 하는 일 | 강의 |
|---|---|---|
| `filters.py` | 이미지 읽기(흑백, 0–1), 가우시안 블러, Sobel 미분, NMS용 최댓값 필터 | L4, L5 |
| `harris.py` | 미분 → M 행렬 → R = det − α·trace² → 임계값 → NMS로 코너 찾기 | L6 53–60 |
| `sift_desc.py` | 16×16 윈도우 → 36-bin 주방향 → 윈도우 회전 → 4×4×8 = 128차원 → 길이 1 | L6 86–91 |
| `match.py` | 가장 가까운 것 / 두 번째로 가까운 것 거리 비율 < 0.75면 짝으로 인정 | L6 93–95 |
| `homography.py` | 4쌍 무작위 → H → inlier 세기 반복(RANSAC), 마지막에 inlier 전부로 재계산 | L7 40–64 |
| `sift_detect.py` | 가우시안을 점점 크게 → 옥타브마다 1/2 축소 → 인접 가우시안의 차(DoG) → 위·아래 스케일까지 26개 이웃보다 크거나 작은 점 → \|DoG\| > 0.03 | L6 72–78 |
| `chain.py` | 인접 H를 곱해서 모든 프레임 → 기준 프레임 변환 계산, 캔버스 크기 결정 | L7 (변환 합성) |
| `warp.py` | 역방향: 결과 픽셀마다 H⁻¹로 원본 위치를 찾아 보간. 순방향: 원본 픽셀을 H로 보냄 | L7 30–35, L3 |
| `blend.py` | 겹침에서 α·I₁ + (1−α)·I₂, α는 겹침 가운데를 중심으로 밴드 폭만큼 1→0 | L7 36 |
| `pipeline.py` | 위 단계를 순서대로 호출 | |
| `run.py` | 명령줄 옵션을 받아 실행하고 결과(그림 + JSON)를 저장 | |

## 5. 강의 밖에서 추가한 것 (보고서 2.4절용 기록)

| 무엇 | 증상 (왜 필요했나) | 어디서 | 빼면? |
|---|---|---|---|
| 좌표 정규화 | 과제 힌트 1: 픽셀 좌표가 수백이라 A의 열 스케일 차이가 큼 | Hartley 1997 | E3에서 비교 |
| inlier 전체로 refit | 과제 힌트 2: 4점은 최선의 샘플이지 최선의 H가 아님 | 과제 힌트 | E3에서 비교 |
| **카메라 뒤쪽 점 제거 (w ≤ 0)** | 12/13: 기준을 프레임 2로 했을 때 프레임 0의 왼쪽 끝이 파노라마 **오른쪽 끝에 뒤집혀** 나타남. 기준에서 90° 넘게 떨어진 점이 H로 나눌 때 w < 0이 되기 때문 | Hartley & Zisserman, *Multiple View Geometry* 21장 | 엉뚱한 위치에 조각이 생김 |
| 캔버스 크기 제한 (가로 ±2장, 세로 ±1장) | 90° 근처에서 평면이 무한히 늘어나 캔버스가 수억 픽셀 → 메모리 부족으로 종료 | 직접 결정 | 메모리 부족 |
| 기준 "가운데" = (n−1)//2 | 프레임 4장의 각도가 약 0, 27, 58, 75°라 프레임 1이 회전 범위의 가운데(37°)에 더 가까움 | 직접 결정 | 프레임 2 기준이면 프레임 0이 대부분 잘림 |
| RANSAC 필요 반복 수 공식 | E2에서 보고하려면 필요 | Fischler & Bolles 1981 | E2 측정 불가 |

## 6. 첫 관찰 (실험 전 미리보기, 실험에서 정식으로 측정)

**축소·회전 채점** (`check_step8.py`, frame_000, ratio 0.75, 정확 매칭 / 전체 매칭)

| | Harris | SIFT (강의 그대로) |
|---|---|---|
| 1.5× 축소 | 15 / 25 (60%) | 16 / 39 (41%) |
| 2× 축소 | **0** / 15 (0%) | **54 / 76 (71%)** |
| 3× 축소 | 0 / 19 (0%) | 10 / 35 (29%) |
| 15° 회전 | 292 / 298 (98%) | 93 / 106 (88%) |
| 30° 회전 | 358 / 366 (98%) | 99 / 116 (85%) |
| 90° 회전 | 410 / 419 (98%) | 131 / 138 (95%) |

- Harris는 스케일 불변이 아니라 2×, 3×에서 0. SIFT는 2×(정확히 옥타브 하나)에서 강함
- SIFT가 1.5×, 3×에서 약한 이유: 기술자 윈도우가 옥타브 안에서 σ에 비례해 커지지 않음 → **E1b 개선 후보 1번**
- 회전에서 SIFT의 정확 매칭 수가 적은 이유: 키포인트 수 자체가 적음 (339 vs 927, contrast 0.03 기준)

**인접 프레임 파노라마** (체크포인트 평균 재투영 오차)

| 검출기 | 쌍별 inlier (0-1 / 1-2 / 2-3) | 체크포인트 오차 (0-1 / 1-2 / 2-3) | 평균 |
|---|---|---|---|
| Harris | 46 / 27 / 272 | 5.7 / 5.0 / 3.2 px | 4.6 px |
| SIFT (강의 그대로) | 13 / 12 / 82 | 6.0 / 4.4 / 7.7 px | 6.0 px |

- 인접 프레임은 스케일 차이가 거의 없어서 SIFT의 장점이 드러나지 않고, 점이 적은 단점만 드러남
- 체크포인트에서 오차가 10 px 넘는 점 3개는 확대해 확인한 결과 클릭은 정확함 → H가 그 영역에서 부정확
  (0-1의 3·4번: Harris 점이 위쪽 가지에 몰려 가운데 높이에 inlier가 적음, 1-2의 4번: 가까운 화단 → 시차)

## 7. 날짜별 로그
- **12/13** 촬영 (S24 Ultra, 4K 30fps, 손떨림 보정 OFF, AE/AF 잠금). `extract_frames.py` 통과 (73.7°, 2.41°/s)
- **12/13** 첫 실행 실패: 파일 이름을 바꿔둔 걸 모르고 원래 이름으로 실행 → 바뀐 이름으로 해결
- **12/13** 0–4단계 구현, OpenCV와 교차 검증 (Sobel 차이 10⁻⁸, H 차이 3 px 이내)
- **12/13** 5–7단계 구현, 첫 파노라마. 위 5절의 문제 3개(뒤집힌 조각, 메모리 부족, 기준 프레임) 발견 후 수정
- **12/13** 관찰: 프레임 2–3 겹침의 나뭇가지에 고스팅 (바람 또는 회전축 문제로 추정), 1–2 쌍은 inlier 27개로 가장 약함
- **12/14** 작업 환경 정리: GitHub 웹사이트로 올리고 GitHub Desktop으로 받는 방식. 처음 받은 폴더가 부분 체크아웃(파일 9%만) 상태라 커밋 실패 → 새 폴더에 다시 clone. 웹 업로드 때 v3 파일 4개가 빠져 다시 추가
- **12/14** 체크포인트 3쌍 × 5점: 클릭 도구로 원본 프레임에서 직접 선택. 오차 큰 점을 확대해 클릭이 정확한지 확인
- **12/14** SIFT 검출기 구현. 처음 실행 때 `sift_desc.py`에서 오류: 가장자리 키포인트의 윈도우가 이미지 밖으로 나가 방향이 NaN → 히스토그램 칸 번호 계산 실패. Harris는 가장자리 10 px를 빼서 드러나지 않았던 버그. 이미지 밖 샘플은 히스토그램에 넣지 않도록 수정 (Harris 결과는 그대로임을 확인)

## 8. 진행 상황
- [x] 촬영, 프레임 추출
- [x] 0–4단계: 필터, Harris, SIFT 기술자, 매칭, 호모그래피
- [x] 5–7단계: 체이닝, 워핑, 블렌딩 → **첫 파노라마**
- [x] 8단계: SIFT 검출기 (스케일 공간, DoG) → `--detector sift`
- [x] 체크포인트 JSON (프레임 쌍 3개 × 5점)
- [ ] 실험 E1–E9, 보고서
