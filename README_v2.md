# 컴퓨터비전 텀 프로젝트: 파노라마 파이프라인

스마트폰 영상에서 뽑은 프레임들을 **NumPy로 직접 구현한 단계들**로 이어 붙여 파노라마 한 장을 만든다.

```
프레임 4장 → ① 특징점 찾기 → ② 특징점 설명(128개 숫자) → ③ 짝 찾기
          → ④ 호모그래피(두 장을 겹치는 변환) → ⑤ 여러 장 연결 → ⑥ 워핑 → ⑦ 블렌딩 → 파노라마
```

---

## 1. 폴더 구성 (`C:\cv_project`)

경로에 **한글이 없는 폴더**를 쓴다. 한글 경로에서는 OpenCV가 영상이나 이미지를 열거나 저장하지 못하는 경우가 있다.

```
C:\cv_project\
├── extract_frames.py      ← 교수님 제공 (프레임 추출)
├── test_pairs.py          ← 교수님 제공 (E1 채점용)
├── README.md              ← 이 문서
├── LECTURE_SCOPE.md       ← 강의 범위 기준표
├── requirements.txt
├── set1.mp4, set2.mp4 ... ← 촬영 영상
├── frames\
│   ├── set1\  frame_000.jpg ~ frame_003.jpg, summary.json, manifest.csv
│   └── set2\  frame_000.jpg ~ frame_001.jpg, summary.json, manifest.csv
├── pano\                  ← 파이프라인 코드 (단계마다 파일 하나)
│   ├── __init__.py        (빈 파일. pano를 하나의 패키지로 묶는 표시)
│   ├── filters.py         0단계: 기본 필터
│   ├── harris.py          1단계: Harris 특징점
│   ├── sift_desc.py       2단계: SIFT 기술자
│   ├── match.py           3단계: 매칭
│   └── homography.py      4단계: 호모그래피 (DLT + RANSAC)
├── tests\                 ← 단계별로 잘 되는지 확인하는 스크립트
│   ├── check_step1.py
│   ├── check_step2.py
│   └── check_step4.py
└── results\               ← 실행 결과 그림 (자동 생성)
```

## 2. 처음 한 번만 하는 준비

```
cd C:\cv_project
pip install -r requirements.txt
```

`frames\set1`, `frames\set2`가 없으면 프레임부터 뽑는다.

```
python extract_frames.py set1.mp4 -o frames\set1
python extract_frames.py set2.mp4 --set 2 -o frames\set2
```

## 3. 실행 순서

**모든 명령은 `C:\cv_project`에서 실행한다.** 다른 폴더에서 실행하면 `pano`나 `frames`를 찾지 못한다.

| 순서 | 명령 | 확인하는 것 | 결과 그림 |
|---|---|---|---|
| 1 | `python tests\check_step1.py` | 필터가 OpenCV와 같은지, Harris 특징점 개수 | `results\step1_harris_frame000.jpg` |
| 2 | `python tests\check_step2.py` | 기술자 길이 = 1, 회전·축소 채점, 프레임 0–1 매칭 | `results\step2_matches_0-1.jpg` |
| 3 | `python tests\check_step4.py` | 가짜 데이터에서 H 복원, 실제 세 쌍의 inlier, OpenCV와 교차 검증 | `results\step4_inliers_0-1.jpg`, `results\step4_overlay_0-1_crosscheck.jpg` |

### check_step1.py 정상 출력 예
```
frame (720, 1280)
gaussian max |diff|: 5.23e-04     ← 작으면 정상 (커널 자르는 길이 차이)
sobel  max |diff|: 2.98e-08 ...   ← 거의 0이면 정상
harris: 938 points in 0.07s
```

### check_step2.py 정상 출력 예
```
(a) norm min 1.0000 max 1.0000            ← 모든 기술자 길이가 1
(b) downscaled 2.0x  0 correct ...        ← Harris는 스케일 불변이 아니라서 실패 (정상)
    rotated 30 deg  358 correct ... 98%   ← 회전에는 강함
(c) frame 0-1: 67 / 927 matches ...
```

### check_step4.py 정상 출력 예
```
(a) synthetic: 118 true inliers, found 118; corner error 0.33 px   ← 정답 H를 거의 정확히 찾음
(b) 0-1:  67 matches,  46 inliers (69%) ...
    1-2:  49 matches,  27 inliers (55%) ...
    2-3: 398 matches, 272 inliers (68%) ...
```
`corners differ by ... px`가 수십~수백 px로 나와도 정상이다. 이미지 모서리는 짝이 없는 바깥 영역이라
작은 차이가 크게 부풀려진다. 실제 짝이 있는 영역에서는 OpenCV와 3 px 이내로 같다.

## 4. 각 파일이 하는 일

| 파일 | 하는 일 | 강의 |
|---|---|---|
| `filters.py` | 이미지 읽기(흑백, 0–1), 가우시안 블러, Sobel 미분, NMS용 최댓값 필터 | L4, L5 |
| `harris.py` | 미분 → M 행렬 → R = det − α·trace² → 임계값 → NMS로 코너 찾기 | L6 53–60 |
| `sift_desc.py` | 16×16 윈도우 → 36-bin 주방향 → 윈도우 회전 → 4×4×8 = 128차원 → 길이 1 | L6 86–91 |
| `match.py` | 가장 가까운 것 / 두 번째로 가까운 것 거리 비율 < 0.75면 짝으로 인정 | L6 93–95 |
| `homography.py` | 짝들로 3×3 행렬 H 계산. 4쌍 무작위 → H → inlier 세기 반복(RANSAC), 마지막에 inlier 전부로 재계산 | L7 40–64 (+정규화, refit: 과제 힌트) |

## 5. 진행 상황

- [x] 촬영, 프레임 추출 (Set 1: 73.7°, 2.41°/s, 4장 / Set 2: 2장)
- [x] 0단계 필터, 1단계 Harris, 2단계 SIFT 기술자, 3단계 매칭
- [x] 4단계 호모그래피 (정규화 + DLT + RANSAC + refit)
- [ ] 5단계 체이닝, 6단계 워핑, 7단계 블렌딩 → **첫 파노라마**
- [ ] 8단계 SIFT 검출기 (스케일 공간, DoG)
- [ ] 체크포인트 JSON, 실험 E1–E9, 보고서
