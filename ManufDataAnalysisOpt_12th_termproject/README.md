# Semiconductor Tray Ball Inspection

반도체 BGA Tray 이미지에서 Tray ROI와 4개 코너를 검출하고, `15 x 8` Chip 배열을 분할·정렬한 뒤 각 Chip 내부 Ball(`10 x 20` 그리드)의 형상·밝기 특징과 불량 확률(`defect_prob`)을 계산하여 **Chip 위험도(Risk)**, **A/B/C 등급**, **재검사 우선순위**를 산출하는 비전 검사·분석·최적화 프로그램입니다.

이 저장소는 다음 두 축으로 구성됩니다.

- **ML (불량 확률 예측)**: Ball 단위 9개 특징 기반 불량 확률 예측 (`RandomForest` / `LogisticRegression`, 저장 지도학습 모델 및 Fallback Pseudo-Label 모드 지원)
- **Optimization (등급 임계값 및 재검사 최적화)**: Grid Search 기반 Chip 등급 경계값(`T1`, `T2`) 탐색 및 0/1 Knapsack DP 기반 예산 제약 하 재검사 대상 선택

---

## 1. 현재 구현 범위 (파이프라인)

현재 코드 기준 전체 분석 파이프라인은 다음과 같습니다.

1. **Tray ROI 검출**: `Grayscale -> GaussianBlur -> Otsu Threshold -> Morphology Close -> Largest Contour`
2. **Tray 코너 검출**: 4개 모서리 영역(`좌상/우상/좌하/우하`) Bilateral Filter + Bright Ratio 프로파일 기울기/피크 분석(`bright_ratio_analyzer.py`, `chip_corner_detector.py`)
3. **Chip 분할 및 정렬(Rectification)**: Tray 코너 기반 `15 x 8` Chip 중심 보간, 개별 Chip 코너 재검출 및 Perspective Transform(`chip_splitter.py`)
4. **Ball 중심 검출 / 투영**: Chip 코너 검출 시 얻은 행·열 피크 교차점을 Rectified Chip 좌표로 투영하거나, 1D 프로파일 피크 탐색으로 자동 검출(`ball_analysis.py`)
5. **Ball ROI 분할 및 특징 추출**: Ball별 Otsu 이진화 + 형태학 연산 + 최적 Contour 선택 후 9개 특징 추출
6. **Ball 불량 확률(`defect_prob`) 예측**: 저장된 지도학습 모델(`models/ball_defect_model.pkl`) 또는 Fallback Pseudo-Label 기반 `RandomForest`/`LogisticRegression` 예측
7. **Chip Risk 계산**: `Risk = w1 * Pt + w2 * Nh + w3 * Cc`
8. **Chip 등급 부여 및 `T1`, `T2` 최적화**: Grid Search 기반 비용함수(`Cost = FN_cost * FN + FP_cost * FP`) 최소화
9. **재검사 대상 선택 최적화**: Chip별 기대 미검 손실(`expected_escape_cost`)과 재검사 비용(`reinspect_cost`)을 바탕으로 0/1 Knapsack DP로 예산 내 최대 순이익(`priority_gain`) 조합 산출(`reinspection_optimizer.py`)
10. **학습 데이터 관리 및 지도학습**: 대표성·다양성 기반 후보 Ball 자동 선정, ROI 미리보기, `good / defect / hold` 라벨 저장(`training_data/`), 지도학습 모델 재학습 및 저장(`training_data_service.py`)

---

## 2. 디렉토리 및 파일 구조

```text
ManufDataAnalysisOpt_12th_termproject/
├── gui.py                           # 메인 Tkinter GUI 애플리케이션 (TrayInspectionApp)
├── gui_utils.py                     # GUI 공용 유틸리티 (이미지 변환/리사이즈, 코너/그리드/불량 오버레이, 통계 포맷)
├── tray_ball_analysis_pipeline.py   # CLI 진입점, Tray ROI/코너 검출, Ball/Chip 통합 분석, Risk 계산, T1/T2 Grid Search
├── ball_analysis.py                 # Ball 중심 검출, ROI 분할 및 9개 특징 추출, 불량 확률 예측, 지도학습 모델 저장/로드
├── chip_splitter.py                 # Tray 코너 기반 15x8 Chip 분할, 개별 Chip 코너 보정, Perspective Rectification 및 Ball 중심 투영
├── chip_corner_detector.py          # 4개 코너 Crop, Bilateral Filter, Bright Ratio 기반 코너 좌표 추정 및 시각화 (단독 테스트 가능)
├── bright_ratio_analyzer.py         # 1D 밝기 비율 프로파일의 상승/하강 기울기 검출, 피크 추출 및 간격/그룹 기반 피크 필터링
├── reinspection_optimizer.py        # Chip별 기대 손실/재검사 비용 계산 및 0/1 Knapsack DP 기반 재검사 계획 최적화
├── training_data_service.py         # 대표성/다양성 기반 학습 후보 선정, Ball ROI 미리보기, CSV/ROI 라벨 저장·로드
├── build_presentation_assets.py     # 분석 결과(outputs/)와 샘플 이미지(datas/)로 발표용 차트·히스토그램·등급맵·지표 JSON 생성
├── build_project_presentation.ps1   # presentation_assets/와 presentation_content_ko.json으로 PowerPoint 초안(.pptx) 생성
├── ImageCanvas.py                   # 리팩토링용 TODO 플레이스홀더 (실제 구현은 widgets/image_canvas.py)
├── requirements.txt                 # Python 의존성 목록
├── widgets/                         # GUI 하위 탭 및 커스텀 캔버스 위젯 패키지
│   ├── __init__.py
│   ├── image_canvas.py              # Zoom +/- 및 스크롤을 지원하는 이미지 뷰어 캔버스 (ImageCanvas)
│   ├── tray_canvas.py               # 15x8 Chip 등급(A/B/C) 및 재검사 순위 표시 캔버스 (클릭/더블클릭 지원)
│   ├── process_tab.py               # 좌상/우상/좌하/우하 4개 코너 탐색 중간 단계(원본/Bilateral/Bright Ratio/결과) 탭
│   ├── split_chip_tab.py            # 분리된 칩 6-뷰, Ball View/Contour View, Ball 판정 기준 및 Pseudo Score 가중치 설정 탭
│   ├── statistics_tab.py            # 요약/분포/위치(Heatmap)/특징(산점도·비교) 4개 하위 탭으로 구성된 통계 시각화 탭
│   └── training_data_tab.py         # 학습 후보 목록, ROI 미리보기, 라벨링(양품/불량/보류), RF/LR 지도학습 실행 탭
├── datas/                           # 입력 Tray 원본 이미지 (TB_000.tiff ~ TB_002.tiff)
├── models/                          # 저장된 지도학습 모델 (ball_defect_model.pkl)
├── outputs/                         # CLI 분석 결과 CSV/JSON 및 GUI 디버그 이미지 출력 폴더
├── training_data/                   # 사용자 라벨 CSV (ball_labels.csv) 및 Ball ROI 이미지 (roi_images/)
├── presentation_assets/             # build_presentation_assets.py가 생성한 발표용 이미지 및 metrics JSON
└── BallInspector/                   # 참조용 C# WPF 비전 검사 프로젝트 (.sln / .csproj)
```

---

## 3. 설치 및 주요 라이브러리

```bash
pip install -r requirements.txt
```

`requirements.txt` 기준 주요 라이브러리:

- `numpy>=1.24`
- `pandas>=2.0`
- `opencv-python>=4.8`
- `scikit-learn>=1.3`
- `scipy>=1.10`
- `tkinter` (Python 표준 GUI 라이브러리, `gui.py` 및 `widgets/`에서 사용)

---

## 4. 실행 방법

### 4.1 GUI 실행

```bash
python gui.py
```

### 4.2 CLI 전체 분석 실행

실제 CLI 진입점은 `tray_ball_analysis_pipeline.py`입니다.

```bash
python tray_ball_analysis_pipeline.py --image-dir ./datas --output-dir ./outputs
```

주요 CLI 옵션 및 기본값:

- `--image-dir` (필수): 입력 Tray 이미지 폴더 경로 (`.png`, `.jpg`, `.jpeg`, `.bmp`, `.tif`, `.tiff` 재귀 탐색)
- `--output-dir`: 결과 저장 폴더 (기본값: `outputs`)
- `--model`: 확률 예측 모델 선택 (`rf` | `lr`, 기본값: `rf`)
- `--chip-grid`: Chip 배열 `rowsxcols` (기본값: `15x8`)
- `--ball-grid`: Ball 배열 `rowsxcols` (기본값: `10x20`)
- `--weights`: Chip Risk 가중치 `w1,w2,w3` (CLI 기본값: `0.5,0.3,0.2` / 코드 `Config` 기본값: `0.3,0.6,0.1`)
- `--high-risk-th`: 고위험 Ball 확률 기준 (CLI 기본값: `0.7` / 코드 `Config` 기본값: `0.5`)

실행 예시:

```bash
python tray_ball_analysis_pipeline.py --image-dir ./datas --output-dir ./outputs --model rf --chip-grid 15x8 --ball-grid 10x20 --weights 0.5,0.3,0.2 --high-risk-th 0.7
```

> **참고**: GUI 상단 표기는 `Tray Chip 상태 (가로 8 x 세로 15)`이지만, CLI `--chip-grid` 인자는 `rows x cols` 형식(`15x8`)을 사용합니다.

### 4.3 발표 자료 에셋 및 개별 모듈 테스트 실행

```bash
# 발표용 차트/다이어그램/히스토그램/지표 JSON 생성 (presentation_assets/)
python build_presentation_assets.py

# 개별 모듈 단위 테스트
python bright_ratio_analyzer.py
python chip_corner_detector.py
python chip_splitter.py
```

Windows PowerShell 환경에서 PowerPoint 설치 시 발표 초안 생성:

```powershell
.\build_project_presentation.ps1
```

---

## 5. GUI 구성

### 왼쪽 패널

- **분석 대상**: 폴더 선택 버튼 및 최근 폴더 히스토리(`directory_history.json`)
- **사진 파일**: 선택 폴더 내 이미지 목록 (클릭 시 백그라운드 스레드에서 5단계 분석 자동 실행)
- **실행 모드**:
  - `학습결과 사용`: `models/ball_defect_model.pkl` 사용
  - `Fallback 사용`: Pseudo-Label 기반 즉석 확률 모델 사용 (`Fallback 불량 비율(%)` 스핀박스 1~50% 조절 가능)
- **진행 상황**: 상태 메시지, Progress Bar, 단계별 로그, `디버그 이미지 저장` 체크박스 (`outputs/split_chip_debug/<파일명>/`)

### 중앙 탭

1. **`Tray 분석 결과`**
   - 좌측: `TrayCanvas` (`가로 8 x 세로 15` 등급 색상 및 재검사 선정 순위 표시). Chip 클릭 시 우측 이미지 중심 이동 및 요약/등급 계산 표시, **더블클릭 시 `분리된 칩` 탭의 해당 Chip으로 이동**
   - 우측(`선택 정보`):
     - `선택된 칩`: `코너 표시`, `중심 Grid`, `불량 Ball` 오버레이 토글 및 Zoom +/- 이미지 뷰어
     - `등급 계산`: 선택 Chip의 9개 Feature 평균, `defect_prob` 계산 모드, `Pt/Nh/Cc`, `Risk`, `T1/T2` 탐색 결과, 재검사 최적화 세부 수치 표시
2. **`코너 탐색 과정`** (`ProcessTab`)
   - 좌상/우상/좌하/우하 4개 코너별 `원본 Crop -> Bilateral Filter -> Bright Ratio / Corner -> Corner Result` 4단계 시각화
3. **`분리된 칩`** (`SplitChipTab`)
   - 칩 목록 및 Ball 목록, 상단 6-뷰(`Tray Crop`, `Corner Detect`, `Final Chip`, `Ball Centers`, `Ball Segment`, `Defect Prob`)
   - `Defect Prob` 이미지 더블클릭 시 가장 가까운 Ball 자동 선택
   - 하단 3개 하위 탭:
     - `Ball 상세 정보`: `Ball View`(가이드 원 토글), `Contour View`, 항목별 판정 사유
     - `Ball 판정 설정`: 확률 주의/불량, 원형도, 직경/면적 편차(절대값·비율), Solidity, Fill Ratio 기준 실시간 조정 및 재적용
     - `Pseudo Score`: Fallback 모드용 6개 가중치(`area_z`, `diameter_dev_z`, `circularity_bad`, `aspect_bad`, `fill_bad`, `solidity_bad`) 실시간 조정 및 재계산
4. **`등급`**
   - `등급계산`: `W1/W2/W3`(자동 정규화), `FN/FP Cost`, `T1/T2 탐색 범위` 체크박스 및 구간 설정 후 재계산
   - `재검 계산`: `검사 예산`, `칩 기본 재검사 비용`, `고위험 재검사 추가 비용` 설정 후 DP 재검사 계획 재계산 및 수식/실제 Chip 예시 표시
5. **`시험 통계`** (`StatisticsTab`)
   - `요약`: 분석 요약, 상위 위험 Chip Top 5, 등급 분포 차트, 재검사 최적화 요약 및 재검사 분포 차트
   - `분포`: Ball 불량 확률 히스토그램, Chip 위험도 히스토그램(`T1/T2`선 포함), Ball 위험 구간 분포, 고위험 Ball 항목별 동반 이상 비율
   - `위치`: Chip Risk Heatmap(`15x8`), Ball Grid Heatmap(`Ball 위치별 평균 defect_prob`)
   - `특징`: `Diameter vs Circularity` 산점도, 고위험 vs 정상 평균 특징 상대 차이 막대그래프
6. **`학습 데이터`** (`TrainingDataTab`)
   - 대표성·다양성 기반 `후보 불러오기`, Ball ROI 확대 미리보기(`기준 원` 토글), `양품(good) / 불량(defect) / 보류(hold)` 라벨링, `rf / lr` 선택 후 지도학습 실행

### 오른쪽 패널

- 분석 통계 요약 (`총 Ball`, `분석 Chip`, `평균 불량 확률`, `고위험 Ball`, `A/B/C 등급 수`)
- 저장 모델 상태 및 현재 실행 모드
- 재검사 최적화 결과 요약 및 우선 재검사 권장 Chip Top 8

---

## 6. 핵심 알고리즘 및 모델

### 6.1 Ball 특징 추출 및 불량 확률 예측 (`ball_analysis.py`)

`BallFeatureExtractor`가 추출하고 `BallDefectPredictor.FEATURE_COLUMNS`에 정의된 **9개 입력 특징**은 다음과 같습니다.

- **형상 특징**: `area`, `diameter`(등가 직경), `circularity`, `aspect_ratio`
- **채움·외곽 특징**: `fill_ratio`, `solidity`
- **밝기 특징**: `mean_intensity`, `std_intensity`
- **편차 특징**: `diameter_deviation` (칩 내 중앙값 직경 대비 절대 편차)

> 참고: `분리된 칩` 탭의 규칙 기반 Ball 판정(`build_ball_items`)에서는 위 특징 중 `defect_prob`, `circularity`, `diameter` 편차, `area` 편차(칩 내 중앙값 면적 대비), `solidity`, `fill_ratio`를 함께 평가합니다.

예측 모드:

- **저장 모델 사용 모드 (`saved`)**: `models/ball_defect_model.pkl`을 로드하여 `predict_proba`로 `defect_prob` 산출
- **Fallback 모드 (`fallback`)**: 6개 이상도 Z-score 가중합(`PseudoScoreConfig`) 상위 비율을 `pseudo defect`로 지정해 약지도 `RandomForest` 또는 `LogisticRegression`을 즉석 학습·예측

### 6.2 Chip Risk 및 A/B/C 등급 최적화 (`tray_ball_analysis_pipeline.py`)

- `Pt`: Chip 내 Ball 평균 불량 확률
- `Nh`: 고위험 Ball(`defect_prob >= high_risk_threshold`) 비중
- `Cc`: 고위험 Ball 좌표 간 평균 정규화 거리를 반전한 집중도 (`1 - avg_dist`)

```text
Risk = w1 * Pt + w2 * Nh + w3 * Cc

Risk < T1        -> A
T1 <= Risk < T2  -> B
Risk >= T2       -> C
```

`T1`, `T2`는 탐색 범위 내 Grid Search로 비용함수 `Cost = FN_cost * FN + FP_cost * FP`를 최소화하는 쌍을 선택합니다. (현재 기준 `true_grade`는 `pseudo_true_grade`로 `0.35 / 0.65` 기준 생성)

### 6.3 재검사 최적화 (`reinspection_optimizer.py`)

각 Chip에 대해 다음 지표를 산출한 뒤, `budget_weight = max(1, ceil(reinspect_cost))` 제약 하에서 총 `priority_gain`을 최대화하는 **0/1 Knapsack DP**로 재검사 대상을 선정합니다.

- `expected_defect_count = Σ defect_prob_j`
- `chip_defect_probability = 1 - Π(1 - defect_prob_j)`
- `reinspect_cost = base_reinspect_cost + high_risk_reinspect_cost * high_risk_ball_count`
- `expected_escape_cost = FN_cost * expected_defect_count`
- `priority_gain = expected_escape_cost - reinspect_cost`

### 6.4 학습 데이터 선정 및 지도학습 (`training_data_service.py`, `ball_analysis.py`)

- **후보 선정**: `high_pool`(`defect_prob >= 0.7`), `uncertain_pool`(`0.3 <= defect_prob < 0.7`, 불확실도 순), `good_pool`(`defect_prob < 0.3`)의 중앙 크기 기준으로 균형을 맞추고, 동일 Chip/Ball 위치 편중을 줄이는 diversity sampling 적용
- **라벨 저장**: `training_data/ball_labels.csv` 및 `training_data/roi_images/*.png` (`good`, `defect`, `hold`)
- **지도학습 (`train_supervised_model`)**: `hold`를 제외한 `good(0)` / `defect(1)` 라벨로 `class_weight="balanced"` 적용 `RandomForestClassifier(n_estimators=300, max_depth=10)` 또는 `StandardScaler + LogisticRegression` 학습 후 `models/ball_defect_model.pkl` 저장

---

## 7. 생성 산출물 (Outputs)

- **CLI 분석 결과 (`outputs/`)**
  - `outputs/ball_features_with_probability.csv`: Ball별 9개 특징, 좌표 및 `defect_prob`
  - `outputs/chip_risk_grading.csv`: Chip별 `risk_score`, `true_grade`, `pred_grade`, `T1`, `T2`
  - `outputs/summary.json`: 총 Ball/Chip 수, 평균 불량 확률, 등급 분포, 임계값 요약
  - `outputs/split_chip_debug/<이미지명>/`: GUI에서 디버그 저장 활성화 시 Chip별 crop·코너·정렬·Ball 분석 오버레이 PNG
- **학습 데이터 및 모델**
  - `training_data/ball_labels.csv`, `training_data/roi_images/*.png`
  - `models/ball_defect_model.pkl`
- **발표 자료 에셋 (`presentation_assets/`)**
  - `tray_overview_tb000.png`, `tray_roi_tb000.png`, `corner_process_tb000.png`, `defect_probability_hist.png`, `chip_risk_hist.png`, `tray_grade_map.png`, `pipeline_diagram.png`, `presentation_metrics.json`

---

## 8. 알려진 한계 및 고도화 방향

- `T1`, `T2` 최적화는 현재 `pseudo_true_grade` 구조의 영향을 받으므로, 실제 공정 적용을 위해서는 Chip-level 실제 정답(Ground Truth) 등급 확보가 필요합니다.
- 학습 데이터가 특정 Tray 이미지에 편중되면 일반화 성능이 저하될 수 있으므로, 다양한 Tray 데이터 확보 및 검증셋 평가 지표(ROC-AUC, F1 등) 추가가 권장됩니다.
- 재검사 최적화 비용 모델에 실제 설비 택트 타임(Tact Time) 및 라인 제약을 반영하면 현장 적용성을 높일 수 있습니다.

---

## 9. 빠른 시작 체크리스트

1. `pip install -r requirements.txt`
2. `python gui.py` 실행
3. 좌측 패널에서 `datas` 폴더 선택 후 이미지 클릭하여 분석 실행
4. `학습 데이터` 탭에서 `후보 불러오기` -> ROI 확인 및 `양품/불량/보류` 라벨링 -> `학습 실행`
5. 실행 모드를 `학습결과 사용`으로 유지하고 재분석하여 저장 모델 기반 등급·통계·재검사 계획 확인
