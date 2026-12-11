# 어프렌티스 프로젝트 10주차 — SKAB 다변량 시계열 이상 탐지

본 프로젝트는 산업용 물 순환 펌프 시스템 벤치마크 데이터셋인 **SKAB (Skoltech Anomaly Benchmark)**를 대상으로, 8종 다변량 센서 시계열의 탐색적 데이터 분석(EDA)부터 **파일 단위 분할(File-level Split) 기반의 비지도·지도 이상 탐지 모델 비교**, **이동통계(Rolling Mean/Variance) 특성 공학**, 그리고 **자동 발표 자료(PPTX) 생성**까지 수행하는 재현 가능한 분석 파이프라인입니다.

또한 공식 벤치마크 저장소(`SKAB-master/core`)의 딥러닝·통계 기반 이상 탐지 참조 모델과 평가 지표 모듈을 함께 포함하고 있습니다.

---

## 디렉토리 및 파일 구조

```text
ApprenticeProject_10th/
├── src/                                                     # 프로젝트 분석·모델링·발표자료 생성 스크립트
│   ├── 00_DataAnalysis_00_review.py                         # 전체 실험 연결 원본 센서 시계열 시각화 및 구간 요약
│   ├── 00_DataAnalysis_01_ExperimentBoundary.py             # 개별 실험 파일별 8개 센서 시계열 플롯 생성
│   ├── 00_DataAnalysis_02_ExperimentBoundary_sensor.py      # 센서별 × 카테고리별(normal/valve1/valve2/other) 실험 비교 플롯
│   ├── 00_DataAnalysis_03_CompareMeanVariance.py            # 전체 데이터 기준 정상 vs 이상 평균·분산·범위 비교
│   ├── 00_DataAnalysis_04_CompareMeanVariance_category.py   # 고장 카테고리별 정상 vs 이상 평균·분산·범위 비교
│   ├── 00_DataAnalysis_05_CompareMeanVariance_file.py       # 개별 CSV 파일별 정상 vs 이상 평균·분산·범위 분리 시각화
│   ├── 00_DataAnalysis_06_CompareMeanVariance_file_sensor.py# 개별 파일 × 개별 센서 조합별 평균·분산·범위 이미지 생성
│   ├── 00_DataAnalysis_07_ChangeValue.py                    # 실험 경계 보존 1차 차분(diff) 전체 시계열 시각화 및 CSV 저장
│   ├── 00_DataAnalysis_08_ChangeValue_Category.py           # 카테고리별 및 파일별 1차 차분(diff) 시계열 시각화 및 CSV 저장
│   ├── 00_DataAnalysis_09_statistics_wnd.py                 # 시간 윈도우(기본 60초) 이동평균·이동분산 계산 및 시각화
│   ├── 00_DataAnlaysis_10_CorrelationHeatmap.py             # 전체 센서 8종 간 피어슨 상관계수 히트맵 생성
│   ├── 00_DataAnlaysis_11_CorrelationHeatmap_abnomal.py     # anomaly 라벨과 8개 센서 간 피어슨 상관계수 히트맵 및 순위표
│   ├── skab_anomaly_detection.py                            # 정상 파일(anomaly-free) 학습 기반 PCA·Isolation Forest 비교 핵심 모듈
│   ├── 01_Detection_Statistics.py                           # 이동통계 특성(16개)을 적용한 PCA·Isolation Forest 이상 탐지
│   ├── 02_Supervised_00_base.py                             # 파일 단위 분할 + 원본 센서(8개) 지도학습(Logistic Regression, Random Forest)
│   ├── 02_Supervised_01_statistics.py                       # 파일 단위 분할 + 이동통계(16개) 지도학습 및 공통 분할/평가 헬퍼
│   ├── 03_Unsupervised_00_base.py                           # 파일 단위 분할 + 원본 센서(8개) 비지도학습(PCA, Isolation Forest)
│   ├── 03_Unsupervised_01_statistics.py                     # 파일 단위 분할 + 이동통계(16개) 비지도학습(PCA, Isolation Forest)
│   ├── make_skab_presentation.py                            # 분석 결과 지표/차트를 취합해 PPTX 보고서 자동 생성
│   └── README.md                                            # 기본 비지도 비교 스크립트 안내 문서
├── SKAB-master/                                             # SKAB 공식 데이터셋 및 벤치마크 코어 모듈
│   ├── data/                                                # anomaly-free, valve1, valve2, other CSV 데이터(구분자 `;`)
│   └── core/                                                # SKAB 공식 벤치마크 모델 및 평가 유틸리티
│       ├── Conv_AE.py                                       # 1D-CNN 기반 Convolutional Autoencoder (TensorFlow/Keras)
│       ├── Isolation_Forest.py                              # scikit-learn IsolationForest 래퍼 클래스
│       ├── LSTM_AE.py                                       # Seq2Seq LSTM Autoencoder (TensorFlow/Keras)
│       ├── LSTM_VAE.py                                      # KL Divergence + Sampling 기반 LSTM Variational Autoencoder
│       ├── MSCRED.py                                        # Multi-Scale Convolutional Recurrent Encoder-Decoder (ConvLSTM2D + Attention)
│       ├── MSET.py                                          # Multivariate State Estimation Technique (커널 기반 비모수 상태 추정)
│       ├── t2.py                                            # Hotelling's T² 및 PCA 기반 T² + Q-statistic 관리도
│       ├── Vanilla_AE.py                                    # Feed-Forward Dense Autoencoder (BatchNorm + ReLU)
│       ├── Vanilla_LSTM.py                                  # 2-Layer Stacked LSTM 시계열 예측/복원 모델
│       ├── metrics.py                                       # NAB 점수(Standard/LowFP/LowFN), 평균 탐지 지연, 이진 분류/혼동행렬 평가(`chp_score`)
│       └── utils.py                                         # SKAB 데이터 로드/분할(`load_skab`, `preprocess_skab`), 시퀀스 생성 및 결과 출력
└── outputs/                                                 # EDA 차트/통계, 모델별 평가 CSV/PNG, 생성된 PPTX 보고서
```

---

## 주요 방법론 및 알고리즘

### 1. 데이터셋 및 대상 센서
- **구성**: 정상 운전 파일(`anomaly-free/anomaly-free.csv`, 9,405행) 1개와 고장 실험 파일 34개(`valve1`, `valve2`, `other`), 총 46,806행(약 1초 간격).
- **8개 센서 변수**: `Accelerometer1RMS`, `Accelerometer2RMS`, `Current`, `Pressure`, `Temperature`, `Thermocouple`, `Voltage`, `Volume Flow RateRMS`.
- **타겟**: 시점별 이상 구간 라벨 `anomaly` (0/1) 및 변화점 `changepoint`.

### 2. 탐색적 분석 및 특성 공학 (`src/00_DataAnalysis_*.py`)
- **시계열·경계 분석**: 전체 연결 시계열, 파일별·센서×카테고리별 시계열, 파일 경계를 넘지 않는 1차 차분(`diff`) 분석.
- **통계·상관 분석**: 정상 vs 이상 상태의 평균·분산·최소/최대 범위 비교(전체/카테고리/파일/파일×센서 단위) 및 센서 간·라벨-센서 간 피어슨 상관계수 히트맵.
- **이동통계 특성 (`00_DataAnalysis_09_statistics_wnd.py`)**: `--window-seconds`(기본 60초) 시간 기반 롤링 윈도우로 8개 센서의 `_rolling_mean`, `_rolling_variance` 총 **16개 통계 피처** 생성.

### 3. 데이터 누수 방지를 위한 파일 단위 분할 (`02_Supervised_01_statistics.py`)
- 인접 시점 간 자기상관이 큰 시계열 특성상 행 단위 무작위 분할 시 발생하는 데이터 누수를 막기 위해 **실험 파일 전체를 하나의 집합(Train / Validation / Test)에만 배정**합니다.
- `anomaly-free`는 `train`에 고정 배정하고, `valve1`, `valve2`, `other` 각 카테고리 내에서 약 `60% / 20% / 20%` 비율로 파일 단위 층화 분할(`RANDOM_STATE = 42`)을 수행합니다.

### 4. 비지도 vs 지도 이상 탐지 모델 비교
- **비지도 모델 (`skab_anomaly_detection.py`, `01_Detection_Statistics.py`, `03_Unsupervised_*.py`)**:
  - `StandardScaler`로 정상 학습 데이터만 표준화.
  - **PCA Reconstruction Error**: 분산 설명력 95%(`PCA(n_components=0.95)`) 주성분 복원 MSE를 이상 점수로 산출.
  - **Isolation Forest**: `IsolationForest(n_estimators=300)`의 `-score_samples`를 이상 점수로 산출.
  - **임계값 정책**: 검증용 정상 데이터(`calibration` 또는 `validation`의 `anomaly == 0`) 점수의 **99.5% 분위수(quantile)**를 경보 임계값으로 설정.
- **지도 모델 (`02_Supervised_00_base.py`, `02_Supervised_01_statistics.py`)**:
  - **Logistic Regression**: `StandardScaler + LogisticRegression(class_weight="balanced", max_iter=2000)`.
  - **Random Forest**: `RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced_subsample")`.
  - **임계값 정책**: Validation 세트의 Precision-Recall 곡선에서 **F1-Score를 최대화하는 확률 임계값**을 선택해 Test 세트에 적용.
- **공통 평가지표**: Precision, Recall, F1-Score, ROC-AUC, PR-AUC(Average Precision), Alert Rate, Confusion Matrix(TN/FP/FN/TP).

### 5. `SKAB-master/core` 벤치마크 모델군
- 딥러닝 복원/예측 계열: `Vanilla_AE`, `Conv_AE`, `Vanilla_LSTM`, `LSTM_AE`, `LSTM_VAE`, `MSCRED` (TensorFlow/Keras 기반)
- 통계/머신러닝 계열: `MSET` (커널 유사도 기반 비모수 상태 추정), `T2` (Hotelling's $T^2$ 및 PCA $Q$-statistic), `Isolation_Forest`
- 시계열 변화점 평가(`metrics.py`): NAB 점수(`Standard`, `LowFP`, `LowFN`), 평균 탐지 지연(`average_time`), 이진 지표(`F1`, `FAR`, `MAR`).

---

## 실행 환경 및 실행 방법

### 주요 사용 라이브러리
- `src/` 파이프라인: `pandas`, `numpy`, `matplotlib`, `scikit-learn`, `python-pptx` (`make_skab_presentation.py` 실행 시)
- `SKAB-master/core/` 참조 모듈 사용 시 추가: `tensorflow`, `scipy`

```bash
pip install pandas numpy matplotlib scikit-learn python-pptx
# SKAB-master/core 딥러닝/통계 모델 사용 시:
pip install tensorflow scipy
```

### 실행 순서 및 명령어

모든 명령은 프로젝트 루트(`ApprenticeProject_10th/`)에서 실행합니다.

1. **탐색적 데이터 분석(EDA) 및 이동통계 생성**
   ```bash
   python src/00_DataAnalysis_00_review.py
   python src/00_DataAnalysis_01_ExperimentBoundary.py
   python src/00_DataAnalysis_02_ExperimentBoundary_sensor.py
   python src/00_DataAnalysis_03_CompareMeanVariance.py
   python src/00_DataAnalysis_04_CompareMeanVariance_category.py
   python src/00_DataAnalysis_05_CompareMeanVariance_file.py
   python src/00_DataAnalysis_06_CompareMeanVariance_file_sensor.py
   python src/00_DataAnalysis_07_ChangeValue.py
   python src/00_DataAnalysis_08_ChangeValue_Category.py
   python src/00_DataAnalysis_09_statistics_wnd.py --window-seconds 60
   python src/00_DataAnlaysis_10_CorrelationHeatmap.py
   python src/00_DataAnlaysis_11_CorrelationHeatmap_abnomal.py
   ```

2. **비지도 이상 탐지 (정상 파일 학습 기준 및 파일 단위 분할 기준)**
   ```bash
   # anomaly-free 학습 → 전체 34개 고장 실험 평가 (원본 센서)
   python src/skab_anomaly_detection.py

   # 파일 단위 분할 기준 비지도 베이스라인 (원본 센서)
   python src/03_Unsupervised_00_base.py

   # 이동통계 피처 기반 비지도 탐지 (입력 폴더 경로 지정 가능)
   python src/01_Detection_Statistics.py --input-dir outputs/data_review/rolling_statistics_60_seconds
   python src/03_Unsupervised_01_statistics.py --input-dir outputs/data_review/rolling_statistics_60_seconds
   ```
   > 참고: `01_Detection_Statistics.py`, `02_Supervised_01_statistics.py`, `03_Unsupervised_01_statistics.py`의 기본 `--input-dir`은 `outputs/data_review/rolling_statistics_window_60`으로 설정되어 있으므로, `00_DataAnalysis_09_statistics_wnd.py`로 생성한 `outputs/data_review/rolling_statistics_60_seconds`를 사용할 경우 `--input-dir` 인자를 명시해 주세요.

3. **지도 이상 탐지 (파일 단위 분할 기준)**
   ```bash
   python src/02_Supervised_00_base.py
   python src/02_Supervised_01_statistics.py --input-dir outputs/data_review/rolling_statistics_60_seconds
   ```

4. **분석 결과 발표 자료(PPTX) 자동 생성**
   ```bash
   python src/make_skab_presentation.py
   ```
   > 선행 조건: `00_DataAnalysis_04_CompareMeanVariance_category.py`, `02_Supervised_00_base.py`, `02_Supervised_01_statistics.py`, `03_Unsupervised_00_base.py`의 결과물이 `outputs/` 하위에 존재해야 합니다.

---

## 예상 출력 및 생성 산출물

- `outputs/data_review/`:
  - 원본 시계열(`all_sensor_timeseries.png`, `by_experiment/`, `by_sensor_category/`)
  - 정상 vs 이상 통계표 및 그래프(`statistics/`, `statistics_by_category/`, `statistics_by_file/`, `statistics_by_file_sensor/`)
  - 1차 차분(`change_values/`, `change_values_by_category/`), 이동통계(`rolling_statistics_60_seconds/`), 상관 히트맵(`correlation/`)
- `outputs/` 및 `outputs/{detection_statistics_window_60, unsupervised_base_raw, unsupervised_statistics_window_60}/`:
  - `data_summary.csv`, `normal_sensor_statistics.csv`, `normal_sensor_distributions.png`
  - `model_metrics.csv`, `anomaly_scores.csv`(또는 `test_anomaly_scores.csv`), `model_confusion_matrices.csv`
  - `model_metric_comparison.png`, `anomaly_score_distributions.png`, `example_anomaly_scores.png`, `model_confusion_matrices.png`
- `outputs/{supervised_base_raw, supervised_base_statistics_window_60}/`:
  - `experiment_split.csv`, `model_metrics.csv`, `test_predictions.csv`, `model_metric_comparison.png`, `model_confusion_matrices.png`
- `outputs/four_model_comparison.png` 및 `outputs/SKAB_anomaly_detection_learning_v4.pptx`: 4개 모델(PCA, Isolation Forest, Logistic Regression, Random Forest) 통합 비교 차트 및 최종 발표 슬라이드.
