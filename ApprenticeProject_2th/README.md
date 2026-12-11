# ApprenticeProject_2th

Motor Driver의 1ms 단위 `MOVELOG_*.csv` 시계열 로그에서 특징량(feature)을 추출하고, 모터 제어 핵심 파라미터인 `inertia(I)`, `load(L)`, `ki(KI)`를 예측하는 제조 AI 머신러닝/딥러닝 프로젝트입니다.

## 프로젝트 목표 및 개요

- **입력 데이터**: `data_train/MOVELOG_*.csv`, `data_validation/MOVELOG_*.csv`, `data_test/MOVELOG_*.csv` (단일 CSV 파일 1개 = 1개 샘플)
- **입력 변수 (`X`)**: raw 시계열(`time_ms`, `pos_delta`, `control_speed`, `pwm_out`, `current`, `flags`)에서 추출한 통계/동작 특징량과 SMOVE 조건 메타데이터(`target`, `accel`, `decel`, `max_speed`, `max_pwm`, `current_limit` 등)
  - 단, `resistance`는 label shortcut 방지를 위해 모든 학습/분석 입력에서 제외
- **출력 변수 (`Y`)**: `inertia(I)`, `load(L)`, `ki(KI)` (Multi-output 회귀)
- **비교 모델 및 실험 범위**:
  - **RandomForest** (`MultiOutputRegressor(RandomForestRegressor)`): 기본 모델 학습, 전처리/튜닝 비교, 단건 추론
  - **MLP 신경망** (`MLPRegressor`): Scaling(`none`, `standard`, `minmax`) 및 하이퍼파라미터 36개 조합 탐색, Validation 기준 `best`/`middle`/`worst` 모델 비교
  - **휴리스틱(Heuristic) 기준선**: Feature-Label 상관관계 분석 및 Train Feature Rank 기반 규칙 예측
  - **SVR 심층 비교**: Train/Validation 분리 vs 병합 전략 비교, Scaling 미적용 Grid Search, Scaling(`none`, `standard`, `minmax`, `robust`) + Grid Search 비교 및 개선율 리포트
  - **다중 ML 모델 Grid Search**: `RandomForest`, `GradientBoosting`, `SVR(StandardScaler)`, `KNN(MinMaxScaler)` 통합 비교
- **평가 지표**: `MAE`, `RMSE`, `R2`, `±1 accuracy` (`|y_true - y_pred| <= 1.0` 비율)

## 디렉터리 및 파일 구조

```text
ApprenticeProject_2th/
├── data_train/                                      # 학습용 MOVELOG_*.csv
├── data_validation/                                 # 검증용 MOVELOG_*.csv
├── data_test/                                       # 최종 평가용 MOVELOG_*.csv
├── outputs/                                         # 데이터셋, 모델(.joblib), 리포트(.txt/.html/.csv), 그래프(plots/)
├── src/
│   ├── 1_build_dataset.py                           # MOVELOG CSV 파싱, 특징량 추출 및 품질 점검
│   ├── 1_visualize_dataset.py                       # Raw 파형, 조건별 오버레이, 산점도, 히스토그램, 상관관계 히트맵 HTML 생성
│   ├── 2_compare_preprocessing_and_tuning.py        # RandomForest Scaling(None/Standard/MinMax) 및 GridSearchCV 비교 (LOO CV)
│   ├── 2_ml_train_model.py                          # Multi-output RandomForest 모델 GridSearchCV 학습 및 저장
│   ├── 2_ml_evaluate_test.py                        # 학습된 RandomForest 모델의 data_test 최종 평가
│   ├── 2_ml_predict_one.py                          # 단일 MOVELOG CSV에 대한 I, L, KI 추론 CLI
│   ├── 3_deep_train_model.py                        # MLPRegressor 36개 조합 탐색 및 best/middle/worst 모델 저장
│   ├── 3_deep_evaluate_test.py                      # MLP best/middle/worst 모델의 data_test 비교 평가 및 HTML 리포트
│   ├── 4_heuristic_data_analysis.py                 # 핵심 특징량-타깃 상관관계 분석 및 Rank 매핑 휴리스틱 기준선 평가
│   ├── 5_0_svr_train_validation_split_compare.py    # SVR(RobustScaler) 기반 Train/Val 분리 vs 병합 학습 전략 비교
│   ├── 5_1_svr_hyperparameter_only.py               # Data Scaling 없이 SVR 24개 하이퍼파라미터 Grid Search 및 best/middle/worst 비교
│   ├── 5_2_svr_hyperparameter_scaling.py            # SVR 하이퍼파라미터 + Scaler(none/standard/minmax/robust) 조합 비교
│   ├── 5_3_svr_scaling_result_report.py             # 5_1(No Scaling) vs 5_2(Best Scaling) 성능 개선율 종합 리포트
│   └── 5_grid_search_ml.py                          # RandomForest/GradientBoosting/SVR/KNN 다중 모델 Grid Search 비교 및 최종 평가
├── make_project_ppt.py                              # 과제 발표용 PPT 자동 생성 스크립트
├── requirements.txt                                 # Python 패키지 의존성
└── README.md
```

## 주요 방법론 및 특징량

### 1. 특징량 추출 (`src/1_build_dataset.py`)
- **동작/시간**: `sample_count`, `duration_ms`, `pos_total`, `abs_pos_total`, `moving_ratio`, `fault_ratio`(`flags & 0x10`), `stopping_ratio`(`flags & 0x08`)
- **속도**: `speed_peak`, `speed_avg`, `speed_std`, `speed_p50`, `speed_p90`, `speed_rise_time_ms`(최대 속도의 90% 도달 시간)
- **전류**: `current_peak`, `current_avg`, `current_std`, `current_ripple`, `current_p90`
- **PWM 및 에너지**: `pwm_peak`, `pwm_avg`, `pwm_std`, `speed_per_pwm_gain`, `energy_proxy`(`sum(current * pwm)`)
- **품질 점검**: 샘플 수 100 미만, 전류/속도/위치 변화량 0 이하, 라벨 누락 여부를 `quality_issues`에 기록

### 2. Data Leakage 방지 및 데이터 분할
- `data_train`, `data_validation`, `data_test` 디렉터리를 명시적으로 분리하여 모델 선택은 `validation`에서만 수행하고, `test`는 최종 평가에만 사용합니다.
- 모든 Scaling 실험(`StandardScaler`, `MinMaxScaler`, `RobustScaler`)은 `sklearn.pipeline.Pipeline` 내부에 포함하여 `train`에만 `fit`하고 `validation`/`test`에는 `transform`만 적용합니다.

### 3. 모델별 핵심 실험 구성
- **Tree 계열 vs 거리/경사 기반 모델**: Tree 기반(`RandomForest`)은 스케일링 영향이 미미한 반면, 경사/거리 기반(`MLP`, `SVR`, `KNN`)은 특징량 단위 차이(`duration_ms`, `energy_proxy` 등)로 인해 Data Scaling이 성능에 큰 영향을 미침을 실험으로 검증합니다.
- **모델 선택 기준**: Validation 평균 MAE(`val_mean_mae`) 기준으로 최적 모델(및 비교용 `middle`/`worst` 모델)을 선정합니다.

## 설치 및 실행 순서

### 환경 설정
주요 의존성(`requirements.txt`): `pandas>=2.0`, `numpy>=1.24`, `scikit-learn>=1.3`, `matplotlib>=3.7`, `joblib>=1.3`, `python-pptx>=0.6.23`

```powershell
pip install -r requirements.txt
```

### 전체 파이프라인 실행
프로젝트 루트(`ApprenticeProject_2th`)에서 순서대로 실행합니다.

```powershell
# 1. 데이터셋 생성 및 시각화
python src/1_build_dataset.py
python src/1_visualize_dataset.py

# 2. RandomForest 전처리 비교, 학습 및 평가
python src/2_compare_preprocessing_and_tuning.py
python src/2_ml_train_model.py
python src/2_ml_evaluate_test.py

# 3. 딥러닝(MLP) 모델 탐색 및 평가
python src/3_deep_train_model.py
python src/3_deep_evaluate_test.py

# 4. 휴리스틱 상관관계 분석 및 규칙 기반 예측
python src/4_heuristic_data_analysis.py

# 5. SVR 분할 전략/하이퍼파라미터/스케일링 비교 및 다중 ML Grid Search
python src/5_0_svr_train_validation_split_compare.py
python src/5_1_svr_hyperparameter_only.py
python src/5_2_svr_hyperparameter_scaling.py
python src/5_3_svr_scaling_result_report.py
python src/5_grid_search_ml.py

# 6. 단일 MOVELOG CSV 추론 (data_test 내 실제 파일 경로 지정)
python src/2_ml_predict_one.py --file data_test/<MOVELOG_파일명>.csv

# 7. 발표용 PPT 생성
python make_project_ppt.py
```

## 주요 출력 파일 (`outputs/`)

### 1단계: 데이터셋 및 시각화
- `outputs/1_dataset_features.csv`: 학습/검증/평가용 통합 feature table
- `outputs/1_movelog_raw_summary.csv`: raw 시계열 컬럼별 min/max/mean/std 요약
- `outputs/1_dataset_quality_report.txt`: CSV 파싱 결과 및 품질 점검 로그
- `outputs/1_visual_report.html`: 데이터 시각화 종합 HTML 리포트
- `outputs/plots/{raw,compare,features}/`: 대표 raw 파형, 조건별 오버레이, 산점도, 히스토그램, 상관관계 히트맵

### 2단계: RandomForest 머신러닝
- `outputs/2_preprocessing_tuning_comparison.{txt,csv}`: RandomForest scaling 및 GridSearchCV 비교 결과
- `outputs/2_ml_model_i_l_ki.joblib`: 학습된 RandomForest 모델 bundle
- `outputs/2_ml_evaluation_report.txt`: Validation/CV 평가 리포트
- `outputs/2_ml_feature_importance.csv`: Feature 중요도
- `outputs/2_ml_test_evaluation_report.txt`, `outputs/2_ml_test_predictions.csv`: `data_test` 최종 평가 및 예측값

### 3단계: Deep MLP 신경망
- `outputs/3_deep_mlp_model.joblib`, `3_deep_mlp_model_{best,middle,worst}.joblib`: MLP 모델 bundle
- `outputs/3_deep_hyperparameter_results.csv`, `3_deep_model_selection_top10.csv`: 36개 후보 탐색 결과 및 상위 10개
- `outputs/3_deep_learning_report.txt`, `3_deep_model_selection_report.txt`, `3_deep_selected_models.{csv,report.txt}`: 학습 및 모델 선택 리포트
- `outputs/3_deep_test_evaluation_report.txt`, `3_deep_test_report.html`: `data_test` 최종 비교 리포트
- `outputs/3_deep_test_predictions.csv`, `3_deep_test_metrics.csv`, `3_deep_test_error_summary.csv`, `3_deep_test_model_comparison.csv`: Test 예측 및 오차 요약
- `outputs/plots/deep/`, `outputs/plots/deep_test/`: Loss curve, scaler boxplot, pred-vs-true, 오차 분포 그래프

### 4단계: 휴리스틱 분석
- `outputs/4_heuristic_analysis_report.{txt,html}`: 휴리스틱 상관관계 및 규칙 예측 리포트
- `outputs/4_heuristic_feature_label_correlation.csv`: Feature-Label 상관계수 표
- `outputs/4_heuristic_rule_predictions.csv`, `outputs/4_heuristic_rule_metrics.csv`: 규칙 기반 예측 결과 및 지표
- `outputs/plots/heuristic/`: 상관관계 히트맵 및 예측 산점도

### 5단계: SVR 비교 및 다중 ML Grid Search
- `outputs/5_0_svr_train_validation_split_compare_{report.txt,report.html,summary.csv,predictions.csv}` 및 `5_0_svr_{split_selected,train_validation_merged}_model.joblib`: Split vs Merged 학습 전략 비교
- `outputs/5_1_svr_hyperparameter_only_{model.joblib,results.csv,test_metrics.csv,cv_results.csv,report.txt,report.html}`: Scaling 미적용 SVR Grid Search 결과
- `outputs/5_2_svr_hyperparameter_scaling_{model.joblib,results.csv,test_metrics.csv,report.txt,report.html}`: SVR 하이퍼파라미터 + Scaling 조합 결과
- `outputs/5_3_svr_scaling_{summary_table.csv,improvement_table.csv,result_report.txt,result_report.html}`: No Scaling 대비 Best Scaling 성능 개선율 종합 리포트
- `outputs/5_grid_search_ml_{best_model.joblib,cv_results.csv,validation_results.csv,test_metrics.csv,test_predictions.csv,report.txt,report.html}`: 다중 ML 모델 Grid Search 비교 및 최종 Test 평가 결과
- `outputs/plots/{svr_train_validation_compare,svr_hyperparameter_only,svr_hyperparameter_scaling,svr_scaling_report,grid_search_ml}/`: 각 실험별 시각화 그래프

### 문서 산출물
- `Manufacturing_AI_Motor_ML_Project.pptx`: 과제 발표용 PPT (`make_project_ppt.py` 생성)

## 과제 절차 대응

- **데이터셋 획득 및 문제 정의**: `MOVELOG_*.csv`에서 입력 변수 `X`와 출력 변수 `Y`(`inertia`, `load`, `ki`) 정의 (`resistance` 제외)
- **데이터 분할 및 비교**: `data_train`, `data_validation`, `data_test` 폴더 명시적 분리 및 `5_0` 스크립트를 통한 Split vs Merged 전략 비교
- **하이퍼파라미터 조정**: RandomForest, MLP, SVR, 다중 ML 모델 대상 Grid Search 수행
- **데이터 스케일링 및 이유 설명**: Tree 모델(`RandomForest`)과 경사/거리 기반 모델(`MLP`, `SVR`, `KNN`)에서의 스케일링 효과 비교 및 `Pipeline` 기반 Data Leakage 방지
- **최종 성능 평가**: `MAE`, `RMSE`, `R2`, `±1 accuracy` 기반 객관적 일반화 성능 검증
