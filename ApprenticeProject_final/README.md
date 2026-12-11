# ApprenticeProject_final

저전력 3상 BLDC 모터에서 부하 물체의 무게(관성)를 사전에 알지 못하는 상태에서, **가속 및 정속 주행 구간의 Hall 센서 데이터와 BLDC 구동 옵션(`pwm_up`, `max_pwm`, `pwm_down`)만으로 브레이크 없이 순수 Coast(관성 정지)하여 목표 위치에 정확히 정지할 수 있는 최적 감속 시작 시점**을 예측하는 AI 회귀 모델 프로젝트입니다.

## 프로젝트 목표 및 개요

- **대상 장비**: 3상 6-step commutation BLDC 모터 (Hall 센서 상승 엣지 기반 로깅)
- **핵심 문제**: 무부하 기준의 고정 감속 제어는 무거운 부하 물체 장착 시 관성으로 인해 큰 오버슈트(Overshoot)를 발생시킴
- **해결 전략**:
  - **데이터 누수(Data Leakage) 차단**: 감속 시작 이전(`accel` + `cruise`) 구간의 Hall 관측값과 구동 옵션만 입력 피처(`X`)로 사용하고, 실제 감속 거리(`decel_distance = final_position - decel_start_pos`)를 타깃(`y`)으로 학습
  - **목표 위치 독립적 제어**: 예측된 감속 거리(`pred_decel_distance`)로부터 `pred_decel_start_pos = target_pos - pred_decel_distance`로 최적 감속 시작 위치를 역산
  - **단계적 모델 고도화**: 전류 포함/제외 비교(`02_`~`03_`) → BLDC 구동 옵션 반영 직접 예측(`04_`) → 이론적 PWM 램프 거리 대비 **잔차(`extra_coast_distance`) 예측 + 물체별 균형 가중치**(`05_`) → **관성(J)·마찰(B) 분리 물리 피처 및 가속 곡률 피처(33개)**(`06_`) → 순수 물리 알고리즘 대비 비교(`07_`) 및 오차·노이즈·분포 진단(`09_`~`11_`)

## 디렉터리 및 파일 구조

```text
ApprenticeProject_final/
├── source/
│   ├── MotorSensing/                                # BLDC 모터 데이터 수집용 C# (.NET Windows WPF) 앱
│   └── AI_Model/
│       ├── 00_config.py                             # 학습(RAW_DATA_DIR) 및 테스트(RAW_TEST_DIR) 원시 CSV 경로 설정
│       ├── 01_DataAnalysis.py                       # CSV 메타데이터/시계열 로더, 3-edge 이동평균 속도 및 accel/cruise/decel 구간 분리, EDA 시각화
│       ├── 02_DecelStartExperiment.py               # 감속 이전 피처(추정 전류 포함 16개) 기반 5종 모델 감속 거리 예측 실험
│       ├── 03_DecelStartExperiment_NoCurrent.py     # 추정 전류를 제외한 Hall+PWM 11개 피처 기반 5종 모델 감속 거리 예측 실험
│       ├── 04_DecelStartPredictor.py                # BLDC 구동 옵션(pwm_up/max_pwm/pwm_down) + Hall 13개 피처 기반 감속 거리 직접 예측 및 감속 시작점 역산
│       ├── 05_DecelResidualPredictor.py             # 이론 PWM 램프 거리 대비 잔차(extra_coast_distance) 예측 + 물체별 균형 가중치 적용 (6종 모델)
│       ├── 06_DecelPhysicsFeatures.py               # 초기 3샘플 노이즈 제거 + 관성(J)/마찰(B) 분리 및 가속 4구간·곡률 피처(총 33개) 기반 잔차 예측
│       ├── 07_PhysicsAlgorithmVsAI.py               # 순수 물리 알고리즘 4종(PWM 공식, 가속 대칭, 온라인 ODE 적분, 4-파라미터 피팅) vs AI 모델 성능 비교
│       ├── 08_GenerateArchitectureDiagram.py        # 발표/보고서용 파이프라인 및 모델 입출력 아키텍처 다이어그램 PNG 생성
│       ├── 09_SignedErrorAnalysis.py                # Hold-out Test 대상 부호 포함 정지 오차(Overshoot/Undershoot) 통계 및 분포 시각화
│       ├── 10_NoiseAndOverfitDiagnosis.py           # 동일 조건 반복 주행 간 피처별 노이즈 증폭도(CV%) 분석 (적분/평균 vs 1·2차 미분 피처 비교)
│       ├── 11_TrainVsTestObjectMap.py               # 학습 물체(6종) vs Hold-out Test 물체(4종)의 물리 특성 분포 및 추세 곡선 비교 맵
│       ├── REPORT_BLDC_Decel_AI.md                  # 전체 실험 결과 및 분석 종합 보고서
│       └── analysis_output/                         # 각 스크립트별 생성 CSV, 그래프(.png), 다이어그램 저장 폴더
└── README.md
```

## 주요 방법론 및 모델 구성

### 1. 데이터셋 및 전처리 (`00_config.py`, `01_DataAnalysis.py`)
- **데이터 구성**:
  - `RAW_DATA_DIR` (`raw_data_for_apprentice`): 학습용 물체 6종 (`00_NONE`, `01_SP01` ~ `01_SP05`)
  - `RAW_TEST_DIR` (`raw_data_for_test`): 학습에 포함되지 않은 Hold-out Test 신규 물체 4종 (`TEST_01` ~ `TEST_04`)
- **신호 처리**: 6-step commutation 3상 전기각 1주기(3 rising edges) 특성을 반영한 `speed_ma3` 이동평균 속도 계산, PWM 프로파일 기반 `accel`/`cruise`/`decel` 자동 라벨링, `06_`에서 기동 초기 3샘플 노이즈 제거.

### 2. 피처 엔지니어링 및 잔차 학습 (`04_` → `05_` → `06_`)
- **기본 구동 옵션 (5개)**: `pwm_up`, `max_pwm`, `pwm_down`, `inv_pwm_down`, `planned_decel_ramp_pos`
- **기본 Hall 관측 피처 (8개)**: `accel_pos_span`, `accel_slope`, `cruise_speed_mean`, `cruise_speed_last`, `cruise_speed_std`, `cruise_speed_sq`, `speed_per_pwm`, `energy_per_pwm_down`
- **물리 분리 피처 (8개, `06_`)**: `accel_time_s`, `dv_dt_mean`, `early_dv_dt`, `late_dv_dt`, `friction_proxy`, `inertia_proxy`, `tau_proxy`, `coast_proxy_pos`
- **가속 프로파일·곡률 피처 (12개, `06_`)**: 가속 4분위 속도비/가속도(`q1~q4`), `accel_curvature_mean`, `accel_mid_curvature`, `t50_s`, `t80_s`, `t50_to_t80_ratio`
- **잔차 타깃 (`05_`, `06_`)**: `extra_coast_distance = decel_distance - planned_decel_ramp_pos`를 물체별 역빈도 균형 가중치(`1 / count`)로 학습한 뒤, `planned_decel_ramp_pos + pred_extra`로 최종 감속 거리 복원.

### 3. 비교 모델 및 3단계 검증 체계
- **경량 회귀 모델 6종**: `MLP(Small, 32-16)`, `Poly2_Ridge`, `Ridge(Linear)`, `GBR(Huber)`, `GBR(Squared)`, `RandomForest`
- **비교 물리 알고리즘 4종 (`07_`)**: 이론적 PWM 램프 공식, 가속 거리 대칭 근사, 1ms Euler 수치 적분 온라인 운동방정식(ODE) 시뮬레이터, 4-파라미터 물리 공식 최소자승 캘리브레이션
- **검증 체계**:
  1. `5-Fold CV` (학습 물체 내 일반화)
  2. `LOOO` (`LeaveOneGroupOut`, 학습 물체 중 1종씩 제외한 미지 물체 교차검증)
  3. `Hold-out Test` (`RAW_TEST_DIR`의 신규 미지 물체 4종 최종 평가)
- **평가 지표**: `MAE (pos)`, `RMSE (pos)`, `R2`, `±15 pos` 이내 달성률, 부호 포함 오차(`Overshoot`/`Undershoot` 비율 및 최대 오버슈트)

## 설치 및 실행 방법

### 필요 라이브러리
별도 `requirements.txt`는 없으며, 아래 Python 패키지가 필요합니다.

```powershell
pip install numpy pandas matplotlib scikit-learn
```

### 데이터 경로 확인 (`00_config.py`)
실행 전 `source/AI_Model/00_config.py`의 `RAW_DATA_DIR`, `RAW_TEST_DIR` 경로가 로컬 데이터 위치와 일치하는지 확인합니다.

### 실행 순서
`source/AI_Model` 디렉터리에서 순서대로 실행합니다. (각 스크립트가 `importlib.import_module("00_config")` 등으로 같은 폴더의 이전 모듈을 로드합니다.)

```powershell
cd source/AI_Model

# 1. 탐색적 데이터 분석 (EDA)
python 01_DataAnalysis.py

# 2. 초기 감속 거리 예측 실험 (전류 포함 vs 제외)
python 02_DecelStartExperiment.py
python 03_DecelStartExperiment_NoCurrent.py

# 3. 단계별 AI 모델 고도화 (직접 예측 -> 잔차 예측 -> 물리 피처 33개)
python 04_DecelStartPredictor.py
python 05_DecelResidualPredictor.py
python 06_DecelPhysicsFeatures.py

# 4. 순수 물리 알고리즘 vs AI 비교
python 07_PhysicsAlgorithmVsAI.py

# 5. 아키텍처 다이어그램 및 심층 오차/노이즈/물체 분포 진단
python 08_GenerateArchitectureDiagram.py
python 09_SignedErrorAnalysis.py
python 10_NoiseAndOverfitDiagnosis.py
python 11_TrainVsTestObjectMap.py
```

## 주요 출력 파일 (`source/AI_Model/analysis_output/`)

- `analysis_output/`: `01_DataAnalysis.py` 요약 통계 CSV 및 대표 주행 프로파일/물체별 특성 비교 그래프
- `analysis_output/experiment/`, `experiment_no_current/`: 전류 포함(`02_`) 및 전류 제외(`03_`) 실험 성능 비교표 및 예측 산점도
- `analysis_output/04_decel_start_predictor/`: 13개 피처 직접 예측 모델의 5-Fold / LOOO / Hold-out Test 성능표 및 시각화
- `analysis_output/05_decel_residual_predictor/`: 잔차 예측 모델 평가 결과 및 `data_trace/` 추적 데이터
- `analysis_output/06_decel_physics_features/`: 33개 물리·곡률 피처 기반 잔차 예측 성능표, 피처 중요도 및 비교 그래프
- `analysis_output/07_physics_algo_vs_ai/`: 순수 물리 알고리즘 4종 vs AI 모델 MAE 및 ±15 pos 달성률 비교 결과
- `analysis_output/diagrams/`: `slide01_data_pipeline_flow.png`, `slide02_model_io_architecture.png`
- `analysis_output/09_signed_error_analysis/`: `01_signed_error_summary.csv`, 물체별 부호 포함 오차 요약 및 Overshoot/Undershoot 분포 히스토그램
- `analysis_output/10_noise_overfit_diagnosis/`: 피처별 반복 측정 변동계수(CV%) 랭킹 및 적분 vs 1·2차 미분 노이즈 증폭 비교 그래프
- `analysis_output/11_train_vs_test_object_map/`: Train(6종) vs Hold-out Test(4종) 물리 특성 2D 맵 및 3-패널 추세 곡선 비교 그래프
