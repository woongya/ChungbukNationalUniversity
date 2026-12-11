# 저전력 BLDC 모터의 최적 Coast 감속 시점 예측 AI 모델 개발 보고서

> **프로젝트 목표**: 부하 물체의 무게(관성)를 모르는 상태에서, 가속 및 주행 구간의 Hall 센서 데이터와 BLDC 구동 옵션(`pwm_up`, `max_pwm`, `pwm_down`)만으로 **브레이크 없이 순수 Coast(관성 정지)하여 목표 위치에 정확히 멈추는 최적 감속 시작 시점**을 AI로 예측

---

## 1. 데이터셋 선정 및 문제 정의 (`01_DataAnalysis.py`)

### 1.1 산업 데이터셋 선정 및 구성
- **대상 장비**: 3상 6-step commutation BLDC 모터 (Hall 센서 상승 엣지 기반 로깅)
- **수집 규모** (`00_config.py` 기준, Train / Hold-out Test 완전 분리):
  - **학습 데이터 (`raw_data_for_apprentice`)**: 총 1,518개 CSV (유효 **1,477건**), **물체 6종** (`00_NONE`, `01_SP01` ~ `01_SP05`)
  - **Hold-out Test (`raw_data_for_test`)**: 총 192개 CSV (유효 **182건**), 학습에 전혀 포함되지 않은 **신규 미지 물체 4종** (`TEST_01` ~ `TEST_04`)
  - 구동 조건: `max_pwm` 300~800 (50 단위), 가/감속 스텝 `[1, 2, 4, 7]` (대칭 및 비대칭 조합 포함)
- **주요 데이터 필드**:
  - **시계열 센서 로그**: `position`(Hall 상승 엣지 누적 위치), `delta_us`(이전 상승 엣지와의 시간차, μsec), `pwm_duty`(3상 공급 PWM, 0.1% 단위)
  - **메타데이터 (`# key=value`)**: `test_name`(물체 ID), `pwm_start_0p1pct`, `pwm_max_0p1pct`, `pwm_up_0p1pct_per_position`, `pwm_down_0p1pct_per_position`, `move_target_position`, `final_position`
  - *(전류 컬럼 `estimated_current_*`는 실제 전류 센서가 아닌 계산 파생값이므로 제외하고, 순수 Hall 센서 + PWM 설정만으로 모델링)*

### 1.2 탐색적 데이터 분석(EDA) 및 문제 정의
- 6-step commutation 3상 모터의 전기각 1주기(3 rising edges) 특성을 반영해 `speed_ma3`(3-point 이동평균 속도)로 리플을 완화하고, PWM 프로파일 기준으로 **가속(`accel`) / 주행(`cruise`) / 감속(`decel`)** 구간을 자동 분리했습니다.
- **핵심 문제**: 기존 고정 감속 제어는 무부하(`00_NONE`, MAE `1.00 pos`) 기준으로 맞춰져 있어, **무거운 물체 장착 시 관성으로 `158 ~ 218 pos`의 심각한 오버슈트**가 발생합니다. (전체 기존 MAE: Train **`103.42 pos`**, Hold-out Test **`91.23 pos`**)
- **해결 목표**: 저전력 구동을 위해 브레이크를 최소화한 **순수 Coast 정지**를 유지하면서, **가속·주행 구간의 Hall 패턴과 설정 감속도(`pwm_down`)만으로 최적 감속 시작 위치(`pred_decel_start_pos`)를 예측**하는 AI 회귀 모델 개발

#### 학습 데이터 물체별 요약 (`raw_data_for_apprentice`, 1,477건)
| 물체 ID (`test_name`) | 샘플 수 | 평균 주행 속도 (edge/s) | 평균 가속 시간 (s) | 초반 가속도 (`early_dv_dt`) | 평균 추가 밀림 거리 (pos) | 기존 정지 오차 MAE (pos) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `00_NONE` (무부하) | 190 | 822.0 | 0.30 | 2,955.1 | -11.28 | 1.00 |
| `01_SP01` | 259 | 755.4 | 0.31 | 2,118.2 | +3.42 | 12.96 |
| `01_SP02` | 255 | 688.2 | 0.35 | 1,545.1 | +59.60 | 69.17 |
| `01_SP05` | 255 | 633.5 | 0.37 | 1,307.0 | +105.76 | 114.49 |
| `01_SP04` | 257 | 550.8 | 0.43 | 963.0 | +168.86 | 176.46 |
| `01_SP03` | 261 | 584.0 | 0.43 | 975.6 | +209.99 | 218.45 |

#### Hold-out Test 물체별 요약 (`raw_data_for_test`, 182건)
| 물체 ID (`test_name`) | 샘플 수 | 평균 주행 속도 (edge/s) | 평균 감속 거리 (pos) | 기존 정지 오차 MAE (pos) |
| :--- | :---: | :---: | :---: | :---: |
| `TEST_01` | 45 | 699.9 | 317.6 | 107.93 |
| `TEST_02` | 46 | 809.1 | 204.2 | 9.04 |
| `TEST_03` | 45 | 730.2 | 292.7 | 86.80 |
| `TEST_04` | 46 | 497.8 | 365.3 | 160.37 |

![대표 주행 프로파일](./analysis_output/01_sample_trajectory.png)
![물체별 주행 특성 비교](./analysis_output/02_object_comparison.png)

---

## 2. AI 모델 설계 및 구현 (`04_`, `08_`)

### 2.1 문제 유형 및 입·출력 구조
- **문제 유형**: **회귀 (Regression)**
- **데이터 누수(Data Leakage) 원천 차단**:
  - CSV 1개 파일(~1,000행 시계열)을 1건의 학습 샘플 `(X, y)`로 요약
  - **입력(`X`)**: 감속 시작 이전(**가속 + 주행 구간**)의 Hall 센서 관측값과 BLDC 구동 옵션(`pwm_up`, `max_pwm`, `pwm_down`)만 사용
  - **정답(`y`)**: **감속 구간**의 실제 이동 거리(`decel_distance = final_position - decel_start_pos`)만 타깃 계산에 사용
- **감속 시작 시점 역산**: 제동 거리(`decel_distance`)는 감속 시작 위치와 무관하게 현재 속도·물체 관성·감속도(`pwm_down`)로 결정되므로, `pred_decel_distance`를 먼저 예측한 뒤 **`pred_decel_start_pos = target_pos - pred_decel_distance`**로 감속 시작 시점을 계산 *(목표 위치가 바뀌어도 재학습 없이 적용 가능)*

![전체 데이터 처리 및 학습 파이프라인](./analysis_output/diagrams/slide01_data_pipeline_flow.png)
![AI 모델 입출력 및 제어 구조](./analysis_output/diagrams/slide02_model_io_architecture.png)

### 2.2 통일된 실험 모델 6종 및 3단계 검증 체계
임베디드 실시간 추론을 고려해 모든 실험(`04_`, `05_`, `06_`)에서 **동일한 경량 회귀 모델 6종**을 비교했습니다.
- **모델 6종**: `MLP(Small, 32-16)`, `Poly2_Ridge`, `Ridge(Linear)`, `GBR(Huber)`, `GBR(Squared)`, `RandomForest`
- **3단계 검증**:
  1. **5-Fold CV**: 학습 물체와 유사 조건에서의 정확도
  2. **LOOO (Leave-One-Object-Out)**: 학습 물체 6종 중 1종씩 통째로 제외한 미지 물체 교차검증
  3. **Hold-out Test (`raw_data_for_test`)**: 별도 수집한 **신규 미지 물체 4종(`TEST_01 ~ TEST_04`, 182건)** 최종 평가

---

## 3. 모델 성능 개선 및 최적화 (`04_` → `05_` → `06_`)

### 3.1 단계별 개선 설계 비교
| 구분 | `04_DecelStartPredictor` | `05_DecelResidualPredictor` | `06_DecelPhysicsFeatures` |
| :--- | :--- | :--- | :--- |
| **입력 피처 수** | **13개** (구동 옵션 5 + 기본 Hall 8) | **13개** (`04_`와 동일) | **33개** (`05_` + 관성·마찰 8 + 가속 4구간·곡률 12) |
| **초기 노이즈 제거** | 미적용 | 미적용 | **기동 초기 3샘플 노이즈 제거** |
| **샘플 가중치** | 미적용 | **물체별 균형 가중치** (`1/count`) | **물체별 균형 가중치** (`1/count`) |
| **모델 직접 출력 (`ŷ`)** | 전체 감속 거리 `decel_distance` | **추가 밀림 거리(잔차)** `extra_coast_distance` | **추가 밀림 거리(잔차)** `extra_coast_distance` |
| **최종 감속 거리 복원** | `ŷ` | `planned_decel_ramp_pos + ŷ` | `planned_decel_ramp_pos + ŷ` |

*(이론적 감속 거리: $\text{planned\_decel\_ramp\_pos} = (\text{max\_pwm} - \text{pwm\_start}) / \text{pwm\_down}$)*

### 3.2 동일 6종 모델 기준 단계별 성능 변화 (3대 지표: `MAE` / `RMSE` / `$R^2$`)

#### ① LOOO (미지 물체 6종 교차검증) — `MAE / RMSE / R²`
| 모델 | `04_` (MAE / RMSE / $R^2$) | `05_` (MAE / RMSE / $R^2$) | **`06_` (MAE / RMSE / $R^2$)** |
| :--- | :---: | :---: | :---: |
| **`MLP(Small)`** | 28.14 / 59.54 / 0.889 | 27.36 / 42.30 / 0.944 | **23.51 / 34.73 / 0.962** |
| `GBR(Huber)` | 35.66 / 51.21 / 0.918 | 37.44 / 51.04 / 0.918 | **34.23 / 46.72 / 0.932** |
| `Ridge(Linear)` | 40.25 / 53.58 / 0.910 | 40.18 / 53.81 / 0.909 | **35.82 / 47.73 / 0.929** |
| `Poly2_Ridge` | **31.74** / 109.83 / 0.622 | 32.96 / 127.77 / 0.488 | 36.01 / **71.55 / 0.840** |
| `GBR(Squared)` | **35.03 / 50.79 / 0.919** | 40.36 / 55.49 / 0.904 | 37.64 / 51.90 / 0.916 |
| `RandomForest` | **36.09 / 50.59 / 0.920** | 40.43 / 54.16 / 0.908 | 38.87 / 52.38 / 0.914 |

#### ② Hold-out Test (`TEST_01 ~ TEST_04`, 182건) — `MAE / RMSE / R²`
| 모델 | `04_` (MAE / RMSE / $R^2$) | `05_` (MAE / RMSE / $R^2$) | `06_` (MAE / RMSE / $R^2$) |
| :--- | :---: | :---: | :---: |
| **`MLP(Small)`** | **16.79 / 23.70 / 0.979** | 24.58 / 40.18 / 0.939 | 22.21 / 36.80 / 0.949 |
| `Poly2_Ridge` | 26.14 / 40.93 / 0.937 | 28.33 / 42.57 / 0.932 | **23.96 / 33.02 / 0.959** |
| `GBR(Huber)` | 35.10 / **55.07 / 0.885** | **34.16** / 55.66 / 0.883 | 34.74 / 56.23 / 0.881 |
| `GBR(Squared)` | **34.60 / 55.45 / 0.884** | 35.08 / 58.99 / 0.869 | 35.83 / 57.28 / 0.876 |
| `RandomForest` | 40.03 / 62.49 / 0.853 | **37.92** / 62.13 / 0.854 | 38.58 / **61.65 / 0.856** |
| `Ridge(Linear)` | 44.88 / 55.74 / 0.883 | 44.09 / **55.27 / 0.885** | **42.17** / 55.92 / 0.882 |

#### ③ 5-Fold CV (알려진 물체 1,477건) — `MAE / R²` (`06_`은 `RMSE` 포함)
| 모델 | `04_` (MAE / $R^2$) | `05_` (MAE / $R^2$) | **`06_` (MAE / RMSE / $R^2$)** |
| :--- | :---: | :---: | :---: |
| **`MLP(Small)`** | 9.94 / 0.916 | 6.64 / 0.992 | **6.03 / 8.46 / 0.998** |
| `RandomForest` | **6.29** / 0.997 | 6.43 / 0.997 | 6.45 / **9.95 / 0.997** |
| `GBR(Squared)` | 8.25 / 0.995 | 7.68 / 0.996 | **7.15 / 11.22 / 0.996** |
| `GBR(Huber)` | 8.62 / 0.995 | 8.28 / 0.994 | **7.58 / 12.00 / 0.995** |
| `Poly2_Ridge` | 14.03 / 0.825 | 14.80 / 0.668 | **8.53 / 12.01 / 0.995** |
| `Ridge(Linear)` | 25.97 / 0.963 | 25.90 / 0.963 | **21.07 / 26.83 / 0.977** |

### 3.3 단계별 실험 해석
1. **`04_` → `05_` (잔차 학습 도입의 효과와 한계)**:
   - 이론 감속 거리를 분리하고 잔차(`extra_coast_distance`)만 학습하자, `MLP(Small)`의 **5-Fold ($R^2$: `0.916 → 0.992`)**와 **LOOO 큰 튐(RMSE: `59.54 → 42.30 pos`, 무부하 `00_NONE`: `23.92 → 8.85 pos`)**이 크게 안정화되었습니다.
   - 다만 13개 피처만으로는 미지 물체(`TEST_01`, `TEST_03`)의 잔차를 충분히 설명하기 어려워 Hold-out Test 오차는 일시적으로 `16.79 → 24.58 pos`로 증가했습니다.
2. **`05_` → `06_` (관성·마찰 8개 + 가속 4구간·곡률 12개 피처 보강)**:
   - 운동방정식 $J\dot\omega + B\omega = \tau$ 기반의 `accel_time_s`, `early/late_dv_dt`, `inertia/friction/tau_proxy`와 가속 곡선 4등분 속도·가속도·곡률($d^2v/dt^2$)·`t50/t80` 도달 시간을 추가하고 초기 3샘플 노이즈를 제거했습니다.
   - 그 결과 `06_ MLP(Small)`이 **5-Fold `6.03 pos` ($R^2=0.998$)**, **LOOO `23.51 pos` ($R^2=0.962$, -14.1% 개선)**로 전 구간 최고치를 달성했고, Hold-out Test도 `24.58 → 22.21 pos`로 개선되었습니다.

![물리적 타당성 및 설정 감속도 시뮬레이션](./analysis_output/06_decel_physics_features/fig05_physics_inertia_relationship.png)

#### 단계별(`04_` → `05_` → `06_`) 정지 오차 박스플롯 비교 (동일 Y축 `-500 ~ +100 pos`)
- **04_ Direct Decel Predictor (13피처, 직접 예측)**
  ![04_ LOOO 박스플롯](./analysis_output/04_decel_start_predictor/01_stop_error_comparison.png)
  ![04_ Hold-out Test 박스플롯](./analysis_output/04_decel_start_predictor/02_holdout_test_stop_error_comparison.png)
- **05_ Residual Predictor (13피처, 잔차 + 균형 가중치)**
  ![05_ LOOO 박스플롯](./analysis_output/05_decel_residual_predictor/01_stop_error_comparison_residual.png)
  ![05_ Hold-out Test 박스플롯](./analysis_output/05_decel_residual_predictor/02_holdout_test_error_comparison_residual.png)
- **06_ Physics + Accel Curve Predictor (33피처, 잔차 + 관성·마찰 + 가속 4구간·곡률)**
  ![06_ LOOO 박스플롯](./analysis_output/06_decel_physics_features/fig07_looo_error_boxplot.png)
  ![06_ Hold-out Test 박스플롯](./analysis_output/06_decel_physics_features/fig08_holdout_test_error_boxplot.png)

---

## 4. 성능 평가 및 결과 분석 (`06_`, `07_`)

### 4.1 4개 성능지표 비교: AI vs 순수 물리 알고리즘 (`07_PhysicsAlgorithmVsAI.py`)
회귀 및 정지 제어 목표에 맞춰 **MAE**, **RMSE**, **$R^2$**, **허용 오차 이내 달성률(`±10 / ±15 / ±20 pos`)** 4개 지표로 평가하고, 순수 물리/규칙 기반 알고리즘 4종과 **동일 Hold-out Test(182건)**에서 직접 비교했습니다.

| 방식 (Hold-out Test 182건, `TEST_01 ~ TEST_04`) | MAE (pos) | RMSE (pos) | $R^2$ | ±10 pos 이내 | ±15 pos 이내 | ±20 pos 이내 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **AI: `04_` MLP(Small) 직접예측 (13피처)** | **16.79** | **23.70** | **0.979** | **48.4%** | **61.0%** | **68.1%** |
| **AI: `06_` MLP(Small) 잔차+물리/곡률 (33피처)** | **22.21** | **36.80** | **0.949** | **47.3%** | **62.1%** | **69.2%** |
| **AI: `06_` Poly2_Ridge 잔차+물리/곡률** | **23.96** | **33.02** | **0.959** | - | - | - |
| **AI: `06_`/`07_` GBR(Huber)** | 35.47 | 57.40 | 0.876 | 30.8% | 43.4% | 52.7% |
| Algo4: 4-계수 물리공식 피팅 | 60.72 | 75.49 | 0.785 | 9.9% | 15.9% | 22.5% |
| Algo3: 물리 운동방정식 적분 (학습 0%) | 72.61 | 104.00 | 0.591 | 17.0% | 25.3% | 29.7% |
| Algo1: 이론 PWM 램프 (학습 0%) | 83.78 | 121.46 | 0.443 | 22.5% | 33.0% | 39.0% |
| Algo2: 가속거리 대칭 근사 (학습 0%) | 89.57 | 124.98 | 0.410 | 18.1% | 25.3% | 29.7% |
| 기존 고정 제어 | 91.23 | - | - | 18.7% | 19.8% | 28.6% |

### 4.2 Hold-out Test 물체별 정지 오차 개선 (`04_ MLP` vs `06_ MLP` 비교)
| 물체 ID | 샘플 수 | 기존 고정 제어 MAE | **`04_` MLP MAE (개선율)** | **`06_` MLP MAE (개선율)** | 해석 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `TEST_01` | 45 | 107.93 | **19.36 (82.1%↓)** | 29.57 (72.6%↓) | `04_`가 과적합 적어 우세 |
| `TEST_02` | 46 | 9.04 | 9.98 (-10.4%) | **6.79 (24.9%↓)** | `06_`이 가벼운 물체에서 기존 제어 능가 |
| `TEST_03` | 45 | 86.80 | **18.07 (79.2%↓)** | 40.11 (53.8%↓) | `04_`가 과적합 적어 우세 |
| `TEST_04` | 46 | 160.37 | 19.82 (87.6%↓) | **12.90 (92.0%↓)** | 둘 다 88~92% 대폭 개선 (`06_` 최고) |
| **전체 평균** | **182** | **91.23** | **16.79 (81.6%↓)** | **22.21 (75.6%↓)** | **완전 미지 물체 일반화는 `04_` 1위** |

- **핵심 비교 해석 (편향-분산 트레이드오프)**:
  - **`04_ MLP(Small)` (13피처, 직접 예측)**: 피처가 간결해 과적합(분산)이 낮으므로, **완전 미지 물체 4종(`TEST_01~04`) 모두에서 `20 pos` 이하의 고르고 뛰어난 일반화 성능(`MAE 16.79 pos`, $R^2=0.979$, 81.6%↓)**을 기록했습니다.
  - **`06_ MLP(Small)` (33피처, 잔차 + 물리/곡률)**: 가벼운 물체(`TEST_02: 6.79 pos`)와 초고중량(`TEST_04: 12.90 pos`), 그리고 **등록 물체(5-Fold `6.03 pos`, ±15 pos 이내 `94.1%`) 및 6종 LOOO(`23.51 pos`, $R^2=0.962$)**에서 최고 정밀도를 보였습니다.
  - 두 모델 모두 순수 물리 알고리즘 최고 성능(`60.72 pos`) 대비 **약 3~3.6배 정밀한 정지 성능**으로 비선형 관성·마찰 환경에서의 AI 도입 타당성을 입증했습니다.

![실제 vs 예측 감속 거리 산점도](./analysis_output/06_decel_physics_features/fig02_pred_vs_actual.png)
![물체별 정지 오차 비교](./analysis_output/06_decel_physics_features/fig03_object_mae_comparison.png)
![정지 오차 분포 및 누적 달성률](./analysis_output/06_decel_physics_features/fig04_error_distribution_cdf.png)
![LOOO 박스플롯 비교](./analysis_output/06_decel_physics_features/fig07_looo_error_boxplot.png)
![Hold-out Test 박스플롯 비교](./analysis_output/06_decel_physics_features/fig08_holdout_test_error_boxplot.png)
![Hold-out Test 순수 물리 알고리즘 vs AI 비교](./analysis_output/07_physics_algo_vs_ai/fig03_holdout_test_algo_vs_ai.png)

### 4.3 모델의 한계 및 향후 개선 방향
1. **트리 모델 대비 신경망(`MLP`)의 일반화 우위와 튜닝 여지**: `04_`/`05_`/`06_` 모두에서 소형 신경망(`MLP(32, 16)`)이 트리 모델보다 미지 물체 외삽·보간에 강했으며, 향후 `04_`의 직접 예측과 `06_`의 물리/곡률 피처 결합 및 L2 정규화(`alpha`) 튜닝 시 Hold-out Test 오차를 `10~15 pos` 이하로 추가 단축 가능
2. **가속 초기 센서 노이즈 강건화**: 기동 직후 3샘플을 제외해 `01_SP02`의 이상치를 해결했으나, 향후 중앙값 필터(Median Filter) 등 실시간 노이즈 필터링 적용 시 저속 구간 신뢰도 추가 향상 가능
3. **실시간 감속 중 미세 보정(Closed-Loop) 확장**: 현재의 감속 시작 전 1회 예측을 넘어, 감속 초반 실측 속도를 반영해 남은 `pwm_down` 기울기만 미세 조정하면 브레이크 없이도 `±1~2 pos` 초정밀 정지 가능

### 4.4 산업적 활용 가능성
- **저비용·저전력 정밀 모션 제어**: 고가의 고해상도 엔코더나 별도 전류 센서 없이 **기존 저가 Hall 센서 BLDC 모터만으로** 부하 무게 변화에 자동 적응하는 **무브레이크(Coast) 저전력 정지 제어** 구현
- **적용 분야**: 물류 이송 컨베이어, 자동문/스마트 블라인드, 소형 협동 로봇, 가전·배터리 구동 액추에이터 등 전력 효율과 원가 절감이 동시에 중요한 산업 현장
- **임베디드 이식성**: 최종 우수 모델인 `MLP(32, 16)`은 파라미터 수가 약 1,600개 수준으로 매우 가벼워 MCU/DSP 단에서 마이크로초 단위의 실시간 추론 적용이 용이함

---

## 부록: 최종 사용 스크립트 및 산출물 목록
- `00_config.py`: `RAW_DATA_DIR` / `RAW_TEST_DIR` 경로 설정
- `01_DataAnalysis.py`: EDA, 구간 분리, Train/Test 요약 (`analysis_output/`)
- `04_DecelStartPredictor.py`: CSV 메타데이터 기반 BLDC 구동 옵션 분리 + 직접 감속 거리 예측 (6종 모델 통일)
- `05_DecelResidualPredictor.py`: 잔차 학습(`extra_coast_distance`) + 균형 가중치 + 5단계 데이터 변화 추적(`data_trace/`) + Y축 통일 박스플롯
- `06_DecelPhysicsFeatures.py`: 관성($J$)·마찰($B$) 8피처 + 가속 4구간/곡률 12피처(총 33피처) + 보고서용 표 6종 및 그림 8종
- `07_PhysicsAlgorithmVsAI.py`: 순수 물리 알고리즘 4종 vs AI 모델 정량 비교 (CV 및 Hold-out Test)
- `08_GenerateArchitectureDiagram.py`: 16:9 발표용 데이터 파이프라인 및 모델 입출력 구조도 생성
