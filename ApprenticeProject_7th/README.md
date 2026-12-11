# ApprenticeProject_7th

전력 변압기 시계열 데이터셋(**ETDataset**, `ETTm2.csv` / `ETTh1.csv`)을 기반으로 부하 특성(`MULL`, `HULL` 등)을 입력받아 변압기 오일 온도(**`OT`: Oil Temperature**)를 예측하는 시계열 딥러닝(RNN / LSTM / GRU) 프로젝트입니다.

## 프로젝트 목표 및 개요

- **대상 데이터**: `ETDataset-main/ETT-small/` (`ETTm2.csv`: 15분 단위, `ETTh1.csv`: 1시간 단위 등)
- **예측 문제**: 과거 시계열 윈도우(`input_length`)의 부하 변수(`MULL`, `HULL` 등)를 입력(`X`)으로 받아 다음 시점의 변압기 오일 온도(`OT`)를 예측(`Y`)하는 시계열 회귀
- **주요 수행 단계**:
  1. **탐색적 데이터 분석(EDA) 및 전처리 (`01_*`)**: 전체/일간/주간/15일/월간 패턴 분석, 이전 시점 변화량(`*_change`) 파생변수 생성 및 상관·지연(lag) 상관 분석, 고정 기간 기준 Train/Validation/Test 분할
  2. **순환신경망 모델 비교 (`02_01_*`)**: PyTorch 기반 `RNN`, `LSTM`, `GRU` 모델 학습 및 테스트 성능 비교
  3. **Ablation Study (`03_*`)**: 레이어 수(`1, 2, 3`), 입력 시계열 길이(`input_length`: 24/48/96/288/672/1344 등) 변경에 따른 성능 영향 분석
  4. **최종 리포트 및 시각화 (`04_*`)**: 정량 지표(`MAE`, `MSE`, `RMSE`, `R2`) 요약표, 비교 그래프, 마크다운 리포트 자동 생성

## 디렉터리 및 파일 구조

```text
ApprenticeProject_7th/
├── ETDataset-main/                                  # 원본 ETT 데이터셋 (ETT-small/ETTh1, ETTh2, ETTm1, ETTm2)
├── outputs/                                         # 분석, 분할 데이터, 학습 모델(.pt), 예측(.csv), 리포트(.md), 그래프(.png)
├── src/
│   ├── 01_01_DataAnalysis.py                        # ETT 전체 CSV(ETTh1~ETTm2) 결측치, 시계열, 분포, 상관관계, lag 상관 분석
│   ├── 01_01_01_00_MergeOneDay.py                   # ETTm2.csv를 일간(daily)/주간(weekly)/월간(monthly) 평균 CSV로 집계
│   ├── 01_01_01_01_MergedDataAnalysis.py            # 집계된 일간/주간/월간 CSV에 대해 01_01_DataAnalysis 분석 수행
│   ├── 01_01_02_00_EachDayAnlaysis.py               # ETTm2의 HULL, MULL, OT 일별/주별/월별 오버레이 시계열 그래프 생성
│   ├── 01_01_02_00_EachWeekAnalysis.py              # 월별로 각 주(0~7일)의 HULL, MULL, OT 패턴 오버레이 그래프 생성
│   ├── 01_01_02_00_Each15DayAnalysis.py             # 분기별로 15일 블록 단위 HULL, MULL, OT 패턴 오버레이 그래프 생성
│   ├── 01_01_02_01_MinTempGenerator.py              # (빈 파일 / 플레이스홀더 스크립트)
│   ├── 01_02_AddChange.py                           # ETTm2 수치 컬럼의 이전 시점 대비 변화량(*_change) 컬럼 추가
│   ├── 01_03_DataAnalysis_CHG.py                    # *_change 컬럼이 추가된 ETTm2 데이터셋의 상관관계 및 lag 상관 분석
│   ├── 01_04_Graph_TimeSeries.py                    # 지정 컬럼/기간/정규화(z-score)/단일축 옵션으로 맞춤형 시계열 그래프 생성
│   ├── 01_05_DivideData.py                          # ETTm2를 고정 날짜 구간(Train/Validation/Test)으로 분할
│   ├── 02_01_RNN_LSTM_GRU.py                        # 분할된 ETTm2 데이터로 RNN, LSTM, GRU 학습 및 테스트 평가/시각화
│   ├── 03_01_AblationTest_Layer.py                  # RNN/LSTM/GRU 레이어 수(1, 2, 3) 변화에 따른 성능 비교 및 리포트 생성
│   ├── 03_02_AblationTest_InputLength.py            # GRU 고정 조건에서 input_length(24, 96, 288, 672) 변화 학습 및 Ablation 평가
│   ├── 03_03_AblationTest_EachModel.py              # RNN/LSTM/GRU 각 모델별 input_length(48, 96, 672, 1344) 결과 비교 분석
│   ├── 04_01_ResultAnalysis_Layer.py                # 02_01 기본 비교 및 03_01 Layer Ablation 최종 한국어 리포트/그래프 생성
│   ├── 04_02_ResultAnalysis_InputLength.py          # 03_02 GRU Input Length Ablation 최종 한국어 리포트/그래프 생성
│   └── ett_rnn_experiment.py                        # ETTh1.csv 기반 통합 단일 스크립트 (70/10/20 분할, RNN/LSTM/GRU + GRU hidden_size ablation)
├── HOMEWORK_GUIDE.md                                # 과제 안내 문서
├── REPORT_SUMMARY.md                                # ETTh1 통합 실험 결과 요약
├── requirements.txt                                 # Python 패키지 의존성
└── README.md
```

## 주요 방법론 및 모델 구성

### 1. 데이터 분할 및 스케일링 (`01_05_DivideData.py`, `02_01_RNN_LSTM_GRU.py`)
- **시계열 순차 분할 (Data Leakage 방지)**:
  - `train`: `2016-07-01` ~ `2017-07-01` (미만)
  - `validation`: `2017-07-01` ~ `2018-01-01` (미만)
  - `test`: `2018-01-01` ~ `2018-06-27` (미만)
- **정규화**: `StandardScaler`를 `train` 구간에만 `fit`한 뒤 `validation`/`test`에 `transform` 적용, 평가 시 `inverse_transform`으로 원래 온도 스케일 복원.
- **슬라이딩 윈도우**: 길이 `input_length`의 과거 시퀀스 `X[t : t+L]`로 `Y[t+L]` 예측 (`ETTWindowDataset`).

### 2. 모델 아키텍처 (`RecurrentRegressor` / `GRURegressor`)
- PyTorch `nn.RNN`, `nn.LSTM`, `nn.GRU` 마지막 타임스텝 출력(`out[:, -1, :]`) → `nn.Dropout` → `nn.Linear(hidden_size, 1)`.
- 기본 설정: `features=["MULL", "HULL"]`, `target="OT"`, `hidden_size=64`, `num_layers=1`, `dropout=0.0`, `lr=1e-3`, `batch_size=64`, `epochs=40`, `max_train_windows=8000`, `MSELoss`, `Adam` 옵티마이저, Validation loss 기준 Best 모델 체크포인트 저장.
- `ett_rnn_experiment.py`는 `ETTh1.csv`의 7개 전체 변수(`HUFL`, `HULL`, `MUFL`, `MULL`, `LUFL`, `LULL`, `OT`)를 사용하여 `RNN`/`LSTM`/`GRU` 비교 및 `GRU`의 `hidden_size` (`32, 64, 128`) Ablation을 한 번에 수행합니다.

### 3. 평가 지표
- `MAE`, `MSE`, `RMSE` (낮을수록 우수), `R2` (높을수록 우수)

## 설치 및 실행 방법

### 환경 설정
주요 의존성(`requirements.txt`): `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `torch`

```powershell
pip install -r requirements.txt
```

### 실행 순서 (ETTm2 메인 파이프라인)
프로젝트 루트(`ApprenticeProject_7th`)에서 실행합니다.

```powershell
# 1. 탐색적 데이터 분석 및 전처리
python src/01_01_DataAnalysis.py
python src/01_01_01_00_MergeOneDay.py
python src/01_01_01_01_MergedDataAnalysis.py
python src/01_01_02_00_EachDayAnlaysis.py
python src/01_01_02_00_EachWeekAnalysis.py
python src/01_01_02_00_Each15DayAnalysis.py
python src/01_02_AddChange.py
python src/01_03_DataAnalysis_CHG.py
python src/01_04_Graph_TimeSeries.py

# 2. Train / Validation / Test 분할 (모델 학습 전 필수)
python src/01_05_DivideData.py

# 3. RNN / LSTM / GRU 모델 학습 및 비교 (예: input_length=96, num_layers=1~3)
python src/02_01_RNN_LSTM_GRU.py --input-length 96 --num-layers 1
python src/02_01_RNN_LSTM_GRU.py --input-length 96 --num-layers 2
python src/02_01_RNN_LSTM_GRU.py --input-length 96 --num-layers 3

# 4. Ablation 분석
# (4-1) 레이어 수 Ablation (위 3단계 예측 CSV 필요)
python src/03_01_AblationTest_Layer.py

# (4-2) GRU 입력 길이(24, 96, 288, 672) 직접 학습 및 Ablation
python src/03_02_AblationTest_InputLength.py

# (4-3) 모델별 입력 길이(48, 96, 672, 1344) 비교 (해당 input_length로 02_01 사전 실행 필요)
python src/03_03_AblationTest_EachModel.py

# 5. 최종 결과 리포트 및 시각화 생성
python src/04_01_ResultAnalysis_Layer.py
python src/04_02_ResultAnalysis_InputLength.py
```

### 참고: ETTh1 단일 통합 스크립트 실행
```powershell
python src/ett_rnn_experiment.py --data ETDataset-main/ETT-small/ETTh1.csv --output-dir outputs
```

## 주요 출력 파일 (`outputs/`)

- `outputs/data_analysis/`: ETT 전체 CSV의 결측치, 시계열, 분포, 상관관계 히트맵, lag 상관 분석 및 `dataset_comparison_summary.csv`
- `outputs/aggregated/`, `outputs/merged_data_analysis/`: 일간/주간/월간 평균 CSV 및 분석 결과
- `outputs/each_day_graphs/`, `outputs/each_week_graphs/`, `outputs/each_15day_graphs/`: 기간별 패턴 오버레이 그래프
- `outputs/processed/ETTm2_with_changes.csv`, `outputs/data_analysis_changes/`: 변화량 파생변수 추가 데이터 및 상관/lag 분석 결과
- `outputs/time_series_graphs/`: 맞춤형 시계열 그래프 및 요약 통계 CSV
- `outputs/divided_data_raw/`: `ETTm2_train.csv`, `ETTm2_validation.csv`, `ETTm2_test.csv`, `split_summary.csv`
- `outputs/02_01_model_comparison/`: 실험 설정별 `{prefix}__{RNN,LSTM,GRU}_best_model.pt`, `model_metrics.csv`, `training_history.csv`, `{model}_test_predictions.csv`, 전체/월별/주별/일별 예측 비교 그래프
- `outputs/03_01_ablation_layer/`: `layer_ablation_metrics.csv`, `layer_ablation_rmse_change.csv`, `layer_ablation_summary.md`, 비교 그래프
- `outputs/03_02_ablation_input_length/`: `GRU_input_length_*_best_model.pt`, `input_length_ablation_metrics.csv`, `input_length_ablation_summary.md`, 비교 그래프
- `outputs/03_03_ablation_each_model/`: `each_model_input_length_rmse_change.csv`, `each_model_input_length_summary.md`, 비교 그래프
- `outputs/04_01_result_analysis/`, `outputs/04_02_result_analysis_input_length/`: 최종 성능평가 리포트(`.md`), 지표 요약 CSV 및 비교 그래프
