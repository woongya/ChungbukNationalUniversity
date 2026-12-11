# 제조 데이터 분석 및 최적화 5주차 실습 — 수치형 제조 설비 예지보전 AI 모델링

본 프로젝트는 수치형 제조 설비 센서 데이터를 활용한 **예지보전(Predictive Maintenance) 및 이상 탐지** 실습 코드 모음입니다. 크게 두 가지 도메인(3개 하위 실습 디렉토리)으로 구성됩니다.

1. **AI4I 2020 설비 고장 예측 (지도 학습 이진 분류)**: 기본 PyTorch MLP 파이프라인(`ai4i_2020_predictive_maintenance`)과 임계값(Threshold) 스윕·네트워크 깊이 확장·손실 가중치(`pos_weight`)·LightGBM 비교 실험 버전(`ai4i_2020_predictive_maintenance_advanced`)
2. **용접 공정 예지보전 이상 탐지 (비지도 시계열 예측/복원)**: 정상 데이터만으로 학습하는 PyTorch `LSTM_AE`(LSTM Autoencoder) 기반 용접 공정 이상 탐지 파이프라인(`welding_predictive_maintenance`)

---

## 디렉토리 및 파일 구조

```text
ManufDataAnalysisOpt_5th_practice_numerical/
├── ai4i_2020_predictive_maintenance/               # [실습 1] AI4I 2020 기본 MLP 파이프라인
│   ├── ai4i2020.csv                                # AI4I 2020 원본 데이터셋
│   ├── step1_eda.py                                # 탐색적 데이터 분석(EDA) 및 분포·상관관계 시각화
│   ├── step2_data_prep.py                          # 전처리, 누수 변수 제거, StandardScaler, WeightedRandomSampler DataLoader
│   ├── step3_train_model.py                        # 2-Layer MLP 학습, TensorBoard 로깅, 평가 및 모델/스케일러 저장
│   ├── step4_inference.py                          # 저장된 MLP/스케일러 로드 및 실시간 단일 샘플 추론 시뮬레이션
│   ├── models/                                     # 학습된 가중치(.pth) 및 스케일러(.pkl)
│   └── runs/                                       # TensorBoard 학습 로그
│
├── ai4i_2020_predictive_maintenance_advanced/      # [실습 2] AI4I 2020 성능 최적화 및 모델 비교 실험
│   ├── ai4i2020.csv                                # AI4I 2020 원본 데이터셋
│   ├── step1_eda.py                                # 확장 EDA (고장 여부/세부 고장 유형별 박스플롯, 제품 등급별 고장률 추가)
│   ├── step2_data_prep.py                          # 전처리 및 불균형 대응 PyTorch DataLoader 모듈
│   ├── step3_train_model.py                        # 기본 2-Layer MLP 학습 및 평가
│   ├── step3_train_model_00_ths.py                 # 2-Layer MLP 대상 Threshold 스윕(0.1~0.9) 실험
│   ├── step3_train_model_01_ths_mlp3.py            # 3-Layer MLP(32→16→8→1) 대상 Threshold 스윕 실험
│   ├── step3_train_model_02_ths_pwgt.py            # 2-Layer MLP + BCEWithLogitsLoss(pos_weight=2.0) Threshold 스윕 실험
│   ├── step3_train_model_03_ths_lightGBM.py        # LightGBM(LGBMClassifier) 대상 Threshold 스윕 실험
│   ├── step4_inference.py                          # 저장된 MLP 모델 기반 단일 샘플 추론
│   ├── models/                                     # 체크포인트(.pth/.pkl), 스케일러, 평가 플롯(.png)
│   ├── runs/                                       # 실험별 TensorBoard 로그
│   └── README.md                                   # Advanced 하위 프로젝트 개별 안내 문서
│
└── welding_predictive_maintenance/                 # [실습 3] 용접 공정 시계열 이상 탐지 (LSTM-AE)
    ├── normal_data.csv                             # 정상 용접 공정 센서 데이터
    ├── outlier_data.csv                            # 이상 용접 공정 센서 데이터
    ├── step1_data_preparation.py                   # MinMaxScaler 적용 및 미래 시퀀스(20-step) 데이터셋 생성 → processed_dataset.pt
    ├── step2_model_training.py                     # PyTorch LSTM_AE 학습, ReduceLROnPlateau, Early Stopping → best_lstm_ae.pth
    ├── step3_evaluation.py                         # 검증셋 Precision-Recall 교점 기반 최적 임계값 탐색 및 테스트셋 평가·시각화
    ├── processed_dataset.pt                        # 전처리 완료 텐서 데이터셋 (출력)
    └── best_lstm_ae.pth                            # 최고 검증 성능 LSTM_AE 가중치 (출력)
```

---

## 주요 방법론 및 알고리즘

### 1. AI4I 2020 설비 고장 예측 (`ai4i_2020_predictive_maintenance` & `_advanced`)
- **입력 피처 (7개)**: 연속형 센서 5종(`Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, `Tool wear [min]`) + 제품 등급(`Type`) One-Hot Encoding 2개(`Type_L`, `Type_M`, `drop_first=True`).
- **데이터 누수(Data Leakage) 방지**: 식별자(`UDI`, `Product ID`) 및 세부 고장 모드 5종(`TWF`, `HDF`, `PWF`, `OSF`, `RNF`)을 입력 피처에서 제거하고 `Machine failure`를 이진 타겟으로 사용.
- **전처리 및 불균형 처리 (`step2_data_prep.py`)**:
  - `train_test_split(..., test_size=0.2, stratify=y, random_state=42)`로 층화 분할.
  - 학습 데이터 기준으로만 `StandardScaler`를 `fit` 후 테스트 데이터에 `transform`.
  - 클래스 불균형 완화를 위해 클래스 빈도 역수 가중치 기반의 PyTorch `WeightedRandomSampler` 적용.
- **모델 아키텍처 및 고도화 실험**:
  - **기본 2-Layer MLP (`FaultDiagnosisMLP`)**: `Linear(7→32) → ReLU → BatchNorm1d → Dropout(0.3) → Linear(32→16) → ReLU → BatchNorm1d → Dropout(0.3) → Linear(16→1)`, `BCEWithLogitsLoss`, `Adam(lr=0.001)`, 30 Epochs.
  - **Threshold 스윕 (`step3_train_model_00_ths.py`)**: 임계값을 `0.1 ~ 0.9`(0.1 단위)로 변경하며 Accuracy, Precision, Recall, F1-Score, ROC-AUC 비교 및 체크포인트 재사용 지원.
  - **3-Layer MLP (`step3_train_model_01_ths_mlp3.py`)**: `Linear(16→8) → ReLU → BatchNorm1d → Dropout(0.3)` 은닉층을 1단 추가하여 표현력 비교.
  - **손실 가중치 적용 (`step3_train_model_02_ths_pwgt.py`)**: `BCEWithLogitsLoss(pos_weight=2.0)` 적용으로 고장 클래스 재현율/F1 변화 관찰.
  - **LightGBM (`step3_train_model_03_ths_lightGBM.py`)**: 특수문자가 포함된 컬럼명을 정규식(`sanitize_feature_names`)으로 정제한 뒤 `LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, subsample=0.8, colsample_bytree=0.8)`로 학습 및 임계값 스윕 수행.

### 2. 용접 공정 이상 탐지 (`welding_predictive_maintenance`)
- **센서 피처 (5개)**: `['DV_R', 'DA_R', 'AV_R', 'AA_R', 'PM_R']`.
- **전처리 및 미래 구간 시퀀스 구성 (`step1_data_preparation.py`)**:
  - 정상 데이터 앞 60,000건을 학습용으로 분리하고 `MinMaxScaler`를 학습 데이터에만 `fit`.
  - 슬라이딩 윈도우로 입력 시퀀스 `X_seq`(길이 20-step, `t ~ t+20`)를 받아 20-step 뒤의 미래 구간 `Y_seq`(`t+40 ~ t+60`, 길이 20-step)을 예측하도록 시퀀스를 구성(라벨은 `t+60` 시점의 `FIN_JGMT`).
  - 검증셋(`X_valid`: 정상 4,000 + 이상 1,200, 학습 검증용 정상 전용 `X_valid_0` 별도 보관)과 테스트셋(`X_test`)을 분리하여 `processed_dataset.pt`로 저장.
- **모델 및 학습 (`step2_model_training.py`)**:
  - **LSTM Autoencoder (`LSTM_AE`)**: Encoder(`LSTM(5→64) → LSTM(64→32)`)의 마지막 은닉 상태를 `seq_len=20`만큼 복제(RepeatVector)한 뒤 Decoder(`LSTM(32→32) → LSTM(32→64) → Linear(64→5)`)로 출력.
  - 정상 데이터(`X_train`, `Y_train`)만으로 `MSELoss` 및 `Adam(lr=0.001)` 학습, `ReduceLROnPlateau(factor=0.7, patience=8)` 및 `Early Stopping(patience=17, min_delta=1e-5)` 적용(최대 50 Epochs).
- **임계값 선정 및 평가 (`step3_evaluation.py`)**:
  - 마지막 타임스텝(`X[:, -1, :]`) 기준 재구성 오차(MSE)를 계산.
  - 검증셋에서 임계값 후보(`np.linspace(0, 20, 100)`)를 탐색하여 **Precision과 Recall이 일치하는 교점**을 최적 임계값으로 선정하고, 셔플된 테스트셋에서 Accuracy, F1-Score, 산점도, 오차 분포, 혼동 행렬을 시각화.

---

## 실행 환경 및 실행 방법

### 주요 사용 라이브러리
- 공통: `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`, `torch`
- AI4I 2020: `joblib`, `tensorboard`, `lightgbm` (LightGBM 실험 시)

```bash
pip install pandas numpy scikit-learn matplotlib seaborn torch joblib tensorboard lightgbm
```

### 실행 순서 및 명령어

각 스크립트는 상대 경로를 사용하므로 **해당 실습 폴더로 이동한 뒤 순차 실행**합니다.

#### 1) AI4I 2020 기본 파이프라인
```bash
cd ai4i_2020_predictive_maintenance
python step1_eda.py
python step2_data_prep.py
python step3_train_model.py
python step4_inference.py
```
> 참고: `step2_data_prep.py`는 UCI 원격 URL에서 `ai4i2020.csv`를 로드하도록 작성되어 있습니다(인터넷 연결 필요). 학습 후 TensorBoard 확인은 `tensorboard --logdir=runs`로 실행할 수 있습니다.

#### 2) AI4I 2020 고도화 및 비교 실험
```bash
cd ai4i_2020_predictive_maintenance_advanced
python step1_eda.py
python step3_train_model.py
python step3_train_model_00_ths.py
python step3_train_model_01_ths_mlp3.py
python step3_train_model_02_ths_pwgt.py
python step3_train_model_03_ths_lightGBM.py
python step4_inference.py
```
> 참고: `step3_train_model_*.py` 스크립트들은 `step2_data_prep` 모듈을 내부에서 자동 임포트하며, `models/` 폴더에 기존 체크포인트가 있으면 재학습을 건너뛰고 평가만 수행합니다.

#### 3) 용접 공정 LSTM-AE 이상 탐지
```bash
cd welding_predictive_maintenance
python step1_data_preparation.py
python step2_model_training.py
python step3_evaluation.py
```

---

## 예상 출력 및 생성 산출물

| 하위 프로젝트 | 주요 생성 파일 및 출력 |
| --- | --- |
| `ai4i_2020_predictive_maintenance` | `models/fault_diagnosis_mlp.pth`, `models/sensor_scaler.pkl`, `runs/fault_diagnosis_experiment/`(TensorBoard 로그), 혼동 행렬/평가지표/ROC 곡선 플롯, 실시간 추론 결함 확률 콘솔 출력 |
| `ai4i_2020_predictive_maintenance_advanced` | 임계값·모델별 체크포인트(`models/fault_diagnosis_*_{MLP2,MLP3,MLP2_pwgt,LightGBM}.{pth,pkl}`), 스케일러(`models/sensor_scaler_*.pkl`), 3패널 평가 이미지(`models/evaluation_*.png`), 실험별 TensorBoard 로그(`runs/fault_diagnosis_experiment_*`), F1 기준 최적 임계값 요약 콘솔 출력 |
| `welding_predictive_maintenance` | `processed_dataset.pt`, `best_lstm_ae.pth`, Precision-Recall 임계값 곡선·재구성 오차 산점도·오차 밀도 분포·혼동 행렬 시각화 4종 및 테스트셋 Accuracy/F1-Score 출력 |
