# AI4I 2020 Predictive Maintenance Advanced

AI4I 2020 Predictive Maintenance 데이터를 사용해 제조설비 고장 여부를 예측하는 실습 프로젝트입니다.  
기본 MLP 모델부터 threshold 실험, `pos_weight` 적용, LightGBM 비교까지 단계적으로 실험할 수 있도록 파일이 분리되어 있습니다.

## Project Goal

- 설비 센서 데이터를 이용해 `Machine failure`를 이진 분류
- 불균형 데이터 환경에서 `F1-Score` 개선
- MLP, threshold tuning, `pos_weight`, LightGBM 성능 비교

## Project Structure

- `step1_eda.py`
  - 데이터 탐색(EDA)
- `step2_data_prep.py`
  - 데이터 전처리
  - One-Hot Encoding
  - StandardScaler 적용
  - Train/Test split
  - PyTorch `DataLoader` 생성
- `step3_train_model.py`
  - 기본 MLP 학습 및 평가
  - 저장된 모델이 있으면 로드 후 평가
- `step3_train_model_00_ths.py`
  - threshold 변경 실험 버전
- `step3_train_model_01_ths_mlp3.py`
  - MLP hidden layer를 1단계 추가한 버전
- `step3_train_model_02_ths_pwgt.py`
  - threshold 실험 + `pos_weight` 적용 버전
- `step3_train_model_03_ths_lightGBM.py`
  - LightGBM 기반 threshold 실험 버전
- `step4_inference.py`
  - 저장된 MLP 모델로 단일 입력 추론
- `models/`
  - 학습된 모델, scaler, 평가 이미지 저장
- `runs/`
  - TensorBoard 로그 저장

## Dataset

- 원본: AI4I 2020 Predictive Maintenance Dataset
- 현재 프로젝트에는 `ai4i2020.csv` 파일이 포함되어 있습니다.
- `step2_data_prep.py`는 현재 코드 기준으로 UCI URL을 읽도록 작성되어 있으므로, 네트워크 환경에 따라 수정이 필요할 수 있습니다.

## Environment

권장 패키지:

```bash
python -m pip install torch pandas numpy scikit-learn matplotlib seaborn joblib tensorboard lightgbm
```

LightGBM 실험을 하지 않을 경우 `lightgbm`은 제외할 수 있습니다.

## Workflow

일반적인 실행 순서는 다음과 같습니다.

1. `step1_eda.py`
2. `step2_data_prep.py`
3. 원하는 학습 스크립트 실행
4. 필요 시 `step4_inference.py` 실행

예시:

```bash
python step1_eda.py
python step2_data_prep.py
python step3_train_model.py
```

Threshold 실험:

```bash
python step3_train_model_00_ths.py
python step3_train_model_02_ths_pwgt.py
python step3_train_model_03_ths_lightGBM.py
```

## Training Variants

### 1. Basic MLP

- 파일: `step3_train_model.py`
- 2-layer MLP 사용
- 모델이 이미 저장되어 있으면 재학습 없이 평가 수행

### 2. Threshold Sweep

- 파일: `step3_train_model_00_ths.py`
- threshold를 `0.1 ~ 0.9`로 바꾸며 평가
- threshold별 모델/결과 저장

### 3. MLP 3-Layer Experiment

- 파일: `step3_train_model_01_ths_mlp3.py`
- 기본 MLP에 hidden layer를 1개 추가한 실험 버전

### 4. `pos_weight` Experiment

- 파일: `step3_train_model_02_ths_pwgt.py`
- `BCEWithLogitsLoss(pos_weight=...)` 적용
- recall 개선 효과 확인 가능

### 5. LightGBM Experiment

- 파일: `step3_train_model_03_ths_lightGBM.py`
- 표형 데이터에 적합한 LightGBM 기반 분류
- threshold별 F1 비교 가능

## Outputs

학습 후 생성될 수 있는 주요 결과물:

- 모델 파일
  - `models/*.pth`
  - `models/*.pkl`
- scaler 파일
  - `models/sensor_scaler*.pkl`
- 평가 이미지
  - `models/evaluation_*.png`
- TensorBoard 로그
  - `runs/*`

## Notes

- MLP 계열 스크립트는 PyTorch 기반입니다.
- LightGBM은 feature name에 특수문자가 있으면 오류가 날 수 있어, 현재 코드에서 컬럼명을 정리하도록 처리했습니다.
- threshold 조정만으로는 F1 개선 폭이 제한적일 수 있습니다.
- 불균형 데이터에서는 `precision`과 `recall`이 trade-off 관계를 가지므로, `pos_weight` 적용 시 precision 저하를 함께 확인해야 합니다.

## Inference

추론 예시는 다음과 같이 실행할 수 있습니다.

```bash
python step4_inference.py
```

이 스크립트는 저장된 MLP 모델과 scaler를 불러와 단일 설비 입력값에 대해 고장 확률을 출력합니다.

## Recommended Next Steps

- `step2_data_prep.py`를 로컬 CSV 우선 사용 방식으로 정리
- MLP와 LightGBM의 결과를 표로 비교
- `XGBoost` 버전 추가
- validation 기준 best checkpoint 저장 방식 도입

