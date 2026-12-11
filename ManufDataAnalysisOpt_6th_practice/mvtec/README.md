# MVTec AD Practice

MVTec AD `bottle` 카테고리를 대상으로 이상 탐지를 실험하는 코드 모음입니다.  
현재 프로젝트에는 `Autoencoder`, `PatchCore`, `Student-Teacher` 기반 실험 파일이 함께 들어 있습니다.

## Directory

데이터 기본 경로는 아래 설정을 사용합니다.

```python
ROOT_DIR = "./mvtec_ad"
CATEGORY = "bottle"
```

예상 데이터 구조:

```text
mvtec_ad/
  bottle/
    train/good/
    test/good/
    test/broken_large/
    test/broken_small/
    test/contamination/
```

## Main Files

### 1. Basic Autoencoder

- Config: `step0_config_00.py`
- Model: `step0_model_00.py`
- Train: `step2_train_00.py`
- Evaluate: `step3_evaluate_00.py`

기본 `MSE loss` 기반 오토인코더입니다.

### 2. Autoencoder + Layer Variant

- Config: `step0_config_00_layer.py`
- Model: `step0_model_00_layer.py`
- Train: `step2_train_00_layer.py`
- Evaluate: `step3_evaluate_00_layer.py`

오토인코더 레이어 구성을 바꾼 실험 버전입니다.

### 3. PatchCore

- Config: `step0_config_01_patchcore.py`
- Model: `step0_model_01_patchcore.py`
- Train: `step2_train_01_patchcore.py`
- Evaluate: `step3_evaluate_01_patchcore.py`

정상 feature memory bank를 구축한 뒤, 최근접 거리 기반으로 anomaly score를 계산합니다.

### 4. Autoencoder + SSIM

- Config: `step0_config_02_ae_ssim_norm.py`
- Train: `step2_train_02_ae_ssim_norm.py`
- Evaluate: `step3_evaluate_02_ae_ssim_norm.py`

`SSIM loss` 기반 오토인코더 실험 버전입니다.

### 5. Student-Teacher

- Config: `step0_config_03_student_teacher.py`
- Model: `step0_model_03_student_teacher.py`
- Train: `step2_train_03_student_teacher.py`
- Evaluate: `step3_evaluate_03_student_teacher.py`

Teacher feature를 Student가 따라가도록 학습하고, 두 feature의 차이를 anomaly map으로 사용합니다.

### 6. Autoencoder + SSIM + 0.1*MSE

- Config: `step0_config_04_ae_ssim_mse.py`
- Model: `step0_model_04_ae_ssim_mse.py`
- Train: `step2_train_04_ae_ssim_mse.py`
- Evaluate: `step3_evaluate_04_ae_ssim_mse.py`

Loss:

```python
loss = (1 - SSIM(pred, target)) + 0.1 * MSE(pred, target)
```

## Quick Start

### Dataset Check

```powershell
python step1_data_eda.py
```

### Basic Autoencoder

```powershell
python step2_train_00.py
python step3_evaluate_00.py
```

### PatchCore

```powershell
python step2_train_01_patchcore.py
python step3_evaluate_01_patchcore.py
```

### Student-Teacher

```powershell
python step2_train_03_student_teacher.py
python step3_evaluate_03_student_teacher.py
```

### AE + SSIM + 0.1*MSE

```powershell
python step2_train_04_ae_ssim_mse.py
python step3_evaluate_04_ae_ssim_mse.py
```

## Evaluation Output

평가 스크립트는 보통 아래 값을 출력합니다.

- `AUROC Score`: 정상/불량 분리 성능
- `Best F1-Score`: threshold 최적화 시 최고 F1
- `Optimal Threshold`: 최고 F1을 만드는 기준값

이후 anomaly heatmap 시각화가 함께 출력됩니다.

## Notes

- `PatchCore`, `Student-Teacher`는 기본 `Autoencoder`와 학습 방식이 다르므로 전용 train/evaluate 파일을 사용해야 합니다.
- 일부 실험 파일은 `Normalize`, `SSIM`, `MSE`, feature-distance 등 서로 다른 설정을 비교하기 위해 분리되어 있습니다.
- 실행 환경에 `torch`, `torchvision`, `opencv-python`, `matplotlib`, `scikit-learn`이 필요합니다.
