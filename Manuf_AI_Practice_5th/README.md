# 제조AI실제 5주차 실습 — 심층 생성 모델 (AE, VAE, GAN, Diffusion)

## 1. 프로젝트 개요 및 학습 목표

본 프로젝트는 **제조AI실제 5주차** 실습 자료로, 비지도 학습 및 심층 생성 모델(Deep Generative Models)의 4대 핵심 패밀리인 **Autoencoder(AE)**, **Variational Autoencoder(VAE)**, **GAN(DCGAN)**, **Diffusion Model(DDPM)**을 `TensorFlow/Keras`와 `MNIST` 데이터셋으로 단계별 구현·비교하는 Jupyter Notebook 모음입니다.

### 주요 학습 목표
- **Autoencoder**: 인코더-병목-디코더 구조 이해, 잠재 공간(Latent Space) 시각화, 노이즈 제거(Denoising), 재구성 오차(Reconstruction Error) 기반 비지도 이상치 탐지(Anomaly Detection)
- **VAE**: 확률적 인코더, 재매개변수화 트릭(Reparameterization Trick), ELBO(재구성 손실 + KL Divergence) 손실 함수 구현 및 2차원 잠재 공간 매니폴드(Manifold) 탐색
- **GAN**: 생성자(Generator)와 판별자(Discriminator)의 적대적 학습(Adversarial Training) 및 DCGAN 기반 손글씨 숫자 이미지 생성
- **Diffusion (DDPM)**: 선형 노이즈 스케줄러(Linear Noise Schedule), 순방향 확산(Forward Process), 경량 `U-Net` 기반 노이즈 예측 학습 및 역확산 샘플링(Reverse Process) 구현
- **제조 AI 관점 비교**: 4대 생성 모델의 장단점 정리 및 불량 데이터 증강, 센서 신호 노이즈 제거, 비지도 결함 탐지 등 제조 현장 응용 방안 이해

---

## 2. 디렉터리 및 파일 구조

```text
Manuf_AI_Practice_5th/
├── lab5_1_autoencoder.ipynb      # Lab 5-1: Autoencoder 종합 실습 (잠재공간 시각화, DAE, 이상치 탐지)
├── lab5_2_vae.ipynb              # Lab 5-2: Variational Autoencoder (VAE) 매니폴드 생성 실습
├── lab5_3_gan.ipynb              # Lab 5-3: DCGAN 기반 MNIST 손글씨 숫자 생성 실습
├── lab5_4_diffusion_model.ipynb  # Lab 5-4: DDPM 기반 Diffusion Model 기초 실습
├── 제조AI실제 - 바로 가기.lnk      # 강의 자료 폴더 바로 가기 (로컬 환경용)
└── README.md                     # 프로젝트 안내 문서
```

---

## 3. 노트북별 상세 구성

### 3.1 `lab5_1_autoencoder.ipynb` — Autoencoder 종합 실습
- **데이터셋**: `MNIST` (`28×28×1`, `[0, 1]` 정규화)
- **구성 및 주요 실험**:
  - **Part 1. 기본 Autoencoder와 잠재 공간 시각화**:
    - 완전 연결 계층(`Dense(128) → Dense(64)` 인코더 / `Dense(128) → Dense(784, sigmoid)` 디코더)으로 784차원 이미지를 64차원 잠재 벡터로 압축 및 복원 (`adam`, `binary_crossentropy`).
    - 추출된 잠재 벡터에 `sklearn.manifold.TSNE`를 적용해 2차원 투영 시각화.
  - **Part 2. Denoising Autoencoder (DAE)**:
    - 원본 이미지에 가우시안 노이즈를 주입해 노이즈 데이터(`x_noisy`) 생성.
    - `Conv2D(32)` + `MaxPooling2D` 인코더와 `Conv2D(32)` + `UpSampling2D` 디코더로 구성된 합성곱 DAE를 학습하여 깨끗한 이미지(`x_clean`) 복원.
  - **Part 3. 비지도 이상치 탐지 (Anomaly Detection)**:
    - 숫자 `0`만 정상 클래스로 간주하여 소형 병목 오토인코더(`Dense(64) → Dense(16) → Dense(64)`, `mse` 손실, 20 epochs)를 정상 데이터로만 학습.
    - 정상(`0`)과 비정상(`1~9`) 테스트 데이터의 재구성 오차(MSE) 분포를 비교하고 임계값(Threshold)을 설정해 `confusion_matrix`, `classification_report`, `roc_auc_score`로 탐지 성능 평가.

### 3.2 `lab5_2_vae.ipynb` — Variational Autoencoder (VAE)
- **데이터셋**: `MNIST` (`28×28×1`, `[0, 1]` 정규화)
- **구성 및 주요 실험**:
  - **커스텀 `Sampling` 레이어**: 표준 정규분포 $\epsilon \sim \mathcal{N}(0, I)$를 활용한 재매개변수화 트릭($z = \mu + \sigma \odot \epsilon$) 구현.
  - **Conv2D 기반 인코더/디코더**: `latent_dim = 2`로 설정하여 평균(`z_mean`)과 로그 분산(`z_log_var`)을 출력하는 확률적 인코더와 디코더 설계.
  - **커스텀 `VAE(models.Model)` 클래스**: `train_step` 오버라이딩으로 픽셀별 `binary_crossentropy` 합(재구성 손실)과 KL Divergence 손실을 합산한 ELBO 손실 및 메트릭 추적 구현.
  - **잠재 공간 분석 및 생성**: 학습된 2차원 잠재 공간 산점도 시각화, 2D 그리드 매니폴드 연속 생성, 원본 대비 복원 이미지 비교.

### 3.3 `lab5_3_gan.ipynb` — GAN (DCGAN) 손글씨 숫자 생성
- **데이터셋**: `MNIST` (`28×28×1`, `[-1, 1]` 범위 정규화)
- **구성 및 주요 실험**:
  - **Generator**: 100차원 잠재 노이즈 벡터 입력 → `Dense(7*7*256)` → `BatchNormalization` + `LeakyReLU` → `Conv2DTranspose(128 → 64 → 1, tanh)` 구조로 `28×28×1` 이미지 생성.
  - **Discriminator**: `Conv2D(64 → 128, strides=2)` + `LeakyReLU` + `Dropout(0.3)` → `Flatten` → `Dense(1)` 로짓 출력.
  - **적대적 학습 루프**: `tf.GradientTape` 기반 커스텀 `train_step`으로 판별자·생성자 손실 계산 및 교대 가중치 업데이트, 에포크별 생성 이미지 진행 과정 및 최종 결과 시각화.

### 3.4 `lab5_4_diffusion_model.ipynb` — Denoising Diffusion Probabilistic Model (DDPM)
- **데이터셋**: `MNIST` (`28×28×1`, `[-1, 1]` 범위 정규화)
- **구성 및 주요 실험**:
  - **선형 노이즈 스케줄러**: `timesteps = 200`, $\beta_t \in [0.0001, 0.02]$ 선형 증가 스케줄 및 $\alpha_t, \bar{\alpha}_t$ 계산·시각화.
  - **순방향 확산 과정(`q_sample`)**: Closed-form 수식으로 임의의 타임스텝 $t$의 노이즈 이미지 $x_t$ 생성 및 단계별 확산 시각화.
  - **경량 U-Net (`build_mini_unet`)**: Sinusoidal Time Embedding(`get_sinusoidal_time_embedding`)을 주입받는 Down-sampling / Bottleneck / Up-sampling(Skip Connection 포함) 구조로 주입된 노이즈 $\epsilon$ 예측.
  - **학습 및 역확산 샘플링(`p_sample_step`)**: `MeanSquaredError` 손실로 노이즈 예측 모델 학습 후, 순수 가우시안 노이즈 $x_T$에서 $t = 199 \to 0$으로 점진적 노이즈 제거 과정을 시각화하고 최종 25개 숫자 생성.
  - **4대 생성 모델 비교 정리**: AE, VAE, GAN, Diffusion의 핵심 원리, 손실 함수, 장단점 및 제조 AI 응용 분야 요약.

---

## 4. 실행 환경 및 방법

### 권장 환경 및 필수 라이브러리
- **Python**: 3.9 ~ 3.12 권장 (GPU 환경 사용 시 학습 속도 대폭 향상)
- **주요 패키지**:
  - `tensorflow` (Keras 포함)
  - `numpy`
  - `matplotlib`
  - `scikit-learn` (`lab5_1_autoencoder.ipynb`의 t-SNE 및 평가 지표용)

```bash
pip install tensorflow numpy matplotlib scikit-learn jupyterlab
```

> **참고**: `lab5_1_autoencoder.ipynb` 등에서는 한글 시각화를 위해 `Malgun Gothic`(Windows 기본 폰트)을 설정합니다. macOS/Linux 또는 Colab 환경에서는 한글 폰트 설정을 환경에 맞게 변경하거나 생략할 수 있습니다.

### 실행 방법
1. **로컬 Jupyter Notebook / JupyterLab**
   ```bash
   cd d:\Chungbuk_Univerty_AI\2026\source\Manuf_AI_Practice_5th
   jupyter lab
   ```
   브라우저에서 `lab5_1_autoencoder.ipynb`부터 `lab5_4_diffusion_model.ipynb`까지 순서대로 열어 실행합니다.
2. **Google Colab**
   - 각 `.ipynb` 파일을 Google Colab에 업로드합니다.
   - `런타임 > 런타임 유형 변경`에서 **GPU(T4 등)**를 선택한 뒤 셀을 순차 실행합니다(특히 `lab5_3_gan.ipynb`, `lab5_4_diffusion_model.ipynb`는 GPU 사용을 권장합니다).
