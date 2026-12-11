# 제조AI실제 7주차 실습 — CNN 기초, 고전 아키텍처, 전이학습 및 파인튜닝

## 1. 프로젝트 개요 및 학습 목표

본 프로젝트는 **제조AI실제 7주차** 실습 자료로, 합성곱 신경망(Convolutional Neural Network, CNN)의 핵심 연산 원리부터 대표적인 고전·현대 CNN 아키텍처(`LeNet-5`, `VGG16`, `InceptionV3`, `ResNet50`), 그리고 `Keras Applications`를 활용한 **사전학습 모델 추론, 전이학습(Transfer Learning), 파인튜닝(Fine-tuning)**까지 단계별로 실습하는 Jupyter Notebook과 강의 자료로 구성되어 있습니다.

### 주요 학습 목표
- **Convolution & Pooling 이해**: `kernel_size`, `padding`(`valid`/`same`), `strides`, `dilation_rate`, 필터 개수, `MaxPooling2D` vs `AveragePooling2D`의 출력 크기 및 특징 맵 변화 확인
- **고전 CNN 아키텍처 구현 및 비교**: `LeNet-5`를 직접 구현해 `MNIST`를 학습하고, `ImageNet` 사전학습 `VGG16`의 구조·예측·파라미터 수 비교
- **심층 CNN 및 전이학습/파인튜닝**: `InceptionV3`(GoogLeNet)와 `ResNet50`을 불러와 이미지 분류 추론을 수행하고, 백본 동결(Feature Extraction) 및 상위 레이어 동결 해제(Fine-tuning) 기법 적용

---

## 2. 디렉터리 및 파일 구조

```text
Manuf_AI_Practice_7th/
├── Lab7_1.cnn_mnist_convolution_pooling.ipynb          # Lab 7-1: Convolution/Pooling 원리 및 기본 CNN 학습
├── Lab7_2.classic_cnn.ipynb                            # Lab 7-2: 고전 CNN (LeNet-5 직접 학습, VGG16 추론 및 비교)
├── Lab7_3.inception_resnet_finetuning_transfer.ipynb   # Lab 7-3: InceptionV3 & ResNet50 추론, Fine-tuning, Transfer Learning
├── 제조AI실제(7주차).pdf                                # 7주차 이론 및 실습 강의 자료 (PDF)
└── README.md                                           # 프로젝트 안내 문서
```

---

## 3. 노트북별 상세 구성

### 3.1 `Lab7_1.cnn_mnist_convolution_pooling.ipynb` — Convolution & Pooling 기초 실습
- **데이터셋**: `MNIST` (`28×28×1`, `[0, 1]` 정규화)
- **구성 및 주요 실험**:
  1. **MNIST 데이터 로드 및 전처리**: 훈련/테스트 데이터 로드, 4차원 텐서 확장(`expand_dims`) 및 샘플 10장 시각화.
  2. **Convolution 연산 실습**:
     - `padding='valid'` vs `padding='same'`에 따른 출력 텐서 크기 비교.
     - `strides=(2, 2)`와 `dilation_rate=(2, 2)` 적용 결과 비교.
     - 다중 필터(`filters=8`) 적용 후 생성되는 8개의 특징 맵(Feature Map) 시각화.
  3. **Pooling 연산 실습**: `MaxPooling2D((2, 2))`와 `AveragePooling2D((2, 2))`의 출력 크기 및 시각적 차이 비교.
  4. **기본 CNN 분류 모델 학습**: `Conv2D(32) → MaxPooling2D → Conv2D(64) → AveragePooling2D → Flatten → Dense(64) → Dense(10, softmax)` 모델을 `adam`, `sparse_categorical_crossentropy`로 30 epochs 학습 및 테스트 정확도 평가.

### 3.2 `Lab7_2.classic_cnn.ipynb` — 고전 CNN 모델 실습 (LeNet-5 / VGG16)
- **데이터셋**: `MNIST`(LeNet-5 학습용), 외부 샘플 이미지 `elephant.jpg`(VGG16 ImageNet 추론용)
- **구성 및 주요 실험**:
  1. **LeNet-5 스타일 CNN 구현 및 MNIST 학습**:
     - `Conv2D(6, 5×5, tanh, same) → AveragePooling2D → Conv2D(16, 5×5, tanh) → AveragePooling2D → Flatten → Dense(120, tanh) → Dense(84, tanh) → Dense(10, softmax)` 구조 구현.
     - `MNIST` 데이터셋으로 30 epochs(`batch_size=128`, `validation_split=0.1`) 학습 및 평가.
  2. **VGG16 사전학습 모델 예측**:
     - `VGG16(weights='imagenet')` 로드, 샘플 이미지를 `224×224`로 리사이즈 후 `preprocess_input` 적용, `decode_predictions(top=3)`로 상위 3개 클래스 예측 확인.
  3. **파라미터 수 비교**: `LeNet-5 (MNIST)`와 `VGG16 (ImageNet)`의 총 파라미터 수(`count_params()`) 비교.

### 3.3 `Lab7_3.inception_resnet_finetuning_transfer.ipynb` — InceptionV3 & ResNet50, 파인튜닝 및 전이학습
- **데이터셋**: 외부 샘플 이미지 `elephant.jpg`(사전학습 모델 추론용), `CIFAR-10`(`32×32×3`, 10클래스, 전이학습용)
- **구성 및 주요 실험**:
  1. **InceptionV3 사전학습 모델 추론**: `InceptionV3(weights='imagenet', include_top=True)` 로드 후 `299×299` 입력으로 상위 3개 클래스 예측.
  2. **ResNet50 사전학습 모델 추론**: `ResNet50(weights='imagenet', include_top=True)` 로드 후 `224×224` 입력으로 상위 3개 클래스 예측.
  3. **모델 튜닝 (Fine-tuning) 구성**:
     - `InceptionV3(include_top=False, input_shape=(150, 150, 3))`를 동결(`trainable = False`)한 뒤 `GlobalAveragePooling2D → Dense(128) → Dropout(0.5) → Dense(5, softmax)` 분류기 결합.
     - 이후 백본의 마지막 30개 레이어(`base_model.layers[-30:]`)의 동결을 해제하고 낮은 학습률(`Adam(1e-5)`)로 재컴파일하는 2단계 Fine-tuning 패턴 구현.
  4. **전이학습 (Transfer Learning) 실행**:
     - `CIFAR-10` 데이터셋 로드 및 One-hot 인코딩(`to_categorical`).
     - 동결된 `ResNet50(weights='imagenet', include_top=False, input_shape=(32, 32, 3))` 위에 `GlobalAveragePooling2D → Dense(256) → Dropout(0.5) → Dense(10, softmax)` 분류기를 결합하여 학습 및 테스트 정확도 평가.
  5. **파라미터 수 비교**: `InceptionV3`, `ResNet50`, `Fine-tuned Inception`, `Transfer ResNet50` 4개 모델의 파라미터 수 비교.

---

## 4. 실행 환경 및 방법

### 권장 환경 및 필수 라이브러리
- **Python**: 3.9 ~ 3.12 권장
- **주요 패키지**:
  - `tensorflow` (Keras 및 `tensorflow.keras.applications` 포함)
  - `numpy`
  - `matplotlib`
  - `pillow` (`keras.preprocessing.image.load_img` 이미지 로딩용)
- **네트워크 연결 필요**: `MNIST`, `CIFAR-10`, `ImageNet` 사전학습 가중치(`VGG16`, `InceptionV3`, `ResNet50`) 및 샘플 이미지(`elephant.jpg`) 최초 다운로드 시 인터넷 연결이 필요합니다.

```bash
pip install tensorflow numpy matplotlib pillow jupyterlab
```

### 실행 방법
1. **로컬 Jupyter Notebook / JupyterLab**
   ```bash
   cd d:\Chungbuk_Univerty_AI\2026\source\Manuf_AI_Practice_7th
   jupyter lab
   ```
   `Lab7_1` → `Lab7_2` → `Lab7_3` 순서로 실행합니다.
   > **팁**: `Lab7_3`의 `CIFAR-10` 전이학습 셀은 기본 설정이 `epochs=1000`으로 되어 있으므로, CPU 환경이나 빠른 실습 확인 시 `epochs`를 `10~30` 수준으로 줄여 실행하거나 GPU 환경(Colab 등)을 사용하는 것을 권장합니다.
2. **Google Colab**
   - 각 `.ipynb` 파일을 Google Colab에 업로드한 뒤 `런타임 > 런타임 유형 변경`에서 **GPU**를 선택하고 셀을 순차 실행합니다.
