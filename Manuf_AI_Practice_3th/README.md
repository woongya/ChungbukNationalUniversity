# 제조AI실제 3주차 실습 (`Manuf_AI_Practice_3th`)

## 개요 및 학습 목표

충북대학교 **제조AI실제 3주차** 실습 프로젝트입니다. **TensorFlow / Keras**를 사용하여 딥러닝의 기초가 되는 **선형 회귀(Linear Regression)**, **로지스틱 회귀(Logistic Regression)**, 그리고 **다층 퍼셉트론(MLP) 기반 MNIST 손글씨 숫자 다중 분류** 모델을 직접 구현하고 학습 곡선과 예측 결과를 시각화합니다.

### 주요 학습 목표
- `tf.keras.Sequential`과 `Dense` 레이어를 활용해 회귀·이진 분류·다중 분류 모델 구성
- 문제 유형에 따른 출력 활성화함수(`Linear`, `Sigmoid`, `Softmax`)와 손실함수(`MSE`, `Binary Cross-Entropy`, `Categorical Cross-Entropy`) 적용
- 옵티마이저(`SGD`, `Adam`)와 학습률(`learning_rate`), 샘플 수, 노이즈, 과적합(Overfitting) 징후에 대한 이해

---

## 디렉터리 및 파일 구조

```text
Manuf_AI_Practice_3th/
├── linear_regression.ipynb         # 실습 1: TensorFlow 선형 회귀
├── logistic_regression.ipynb       # 실습 2: TensorFlow 로지스틱 회귀 (Iris 이진 분류)
├── mnist_nn_classification.ipynb   # 실습 3: 신경망 기반 MNIST 손글씨 숫자(0~9) 다중 분류
├── 제조AI실제 - 바로 가기.lnk         # 강의 자료 바로 가기
└── README.md                       # 프로젝트 안내 문서
```

---

## 노트북별 상세 내용

### 1. `linear_regression.ipynb` — TensorFlow를 활용한 선형 회귀 실습

| 구분 | 내용 |
| :--- | :--- |
| **데이터셋** | 합성 선형 데이터 ($y = 3x + 2 + \text{noise}$, `n_samples = 10000`, `X ∈ [-5, 5]`) |
| **모델 구조** | `InputLayer(input_shape=(1,))` → `Dense(1)` |
| **손실함수 / 옵티마이저** | `loss='mse'`, `SGD(learning_rate=0.01)` |
| **학습 설정** | `epochs=200` |

#### 주요 섹션 및 실험 구성
1. **데이터 생성**: 가우시안 노이즈가 포함된 선형 데이터를 생성하고 산점도로 시각화
2. **모델 정의 및 컴파일**: 단일 `Dense(1)` 레이어 구성, `MSE` 손실함수 및 `SGD` 옵티마이저 설정
3. **모델 학습 및 손실 곡선 확인**: 200 에포크 학습 후 에포크별 `Loss (MSE)` 변화 추이 시각화
4. **결과 확인**: 학습된 가중치(`W`)와 편향(`b`)을 출력하고 실제 데이터와 회귀 직선(`Fitted Line`) 비교 시각화
5. **생각해보기**: 학습 샘플 수 감소 및 잡음 크기 증가가 추정 파라미터(`W`, `b`)와 모델 성능에 미치는 영향 고찰

---

### 2. `logistic_regression.ipynb` — TensorFlow를 활용한 로지스틱 회귀 실습

| 구분 | 내용 |
| :--- | :--- |
| **데이터셋** | `sklearn.datasets.load_iris` (2개 특성: 꽃받침 길이·너비, 이진 라벨: `Setosa = 1` vs `Others = 0`) |
| **전처리** | `train_test_split(test_size=0.2, random_state=42)` 및 `StandardScaler` 표준화 |
| **모델 구조** | `InputLayer(shape=(2,))` → `Dense(1, activation='sigmoid')` |
| **손실함수 / 옵티마이저** | `loss='binary_crossentropy'`, `SGD(learning_rate=0.1)`, `metrics=['accuracy']` |
| **학습 설정** | `epochs=100`, `validation_data=(X_test, y_test)` |

#### 주요 섹션 및 실험 구성
1. **데이터 불러오기 및 전처리**: Iris 데이터셋에서 시각화가 용이한 2개 특성을 추출하여 이진 분류 문제로 변환 후 표준화
2. **모델 정의 및 컴파일**: 출력층에 `sigmoid` 활성화함수와 `binary_crossentropy` 손실함수 적용
3. **모델 학습 및 학습 곡선 확인**: 훈련/검증 손실(`Loss`) 및 정확도(`Accuracy`) 곡선 시각화
4. **모델 평가 및 결정 경계 시각화**: 테스트 정확도 산출 후 2D 격자(`np.meshgrid`) 예측 확률을 이용해 선형 결정 경계(`contourf`)와 전체 데이터 산점도 시각화
5. **생각해보기**: 선형 회귀와 로지스틱 회귀의 손실함수 차이(`MSE` vs `Log Loss`) 및 학습률(`Learning Rate`)이 경사 하강 수렴에 미치는 영향 정리

---

### 3. `mnist_nn_classification.ipynb` — MNIST 손글씨 숫자 신경망 분류 실습

| 구분 | 내용 |
| :--- | :--- |
| **데이터셋** | `tensorflow.keras.datasets.mnist` (28×28 흑백 손글씨 숫자 이미지, 0~9 총 10개 클래스) |
| **전처리** | `0~255` → `0~1` 정규화, `(28, 28)` → `(784,)` 평탄화, `to_categorical(..., 10)` 원-핫 인코딩 |
| **모델 구조** | `InputLayer(shape=(784,))` → `Dense(256, relu)` → `Dense(128, relu)` → `Dense(10, softmax)` |
| **손실함수 / 옵티마이저** | `loss='categorical_crossentropy'`, `Adam(learning_rate=0.001)`, `metrics=['accuracy']` |
| **학습 설정** | `epochs=10`, `batch_size=128`, `validation_split=0.2` |

#### 주요 섹션 및 실험 구성
1. **데이터 불러오기 및 전처리**: MNIST 데이터 로드, 픽셀 정규화, 1차원 벡터화 및 레이블 원-핫 인코딩
2. **신경망 모델 정의 및 학습**: 2개의 은닉층(`256`, `128`, `ReLU`)과 10개 출력층(`Softmax`)으로 구성된 MLP 학습
3. **학습 곡선 확인 및 모델 평가**: 훈련/검증 정확도 및 손실 곡선 시각화와 테스트셋 최종 정확도 평가
4. **예측 및 오분류 예시 시각화**: 테스트 샘플 10개의 예측/실제 라벨 시각화 및 오분류된(`y_pred_classes != y_true`) 샘플 10개를 별도로 추출해 시각화
5. **생각해보기**: Train/Validation 학습 곡선에서 과적합(Overfitting) 징후를 판별하는 기준 정리

---

## 실행 환경 및 방법

### 필수 라이브러리
- Python 3.8+
- `tensorflow`, `numpy`, `matplotlib`, `scikit-learn`, `jupyter`

```bash
pip install tensorflow numpy matplotlib scikit-learn jupyter
```

### 실행 방법
- **Jupyter Notebook / JupyterLab (로컬 실행)**
  ```bash
  cd d:\Chungbuk_Univerty_AI\2026\source\Manuf_AI_Practice_3th
  jupyter notebook
  # 또는
  jupyter lab
  ```
  `linear_regression.ipynb` → `logistic_regression.ipynb` → `mnist_nn_classification.ipynb` 순서로 실행하는 것을 권장합니다.

- **Google Colab**
  - 별도의 로컬 데이터 파일 없이 `scikit-learn` 및 `tf.keras.datasets` 내장 데이터를 사용하므로, `.ipynb` 파일만 Colab에 업로드하면 바로 실행할 수 있습니다.
  - Windows 환경이 아닌 경우 `mnist_nn_classification.ipynb`의 폰트 설정(`Malgun Gothic` / `NanumGothic`)을 환경에 맞게 조정하세요.
