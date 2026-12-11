# 제조AI실제 4주차 실습 (`Manuf_AI_Practice_4th`)

## 개요 및 학습 목표

충북대학교 **제조AI실제 4주차** 실습 프로젝트입니다. 제조 설비 예지보전(RUL 예측) 및 결함 진단 시나리오를 중심으로 **회귀·분류 문제에서의 출력 활성화함수와 손실함수 설계**를 익히고, 지도학습에서 흔히 직면하는 **4대 도전과제(기울기 소실, 모델 복잡도 과적합, 데이터 부족, 클래스 불균형)**를 직접 체감한 뒤 이를 해결하는 핵심 딥러닝 테크닉을 비교 실험합니다.

### 주요 학습 목표
- 회귀 문제의 물리적 유효 범위에 맞는 출력 활성화함수(`Linear`, `ReLU`, `Sigmoid`, `Tanh`)와 이상치 대응 손실함수(`MSE`, `MAE`, `Huber Loss`) 선정
- `Logits`의 개념을 이해하고, 이진(`Binary`)·다중 클래스(`Multi-Class`)·다중 라벨(`Multi-Label`) 분류에 적합한 출력층(`Sigmoid` vs `Softmax`)과 손실함수(`BCE` vs `CCE`) 설계
- 지도학습 4대 도전과제(Vanishing Gradient, Overfitting, Few Labeled Data, Class Imbalance)의 발생 원인과 현상 체감
- `Residual Connection`, `L1/L2 Regularization`, `Dropout`, `Balanced Data Augmentation`, `Class Weighting`의 개선 효과 정량 검증

---

## 디렉터리 및 파일 구조

```text
Manuf_AI_Practice_4th/
├── lab4_1_regression_activation_and_loss.ipynb      # 실습 4-1: 회귀 출력 활성화함수 & 손실함수
├── lab4_2_classification_activation_and_loss.ipynb  # 실습 4-2: 분류 Logits, 활성화함수 & 손실함수
├── lab4_3_challenging_problems.ipynb                # 실습 4-3: 지도학습 4대 도전과제 체감
├── lab4_4_techniques_for_challenging_problems.ipynb # 실습 4-4: 도전과제 극복 핵심 테크닉
├── 제조AI실제 - 바로 가기.lnk                          # 강의 자료 바로 가기
└── README.md                                        # 프로젝트 안내 문서
```

> **데이터 파일 참고**: `lab4_1`, `lab4_2`는 현재 또는 상위 디렉터리에서 CWRU 진동 데이터(`cwru_normal.mat`, `cwru_fault_inner.mat`, `cwru_fault_outer.mat`, `cwru_fault_ball.mat`)를 탐색하며, 파일이 없는 경우 내장된 대체 기준값/합성 데이터를 사용해 정상 실행되도록 구성되어 있습니다. `lab4_4`의 Part 4에서는 `tf.keras.datasets.cifar10`을 자동 다운로드합니다.

---

## 노트북별 상세 내용

### 1. `lab4_1_regression_activation_and_loss.ipynb` — 회귀 문제에서의 출력 활성화함수와 손실함수

| 구분 | 내용 |
| :--- | :--- |
| **데이터셋** | CWRU 진동 RMS 기반 가속 수명 열화 데이터 (`300`샘플, 입력 4개: 가동 주기·진동 RMS·첨도·온도 / 타겟: 잔여수명 비율 `RUL ∈ [0, 1]`) |
| **모델 구조** | `Input(4)` → `Dense(32, relu)` → `Dense(16, relu)` → `Dense(1, activation=...)` |
| **비교 대상** | 출력 활성화함수(`linear`, `relu`, `sigmoid`), 회귀 손실함수(`MSE`, `MAE`, `Huber(delta=0.1)`) |

#### 주요 섹션 및 실험 구성
1. **제조 실데이터 기반 RUL & 센서 신호 생성**: 가동 주기에 따른 지수적 열화 곡선과 센서 특징(진동 RMS, 첨도, 온도) 생성 및 시각화
2. **출력 활성화함수 비교 실험**: `linear`, `relu`, `sigmoid` 모델 학습 후 테스트 데이터 및 극한 운전 조건(신규 설비 / 한계 마모)에서 물리적 유효 범위(`[0, 1]`) 준수 여부 검증
3. **센서 글리치 이상치 주입 및 손실함수 비교**: 훈련 데이터의 약 6%에 스파이크 이상치를 주입하고 `MSE`, `MAE`, `Huber Loss`의 테스트 오차 및 열화 곡선 추종 성능 비교
4. **인터랙티브 퀴즈 (5문항)**: 잔여수명 비율, CNC 가공 오프셋, 소비 전력량, 로봇 관절 변위, EMI 노이즈 압력 예측 시나리오별 자동 채점 및 해설

---

### 2. `lab4_2_classification_activation_and_loss.ipynb` — 분류 문제에서의 Logits, 출력 활성화함수 및 손실함수

| 구분 | 내용 |
| :--- | :--- |
| **데이터셋** | CWRU 2종/4종 베어링 결함 진동 특징(`RMS`, `Peak`, `Crest Factor`, `Kurtosis`), 3대 복합 고장 합성 데이터(`600`샘플) |
| **모델 구조** | 이진 분류(`Dense(1, sigmoid)`), 다중 클래스(`Dense(4, softmax)`), 다중 라벨(`Dense(3, sigmoid)` vs 잘못된 `Dense(3, softmax)`) |
| **손실함수 / 평가** | `BinaryCrossentropy`, `CategoricalCrossentropy`, 혼동 행렬(`ConfusionMatrixDisplay`) |

#### 주요 섹션 및 실험 구성
1. **Logits과 확률 변환**: 원시 출력값 Logits($z \in (-\infty, \infty)$)이 `Sigmoid` / `Softmax`를 통해 확률($[0, 1]$)로 변환되는 과정 시각화
2. **이진 분류 (정상 vs 결함)**: `Sigmoid + BCE` 학습 후 기본 임계값(`0.5`)과 안전 중시 임계값(`0.3`) 적용 시 고장 미검출(False Negative) 변화 비교
3. **다중 클래스 분류 (CWRU 4종 결함 진단)**: 정상·내륜·외륜·볼 결함 4개 상호 배타적 클래스를 `Softmax + CCE`로 분류하고 확률 합(`1.0`) 및 혼동 행렬 확인
4. **다중 라벨 분류 (복합 고장 동시 진단)**: `[베어링결함, 모터과열, 축불균형]` 동시 발생 시나리오에서 독립 `Sigmoid + BCE`와 잘못 적용한 `Softmax`의 확률 억제 현상 비교
5. **인터랙티브 퀴즈 (3문항)**: 반도체 웨이퍼 2분류, 사출 성형품 5대 단일 불량, 플랜트 펌프 복합 고장 진단 시나리오별 자동 채점

---

### 3. `lab4_3_challenging_problems.ipynb` — 지도학습의 4대 Challenging Problems 체감 실습

| 구분 | 내용 |
| :--- | :--- |
| **데이터셋** | `sklearn.datasets.make_moons` (Part 1~3), `sklearn.datasets.make_classification` (Part 4, 90:10 불균형 vs 50:50 균형 테스트셋) |
| **모델 구조** | 20층/3층 심층·천층 MLP, 단순(`Dense(8)`) vs 복잡(`Dense(128)×3`) MLP, 20차원 입력 MLP |

#### 주요 섹션 및 실험 구성
1. **Part 1 — 기울기 소실 문제 (Vanishing Gradient)**
   - 20층 `Sigmoid` 심층망 vs 3층 `Sigmoid` 천층망 학습 비교로 역전파 기울기 소실 체감
   - 20층 `Sigmoid` vs 20층 `ReLU` 비교로 활성화함수 전환 효과 확인
2. **Part 2 — 과적합 문제 (모델 복잡도 관점)**
   - 300개 샘플에서 단순 모델(`8`유닛 1층)과 복잡 모델(`128`유닛 3층)의 Train/Val Loss 및 Accuracy 곡선 비교
3. **Part 3 — 레이블 데이터 부족 문제 (데이터 크기 관점)**
   - 동일한 복잡 모델을 작은 데이터셋(`100`개)과 큰 데이터셋(`2000`개)에 학습시켜 일반화 격차 변화 관찰
4. **Part 4 — 클래스 불균형 문제 (Class Imbalance)**
   - 90:10 불균형 데이터로 학습한 모델을 불균형 테스트셋과 50:50 균형 테스트셋에서 각각 평가하여 **정확도의 착시**와 `Classification Report` / `Confusion Matrix` 변화 체감

---

### 4. `lab4_4_techniques_for_challenging_problems.ipynb` — 지도학습 도전과제 극복을 위한 핵심 테크닉 실습

| 구분 | 내용 |
| :--- | :--- |
| **데이터셋** | `make_moons` (`2000`샘플 / `100`샘플), `CIFAR-10` 이진 불균형 데이터(`Cat` 20% 축소 vs `Dog` 100%) |
| **모델 구조** | 20층 Plain MLP vs 10-Block 커스텀 `ResidualBlock` ResNet, 규제/Dropout MLP, 2-Conv CNN(`Conv2D` + `MaxPooling2D`) |

#### 주요 섹션 및 실험 구성
1. **Part 1 — Residual Connection을 통한 기울기 소실 완화**
   - 커스텀 Keras 레이어 `ResidualBlock`($\text{ReLU}(F(x) + x)$) 구현 및 20층 Plain DeepNet과 10-Block Residual Net의 학습 손실·검증 정확도 비교
2. **Part 2 — L1 / L2 Regularization**
   - 100개 소규모 데이터에서 `No Regularization`, `L1(0.001)`, `L2(0.001)`, `L1+L2(0.001)` 적용 모델의 Train/Val 곡선 비교
3. **Part 3 — Dropout**
   - 은닉층 사이 `Dropout(0.5)` 적용 여부에 따른 과적합 억제 효과 비교
4. **Part 4 — Balanced Data Augmentation & Class Weighting**
   - 불균형 CIFAR-10(`Cat` vs `Dog`)에서 `Baseline`, `ImageDataGenerator` 기반 소수 클래스 증강(`Balanced Augmentation`), `compute_class_weight("balanced")` 기반 `Class Weighting` 3가지 방식의 Validation Accuracy, Confusion Matrix, Recall 및 F1-Score 비교

---

## 실행 환경 및 방법

### 필수 라이브러리
- Python 3.8+
- `tensorflow`, `numpy`, `pandas`, `scipy`, `matplotlib`, `scikit-learn`, `jupyter`

```bash
pip install tensorflow numpy pandas scipy matplotlib scikit-learn jupyter
```

### 실행 방법
- **Jupyter Notebook / JupyterLab (로컬 실행)**
  ```bash
  cd d:\Chungbuk_Univerty_AI\2026\source\Manuf_AI_Practice_4th
  jupyter notebook
  # 또는
  jupyter lab
  ```
  `lab4_1` → `lab4_2` → `lab4_3` → `lab4_4` 순서로 실행하는 것을 권장합니다.

- **Google Colab**
  - 각 `.ipynb` 파일을 Colab에 업로드해 실행할 수 있으며, 특히 `lab4_4` Part 4(CIFAR-10 CNN 학습)는 GPU 런타임(`T4` 등)을 활성화하면 빠르게 실행됩니다.
  - `lab4_1`의 손실함수 딕셔너리 내 `Huber (delta=0.1)` 등 실습용 `TODO` 항목을 완성한 뒤 실행하면 전체 비교 그래프를 확인할 수 있습니다.
