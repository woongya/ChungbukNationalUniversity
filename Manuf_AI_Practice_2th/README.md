# 제조AI실제 2주차 실습 (`Manuf_AI_Practice_2th`)

## 개요 및 학습 목표

충북대학교 **제조AI실제 2주차** 실습 프로젝트입니다. 실제 제조 설비 진동 데이터인 **CWRU(Case Western Reserve University) 모터 베어링 데이터셋**을 활용하여 패턴인식의 핵심 개념인 **좋은 특징(Good Feature)**, **클래스 분리성(Separability)**, **일반화(Generalization)**, 그리고 **제약 조건(Constraints)**이 AI 모델 성능과 문제 난이도에 미치는 영향을 시각화와 정량 지표를 통해 체감합니다.

### 주요 학습 목표
- **패턴(Pattern)**과 **특징(Feature)**의 정의를 이해하고, 나쁜 특징과 좋은 특징의 차이를 시각화하여 확인
- **Fisher 분리도 지수(Fisher Discriminant Ratio, FDR)**와 분류 정확도를 통해 특징의 품질을 정량적으로 평가
- **데이터/환경 제약**, **모델 제약**, **작업(Task) 제약**이 모델의 일반화 능력과 문제 해결 난이도에 미치는 영향 비교

---

## 디렉터리 및 파일 구조

```text
Manuf_AI_Practice_2th/
├── manufacturing_ai_lab2_1.ipynb        # 실습 2-1: 좋은 특징(Good Feature)과 클래스 분리성
├── manufacturing_ai_lab2_2.ipynb        # 실습 2-2: 제약 조건에 따른 일반화와 문제 난이도 비교
├── cwru_normal.mat                      # CWRU 정상 모터 베어링 진동 데이터 (97.mat, DE_time)
├── cwru_fault.mat                       # CWRU 내륜 결함 모터 베어링 진동 데이터 (105.mat, DE_time)
├── 제조AI실제(2주차).pdf - 바로 가기.lnk   # 2주차 강의 자료 바로 가기
└── README.md                            # 프로젝트 안내 문서
```

> **참고**: `cwru_normal.mat`, `cwru_fault.mat` 파일이 이미 디렉터리에 포함되어 있으며, 파일이 없거나 오프라인 환경인 경우 노트북 내 `load_cwru_data()` 함수가 자동 다운로드 또는 대체 모의 신호 생성을 지원합니다.

---

## 노트북별 상세 내용

### 1. `manufacturing_ai_lab2_1.ipynb` — 좋은 특징(Good Feature)의 정의와 클래스 분리성 체감

| 구분 | 내용 |
| :--- | :--- |
| **데이터셋** | CWRU 모터 베어링 진동 신호 (`Normal` vs `Inner Race Fault`, 샘플링 주파수 `fs = 12000 Hz`, 세그먼트 길이 `2048`) |
| **사용 모델** | `sklearn.linear_model.LogisticRegression` |
| **평가 지표** | Fisher 분리도 지수(`Fisher Ratio`), 분류 정확도(`accuracy_score`) |

#### 주요 섹션 및 실험 구성
1. **Step 0 — CWRU 제조 실데이터 로드 및 파형 시각화**
   - `scipy.io.loadmat`으로 `cwru_normal.mat`, `cwru_fault.mat`에서 `DE_time` 채널을 추출하고 정상/결함 시간 영역 파형을 비교 시각화
2. **Part 1 — 나쁜 특징(Bad Feature) 추출 및 문제점 체감**
   - 단순 산술 평균(`Mean`)과 임의 시점의 순간 가속도값(`Instant Point`) 추출 (`extract_bad_features`)
   - 1D 히스토그램 및 2D 산점도에서 정상/결함 분포가 완전히 중첩되어 분류가 불가능함을 확인
3. **Part 2 — 좋은 특징(Good Feature) 추출 및 클래스 분리 체감**
   - 진동 실효 전력(`RMS`)과 `np.fft.rfft` 기반 2,000 Hz 초과 **고주파 에너지 비율(`High-Frequency Spectral Ratio`)** 추출 (`extract_good_features`)
   - 클래스 내 밀집도(Intra-class Compactness) 증가 및 클래스 간 거리(Inter-class Distance) 확대를 시각화하여 확인
4. **Part 3 — 정량적 평가 및 분류 정확도 비교**
   - Fisher 분리도 지수($\text{FDR} = \frac{(\mu_1 - \mu_2)^2}{\sigma_1^2 + \sigma_2^2}$) 계산 및 `LogisticRegression` 학습을 통해 나쁜 특징 vs 좋은 특징의 분류 정확도 비교
5. **Part 4 — 학생 자율 실습 (TODO & 관찰 소감)**
   - 신호의 최대 절댓값과 RMS의 비율인 **파두율(`Crest Factor`)** 계산 함수(`extract_crest_factor`) 구현 및 정상/결함 평균 파두율 비교

---

### 2. `manufacturing_ai_lab2_2.ipynb` — 제약 조건(Constraints)에 따른 일반화와 문제 난이도 비교

| 구분 | 내용 |
| :--- | :--- |
| **데이터셋** | CWRU 모터 베어링 진동 신호 + 가우시안 노이즈 주입 신호, 소규모 2D 합성 데이터, 연속형 회귀/이진 분류 합성 데이터 |
| **사용 모델** | `LogisticRegression`, `make_pipeline(PolynomialFeatures(degree=4), LogisticRegression(C=1000))` |
| **핵심 기법** | 이동 평균 필터(`simple_moving_average_filter`), 모델 정규화(`C=0.1` vs `C=1000`), 문제 재정의(회귀 → 이진 분류) |

#### 주요 섹션 및 실험 구성
1. **Step 0 — 환경 설정 및 CWRU 실데이터 수집**
   - 한글 폰트 설정(`Malgun Gothic` / `AppleGothic` / `NanumGothic`) 및 CWRU 진동 데이터 로드
2. **Part 1 — 데이터/환경 제약 (Data Constraints)**
   - 가우시안 노이즈($\sigma = 0.15$)가 섞인 무제약 신호와 깨끗한 제약 신호에서 `RMS` 특징 히스토그램을 비교하여 노이즈 통제의 효과를 확인
3. **Part 2 — 모델 제약 (Model Constraints)**
   - 소규모 학습 데이터(6개 샘플)에서 제약 없는 고차 다항 모델(`PolynomialFeatures(degree=4)`, `C=1000`)의 과적합 결정 경계와 단순 정규화 선형 모델(`LogisticRegression(C=0.1)`)의 일반화된 결정 경계를 비교 시각화
4. **Part 3 — 작업(Task) 제약 (Task Scope Constraints)**
   - 연속 실수값 예측(회귀)과 임계값 기준 정상(`0`)/불량(`1`) 이진 분류를 시각화 비교하여 문제 범위 단순화의 효과를 이해
5. **Part 4 — 학생 자율 실습 (TODO & 소감 서술)**
   - `np.convolve` 기반 이동 평균 필터(`simple_moving_average_filter`, `window_size=5`)를 노이즈 신호에 적용하고 필터링 전후 표준편차 감소 확인

---

## 실행 환경 및 방법

### 필수 라이브러리
- Python 3.8+
- `numpy`, `pandas`, `scipy`, `matplotlib`, `scikit-learn`, `jupyter`

```bash
pip install numpy pandas scipy matplotlib scikit-learn jupyter
```

### 실행 방법
- **Jupyter Notebook / JupyterLab (로컬 실행)**
  ```bash
  cd d:\Chungbuk_Univerty_AI\2026\source\Manuf_AI_Practice_2th
  jupyter notebook
  # 또는
  jupyter lab
  ```
  브라우저에서 `manufacturing_ai_lab2_1.ipynb`, `manufacturing_ai_lab2_2.ipynb`를 순서대로 열어 셀을 실행합니다.

- **Google Colab**
  - 각 `.ipynb` 파일을 Colab에 업로드하여 실행할 수 있습니다.
  - `.mat` 파일을 함께 업로드하지 않아도 코드 내 자동 다운로드(또는 오프라인 모의 신호 생성) 로직으로 정상 실행됩니다.
  - Linux/Colab 환경에서 그래프 한글이 깨질 경우 나눔고딕 폰트(`fonts-nanum`)를 설치한 뒤 런타임을 재시작하세요.
