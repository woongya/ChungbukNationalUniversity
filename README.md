# Chungbuk National University AI — 2026 Graduate Projects

충북대학교 AI 대학원 2026년 실습·도제·텀프로젝트 모음 저장소입니다.  
총 **18개 프로젝트**(`.py` 기반 12개, Jupyter Notebook `.ipynb` 기반 6개)가 3개 트랙으로 구성되어 있으며, 각 프로젝트 폴더 내부에 상세한 개별 `README.md`가 포함되어 있습니다.

---

## 전체 프로젝트 한눈에 보기

| 트랙 | 프로젝트 수 | 구성 형식 | 주요 주제 |
| :--- | :---: | :---: | :--- |
| **ApprenticeProject** (도제/현장 프로젝트) | 4 | `.py` | 모터 파라미터 예측, 시계열 온도 예측, SKAB 이상 탐지, BLDC 감속 시작점 예측 |
| **ManufDataAnalysisOpt** (제조데이터 분석 및 최적화) | 7 | `.py` | 데이터 품질 정제, 예지보전, 비전/음향 이상 탐지, 최적화(DP/LP/IP/GA), 반도체 Tray 검사 |
| **Manuf_AI_Practice** (제조AI실제) | 7 | `.ipynb` (6) / `.py` (1) | 특징 공학, 딥러닝 기초, 생성모델, CNN/전이학습, TSB-AD, 반도체 Tray Ball VAD/Hybrid 검사 |

---

## 1. ApprenticeProject (도제/현장 프로젝트 — 4개)

| 프로젝트 | 형식 | 주요 데이터 / 도메인 | 요약 |
| :--- | :---: | :--- | :--- |
| [ApprenticeProject_2th](./ApprenticeProject_2th/README.md) | `.py` (15) | Motor Driver `MOVELOG_*.csv` | 모터 시계열 로그에서 특징량을 추출해 `I`, `L`, `KI`를 예측. RandomForest, Deep MLP(36조합), 휴리스틱 Rank 매핑, SVR(분할·하이퍼파라미터·스케일링 비교), 다중 ML Grid Search(`5_grid_search_ml.py`) 및 발표 PPT 자동 생성 포함 |
| [ApprenticeProject_7th](./ApprenticeProject_7th/README.md) | `.py` (18) | ETDataset (`ETTm2.csv`, `ETTh1.csv`) | 변압기 오일 온도(`OT`) 시계열 예측 프로젝트. 일/주/15일 단위 EDA, 변화량 피처 추가, 고정 기간 분할(Data Leakage 방지) 기반 PyTorch `RNN`/`LSTM`/`GRU` 비교 및 Layer·InputLength Ablation 수행 |
| [ApprenticeProject_10th](./ApprenticeProject_10th/README.md) | `.py` (30) | SKAB (수순환 설비 다변량 시계열) | SKAB 데이터셋의 실험 경계·센서별 평균/분산·변화량·상관관계 EDA(12종), 이동통계 특성 생성, 파일 단위 층화 분할 기반 비지도(PCA, Isolation Forest) vs 지도(LR, RF) 비교 및 `SKAB-master/core/` 11개 벤치마크 모델 수록 |
| [ApprenticeProject_final](./ApprenticeProject_final/README.md) | `.py` (12) | 3상 BLDC 모터 주행 로그 | 저전력 3상 BLDC 모터의 순수 Coast 최적 감속 시작 시점 예측. 전류 유무 비교 → 13피처 직접 예측 → 잔차(`extra_coast_distance`) 예측 → 관성·마찰 분리 33피처 고도화, 순수 물리 알고리즘 4종 vs 경량 AI 6종 비교 및 오차·노이즈·분포 진단 |

---

## 2. ManufDataAnalysisOpt (제조데이터 분석 및 최적화 — 7개)

| 프로젝트 | 형식 | 주요 데이터 / 도메인 | 요약 |
| :--- | :---: | :--- | :--- |
| [ManufDataAnalysisOpt_4th_practice](./ManufDataAnalysisOpt_4th_practice/README.md) | `.py` (4) | 사출 성형, UCI SECOM | 5대 데이터 품질 지표(유일성·완전성·유효성·일관성·정확성) 기반 1차 정제 및 UCI SECOM 핵심 센서 6종 `KMeans(k=3)` 불량 군집화·도메인 룰 검증·선택적 3-Sigma 클리핑 |
| [ManufDataAnalysisOpt_5th_practice_numerical](./ManufDataAnalysisOpt_5th_practice_numerical/README.md) | `.py` (15) | AI4I 2020, 용접 공정 시계열 | AI4I 2020 예지보전(기본/고급: 데이터 누수 방지, `WeightedRandomSampler`, 2/3-Layer MLP, `pos_weight`, LightGBM, Threshold 스윕) 및 용접 공정 `LSTM_AE` 미래 20-step 예측·PR 교점 임계값 탐색 |
| [ManufDataAnalysisOpt_6th_practice](./ManufDataAnalysisOpt_6th_practice/README.md) | `.py` (28) | MVTec AD (`bottle`) | 제조 비전 이상 탐지 파이프라인. 기본/4-Layer `ConvAutoencoder`, `PatchCore`, `AE + Normalize + SSIM`, `Student-Teacher`, `AE + SSIM + 0.1*MSE` 모델 비교 및 7종 이상치 스코어링·오분류 분석 |
| [ManufDataAnalysisOpt_7th_practice](./ManufDataAnalysisOpt_7th_practice/README.md) | `.py` (17) | MIMII Sound (`valve/id_02`) | 산업용 밸브 음향 이상 탐지. STFT/Mel 스펙트로그램·고정 dB 스케일·주파수 에너지 비율·rFFT·클릭 주기/실시간 분석 EDA 및 `AudioAutoencoder` 학습·평가·롤링 버퍼 실시간 추론 |
| [ManufDataAnalysisOpt_8th_practice](./ManufDataAnalysisOpt_8th_practice/README.md) | `.py` (5) | 0/1 배낭 문제, 원료 배합 최적화 | 0/1 배낭 문제 DP 테이블 콘솔 애니메이션과 원료 배합(`FormulationEnv`) 비용 최소화 문제에 대한 수리 최적화(`PuLP/CBC`) vs 블랙박스 최적화(`Optuna` 소프트 페널티) 비교 |
| [ManufDataAnalysisOpt_11th_practice](./ManufDataAnalysisOpt_11th_practice/README.md) | `.py` (10) | 가구 공장 생산 계획 (`ProductionEnv`) | 의자·책상·선반 생산 계획 최적화 공통 환경에서 6종 솔버(`LP`, `IP`, `DP`, `Greedy`, `GA`, `AI`) 성능을 통합 비교(`main_compare.py`)하고 ASCII/Matplotlib로 시각화 |
| [ManufDataAnalysisOpt_12th_termproject](./ManufDataAnalysisOpt_12th_termproject/README.md) | `.py` (18) | 반도체 Tray Ball 이미지 (`datas/`) | Tray ROI 검출·8×15 Chip 분할·Ball 9특징 추출·불량 확률(`RF`/`LR`) 예측·Chip Risk 계산·`T1/T2` Grid Search 등급 분류·재검사 비용 최적화 및 PyQt/Tkinter 기반 멀티 탭 GUI·라벨링 도구 제공 |

---

## 3. Manuf_AI_Practice (제조AI실제 — 7개)

| 프로젝트 | 형식 | 주요 데이터 / 도메인 | 요약 |
| :--- | :---: | :--- | :--- |
| [Manuf_AI_Practice_2th](./Manuf_AI_Practice_2th/README.md) | `.ipynb` (2) | CWRU 베어링 진동 (`.mat`) | 좋은 특징(Good Feature)과 클래스 분리성(FFT 고주파 비율, Fisher 분리도, Crest Factor) 및 데이터·모델·작업 제약 조건과 이동 평균 필터 실습 |
| [Manuf_AI_Practice_3th](./Manuf_AI_Practice_3th/README.md) | `.ipynb` (3) | 합성 선형, Iris, MNIST | TensorFlow 기초 3종 실습: 선형 회귀(`MSE`/`SGD`), Iris 이진 로지스틱 회귀(`Sigmoid`/결정 경계), MNIST 10클래스 MLP(`ReLU`/`Softmax`/`Adam`) |
| [Manuf_AI_Practice_4th](./Manuf_AI_Practice_4th/README.md) | `.ipynb` (4) | RUL 회귀, CIFAR-10 등 | 회귀·분류 출력 활성화/손실함수(`MSE`/`MAE`/`Huber`, `Sigmoid`/`Softmax`) 비교 및 지도학습 4대 도전과제(기울기 소실·과적합·데이터 부족·클래스 불균형)와 극복 기법(`ResidualBlock`, `L1/L2`, `Dropout`, 증강, Class Weighting) |
| [Manuf_AI_Practice_5th](./Manuf_AI_Practice_5th/README.md) | `.ipynb` (4) | MNIST | TensorFlow/Keras 기반 심층 생성 모델 4대 패밀리 실습: Autoencoder/Denoising AE(+t-SNE·이상치 탐지), VAE(ELBO·2D 매니폴드), DCGAN, DDPM Diffusion(경량 U-Net) |
| [Manuf_AI_Practice_7th](./Manuf_AI_Practice_7th/README.md) | `.ipynb` (3) | MNIST, ImageNet, CIFAR-10 | CNN 합성곱·풀링 기초, 고전 모델(`LeNet-5` 직접 학습 & `VGG16` 추론/파라미터 비교), 사전학습 모델(`InceptionV3`, `ResNet50`) Fine-tuning 및 CIFAR-10 전이학습 |
| [Manuf_AI_Practice_13th](./Manuf_AI_Practice_13th/README.md) | `.ipynb` (3) | NAB, 사용자 CSV, SKAB | TSB-AD 기반 시계열 이상감지 실습: NAB 단변량 `LSTMAD`, 사용자 다변량 CSV(`LSTMAD`/`USAD`/`PaAno_PAI`), SKAB 8센서 입력·모델·운영규칙 설계(FPR≤10% 동결 선정 및 멀티 시드 최종 시험) |
| [Manuf_AI_Practice_final](./Manuf_AI_Practice_final/README.md) | `.py` (27) | 반도체 Tray Ball 이미지 | 12주차 Term Project 기반 비전·GUI(`01_`~`11_`, `widgets/`)에 3단 육안 검수 라벨링 UI(`14_`), Tray 단위 분리 비지도 데이터셋(`15_`), 입력 설계 Ablation(`18_`), VAD/Feature-AD/Hybrid 벤치마크(`16_`), `T1/T2` 운용 규칙 최적화(`17_`) 및 최종 PPTX 자동 생성(`19_`~`20_`)을 통합한 최종 프로젝트 |

---

## 디렉터리 구조

```text
source/
├── README.md                                  # 전체 프로젝트 목록 및 요약 (본 문서)
├── Graduate_Projects.code-workspace           # VS Code 워크스페이스 설정
├── ApprenticeProject_2th/                     # 모터 로그 I/L/KI 예측
├── ApprenticeProject_7th/                     # ETDataset 오일 온도 시계열 예측
├── ApprenticeProject_10th/                    # SKAB 시계열 이상 탐지
├── ApprenticeProject_final/                   # 3상 BLDC 모터 감속 시작점 예측
├── ManufDataAnalysisOpt_4th_practice/         # 사출/SECOM 데이터 정제 및 군집화
├── ManufDataAnalysisOpt_5th_practice_numerical/ # AI4I 2020 & 용접 예지보전
├── ManufDataAnalysisOpt_6th_practice/         # MVTec AD 비전 이상 탐지
├── ManufDataAnalysisOpt_7th_practice/         # MIMII 음향 이상 탐지
├── ManufDataAnalysisOpt_8th_practice/         # DP 배낭 & LP/Optuna 원료 배합
├── ManufDataAnalysisOpt_11th_practice/        # 생산 계획 6종 최적화 솔버 비교
├── ManufDataAnalysisOpt_12th_termproject/     # 반도체 Tray Ball 검사 GUI/ML/최적화
├── Manuf_AI_Practice_2th/                     # 특징 공학 & 제약 조건 (Notebook)
├── Manuf_AI_Practice_3th/                     # TensorFlow 기초 모델 (Notebook)
├── Manuf_AI_Practice_4th/                     # 활성화/손실함수 & 도전과제 (Notebook)
├── Manuf_AI_Practice_5th/                     # 심층 생성 모델 4종 (Notebook)
├── Manuf_AI_Practice_7th/                     # CNN, 고전 아키텍처 & 전이학습 (Notebook)
├── Manuf_AI_Practice_13th/                    # TSB-AD 시계열 이상감지 (Notebook)
└── Manuf_AI_Practice_final/                   # 반도체 Tray Ball VAD/Hybrid 최종 프로젝트
```
