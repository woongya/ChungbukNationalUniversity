# 제조AI실제 13주차 실습 — TSB-AD 기반 시계열 이상감지 (기초 · 사용자 데이터 · SKAB 시스템 설계)

## 1. 프로젝트 개요 및 학습 목표

본 프로젝트는 **제조AI실제 13주차** 실습 자료로, 시계열 이상감지 벤치마크 라이브러리인 **TSB-AD (Time-Series Benchmark for Anomaly Detection)**를 활용하여 **단변량 기초 실습(NAB)**부터 **다변량 사용자 정의 CSV 적용**, 그리고 **실제 산업 설비 벤치마크(SKAB) 기반 이상감지 시스템 설계·운영 규칙 검증**까지 단계적으로 수행하는 Jupyter Notebook 3종으로 구성되어 있습니다.

### 주요 학습 목표
- **TSB-AD 공식 워크플로우 습득**: 공식 저장소(`thedatumorg/TSB-AD`) 소스 로드 및 `모델 생성 → fit() → decision_function()` 표준 인터페이스 활용
- **3대 시계열 이상감지 패러다임 비교**:
  - 예측 기반(Forecasting): `LSTMAD`
  - 복원 기반(Reconstruction): `USAD`
  - 대조 학습 기반(Contrastive / Patch): `PaAno_PAI` (`PaAno`)
- **누수 없는 시간순 분할 및 임계값 보정**: 정상 학습(`train`), 내부 검증(`valid`), 정상 임계값 보정(`calib`), 시험(`test`) 구간 분리 및 정상 보정 점수 분위수 기반 임계값 산정
- **운영 관점의 시스템 설계 및 검증**: 센서 조합, 윈도 길이(`W16`/`W64`), 점수 평활화(`EMA`), 경보 트리거(연속 조건, 히스테리시스)가 `F1-Score`, `FPR`, `AUROC`, `NAB Score`에 미치는 영향 분석 및 사후 히스토그램 진단

---

## 2. 디렉터리 및 파일 구조

```text
Manuf_AI_Practice_13th/
├── 01_tsb_ad_basic.ipynb         # 실습 1: TSB-AD 기초 가이드 (NAB 단변량 데이터 + LSTMAD)
├── 02_tsb_ad_custom_data.ipynb   # 실습 2: 사용자 정의 다변량 CSV 적용 (LSTMAD / USAD / PaAno 비교)
├── 03_tsb_ad_advanced.ipynb      # 실습 3: 심화 — SKAB 수순환 설비 이상감지 시스템 설계 및 검증
├── 제조AI실제_13주차실습.zip       # 3개 실습 노트북 원본 아카이브
└── README.md                     # 프로젝트 안내 문서
```

> **참고**: 노트북 실행 시 작업 디렉터리(또는 `lab13/` 하위)에 `.cache/`(TSB-AD/NAB 공식 소스 캐시), `data/`(합성 CSV 및 SKAB 데이터), `results/`(점수·경보·평가표·그림 결과) 폴더가 자동으로 생성됩니다.

---

## 3. 노트북별 상세 구성

### 3.1 `01_tsb_ad_basic.ipynb` — TSB-AD 기초 사용 가이드 (LSTMAD)
- **데이터셋**: `NAB` (Numenta Anomaly Benchmark) — TSB-AD 동봉 AWS 서버 모니터링 단변량 시계열 (`001_NAB_id_1_Facility_tr_1007_1st_2014.csv`, 총 4,031개 관측, `Data`·`Label` 열)
- **모델 및 원리**: `LSTMAD` — 과거 32개 시점(`window_size=32`)으로 다음 1개 시점을 예측하고, 예측 오차(MSE)를 이상 점수로 산출.
- **주요 단계 및 실험**:
  1. **TSB-AD 공식 소스 자동 다운로드** (`TSB_SHA = 303dffbfc11612995b17b06633f8c9d0ea0e38e5`) 및 `.cache/` 캐싱.
  2. **데이터 탐색 및 구간 분리**: 초기 정상 1,007개 중 앞 **805개(학습·내부 검증)**, 뒤 **202개(임계값 보정)**, 나머지 구간(시험)으로 분리하고 `ForecastDataset` 입출력 형상 확인.
  3. **학습 및 임계값 설정**: `LSTMAD` 학습 후 정상 보정 점수의 **99% 분위수**를 임계값으로 설정.
  4. **정량 평가 및 공식 NAB Score**: 시험 구간의 `Accuracy`, `F1-Score`, `AUROC`, 혼동행렬 계산 및 공식 `nab.sweeper.Sweeper` 기반 **NAB Score**를 항상 정상 예측 기준선과 비교.
  5. **시각화 및 산출물 저장**: 시험 파형·예측 오차·임계값 비교 그래프 및 평가표 저장.

### 3.2 `02_tsb_ad_custom_data.ipynb` — 사용자 정의 다변량 데이터 실습 (3종 모델 비교)
- **데이터셋**: 사용자 정의 다변량 시계열 CSV (최초 실행 시 `Pressure`, `Temperature`, `Vibration` 3개 센서 + `timestamp` + `Label`로 구성된 합성 예제 `native_custom_demo.csv` 자동 생성: 정상 학습 600개 / 정상 보정 200개 / 시험 600개).
- **비교 모델**:
  - `LSTMAD` (예측 기반)
  - `USAD` (복원 기반)
  - `PaAno_PAI` (`PaAno`, 대조 기반)
- **주요 단계 및 실험**:
  1. **사용자 CSV 경로 및 열 설정**: `CSV_PATH`, `FEATURES`, `TIME_COLUMN`, `LABEL_COLUMN`, `TRAIN_END`, `CALIB_END` 변수만 수정해 자신의 공정 데이터에 바로 적용 가능하도록 구성.
  2. **시간순 전처리 및 모델 학습**: 세 모델의 API 차이 확인 후 동일 데이터·동일 윈도 조건으로 학습 및 보정·시험 이상 점수 계산.
  3. **정상 보정 99% 분위수 vs 히스토그램 기반 임계값 비교**: 정상 보정 99% 분위수 기준 성능과 사후 점수 히스토그램 기반 최적 분리 임계값의 경보 위치·지표 비교.
  4. **결과 저장**: 각 모델의 점수, 경보, 설정 및 임계값 비교 결과 JSON/CSV 저장.

### 3.3 `03_tsb_ad_advanced.ipynb` — 심화: SKAB 이상감지 시스템 설계와 검증
- **데이터셋**: `SKAB` (Skoltech Anomaly Benchmark, `SKAB_SHA = b2c0d46c2971dcbfe71e26087b6d231998bb91c2`) — 수순환 펌프 시험 설비의 8개 센서(`Accelerometer1RMS`, `Accelerometer2RMS`, `Current`, `Pressure`, `Temperature`, `Thermocouple`, `Voltage`, `RateRMS`)와 `anomaly` 정답.
  - **개발용(Dev)**: `valve1/1.csv`, `valve2/1.csv` (입구/출구 밸브 폐쇄 실험)
  - **최종 시험용(Test)**: `valve1/2.csv`, `valve2/2.csv`, `other/3.csv` (미사용 독립 시험 파일)
  - 각 파일 초기 정상 400개 관측을 학습(`0:240`), 검증(`240:320`), 보정(`320:400`)으로 엄격 분리.
- **시스템 설계 및 실험 축**:
  - **입력 설계**: 전체 8개 센서(`all8`) vs 핵심 4개 공정 센서(`process4`: 진동·전류·압력·유량), 윈도 길이(`W16` vs `W64`), 센서 1개씩 추가에 따른 민감도 분석.
  - **방법 설계**: `LSTMAD`, `USAD`, `PaAno_PAI` 3종 모델 및 내부 표준화 비교.
  - **운영 규칙 설계**: 임계값 분위수, 원점수 vs `EMA` 평활화, 경보 트리거(단일, 3연속, 히스테리시스 진입/해제) 비교.
  - **선정 기준 및 동결(Freeze)**: 두 개발 파일 모두 **FPR ≤ 10%** 요구사항을 만족하는 후보 중 평균 `F1-Score` 최고 구성을 선정(최종 선정안: `USAD` + `W64` + `process4` + 95% 분위수 + 원점수 + 히스테리시스)하고 시험 전 구성을 동결.
  - **최종 시험 및 사후 진단**: 3개 시드(`42, 52, 62`)로 독립 시험 파일 평가, 실제 예측·복원 파형 확인, 점수 히스토그램 분석을 통해 모델 구분력 문제와 경보 임계값 문제를 분리 진단.

---

## 4. 실행 환경 및 방법

### 권장 환경 및 필수 라이브러리
- **Python**: **Python 3.12** Jupyter 커널 권장
- **네트워크 연결 필요**: 최초 실행 시 GitHub에서 `TSB-AD`, `NAB` 평가 코드, `SKAB` 데이터셋을 자동으로 다운로드하여 `.cache/` 및 `data/`에 캐싱합니다.
- **필수 패키지 설치** (노트북 안내 기준, CPU 버전 PyTorch):

```bash
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
pip install numpy==1.26.4 pandas==2.2.3 matplotlib==3.9.4 scikit-learn==1.6.1 requests==2.32.3 torchinfo==1.8.0 tqdm==4.67.1
```

> Jupyter 노트북 내부에서 설치할 경우 새 코드 셀에 `%pip install ...` 명령을 실행한 뒤 **커널을 재시작(Restart Kernel)**해야 합니다.

### 실행 방법
1. **로컬 Jupyter Notebook / JupyterLab**
   ```bash
   cd d:\Chungbuk_Univerty_AI\2026\source\Manuf_AI_Practice_13th
   jupyter lab
   ```
   `01_tsb_ad_basic.ipynb` → `02_tsb_ad_custom_data.ipynb` → `03_tsb_ad_advanced.ipynb` 순서로 열어 **Run All**로 실행합니다.
2. **Google Colab**
   - 각 `.ipynb` 파일을 Colab에 업로드하고, 첫 셀에서 위 패키지 설치 명령을 실행한 뒤(Colab에 기본 설치된 PyTorch 환경에서도 실행 가능하나 버전 일치를 원할 경우 지정 버전 설치) 순차 실행합니다.
   - `03_tsb_ad_advanced.ipynb`는 다수의 후보 조합 및 멀티 시드(`42, 52, 62`) 실험을 포함하므로 실행에 시간이 다소 소요될 수 있습니다.
