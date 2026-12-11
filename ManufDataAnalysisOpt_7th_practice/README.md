# 제조 데이터 분석 및 최적화 7주차 실습 — MIMII 음향 이상 탐지 (ManufDataAnalysisOpt_7th_practice)

본 프로젝트는 **MIMII(Malfunctioning Industrial Machine Investigation and Inspection)** 산업용 밸브(`0_dB_valve/valve/id_02`) 음향 데이터를 활용하여, 시간·주파수·클릭 주기 관점의 탐색적 데이터 분석(EDA)을 수행하고 **Mel-Spectrogram 기반 2D CNN Autoencoder**로 비지도 음향 이상 탐지(학습·평가·단일/실시간 추론)를 구현한 실습 프로젝트입니다.

---

## 디렉터리 및 파일 구조

```text
ManufDataAnalysisOpt_7th_practice/
└── MIMII_sound/
    ├── 0_dB_valve/valve/id_02/
    │   ├── normal/                                # 정상 밸브 .wav 데이터
    │   └── abnormal/                              # 비정상(고장) 밸브 .wav 데이터
    ├── step0_config_00.py                         # 공통 경로, 오디오/스펙트럼, 학습/평가/추론 하이퍼파라미터 설정
    ├── step0_model_00.py                          # AudioAutoencoder (2D CNN Encoder-Decoder) 모델 정의
    ├── step1_eda_audio.py                         # [기본] 단일 정상/비정상 파형·청음·STFT·Mel 스펙트로그램 EDA
    ├── step1_eda_audio_00.py                      # [확장] 전체 파일 쌍 STFT/Mel 비교 이미지 일괄 저장 + 선택 파일 시각화
    ├── step1_eda_audio_01_fixed_scale.py          # [확장] 고정 dB 스케일(-80~0 dB, ref=1.0) 기반 STFT/Mel 쌍 비교
    ├── step1_eda_audio_02_frequency_ratio.py      # [확장] 전체 및 구간별(0~29, 30~59, 60~89, 90~119) STFT/Mel 주파수 에너지 비율 분석
    ├── step1_fft_file_analysis_00.py              # 정상/비정상 파일 쌍별 rFFT 스펙트럼(dB) 중첩 비교 그래프 저장
    ├── step1_click_cycle_analysis_00.py           # 연속 wav 병합 후 클릭(충격음) 주기·지속시간 분석 및 학습 세그먼트(.wav/.npy/.txt) 추출
    ├── step1_click_cycle_analysis_01_realtime.py  # 신규 wav 파일 생성 대기(폴링) 기반 실시간 스트림 버퍼 클릭 분석
    ├── step1_click_cycle_analysis_02_per_file.py  # 파일 쌍별 파형 및 클릭 Envelope 2×2 그래프 일괄 저장
    ├── step2_train_audio_ae.py                    # [기본] 독립 실행형 정상 음원 Autoencoder 학습 스크립트
    ├── step2_train_audio_ae_00.py                 # [모듈화] step0_config_00/step0_model_00 기반 정상 음원 Autoencoder 학습
    ├── step3_eval_audio_ae.py                     # [기본] 독립 실행형 복원 오차 분포·ROC-AUC·최적 F1·혼동행렬·복원 비교 평가
    ├── step3_eval_audio_ae_00.py                  # [모듈화] step0_config_00/step0_model_00 기반 모델 평가 스크립트
    ├── step4_inference_audio_ae.py                # [기본] 단일 비정상 파일 대상 2초 윈도우/1초 hop 슬라이딩 추론
    ├── step4_inference_audio_ae_00.py             # [모듈화] step0_config_00/step0_model_00 기반 슬라이딩 윈도우 추론
    ├── step4_inference_audio_ae_01_realtime.py    # 신규 wav 파일 감시 + 128프레임 롤링 버퍼(hop=32프레임) 실시간 추론
    └── README.md                                  # MIMII_sound 내부 요약 문서
```

---

## 핵심 방법론 및 모델 구조

### 1. 오디오 전처리 및 피처 추출 (`step0_config_00.py`)
- **샘플링 레이트**: `SAMPLE_RATE = 16000` Hz
- **스펙트로그램 파라미터**: `N_FFT = 2048`, `HOP_LENGTH = 512`, `N_MELS = 128`, `MAX_FRAMES = 128`
- **정규화**: Power Mel-Spectrogram을 dB 변환(`ref=np.max`) 후 `(mel_db - (-80.0)) / 80.0`으로 `[0, 1]` 범위 스케일링하고, 시간 축을 `128`프레임으로 자르거나 0-패딩하여 `(1, 128, 128)` 텐서로 입력합니다.

### 2. 음향 탐색 및 신호 분석 (`step1_*.py`)
- **스펙트로그램 & FFT 분석**: 상대/고정 dB 스케일 STFT·Mel 비교, 전체/구간별 주파수 에너지 비율(`normal_ratio` vs `abnormal_ratio`) CSV/그래프 생성, 파일 쌍별 `np.fft.rfft` 스펙트럼 비교.
- **클릭(충격음) 주기 분석**: `librosa.effects.preemphasis`로 고주파 충격음을 강조하고 짧은 프레임(`10ms`, hop `2ms`)의 RMS Envelope를 정규화한 뒤 `scipy.signal.find_peaks`·`peak_widths`로 클릭 발생 시점·지속시간·주기를 계산합니다. 연속 파일 결합 시 경계면 잡음을 줄이기 위해 `10ms` 선형 보간 완화(`smooth_boundaries_for_detection`)를 적용합니다.

### 3. 이상 탐지 모델 (`step0_model_00.py` — `AudioAutoencoder`)
- **인코더**: `Conv2d` 5개 블록(`1→16→32→64→128→256`, `kernel_size=3`, `stride=2`, `padding=1`, `ReLU` + `BatchNorm2d`) 후 `Flatten` → `Linear(256*4*4, 64)`로 64차원 잠재 벡터 압축.
- **디코더**: `Linear(64, 256*4*4)` → `ConvTranspose2d` 5개 블록(`256→128→64→32→16→1`, `stride=2`, `output_padding=1`) → `Sigmoid`로 `(1, 128, 128)` 복원.
- **학습 및 이상 점수**: 정상 밸브 음원만으로 `nn.MSELoss()`와 `Adam(lr=0.001, batch_size=32, epochs=50)`으로 학습하며, 추론 시 원본과 복원 Mel-Spectrogram 간 **MSE 복원 오차**를 이상 점수(Anomaly Score)로 사용합니다.
- **평가 지표**: 정상/비정상 오차 히스토그램(KDE), `ROC-AUC`, `Precision-Recall Curve` 기반 최대 `F1-Score` 및 최적 임계값, 혼동행렬(`ConfusionMatrixDisplay`), 원본 vs. 복원 스펙트로그램 시각 비교.

---

## 주요 라이브러리 및 실행 방법

### 필요 라이브러리
- `torch`, `librosa`, `numpy`, `matplotlib`, `scipy`, `scikit-learn`, `seaborn`, `sounddevice`

```bash
pip install torch librosa numpy matplotlib scipy scikit-learn seaborn sounddevice
```

### 실행 순서 및 명령어
모든 스크립트는 `MIMII_sound/` 디렉터리에서 실행하는 것을 기준으로 작성되어 있습니다. (설정이 통합된 `*_00.py` / `*_01_realtime.py` 시리즈 사용을 권장합니다.)

```bash
cd MIMII_sound

# 1. 음향 데이터 EDA 및 신호 분석 (필요한 분석 선택 실행)
python step1_eda_audio_00.py
python step1_eda_audio_01_fixed_scale.py
python step1_eda_audio_02_frequency_ratio.py
python step1_fft_file_analysis_00.py
python step1_click_cycle_analysis_00.py
python step1_click_cycle_analysis_02_per_file.py

# 2. 정상 밸브 음원으로 Autoencoder 학습
python step2_train_audio_ae_00.py

# 3. 정상/비정상 테스트셋 평가 (ROC-AUC, F1, 혼동행렬, 복원 시각화)
python step3_eval_audio_ae_00.py

# 4. 슬라이딩 윈도우 추론 (단일 파일 또는 실시간 스트림 감시)
python step4_inference_audio_ae_00.py
python step4_inference_audio_ae_01_realtime.py
```

---

## 예상 출력 및 생성 산출물

| 스크립트 | 생성 디렉터리 / 주요 산출물 |
| :--- | :--- |
| `step1_eda_audio_00.py` | `eda_pair_spectrograms_00/` — 정상/비정상 쌍 STFT·Mel 비교 PNG |
| `step1_eda_audio_01_fixed_scale.py` | `eda_pair_spectrograms_01_fixed_scale/` — 고정 dB 스케일 비교 PNG |
| `step1_eda_audio_02_frequency_ratio.py` | `eda_frequency_ratio_02/` — STFT/Mel 주파수 비율·차이·구간별 PNG 및 `.csv` |
| `step1_fft_file_analysis_00.py` | `fft_file_analysis_00/` — 파일 쌍별 FFT 스펙트럼 비교 PNG |
| `step1_click_cycle_analysis_00.py` | `click_training_segments_00/{normal,abnormal}/{wav,mel_npy}/` — 클릭 기반 `.wav`, 128프레임 `.npy`, 메타 `.txt` |
| `step1_click_cycle_analysis_01_realtime.py` | `click_analysis_plots_01_realtime/` — 실시간 버퍼 파형·Envelope PNG |
| `step1_click_cycle_analysis_02_per_file.py` | `click_cycle_analysis_02_per_file/` — 파일 쌍별 파형·Envelope 2×2 PNG |
| `step2_train_audio_ae*.py` | `audio_models/audio_autoencoder_real.pth` — 학습된 Autoencoder 가중치 |
| `step3_eval_audio_ae*.py` | 콘솔 출력(최적 임계값, 최고 F1) 및 그래프 4종(오차 분포, ROC, 혼동행렬, 원본/복원 Mel) |
| `step4_inference_audio_ae*.py` | 시간 구간별 Anomaly Score 및 `[NORMAL]`/`[ABNORMAL]` 판정 로그, 시계열 모니터링 그래프 |
