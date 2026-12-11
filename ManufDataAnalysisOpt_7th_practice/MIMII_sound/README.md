# MIMII Sound Anomaly Detection

MIMII 밸브 소리를 이용해 정상/비정상 음향을 분석하고, Mel-Spectrogram 기반 Autoencoder로 이상 탐지를 수행하는 실습 프로젝트입니다.

## 구성

- [step0_config_00.py](/D:/Chungbuk_Univerty_AI/2026/source/7th_practice/MIMII_sound/step0_config_00.py)
  공통 설정과 step별 설정을 관리합니다.
- [step0_model_00.py](/D:/Chungbuk_Univerty_AI/2026/source/7th_practice/MIMII_sound/step0_model_00.py)
  `AudioAutoencoder` 모델 정의 파일입니다.
- [step1_eda_audio_00.py](/D:/Chungbuk_Univerty_AI/2026/source/7th_practice/MIMII_sound/step1_eda_audio_00.py)
  정상/비정상 파일 쌍의 STFT/Mel 스펙트로그램을 저장하고, 선택한 파일을 화면에 표시합니다.
- [step1_eda_audio_01_fixed_scale.py](/D:/Chungbuk_Univerty_AI/2026/source/7th_practice/MIMII_sound/step1_eda_audio_01_fixed_scale.py)
  고정 dB 스케일로 STFT/Mel 스펙트로그램을 저장하고 비교합니다.
- [step1_eda_audio_02_frequency_ratio.py](/D:/Chungbuk_Univerty_AI/2026/source/7th_practice/MIMII_sound/step1_eda_audio_02_frequency_ratio.py)
  모든 파일의 STFT/Mel 주파수별 합을 구해 비율 그래프를 생성합니다.
- [step1_fft_file_analysis_00.py](/D:/Chungbuk_Univerty_AI/2026/source/7th_practice/MIMII_sound/step1_fft_file_analysis_00.py)
  정상/비정상 파일 쌍의 FFT 스펙트럼을 겹쳐 비교합니다.
- [step1_click_cycle_analysis_00.py](/D:/Chungbuk_Univerty_AI/2026/source/7th_practice/MIMII_sound/step1_click_cycle_analysis_00.py)
  여러 wav 파일을 이어 붙여 클릭 주기와 지속시간을 분석합니다.
- [step1_click_cycle_analysis_01_realtime.py](/D:/Chungbuk_Univerty_AI/2026/source/7th_practice/MIMII_sound/step1_click_cycle_analysis_01_realtime.py)
  실시간처럼 다음 wav 파일 생성을 기다리며 클릭 분석을 수행합니다.
- [step1_click_cycle_analysis_02_per_file.py](/D:/Chungbuk_Univerty_AI/2026/source/7th_practice/MIMII_sound/step1_click_cycle_analysis_02_per_file.py)
  파일별로 정상/비정상 한 쌍의 파형과 클릭 envelope를 4개 그래프로 저장합니다.
- [step2_train_audio_ae_00.py](/D:/Chungbuk_Univerty_AI/2026/source/7th_practice/MIMII_sound/step2_train_audio_ae_00.py)
  정상 음원으로 Autoencoder를 학습합니다.
- [step3_eval_audio_ae_00.py](/D:/Chungbuk_Univerty_AI/2026/source/7th_practice/MIMII_sound/step3_eval_audio_ae_00.py)
  정상/비정상 평가 파일을 이용해 ROC, F1, confusion matrix를 계산합니다.
- [step4_inference_audio_ae_00.py](/D:/Chungbuk_Univerty_AI/2026/source/7th_practice/MIMII_sound/step4_inference_audio_ae_00.py)
  하나의 비정상 파일에 대해 슬라이딩 윈도우 기반 추론을 수행합니다.
- [step4_inference_audio_ae_01_realtime.py](/D:/Chungbuk_Univerty_AI/2026/source/7th_practice/MIMII_sound/step4_inference_audio_ae_01_realtime.py)
  다음 wav 파일이 생길 때까지 기다리며 버퍼 기반 실시간 추론을 수행합니다.

## 데이터 위치

기본 데이터 경로는 아래와 같습니다.

- 정상: `0_dB_valve/valve/id_02/normal`
- 비정상: `0_dB_valve/valve/id_02/abnormal`

필요하면 [step0_config_00.py](/D:/Chungbuk_Univerty_AI/2026/source/7th_practice/MIMII_sound/step0_config_00.py)의 `DATA_ROOT`, `NORMAL_DIR`, `ABNORMAL_DIR`를 수정하면 됩니다.

## 실행 순서

일반적인 흐름은 아래와 같습니다.

1. EDA 실행
```powershell
python step1_eda_audio_00.py
```

2. 모델 학습
```powershell
python step2_train_audio_ae_00.py
```

3. 모델 평가
```powershell
python step3_eval_audio_ae_00.py
```

4. 단일 파일 추론
```powershell
python step4_inference_audio_ae_00.py
```

실시간 스타일 추론은 아래를 사용합니다.

```powershell
python step4_inference_audio_ae_01_realtime.py
```

## 주요 설정

모든 주요 설정은 [step0_config_00.py](/D:/Chungbuk_Univerty_AI/2026/source/7th_practice/MIMII_sound/step0_config_00.py)에서 관리합니다.

자주 바꾸는 항목:

- 오디오/스펙트럼
  - `SAMPLE_RATE`
  - `N_FFT`
  - `HOP_LENGTH`
  - `N_MELS`
  - `MAX_FRAMES`
- 학습
  - `TRAIN_BATCH_SIZE`
  - `TRAIN_EPOCHS`
  - `TRAIN_LR`
- 평가
  - `EVAL_NORMAL_START_INDEX`
  - `EVAL_ABNORMAL_START_INDEX`
  - `EVAL_MAX_NORMAL_FILES`
  - `EVAL_MAX_ABNORMAL_FILES`
- 추론
  - `INFERENCE_THRESHOLD`
  - `INFERENCE_WINDOW_SECONDS`
  - `INFERENCE_HOP_SECONDS`
- EDA
  - `EDA_NORMAL_FILE_INDEX`
  - `EDA_ABNORMAL_FILE_INDEX`
  - `EDA_SHOW_WAVEFORM`
  - `EDA_PLAY_AUDIO`

## 생성 결과 폴더

스크립트 실행 후 아래 폴더들이 생성될 수 있습니다.

- `audio_models`
  학습된 모델 가중치 저장
- `eda_pair_spectrograms_00`
  기본 EDA 스펙트로그램 저장
- `eda_pair_spectrograms_01_fixed_scale`
  고정 스케일 EDA 스펙트로그램 저장
- `eda_frequency_ratio_02`
  주파수 비율 분석 결과 저장
- `fft_file_analysis_00`
  FFT 비교 그래프 저장
- `click_cycle_analysis_02_per_file`
  파일별 클릭 분석 그래프 저장
- `click_analysis_plots_01_realtime`
  실시간 클릭 분석 그래프 저장

## 필요 패키지

환경에 따라 아래 패키지가 필요합니다.

```powershell
python -m pip install torch librosa numpy matplotlib scipy scikit-learn seaborn sounddevice
```

실시간 오디오 재생이나 일부 환경에서는 추가 설정이 필요할 수 있습니다.

## 주의 사항

- 현재 `step2_train_audio_ae_00.py`, `step3_eval_audio_ae_00.py`는 기본적으로 파일 전체가 아니라 앞쪽 `MAX_FRAMES` 기준 Mel 구간을 사용합니다.
- 실시간/연속 파일 처리 실험은 `01_realtime` 버전 스크립트들을 사용합니다.
- 일부 `step1_*` 분석 스크립트는 결과를 많이 저장하므로 실행 전에 출력 폴더를 확인하는 편이 좋습니다.
