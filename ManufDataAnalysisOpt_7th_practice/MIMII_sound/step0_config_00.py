import os


# ============================================================
# 공통 설정
# 여러 step에서 함께 사용하는 기본 경로/오디오/모델 설정
# ============================================================

# 선택한 MIMII 기계 종류/id 세트의 기준 디렉터리입니다.
DATA_ROOT = "0_dB_valve/valve/id_02"

# 정상 .wav 파일이 들어 있는 디렉터리입니다.
NORMAL_DIR = os.path.join(DATA_ROOT, "normal")

# 비정상 .wav 파일이 들어 있는 디렉터리입니다.
ABNORMAL_DIR = os.path.join(DATA_ROOT, "abnormal")

# librosa로 오디오를 불러올 때 사용할 목표 샘플링 주파수입니다.
SAMPLE_RATE = 16000

# Mel-Spectrogram에서 사용할 mel 주파수 bin 개수입니다.
N_MELS = 128

# 각 Mel-Spectrogram에서 유지할 최대 시간 프레임 수입니다.
MAX_FRAMES = 128

# 정규화 시 기준으로 사용하는 최소 dB 값입니다.
DB_MIN = -80.0

# mel 값을 0~1 범위 근처로 스케일링할 때 사용하는 dB 범위 크기입니다.
DB_SCALE = 80.0

# STFT 및 Mel-Spectrogram 추출에 사용할 FFT 윈도우 크기입니다.
N_FFT = 2048

# 인접한 분석 프레임 사이의 hop 크기입니다.
HOP_LENGTH = 512

# 학습된 모델 가중치를 저장할 디렉터리입니다.
MODEL_DIR = "audio_models"

# 학습된 오토인코더 가중치 파일의 전체 경로입니다.
MODEL_PATH = os.path.join(MODEL_DIR, "audio_autoencoder_real.pth")


# ============================================================
# Step1 EDA 전용 설정
# step1_eda_audio_00.py
# step1_eda_audio_01_fixed_scale.py
# ============================================================

# EDA 파형 그래프의 기본 크기입니다.
EDA_FIGSIZE = (12, 6)

# EDA 스펙트로그램 그래프의 기본 크기입니다.
EDA_SPEC_FIGSIZE = (14, 5)

# EDA에서 선택할 정상 wav 파일 인덱스입니다.
EDA_NORMAL_FILE_INDEX = 100

# EDA에서 선택할 비정상 wav 파일 인덱스입니다.
EDA_ABNORMAL_FILE_INDEX = 100

# EDA에서 선택한 파일의 파형 그래프를 화면에 표시할지 여부입니다.
EDA_SHOW_WAVEFORM = True

# EDA에서 선택한 파일의 소리를 재생할지 여부입니다.
EDA_PLAY_AUDIO = False

# 모든 파일의 STFT 스펙트로그램 그래프를 저장할 디렉터리입니다.
EDA_STFT_OUTPUT_DIR = "eda_stft_all_00"

# 모든 파일의 Mel-Spectrogram 그래프를 저장할 디렉터리입니다.
EDA_MEL_OUTPUT_DIR = "eda_mel_all_00"


# ============================================================
# Step2 학습 전용 설정
# step2_train_audio_ae_00.py
# ============================================================

# 오토인코더 학습 시 사용할 배치 크기입니다.
TRAIN_BATCH_SIZE = 32

# 모델 학습 epoch 수입니다.
TRAIN_EPOCHS = 50

# Adam 옵티마이저에 사용할 학습률입니다.
TRAIN_LR = 0.001


# ============================================================
# Step3 평가 전용 설정
# step3_eval_audio_ae_00.py
# ============================================================

# 평가 시 사용할 정상 파일의 최대 개수입니다.
EVAL_MAX_NORMAL_FILES = 50

# 평가 시 사용할 비정상 파일의 최대 개수입니다.
EVAL_MAX_ABNORMAL_FILES = 50

# 평가 시 정상 파일을 선택할 시작 인덱스입니다.
EVAL_NORMAL_START_INDEX = 0

# 평가 시 비정상 파일을 선택할 시작 인덱스입니다.
EVAL_ABNORMAL_START_INDEX = 60

# 평가 히스토그램 그래프 크기입니다.
EVAL_HIST_FIGSIZE = (10, 6)

# ROC 그래프 크기입니다.
EVAL_ROC_FIGSIZE = (8, 6)

# 혼동행렬 그래프 크기입니다.
EVAL_CM_FIGSIZE = (6, 5)

# 원본/복원 Mel-Spectrogram 비교 그래프 크기입니다.
EVAL_RECON_FIGSIZE = (12, 4)


# ============================================================
# Step4 추론 전용 설정
# step4_inference_audio_ae_00.py
# step4_inference_audio_ae_01_realtime.py
# ============================================================

# 추론 시 이상 여부를 판정할 anomaly score 임계값입니다.
INFERENCE_THRESHOLD = 0.0016

# 추론 시 슬라이딩 윈도우 길이(초)입니다.
INFERENCE_WINDOW_SECONDS = 2

# 추론 시 슬라이딩 윈도우 이동 간격(초)입니다.
INFERENCE_HOP_SECONDS = 1

# 추론 시 시간축 anomaly score 그래프 크기입니다.
INFERENCE_FIGSIZE = (12, 5)
