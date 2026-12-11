import glob
import os

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

from step0_config_00 import (
    ABNORMAL_DIR,
    EDA_ABNORMAL_FILE_INDEX,
    EDA_NORMAL_FILE_INDEX,
    HOP_LENGTH,
    N_FFT,
    N_MELS,
    NORMAL_DIR,
    SAMPLE_RATE,
)


# 고정 스케일 EDA 결과를 저장할 디렉터리입니다.
OUTPUT_DIR = "eda_pair_spectrograms_01_fixed_scale"

# 선택한 파일의 그래프를 화면에 표시할지 여부입니다.
SHOW_SELECTED_PLOT = True

# STFT dB 스케일의 최댓값입니다.
STFT_VMAX_DB = 0.0

# STFT dB 스케일의 최솟값입니다.
STFT_VMIN_DB = -80.0

# Mel dB 스케일의 최댓값입니다.
MEL_VMAX_DB = 0.0

# Mel dB 스케일의 최솟값입니다.
MEL_VMIN_DB = -80.0


def load_sorted_wavs(directory):
    return sorted(glob.glob(os.path.join(directory, "*.wav")))


def validate_index(name, index, files):
    if index < 0 or index >= len(files):
        print(f"Error: {name}={index} is out of range ({len(files)} files).")
        raise SystemExit(1)


def compute_stft_db(y, sr):
    stft = librosa.stft(y, n_fft=N_FFT, hop_length=HOP_LENGTH)
    magnitude = np.abs(stft)
    ref_value = 1.0
    return librosa.amplitude_to_db(magnitude, ref=ref_value)


def compute_mel_db(y, sr):
    mel = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
    )
    ref_value = 1.0
    return librosa.power_to_db(mel, ref=ref_value)


def draw_pair_figure(normal_audio_path, abnormal_audio_path):
    y_normal, sr = librosa.load(normal_audio_path, sr=SAMPLE_RATE)
    y_abnormal, _ = librosa.load(abnormal_audio_path, sr=SAMPLE_RATE)

    stft_db_normal = compute_stft_db(y_normal, sr)
    stft_db_abnormal = compute_stft_db(y_abnormal, sr)
    mel_db_normal = compute_mel_db(y_normal, sr)
    mel_db_abnormal = compute_mel_db(y_abnormal, sr)

    fig, ax = plt.subplots(nrows=2, ncols=2, figsize=(16, 10))
    fig.subplots_adjust(right=0.88, wspace=0.25, hspace=0.28)

    img1 = librosa.display.specshow(
        stft_db_normal,
        sr=sr,
        hop_length=HOP_LENGTH,
        x_axis="time",
        y_axis="hz",
        ax=ax[0, 0],
        cmap="magma",
        vmin=STFT_VMIN_DB,
        vmax=STFT_VMAX_DB,
    )
    ax[0, 0].set_title(f"STFT - Normal ({os.path.basename(normal_audio_path)})")

    img2 = librosa.display.specshow(
        stft_db_abnormal,
        sr=sr,
        hop_length=HOP_LENGTH,
        x_axis="time",
        y_axis="hz",
        ax=ax[0, 1],
        cmap="magma",
        vmin=STFT_VMIN_DB,
        vmax=STFT_VMAX_DB,
    )
    ax[0, 1].set_title(f"STFT - Abnormal ({os.path.basename(abnormal_audio_path)})")

    img3 = librosa.display.specshow(
        mel_db_normal,
        sr=sr,
        hop_length=HOP_LENGTH,
        x_axis="time",
        y_axis="mel",
        ax=ax[1, 0],
        cmap="viridis",
        vmin=MEL_VMIN_DB,
        vmax=MEL_VMAX_DB,
    )
    ax[1, 0].set_title(f"Mel - Normal ({os.path.basename(normal_audio_path)})")

    img4 = librosa.display.specshow(
        mel_db_abnormal,
        sr=sr,
        hop_length=HOP_LENGTH,
        x_axis="time",
        y_axis="mel",
        ax=ax[1, 1],
        cmap="viridis",
        vmin=MEL_VMIN_DB,
        vmax=MEL_VMAX_DB,
    )
    ax[1, 1].set_title(f"Mel - Abnormal ({os.path.basename(abnormal_audio_path)})")

    cax_top = fig.add_axes([0.90, 0.56, 0.015, 0.30])
    cax_bottom = fig.add_axes([0.90, 0.14, 0.015, 0.30])
    fig.colorbar(img1, cax=cax_top, format="%+2.0f dB")
    fig.colorbar(img3, cax=cax_bottom, format="%+2.0f dB")

    return fig, mel_db_normal.shape


def save_all_pair_spectrograms(normal_files, abnormal_files):
    pair_count = min(len(normal_files), len(abnormal_files))
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"Saving fixed-scale paired spectrogram plots to: {OUTPUT_DIR}")
    print(f"Number of pairs: {pair_count}")

    for pair_index, (normal_path, abnormal_path) in enumerate(zip(normal_files[:pair_count], abnormal_files[:pair_count]), start=1):
        fig, _ = draw_pair_figure(normal_path, abnormal_path)
        normal_name = os.path.splitext(os.path.basename(normal_path))[0]
        abnormal_name = os.path.splitext(os.path.basename(abnormal_path))[0]
        output_path = os.path.join(OUTPUT_DIR, f"F{pair_index:05d}_{normal_name}_vs_{abnormal_name}.png")
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)


def main():
    normal_files = load_sorted_wavs(NORMAL_DIR)
    abnormal_files = load_sorted_wavs(ABNORMAL_DIR)

    if not normal_files or not abnormal_files:
        print("Error: .wav files were not found in the configured directories.")
        print(f" - Normal path: {os.path.abspath(NORMAL_DIR)}")
        print(f" - Abnormal path: {os.path.abspath(ABNORMAL_DIR)}")
        raise SystemExit(1)

    validate_index("EDA_NORMAL_FILE_INDEX", EDA_NORMAL_FILE_INDEX, normal_files)
    validate_index("EDA_ABNORMAL_FILE_INDEX", EDA_ABNORMAL_FILE_INDEX, abnormal_files)

    normal_audio_path = normal_files[EDA_NORMAL_FILE_INDEX]
    abnormal_audio_path = abnormal_files[EDA_ABNORMAL_FILE_INDEX]

    print(f"Selected normal audio: {normal_audio_path}")
    print(f"Selected abnormal audio: {abnormal_audio_path}")

    save_all_pair_spectrograms(normal_files, abnormal_files)

    if SHOW_SELECTED_PLOT:
        fig, mel_shape = draw_pair_figure(normal_audio_path, abnormal_audio_path)
        plt.show()
        plt.close(fig)
        print(f"Selected mel-spectrogram shape: {mel_shape}")


if __name__ == "__main__":
    main()
