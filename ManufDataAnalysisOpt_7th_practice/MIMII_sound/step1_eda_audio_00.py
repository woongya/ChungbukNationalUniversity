# %% [1] Library imports and visualization setup
import glob
import os

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import sounddevice as sd

from step0_config_00 import (
    ABNORMAL_DIR,
    EDA_ABNORMAL_FILE_INDEX,
    EDA_FIGSIZE,
    EDA_MEL_OUTPUT_DIR,
    EDA_NORMAL_FILE_INDEX,
    EDA_PLAY_AUDIO,
    EDA_SHOW_WAVEFORM,
    EDA_SPEC_FIGSIZE,
    EDA_STFT_OUTPUT_DIR,
    HOP_LENGTH,
    N_FFT,
    N_MELS,
    NORMAL_DIR,
    SAMPLE_RATE,
)

plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams["figure.figsize"] = EDA_FIGSIZE
print("Libraries loaded.")


def load_sorted_wavs(directory):
    return sorted(glob.glob(os.path.join(directory, "*.wav")))


def validate_index(name, index, files):
    if index < 0 or index >= len(files):
        print(f"Error: {name}={index} is out of range ({len(files)} files).")
        raise SystemExit(1)


def compute_stft_db(y, sr):
    stft = librosa.stft(y, n_fft=N_FFT, hop_length=HOP_LENGTH)
    return librosa.amplitude_to_db(np.abs(stft), ref=np.max)


def compute_mel_db(y, sr):
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS)
    return librosa.power_to_db(mel, ref=np.max)


def save_pair_spectrograms(normal_audio_path, abnormal_audio_path, output_dir, output_index):
    y_normal, sr = librosa.load(normal_audio_path, sr=SAMPLE_RATE)
    y_abnormal, _ = librosa.load(abnormal_audio_path, sr=SAMPLE_RATE)

    stft_db_normal = compute_stft_db(y_normal, sr)
    stft_db_abnormal = compute_stft_db(y_abnormal, sr)
    mel_db_normal = compute_mel_db(y_normal, sr)
    mel_db_abnormal = compute_mel_db(y_abnormal, sr)

    os.makedirs(output_dir, exist_ok=True)
    normal_name = os.path.splitext(os.path.basename(normal_audio_path))[0]
    abnormal_name = os.path.splitext(os.path.basename(abnormal_audio_path))[0]
    output_path = os.path.join(output_dir, f"F{output_index:05d}_{normal_name}_vs_{abnormal_name}.png")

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
    )
    ax[0, 0].set_title(f"STFT - Normal ({normal_name})")

    img2 = librosa.display.specshow(
        stft_db_abnormal,
        sr=sr,
        hop_length=HOP_LENGTH,
        x_axis="time",
        y_axis="hz",
        ax=ax[0, 1],
        cmap="magma",
    )
    ax[0, 1].set_title(f"STFT - Abnormal ({abnormal_name})")

    img3 = librosa.display.specshow(
        mel_db_normal,
        sr=sr,
        hop_length=HOP_LENGTH,
        x_axis="time",
        y_axis="mel",
        ax=ax[1, 0],
        cmap="viridis",
    )
    ax[1, 0].set_title(f"Mel - Normal ({normal_name})")

    img4 = librosa.display.specshow(
        mel_db_abnormal,
        sr=sr,
        hop_length=HOP_LENGTH,
        x_axis="time",
        y_axis="mel",
        ax=ax[1, 1],
        cmap="viridis",
    )
    ax[1, 1].set_title(f"Mel - Abnormal ({abnormal_name})")

    cax_top = fig.add_axes([0.90, 0.56, 0.015, 0.30])
    cax_bottom = fig.add_axes([0.90, 0.14, 0.015, 0.30])
    fig.colorbar(img1, cax=cax_top, format="%+2.0f dB")
    fig.colorbar(img3, cax=cax_bottom, format="%+2.0f dB")
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_all_pair_spectrograms(normal_files, abnormal_files, output_dir):
    pair_count = min(len(normal_files), len(abnormal_files))
    print(f"Saving paired spectrogram plots to: {output_dir}")
    print(f"Number of pairs: {pair_count}")

    for pair_index, (normal_path, abnormal_path) in enumerate(zip(normal_files[:pair_count], abnormal_files[:pair_count]), start=1):
        save_pair_spectrograms(normal_path, abnormal_path, output_dir, pair_index)


def show_selected_waveform(normal_audio_path, abnormal_audio_path):
    y_normal, sr = librosa.load(normal_audio_path, sr=SAMPLE_RATE)
    y_abnormal, _ = librosa.load(abnormal_audio_path, sr=SAMPLE_RATE)

    fig, ax = plt.subplots(nrows=2, sharex=True, sharey=True, figsize=EDA_FIGSIZE)
    librosa.display.waveshow(y_normal, sr=sr, ax=ax[0], color="steelblue")
    ax[0].set_title(f"Normal Valve Sound - Waveform ({os.path.basename(normal_audio_path)})")

    librosa.display.waveshow(y_abnormal, sr=sr, ax=ax[1], color="crimson")
    ax[1].set_title(f"Abnormal Valve Sound - Waveform ({os.path.basename(abnormal_audio_path)})")

    plt.tight_layout()
    plt.show()


def play_selected_audio(normal_audio_path, abnormal_audio_path):
    y_normal, sr = librosa.load(normal_audio_path, sr=SAMPLE_RATE)
    y_abnormal, _ = librosa.load(abnormal_audio_path, sr=SAMPLE_RATE)

    print(f"Playing normal audio: {os.path.basename(normal_audio_path)}")
    sd.play(y_normal, sr)
    sd.wait()

    print(f"Playing abnormal audio: {os.path.basename(abnormal_audio_path)}")
    sd.play(y_abnormal, sr)
    sd.wait()


def show_selected_spectrograms(normal_audio_path, abnormal_audio_path):
    y_normal, sr = librosa.load(normal_audio_path, sr=SAMPLE_RATE)
    y_abnormal, _ = librosa.load(abnormal_audio_path, sr=SAMPLE_RATE)

    stft_db_normal = compute_stft_db(y_normal, sr)
    stft_db_abnormal = compute_stft_db(y_abnormal, sr)
    mel_db_normal = compute_mel_db(y_normal, sr)
    mel_db_abnormal = compute_mel_db(y_abnormal, sr)

    fig, ax = plt.subplots(nrows=2, ncols=2, figsize=(16, 10))
    fig.subplots_adjust(right=0.88, wspace=0.25, hspace=0.28)

    img1 = librosa.display.specshow(stft_db_normal, sr=sr, hop_length=HOP_LENGTH, x_axis="time", y_axis="hz", ax=ax[0, 0], cmap="magma")
    ax[0, 0].set_title(f"STFT - Normal ({os.path.basename(normal_audio_path)})")

    img2 = librosa.display.specshow(stft_db_abnormal, sr=sr, hop_length=HOP_LENGTH, x_axis="time", y_axis="hz", ax=ax[0, 1], cmap="magma")
    ax[0, 1].set_title(f"STFT - Abnormal ({os.path.basename(abnormal_audio_path)})")

    img3 = librosa.display.specshow(mel_db_normal, sr=sr, hop_length=HOP_LENGTH, x_axis="time", y_axis="mel", ax=ax[1, 0], cmap="viridis")
    ax[1, 0].set_title(f"Mel - Normal ({os.path.basename(normal_audio_path)})")

    img4 = librosa.display.specshow(mel_db_abnormal, sr=sr, hop_length=HOP_LENGTH, x_axis="time", y_axis="mel", ax=ax[1, 1], cmap="viridis")
    ax[1, 1].set_title(f"Mel - Abnormal ({os.path.basename(abnormal_audio_path)})")

    cax_top = fig.add_axes([0.90, 0.56, 0.015, 0.30])
    cax_bottom = fig.add_axes([0.90, 0.14, 0.015, 0.30])
    fig.colorbar(img1, cax=cax_top, format="%+2.0f dB")
    fig.colorbar(img3, cax=cax_bottom, format="%+2.0f dB")
    plt.show()

    print(f"Selected mel-spectrogram shape: {mel_db_normal.shape}")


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

combined_output_dir = "eda_pair_spectrograms_00"
save_all_pair_spectrograms(normal_files, abnormal_files, combined_output_dir)

if EDA_SHOW_WAVEFORM:
    show_selected_waveform(normal_audio_path, abnormal_audio_path)

if EDA_PLAY_AUDIO:
    play_selected_audio(normal_audio_path, abnormal_audio_path)

show_selected_spectrograms(normal_audio_path, abnormal_audio_path)
