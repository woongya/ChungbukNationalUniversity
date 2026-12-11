import glob
import os

import librosa
import matplotlib.pyplot as plt
import numpy as np

from step0_config_00 import ABNORMAL_DIR, NORMAL_DIR, SAMPLE_RATE


# 몇 번째 파일부터 분석할지 정합니다.
START_FILE_INDEX = 0

# 분석할 최대 파일 쌍 개수입니다.
NUM_FILE_PAIRS_TO_ANALYZE = 120

# FFT 비교 그래프를 저장할 디렉터리입니다.
OUTPUT_DIR = "fft_file_analysis_00"

# 그래프를 화면에 표시할지 여부입니다.
SHOW_PLOT = False

# FFT 크기를 dB로 바꿀 때 사용할 작은 값입니다.
EPSILON = 1e-10


def get_target_files(directory, start_index, num_files):
    wav_files = sorted(glob.glob(os.path.join(directory, "*.wav")))
    return wav_files[start_index:start_index + num_files]


def compute_fft_spectrum(y, sr):
    fft_complex = np.fft.rfft(y)
    magnitude = np.abs(fft_complex)
    magnitude_db = 20.0 * np.log10(magnitude + EPSILON)
    freqs = np.fft.rfftfreq(len(y), d=1.0 / sr)
    return freqs, magnitude_db


def save_fft_comparison_plot(normal_file_path, abnormal_file_path, output_index):
    y_normal, _ = librosa.load(normal_file_path, sr=SAMPLE_RATE)
    y_abnormal, _ = librosa.load(abnormal_file_path, sr=SAMPLE_RATE)

    normal_freqs, normal_magnitude_db = compute_fft_spectrum(y_normal, SAMPLE_RATE)
    abnormal_freqs, abnormal_magnitude_db = compute_fft_spectrum(y_abnormal, SAMPLE_RATE)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    normal_base = os.path.splitext(os.path.basename(normal_file_path))[0]
    abnormal_base = os.path.splitext(os.path.basename(abnormal_file_path))[0]
    output_path = os.path.join(OUTPUT_DIR, f"F{output_index:05d}_{normal_base}_vs_{abnormal_base}.png")

    plt.figure(figsize=(12, 5))
    plt.plot(normal_freqs, normal_magnitude_db, color="steelblue", linewidth=0.8, label=f"Normal: {normal_base}")
    plt.plot(abnormal_freqs, abnormal_magnitude_db, color="crimson", linewidth=0.8, alpha=0.8, label=f"Abnormal: {abnormal_base}")
    plt.title(f"FFT Spectrum Comparison - {normal_base} vs {abnormal_base}")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Magnitude (dB)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")

    if SHOW_PLOT:
        plt.show()
    else:
        plt.close()

    print(f"Saved plot: {output_path}")


def main():
    normal_files = get_target_files(NORMAL_DIR, START_FILE_INDEX, NUM_FILE_PAIRS_TO_ANALYZE)
    abnormal_files = get_target_files(ABNORMAL_DIR, START_FILE_INDEX, NUM_FILE_PAIRS_TO_ANALYZE)

    pair_count = min(len(normal_files), len(abnormal_files))
    if pair_count == 0:
        print("No normal/abnormal file pairs found.")
        raise SystemExit(1)

    print(f"Normal directory: {NORMAL_DIR}")
    print(f"Abnormal directory: {ABNORMAL_DIR}")
    print(f"Number of file pairs to analyze: {pair_count}")

    for output_index, (normal_file_path, abnormal_file_path) in enumerate(zip(normal_files[:pair_count], abnormal_files[:pair_count]), start=1):
        print(
            f"Analyzing pair: "
            f"{os.path.basename(normal_file_path)} / {os.path.basename(abnormal_file_path)}"
        )
        save_fft_comparison_plot(normal_file_path, abnormal_file_path, output_index)


if __name__ == "__main__":
    main()
