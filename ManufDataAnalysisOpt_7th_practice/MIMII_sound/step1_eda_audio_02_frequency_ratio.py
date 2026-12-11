import glob
import os

import librosa
import matplotlib.pyplot as plt
import numpy as np

from step0_config_00 import ABNORMAL_DIR, HOP_LENGTH, N_FFT, N_MELS, NORMAL_DIR, SAMPLE_RATE


# 분석 결과 그래프를 저장할 디렉터리입니다.
OUTPUT_DIR = "eda_frequency_ratio_02"

# 그래프를 화면에 표시할지 여부입니다.
SHOW_PLOT = True

# 파일별 합산 전에 사용할 STFT 크기 종류입니다. "power" 또는 "magnitude"를 사용할 수 있습니다.
STFT_VALUE_MODE = "power"

# 구간별 비교에 사용할 파일 인덱스 범위입니다.
FILE_INDEX_RANGES = [(0, 29), (30, 59), (60, 89), (90, 119)]


def load_sorted_wavs(directory):
    return sorted(glob.glob(os.path.join(directory, "*.wav")))


def aggregate_stft_by_frequency(file_paths):
    total_spectrum = None
    freqs = None

    for file_path in file_paths:
        y, sr = librosa.load(file_path, sr=SAMPLE_RATE)
        stft = librosa.stft(y, n_fft=N_FFT, hop_length=HOP_LENGTH)

        if STFT_VALUE_MODE == "power":
            values = np.abs(stft) ** 2
        else:
            values = np.abs(stft)

        spectrum_sum = values.sum(axis=1)

        if total_spectrum is None:
            total_spectrum = spectrum_sum
            freqs = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)
        else:
            total_spectrum += spectrum_sum

    return freqs, total_spectrum


def aggregate_mel_by_frequency(file_paths):
    total_mel = None
    mel_freqs = librosa.mel_frequencies(n_mels=N_MELS, fmin=0.0, fmax=SAMPLE_RATE / 2.0)

    for file_path in file_paths:
        y, sr = librosa.load(file_path, sr=SAMPLE_RATE)
        mel = librosa.feature.melspectrogram(
            y=y,
            sr=sr,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
            n_mels=N_MELS,
            power=2.0,
        )
        mel_sum = mel.sum(axis=1)

        if total_mel is None:
            total_mel = mel_sum
        else:
            total_mel += mel_sum

    return mel_freqs, total_mel


def to_ratio(values):
    total = np.sum(values)
    if total <= 0:
        return np.zeros_like(values)
    return values / total


def save_ratio_plot(freqs, normal_ratio, abnormal_ratio, title, xlabel, output_path):
    plt.figure(figsize=(12, 5))
    plt.plot(freqs, normal_ratio, color="steelblue", linewidth=1.2, label="Normal ratio")
    plt.plot(freqs, abnormal_ratio, color="crimson", linewidth=1.2, label="Abnormal ratio")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Ratio")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")

    if SHOW_PLOT:
        plt.show()
    else:
        plt.close()


def save_difference_plot(freqs, ratio_diff, title, xlabel, output_path):
    plt.figure(figsize=(12, 5))
    plt.plot(freqs, ratio_diff, color="darkgreen", linewidth=1.2)
    plt.axhline(0.0, color="gray", linestyle="--", linewidth=0.8)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Abnormal ratio - Normal ratio")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")

    if SHOW_PLOT:
        plt.show()
    else:
        plt.close()


def save_csv(freqs, normal_ratio, abnormal_ratio, output_path):
    data = np.column_stack([freqs, normal_ratio, abnormal_ratio, abnormal_ratio - normal_ratio])
    header = "frequency,normal_ratio,abnormal_ratio,diff_abnormal_minus_normal"
    np.savetxt(output_path, data, delimiter=",", header=header, comments="")


def get_range_slice(files, start_idx, end_idx):
    if start_idx >= len(files):
        return []
    return files[start_idx:min(end_idx + 1, len(files))]


def save_multi_range_ratio_plot(all_range_results, title, xlabel, output_path):
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    axes = axes.flatten()

    for ax, result in zip(axes, all_range_results):
        ax.plot(result["freqs"], result["normal_ratio"], color="steelblue", linewidth=1.0, label="Normal ratio")
        ax.plot(result["freqs"], result["abnormal_ratio"], color="crimson", linewidth=1.0, label="Abnormal ratio")
        ax.set_title(f'{result["label"]}')
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Ratio")
        ax.grid(True, alpha=0.3)
        ax.legend()

    for ax in axes[len(all_range_results):]:
        ax.axis("off")

    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")

    if SHOW_PLOT:
        plt.show()
    else:
        plt.close(fig)


def build_range_results(normal_files, abnormal_files, aggregate_fn):
    results = []
    for start_idx, end_idx in FILE_INDEX_RANGES:
        normal_subset = get_range_slice(normal_files, start_idx, end_idx)
        abnormal_subset = get_range_slice(abnormal_files, start_idx, end_idx)
        pair_count = min(len(normal_subset), len(abnormal_subset))
        if pair_count == 0:
            continue

        normal_subset = normal_subset[:pair_count]
        abnormal_subset = abnormal_subset[:pair_count]

        freqs_normal, sum_normal = aggregate_fn(normal_subset)
        freqs_abnormal, sum_abnormal = aggregate_fn(abnormal_subset)

        results.append(
            {
                "label": f"{start_idx}~{end_idx}",
                "freqs": freqs_normal,
                "normal_ratio": to_ratio(sum_normal),
                "abnormal_ratio": to_ratio(sum_abnormal),
            }
        )
    return results


def main():
    normal_files = load_sorted_wavs(NORMAL_DIR)
    abnormal_files = load_sorted_wavs(ABNORMAL_DIR)

    if not normal_files or not abnormal_files:
        print("Error: normal or abnormal wav files were not found.")
        raise SystemExit(1)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"Normal files: {len(normal_files)}")
    print(f"Abnormal files: {len(abnormal_files)}")

    stft_freqs_normal, stft_sum_normal = aggregate_stft_by_frequency(normal_files)
    stft_freqs_abnormal, stft_sum_abnormal = aggregate_stft_by_frequency(abnormal_files)

    mel_freqs_normal, mel_sum_normal = aggregate_mel_by_frequency(normal_files)
    mel_freqs_abnormal, mel_sum_abnormal = aggregate_mel_by_frequency(abnormal_files)

    stft_ratio_normal = to_ratio(stft_sum_normal)
    stft_ratio_abnormal = to_ratio(stft_sum_abnormal)
    mel_ratio_normal = to_ratio(mel_sum_normal)
    mel_ratio_abnormal = to_ratio(mel_sum_abnormal)

    save_ratio_plot(
        stft_freqs_normal,
        stft_ratio_normal,
        stft_ratio_abnormal,
        title="STFT Frequency Ratio Comparison (All Files Aggregated)",
        xlabel="Frequency (Hz)",
        output_path=os.path.join(OUTPUT_DIR, "stft_frequency_ratio_comparison.png"),
    )
    save_difference_plot(
        stft_freqs_normal,
        stft_ratio_abnormal - stft_ratio_normal,
        title="STFT Frequency Ratio Difference (All Files Aggregated)",
        xlabel="Frequency (Hz)",
        output_path=os.path.join(OUTPUT_DIR, "stft_frequency_ratio_difference.png"),
    )
    save_csv(
        stft_freqs_normal,
        stft_ratio_normal,
        stft_ratio_abnormal,
        os.path.join(OUTPUT_DIR, "stft_frequency_ratio.csv"),
    )

    save_ratio_plot(
        mel_freqs_normal,
        mel_ratio_normal,
        mel_ratio_abnormal,
        title="Mel Frequency Ratio Comparison (All Files Aggregated)",
        xlabel="Mel center frequency (Hz)",
        output_path=os.path.join(OUTPUT_DIR, "mel_frequency_ratio_comparison.png"),
    )
    save_difference_plot(
        mel_freqs_normal,
        mel_ratio_abnormal - mel_ratio_normal,
        title="Mel Frequency Ratio Difference (All Files Aggregated)",
        xlabel="Mel center frequency (Hz)",
        output_path=os.path.join(OUTPUT_DIR, "mel_frequency_ratio_difference.png"),
    )
    save_csv(
        mel_freqs_normal,
        mel_ratio_normal,
        mel_ratio_abnormal,
        os.path.join(OUTPUT_DIR, "mel_frequency_ratio.csv"),
    )

    stft_range_results = build_range_results(normal_files, abnormal_files, aggregate_stft_by_frequency)
    mel_range_results = build_range_results(normal_files, abnormal_files, aggregate_mel_by_frequency)

    if stft_range_results:
        save_multi_range_ratio_plot(
            stft_range_results,
            title="STFT Frequency Ratio Comparison by File Index Range",
            xlabel="Frequency (Hz)",
            output_path=os.path.join(OUTPUT_DIR, "stft_frequency_ratio_comparison_by_ranges.png"),
        )

    if mel_range_results:
        save_multi_range_ratio_plot(
            mel_range_results,
            title="Mel Frequency Ratio Comparison by File Index Range",
            xlabel="Mel center frequency (Hz)",
            output_path=os.path.join(OUTPUT_DIR, "mel_frequency_ratio_comparison_by_ranges.png"),
        )

    print(f"Saved outputs to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
