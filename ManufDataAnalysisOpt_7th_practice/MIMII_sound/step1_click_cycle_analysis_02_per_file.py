import glob
import os

import librosa
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks, peak_widths

from step0_config_00 import ABNORMAL_DIR, NORMAL_DIR, SAMPLE_RATE


# 몇 번째 파일부터 분석할지 정합니다.
START_FILE_INDEX = 0

# 분석할 최대 파일 쌍 개수입니다.
NUM_FILE_PAIRS_TO_ANALYZE = 120

# Envelope를 계산할 때 사용할 프레임 길이(초)입니다.
ENVELOPE_FRAME_SECONDS = 0.010

# Envelope를 계산할 때 사용할 hop 길이(초)입니다.
ENVELOPE_HOP_SECONDS = 0.002

# 클릭 검출 시 최소 피크 간격(초)입니다.
MIN_PEAK_DISTANCE_SECONDS = 0.05

# 클릭 검출 강도 임계값입니다.
PEAK_HEIGHT_THRESHOLD = 0.20

# 클릭 검출 돌출도(prominence) 임계값입니다.
PEAK_PROMINENCE_THRESHOLD = 0.10

# 지속시간 계산 시 사용할 피크 상대 높이입니다.
PEAK_WIDTH_REL_HEIGHT = 0.5

# 그래프를 저장할 디렉터리입니다.
OUTPUT_DIR = "click_cycle_analysis_02_per_file"

# 그래프를 화면에 표시할지 여부입니다.
SHOW_PLOT = False


def get_target_files(directory, start_index, num_files):
    wav_files = sorted(glob.glob(os.path.join(directory, "*.wav")))
    return wav_files[start_index:start_index + num_files]


def compute_click_envelope(y, sr):
    frame_length = max(1, int(sr * ENVELOPE_FRAME_SECONDS))
    hop_length = max(1, int(sr * ENVELOPE_HOP_SECONDS))

    y_preemph = librosa.effects.preemphasis(y)
    envelope = librosa.feature.rms(
        y=np.abs(y_preemph),
        frame_length=frame_length,
        hop_length=hop_length,
        center=True,
    )[0]

    if np.max(envelope) > 0:
        envelope = envelope / np.max(envelope)

    times = librosa.frames_to_time(np.arange(len(envelope)), sr=sr, hop_length=hop_length)
    return envelope, times, hop_length


def detect_clicks(envelope, sr, hop_length):
    min_distance_frames = max(1, int((MIN_PEAK_DISTANCE_SECONDS * sr) / hop_length))

    peak_indices, _ = find_peaks(
        envelope,
        height=PEAK_HEIGHT_THRESHOLD,
        prominence=PEAK_PROMINENCE_THRESHOLD,
        distance=min_distance_frames,
    )

    if len(peak_indices) == 0:
        return np.array([]), np.array([])

    widths, _, _, _ = peak_widths(
        envelope,
        peak_indices,
        rel_height=PEAK_WIDTH_REL_HEIGHT,
    )

    peak_times_sec = peak_indices * hop_length / sr
    durations_sec = widths * hop_length / sr
    return peak_times_sec, durations_sec


def summarize_clicks(label, file_name, peak_times_sec, durations_sec):
    print(f"\n[{label} - {file_name}]")
    print(f"Detected clicks: {len(peak_times_sec)}")

    if len(peak_times_sec) == 0:
        print("No click candidates were detected.")
        return

    periods_sec = np.diff(peak_times_sec)

    print("Click times (sec):")
    print(np.round(peak_times_sec, 4))

    print("Click durations (ms):")
    print(np.round(durations_sec * 1000.0, 2))

    if len(periods_sec) > 0:
        print("Click-to-click periods (ms):")
        print(np.round(periods_sec * 1000.0, 2))
        print(f"Mean period: {np.mean(periods_sec) * 1000.0:.2f} ms")
        print(f"Median period: {np.median(periods_sec) * 1000.0:.2f} ms")
    else:
        print("Only one click detected, so period statistics are not available.")

    print(f"Mean duration: {np.mean(durations_sec) * 1000.0:.2f} ms")
    print(f"Median duration: {np.median(durations_sec) * 1000.0:.2f} ms")


def save_pair_plot(
    normal_file_path,
    abnormal_file_path,
    y_normal,
    y_abnormal,
    normal_envelope_times,
    normal_envelope,
    abnormal_envelope_times,
    abnormal_envelope,
    normal_peak_times,
    abnormal_peak_times,
    output_index,
):
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    normal_name = os.path.splitext(os.path.basename(normal_file_path))[0]
    abnormal_name = os.path.splitext(os.path.basename(abnormal_file_path))[0]
    output_path = os.path.join(OUTPUT_DIR, f"F{output_index:05d}_{normal_name}_vs_{abnormal_name}.png")

    normal_time_axis = np.arange(len(y_normal)) / SAMPLE_RATE
    abnormal_time_axis = np.arange(len(y_abnormal)) / SAMPLE_RATE

    fig, axes = plt.subplots(2, 2, figsize=(16, 9), sharex=False)

    axes[0, 0].plot(normal_time_axis, y_normal, color="steelblue", linewidth=0.8)
    for peak_time in normal_peak_times:
        axes[0, 0].axvline(peak_time, color="crimson", linestyle="--", alpha=0.7)
    axes[0, 0].set_title(f"Normal Waveform - {normal_name}")
    axes[0, 0].set_xlabel("Time (sec)")
    axes[0, 0].set_ylabel("Amplitude")

    axes[0, 1].plot(abnormal_time_axis, y_abnormal, color="darkorange", linewidth=0.8)
    for peak_time in abnormal_peak_times:
        axes[0, 1].axvline(peak_time, color="crimson", linestyle="--", alpha=0.7)
    axes[0, 1].set_title(f"Abnormal Waveform - {abnormal_name}")
    axes[0, 1].set_xlabel("Time (sec)")
    axes[0, 1].set_ylabel("Amplitude")

    axes[1, 0].plot(normal_envelope_times, normal_envelope, color="navy", linewidth=1.2, label="Normal envelope")
    if len(normal_peak_times) > 0:
        peak_values = np.interp(normal_peak_times, normal_envelope_times, normal_envelope)
        axes[1, 0].scatter(normal_peak_times, peak_values, color="red", s=30, label="Detected clicks")
    axes[1, 0].set_title(f"Normal Click Envelope - {normal_name}")
    axes[1, 0].set_xlabel("Time (sec)")
    axes[1, 0].set_ylabel("Normalized energy")
    axes[1, 0].legend()

    axes[1, 1].plot(abnormal_envelope_times, abnormal_envelope, color="green", linewidth=1.2, label="Abnormal envelope")
    if len(abnormal_peak_times) > 0:
        peak_values = np.interp(abnormal_peak_times, abnormal_envelope_times, abnormal_envelope)
        axes[1, 1].scatter(abnormal_peak_times, peak_values, color="red", s=30, label="Detected clicks")
    axes[1, 1].set_title(f"Abnormal Click Envelope - {abnormal_name}")
    axes[1, 1].set_xlabel("Time (sec)")
    axes[1, 1].set_ylabel("Normalized energy")
    axes[1, 1].legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")

    if SHOW_PLOT:
        plt.show()
    else:
        plt.close(fig)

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
        print(f"Analyzing pair: {os.path.basename(normal_file_path)} / {os.path.basename(abnormal_file_path)}")

        y_normal, _ = librosa.load(normal_file_path, sr=SAMPLE_RATE)
        y_abnormal, _ = librosa.load(abnormal_file_path, sr=SAMPLE_RATE)

        normal_envelope, normal_envelope_times, normal_hop_length = compute_click_envelope(y_normal, SAMPLE_RATE)
        abnormal_envelope, abnormal_envelope_times, abnormal_hop_length = compute_click_envelope(y_abnormal, SAMPLE_RATE)

        normal_peak_times, normal_durations = detect_clicks(normal_envelope, SAMPLE_RATE, normal_hop_length)
        abnormal_peak_times, abnormal_durations = detect_clicks(abnormal_envelope, SAMPLE_RATE, abnormal_hop_length)

        summarize_clicks("Normal", os.path.basename(normal_file_path), normal_peak_times, normal_durations)
        summarize_clicks("Abnormal", os.path.basename(abnormal_file_path), abnormal_peak_times, abnormal_durations)

        save_pair_plot(
            normal_file_path=normal_file_path,
            abnormal_file_path=abnormal_file_path,
            y_normal=y_normal,
            y_abnormal=y_abnormal,
            normal_envelope_times=normal_envelope_times,
            normal_envelope=normal_envelope,
            abnormal_envelope_times=abnormal_envelope_times,
            abnormal_envelope=abnormal_envelope,
            normal_peak_times=normal_peak_times,
            abnormal_peak_times=abnormal_peak_times,
            output_index=output_index,
        )


if __name__ == "__main__":
    main()
