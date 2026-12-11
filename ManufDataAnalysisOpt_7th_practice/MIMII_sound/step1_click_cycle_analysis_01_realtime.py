import glob
import os
import time

import librosa
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks, peak_widths

from step0_config_00 import ABNORMAL_DIR, NORMAL_DIR, SAMPLE_RATE


# 실시간 감시 대상으로 볼 디렉터리입니다.
WATCH_DIR = ABNORMAL_DIR

# 몇 번째 파일부터 읽기 시작할지 정합니다.
START_FILE_INDEX = 0

# 다음 파일이 없을 때 기다릴 최대 시간(초)입니다.
NEXT_FILE_TIMEOUT_SECONDS = 10.0

# 다음 파일 생성 여부를 다시 확인할 주기(초)입니다.
POLL_INTERVAL_SECONDS = 0.5

# 파일이 생성 직후 아직 쓰는 중일 수 있으므로 크기 안정화를 확인하는 대기 시간(초)입니다.
FILE_STABLE_WAIT_SECONDS = 0.2

# Envelope를 계산할 때 사용할 프레임 길이(초)입니다.
ENVELOPE_FRAME_SECONDS = 0.010

# Envelope를 계산할 때 사용할 hop 길이(초)입니다.
ENVELOPE_HOP_SECONDS = 0.002

# 클릭 검출 시 최소 피크 간격(초)입니다.
MIN_PEAK_DISTANCE_SECONDS = 0.05

# 클릭 검출 강도 임계값입니다.
PEAK_HEIGHT_THRESHOLD = 0.20

# 클릭 검출 prominence 임계값입니다.
PEAK_PROMINENCE_THRESHOLD = 0.10

# 지속시간 계산 시 사용할 피크 상대 높이입니다.
PEAK_WIDTH_REL_HEIGHT = 0.5

# 파일 경계에서 생기는 인위적 클릭을 줄이기 위해 검출용 신호에만 적용할 완화 구간(초)입니다.
BOUNDARY_SMOOTHING_SECONDS = 0.01

# 중복 분석을 줄이기 위해 클릭 검출을 다시 시도할 최소 추가 오디오 길이(초)입니다.
MIN_ANALYSIS_ADVANCE_SECONDS = 1.0

# 그래프를 저장할 디렉터리입니다.
PLOT_OUTPUT_DIR = "click_analysis_plots_01_realtime"

# 그래프를 화면에 표시할지 여부입니다.
SHOW_PLOT = True


def get_sorted_wav_files(directory):
    return sorted(glob.glob(os.path.join(directory, "*.wav")))


def wait_for_file(directory, file_index, timeout_seconds):
    start_time = time.time()

    while True:
        wav_files = get_sorted_wav_files(directory)
        if file_index < len(wav_files):
            file_path = wav_files[file_index]
            size_1 = os.path.getsize(file_path)
            time.sleep(FILE_STABLE_WAIT_SECONDS)
            size_2 = os.path.getsize(file_path)

            if size_1 == size_2:
                return file_path

        if time.time() - start_time >= timeout_seconds:
            return None

        time.sleep(POLL_INTERVAL_SECONDS)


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
        return np.array([]), np.array([]), np.array([])

    widths, _, left_ips, _ = peak_widths(
        envelope,
        peak_indices,
        rel_height=PEAK_WIDTH_REL_HEIGHT,
    )

    peak_times_sec = peak_indices * hop_length / sr
    durations_sec = widths * hop_length / sr
    start_times_sec = left_ips * hop_length / sr
    return peak_times_sec, durations_sec, start_times_sec


def smooth_boundaries_for_detection(y, boundary_sample_indices, sr):
    y_smoothed = y.copy()
    half_window = max(1, int((BOUNDARY_SMOOTHING_SECONDS * sr) / 2))

    for boundary_idx in boundary_sample_indices:
        left = max(0, boundary_idx - half_window)
        right = min(len(y_smoothed), boundary_idx + half_window)
        if right - left < 2:
            continue
        y_smoothed[left:right] = np.linspace(y_smoothed[left], y_smoothed[right - 1], right - left)

    return y_smoothed


def plot_summary(buffer_times, envelope_times, envelope, peak_times_sec, boundary_times_sec, source_file_names, plot_index):
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=False)

    axes[0].plot(buffer_times[0], buffer_times[1], color="steelblue", linewidth=0.8)
    for boundary_time in boundary_times_sec:
        axes[0].axvline(boundary_time, color="gray", linestyle=":", alpha=0.9)
    for peak_time in peak_times_sec:
        axes[0].axvline(peak_time, color="crimson", linestyle="--", alpha=0.7)
    axes[0].set_title("Realtime Click Analysis - Waveform")
    axes[0].set_xlabel("Time (sec)")
    axes[0].set_ylabel("Amplitude")

    axes[1].plot(envelope_times[0], envelope, color="darkorange", linewidth=1.2, label="Click envelope")
    for boundary_time in boundary_times_sec:
        axes[1].axvline(boundary_time, color="gray", linestyle=":", alpha=0.9)
    if len(peak_times_sec) > 0:
        peak_values = np.interp(peak_times_sec, envelope_times[0], envelope)
        axes[1].scatter(peak_times_sec, peak_values, color="red", s=30, label="Detected clicks")
    axes[1].set_title("Realtime Click Analysis - Envelope")
    axes[1].set_xlabel("Time (sec)")
    axes[1].set_ylabel("Normalized energy")
    axes[1].legend()

    if source_file_names:
        segment_edges = [buffer_times[0][0]] + boundary_times_sec + [buffer_times[0][-1]]
        for idx, file_name in enumerate(source_file_names):
            if idx + 1 >= len(segment_edges):
                break
            x_mid = 0.5 * (segment_edges[idx] + segment_edges[idx + 1])
            short_name = os.path.basename(file_name)
            axes[0].text(
                x_mid,
                0.92,
                short_name,
                transform=axes[0].get_xaxis_transform(),
                ha="center",
                va="top",
                fontsize=8,
                color="dimgray",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.6, pad=1.5),
            )

    plt.tight_layout()

    os.makedirs(PLOT_OUTPUT_DIR, exist_ok=True)
    plot_path = os.path.join(PLOT_OUTPUT_DIR, f"F{plot_index:05d}.png")
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    print(f"Saved plot: {plot_path}")

    if SHOW_PLOT:
        plt.show()
    else:
        plt.close(fig)


def main():
    label = "normal" if os.path.normpath(WATCH_DIR) == os.path.normpath(NORMAL_DIR) else "abnormal"
    min_analysis_advance_samples = int(MIN_ANALYSIS_ADVANCE_SECONDS * SAMPLE_RATE)

    buffer = np.array([], dtype=np.float32)
    buffer_start_sample = 0
    next_file_index = START_FILE_INDEX
    file_boundaries_global = []
    last_analyzed_buffer_length = 0
    processed_files = []
    plot_index = 1

    print(f"Realtime click analysis started: {WATCH_DIR}")
    print(f"Label: {label}")

    while True:
        next_file = wait_for_file(WATCH_DIR, next_file_index, NEXT_FILE_TIMEOUT_SECONDS)
        if next_file is None:
            print(f"No new file detected for {NEXT_FILE_TIMEOUT_SECONDS:.1f} seconds. Stopping.")
            break

        print(f"Loading file: {os.path.basename(next_file)}")
        y, _ = librosa.load(next_file, sr=SAMPLE_RATE)
        processed_files.append(os.path.basename(next_file))

        previous_total_length = buffer_start_sample + len(buffer)
        buffer = np.concatenate([buffer, y.astype(np.float32)])
        new_boundary = previous_total_length
        file_boundaries_global.append(new_boundary)
        next_file_index += 1

        if len(buffer) - last_analyzed_buffer_length < min_analysis_advance_samples:
            continue

        local_boundary_indices = []
        boundary_times_sec = []
        for boundary_sample in file_boundaries_global:
            if buffer_start_sample < boundary_sample < buffer_start_sample + len(buffer):
                local_boundary_indices.append(boundary_sample - buffer_start_sample)
                boundary_times_sec.append(boundary_sample / SAMPLE_RATE)

        y_detect = smooth_boundaries_for_detection(buffer, local_boundary_indices, SAMPLE_RATE)
        envelope, envelope_time_local, envelope_hop_length = compute_click_envelope(y_detect, SAMPLE_RATE)
        peak_times_local, durations_sec, start_times_local = detect_clicks(envelope, SAMPLE_RATE, envelope_hop_length)

        peak_times_global = (buffer_start_sample / SAMPLE_RATE) + peak_times_local
        start_times_global = (buffer_start_sample / SAMPLE_RATE) + start_times_local

        print(f"Detected clicks in current stream buffer: {len(peak_times_local)}")
        if len(peak_times_local) > 0:
            print("Click start times (sec):")
            print(np.round(start_times_global, 4))
            print("Click center times (sec):")
            print(np.round(peak_times_global, 4))
            print("Click durations (ms):")
            print(np.round(durations_sec * 1000.0, 2))

        time_axis_global = np.arange(len(buffer)) / SAMPLE_RATE + (buffer_start_sample / SAMPLE_RATE)
        envelope_times_global = envelope_time_local + (buffer_start_sample / SAMPLE_RATE)
        plot_summary(
            buffer_times=(time_axis_global, buffer),
            envelope_times=(envelope_times_global,),
            envelope=envelope,
            peak_times_sec=peak_times_global,
            boundary_times_sec=boundary_times_sec,
            source_file_names=processed_files,
            plot_index=plot_index,
        )
        plot_index += 1

        keep_tail_samples = int(5 * SAMPLE_RATE)
        if len(buffer) > keep_tail_samples:
            trim_samples = len(buffer) - keep_tail_samples
            buffer = buffer[trim_samples:]
            buffer_start_sample += trim_samples

        last_analyzed_buffer_length = len(buffer)

    print(f"Processed files: {len(processed_files)}")
    for file_name in processed_files:
        print(f" - {file_name}")


if __name__ == "__main__":
    main()
