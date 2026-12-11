import glob
import os

import librosa
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile
from scipy.signal import find_peaks, peak_widths

from step0_config_00 import (
    ABNORMAL_DIR,
    DB_MIN,
    DB_SCALE,
    HOP_LENGTH,
    MAX_FRAMES,
    N_FFT,
    N_MELS,
    NORMAL_DIR,
    SAMPLE_RATE,
)


# 분석할 연속 파일 개수입니다.
# wav 파일 하나가 약 9초라면 20개는 대략 3분 분량입니다.
NUM_FILES_TO_ANALYZE = 20

# 시작 파일 인덱스입니다.
START_FILE_INDEX = 0

# Envelope를 계산할 때 사용할 프레임 길이(초)입니다.
ENVELOPE_FRAME_SECONDS = 0.010

# Envelope를 계산할 때 사용할 hop 길이(초)입니다.
ENVELOPE_HOP_SECONDS = 0.002

# 클릭 검출 시 최소 피크 간격(초)입니다.
MIN_PEAK_DISTANCE_SECONDS = 0.05

# 클릭 검출 강도 임계값입니다. 값이 클수록 강한 클릭만 잡습니다.
PEAK_HEIGHT_THRESHOLD = 0.20

# 클릭 검출 돌출도(prominence) 임계값입니다.
PEAK_PROMINENCE_THRESHOLD = 0.10

# 지속시간 계산 시 사용할 피크 상대 높이입니다.
PEAK_WIDTH_REL_HEIGHT = 0.5

# 클릭 시작점보다 약간 앞에서부터 샘플을 자르기 위한 시간(초)입니다.
PRE_CLICK_SECONDS = 0.10

# 추출한 학습용 샘플을 저장할 루트 디렉터리입니다.
OUTPUT_ROOT_DIR = "click_training_segments_00"

# 추출한 파형 조각(.wav)을 저장할지 여부입니다.
SAVE_WAV_SEGMENTS = True

# 추출한 128프레임 mel 패치(.npy)를 저장할지 여부입니다.
SAVE_MEL_PATCHES = True

# 파일 경계에서 생기는 인위적 클릭을 줄이기 위해 검출용 신호에만 적용할 완화 구간(초)입니다.
BOUNDARY_SMOOTHING_SECONDS = 0.01


def load_consecutive_files(directory, start_index=0, num_files=5, sr=SAMPLE_RATE):
    wav_paths = sorted(glob.glob(os.path.join(directory, "*.wav")))
    selected_paths = wav_paths[start_index:start_index + num_files]

    if not selected_paths:
        raise ValueError(f"No wav files found in: {directory}")

    audio_segments = []
    for path in selected_paths:
        y, _ = librosa.load(path, sr=sr)
        audio_segments.append(y)

    concatenated = np.concatenate(audio_segments)

    boundary_times_sec = []
    boundary_sample_indices = []
    elapsed_samples = 0
    for segment in audio_segments[:-1]:
        elapsed_samples += len(segment)
        boundary_sample_indices.append(elapsed_samples)
        boundary_times_sec.append(elapsed_samples / sr)

    return concatenated, selected_paths, boundary_times_sec, boundary_sample_indices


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


def compute_click_envelope(y, sr):
    frame_length = max(1, int(sr * ENVELOPE_FRAME_SECONDS))
    hop_length = max(1, int(sr * ENVELOPE_HOP_SECONDS))

    # 고주파 성분을 강조해 짹각거리는 충격음을 더 잘 드러냅니다.
    y_preemph = librosa.effects.preemphasis(y)

    # 절댓값 기반 짧은 구간 평균 에너지로 envelope를 만듭니다.
    envelope = librosa.feature.rms(
        y=np.abs(y_preemph),
        frame_length=frame_length,
        hop_length=hop_length,
        center=True,
    )[0]

    if np.max(envelope) > 0:
        envelope = envelope / np.max(envelope)

    times = librosa.frames_to_time(np.arange(len(envelope)), sr=sr, hop_length=hop_length)
    return envelope, times, frame_length, hop_length


def detect_clicks(envelope, sr, hop_length):
    min_distance_frames = max(1, int((MIN_PEAK_DISTANCE_SECONDS * sr) / hop_length))

    peak_indices, properties = find_peaks(
        envelope,
        height=PEAK_HEIGHT_THRESHOLD,
        prominence=PEAK_PROMINENCE_THRESHOLD,
        distance=min_distance_frames,
    )

    if len(peak_indices) == 0:
        return peak_indices, np.array([]), np.array([]), np.array([]), np.array([]), properties

    widths, _, left_ips, right_ips = peak_widths(
        envelope,
        peak_indices,
        rel_height=PEAK_WIDTH_REL_HEIGHT,
    )

    durations_sec = widths * hop_length / sr
    peak_times_sec = peak_indices * hop_length / sr
    start_times_sec = left_ips * hop_length / sr
    end_times_sec = right_ips * hop_length / sr
    return peak_indices, peak_times_sec, durations_sec, start_times_sec, end_times_sec, properties


def summarize_clicks(label, peak_times_sec, durations_sec):
    print(f"\n[{label}]")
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


def plot_click_analysis(label, y, sr, envelope_times, envelope, peak_times_sec, boundary_times_sec):
    time_axis = np.arange(len(y)) / sr

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=False)

    axes[0].plot(time_axis, y, color="steelblue", linewidth=0.8)
    for boundary_time in boundary_times_sec:
        axes[0].axvline(boundary_time, color="gray", linestyle=":", alpha=0.9)
    for peak_time in peak_times_sec:
        axes[0].axvline(peak_time, color="crimson", linestyle="--", alpha=0.7)
    axes[0].set_title(f"{label} - Waveform with Detected Click Times")
    axes[0].set_xlabel("Time (sec)")
    axes[0].set_ylabel("Amplitude")

    axes[1].plot(envelope_times, envelope, color="darkorange", linewidth=1.2, label="Click envelope")
    for boundary_time in boundary_times_sec:
        axes[1].axvline(boundary_time, color="gray", linestyle=":", alpha=0.9)
    if len(peak_times_sec) > 0:
        peak_values = np.interp(peak_times_sec, envelope_times, envelope)
        axes[1].scatter(peak_times_sec, peak_values, color="red", s=30, label="Detected clicks")
    axes[1].set_title(f"{label} - Click Envelope")
    axes[1].set_xlabel("Time (sec)")
    axes[1].set_ylabel("Normalized energy")
    axes[1].legend()

    plt.tight_layout()
    plt.show()


def extract_training_segments(label, y, start_times_sec, boundary_times_sec, sr=SAMPLE_RATE):
    segment_duration_samples = (MAX_FRAMES - 1) * HOP_LENGTH + N_FFT
    pre_click_samples = int(PRE_CLICK_SECONDS * sr)

    label_dir = os.path.join(OUTPUT_ROOT_DIR, label.lower())
    wav_dir = os.path.join(label_dir, "wav")
    mel_dir = os.path.join(label_dir, "mel_npy")

    if SAVE_WAV_SEGMENTS:
        os.makedirs(wav_dir, exist_ok=True)
    if SAVE_MEL_PATCHES:
        os.makedirs(mel_dir, exist_ok=True)

    saved_count = 0

    for idx, click_start_sec in enumerate(start_times_sec):
        segment_start_sample = max(0, int(click_start_sec * sr) - pre_click_samples)
        segment_end_sample = segment_start_sample + segment_duration_samples

        if segment_end_sample > len(y):
            continue

        segment_y = y[segment_start_sample:segment_end_sample]

        mel = librosa.feature.melspectrogram(
            y=segment_y,
            sr=sr,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
            n_mels=N_MELS,
        )
        mel_db = librosa.power_to_db(mel, ref=np.max)
        mel_db = (mel_db - DB_MIN) / DB_SCALE

        if mel_db.shape[1] < MAX_FRAMES:
            pad_width = MAX_FRAMES - mel_db.shape[1]
            mel_db = np.pad(mel_db, ((0, 0), (0, pad_width)), mode="constant")
        else:
            mel_db = mel_db[:, :MAX_FRAMES]

        file_stem = f"{label.lower()}_{START_FILE_INDEX:04d}_{idx:04d}"

        if SAVE_WAV_SEGMENTS:
            wav_path = os.path.join(wav_dir, f"{file_stem}.wav")
            wavfile.write(wav_path, sr, segment_y.astype(np.float32))

        if SAVE_MEL_PATCHES:
            mel_path = os.path.join(mel_dir, f"{file_stem}.npy")
            np.save(mel_path, mel_db.astype(np.float32))

            meta_path = os.path.join(mel_dir, f"{file_stem}.txt")
            segment_start_sec = segment_start_sample / sr
            segment_end_sec = segment_end_sample / sr
            crossed_boundaries = [
                f"{boundary_time:.6f}"
                for boundary_time in boundary_times_sec
                if segment_start_sec <= boundary_time <= segment_end_sec
            ]
            with open(meta_path, "w", encoding="utf-8") as f:
                f.write(f"label={label}\n")
                f.write(f"click_start_sec={click_start_sec:.6f}\n")
                f.write(f"segment_start_sec={segment_start_sec:.6f}\n")
                f.write(f"segment_end_sec={segment_end_sec:.6f}\n")
                f.write(f"mel_shape={mel_db.shape}\n")
                f.write(f"crossed_boundary_count={len(crossed_boundaries)}\n")
                f.write(f"crossed_boundaries_sec={','.join(crossed_boundaries)}\n")

        saved_count += 1

    print(f"Saved training segments for {label}: {saved_count}")


def analyze_directory(label, directory):
    y_raw, selected_paths, boundary_times_sec, boundary_sample_indices = load_consecutive_files(
        directory=directory,
        start_index=START_FILE_INDEX,
        num_files=NUM_FILES_TO_ANALYZE,
        sr=SAMPLE_RATE,
    )
    y_detect = smooth_boundaries_for_detection(y_raw, boundary_sample_indices, SAMPLE_RATE)

    print(f"\n=== {label} ===")
    print("Analyzed files:")
    for path in selected_paths:
        print(f" - {os.path.basename(path)}")

    envelope, envelope_times, _, hop_length = compute_click_envelope(y_detect, SAMPLE_RATE)
    _, peak_times_sec, durations_sec, start_times_sec, _, _ = detect_clicks(envelope, SAMPLE_RATE, hop_length)

    summarize_clicks(label, peak_times_sec, durations_sec)
    plot_click_analysis(label, y_raw, SAMPLE_RATE, envelope_times, envelope, peak_times_sec, boundary_times_sec)
    extract_training_segments(label, y_raw, start_times_sec, boundary_times_sec, SAMPLE_RATE)


def main():
    analyze_directory("Normal", NORMAL_DIR)
    analyze_directory("Abnormal", ABNORMAL_DIR)


if __name__ == "__main__":
    main()
