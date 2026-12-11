import glob
import os
import time

import librosa
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from step0_config_00 import (
    ABNORMAL_DIR,
    DB_MIN,
    DB_SCALE,
    HOP_LENGTH,
    INFERENCE_FIGSIZE,
    INFERENCE_THRESHOLD,
    MAX_FRAMES,
    MODEL_PATH,
    N_FFT,
    N_MELS,
    SAMPLE_RATE,
)
from step0_model_00 import AudioAutoencoder


# 실시간 감시 대상으로 볼 디렉터리입니다.
WATCH_DIR = ABNORMAL_DIR

# 몇 번째 파일부터 읽기 시작할지 정합니다.
START_FILE_INDEX = 0

# 슬라이딩 윈도우가 한 번 이동할 mel 프레임 수입니다.
WINDOW_HOP_FRAMES = 32

# 다음 파일이 없을 때 기다릴 최대 시간(초)입니다.
NEXT_FILE_TIMEOUT_SECONDS = 10.0

# 다음 파일 생성 여부를 다시 확인할 주기(초)입니다.
POLL_INTERVAL_SECONDS = 0.5

# 파일이 생성 직후 아직 쓰는 중일 수 있으므로 크기 안정화를 확인하는 대기 시간(초)입니다.
FILE_STABLE_WAIT_SECONDS = 0.2


def build_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    model = AudioAutoencoder().to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    return model, device


def get_sorted_wav_files(directory):
    return sorted(glob.glob(os.path.join(directory, "*.wav")))


def wait_for_file(file_index, timeout_seconds):
    start_time = time.time()

    while True:
        wav_files = get_sorted_wav_files(WATCH_DIR)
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


def waveform_to_model_input(y):
    mel = librosa.feature.melspectrogram(
        y=y,
        sr=SAMPLE_RATE,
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

    return mel_db


def main():
    model, device = build_model()
    criterion = nn.MSELoss()

    window_size_samples = (MAX_FRAMES - 1) * HOP_LENGTH + N_FFT
    window_hop_samples = WINDOW_HOP_FRAMES * HOP_LENGTH

    buffer = np.array([], dtype=np.float32)
    file_index = START_FILE_INDEX
    consumed_samples_global = 0

    scores = []
    times_sec = []
    source_files = []

    print(f"Realtime-style monitoring started: {WATCH_DIR}")
    print(f"Window size: {window_size_samples} samples ({window_size_samples / SAMPLE_RATE:.3f} sec)")
    print(f"Window hop: {window_hop_samples} samples ({window_hop_samples / SAMPLE_RATE:.3f} sec)")
    print(f"Threshold: {INFERENCE_THRESHOLD}")

    while True:
        next_file = wait_for_file(file_index, NEXT_FILE_TIMEOUT_SECONDS)
        if next_file is None:
            print(f"No new file detected for {NEXT_FILE_TIMEOUT_SECONDS:.1f} seconds. Stopping.")
            break

        print(f"Loading file: {os.path.basename(next_file)}")
        y, _ = librosa.load(next_file, sr=SAMPLE_RATE)
        buffer = np.concatenate([buffer, y.astype(np.float32)])
        source_files.append(os.path.basename(next_file))
        file_index += 1

        while len(buffer) >= window_size_samples:
            window = buffer[:window_size_samples]
            model_input = waveform_to_model_input(window)
            input_tensor = torch.tensor(model_input, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)

            with torch.no_grad():
                reconstructed = model(input_tensor)
                loss = criterion(reconstructed, input_tensor).item()

            current_time_sec = consumed_samples_global / SAMPLE_RATE
            times_sec.append(current_time_sec)
            scores.append(loss)

            status = "[ABNORMAL]" if loss > INFERENCE_THRESHOLD else "[NORMAL]"
            print(f"Time: {current_time_sec:7.3f}s | Score: {loss:.6f} | Status: {status}")

            buffer = buffer[window_hop_samples:]
            consumed_samples_global += window_hop_samples

    if scores:
        plt.figure(figsize=INFERENCE_FIGSIZE)
        plt.plot(times_sec, scores, marker="o", label="Anomaly Score")
        plt.axhline(y=INFERENCE_THRESHOLD, color="red", linestyle="--", label="Detection Threshold")
        plt.title("Realtime-Style Machine Status Monitoring")
        plt.xlabel("Time (sec)")
        plt.ylabel("Reconstruction Error (MSE)")
        plt.legend()
        plt.show()
    else:
        print("No analysis window was produced.")

    print("Processed files:")
    for file_name in source_files:
        print(f" - {file_name}")

    print(f"Remaining buffer samples: {len(buffer)}")


if __name__ == "__main__":
    main()
