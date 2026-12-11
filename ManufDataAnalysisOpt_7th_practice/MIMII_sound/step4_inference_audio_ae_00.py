# %% [1] Library imports and model loading
import glob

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
    INFERENCE_HOP_SECONDS,
    INFERENCE_THRESHOLD,
    INFERENCE_WINDOW_SECONDS,
    MAX_FRAMES,
    MODEL_PATH,
    N_FFT,
    N_MELS,
    SAMPLE_RATE,
)
from step0_model_00 import AudioAutoencoder

device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
model = AudioAutoencoder().to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

print(f"Model loaded. Detection threshold: {INFERENCE_THRESHOLD}")

abnormal_files = glob.glob(f"{ABNORMAL_DIR}/*.wav")
test_file = abnormal_files[0]
print(f"Target file: {test_file}")

y, sr = librosa.load(test_file, sr=SAMPLE_RATE)
window_size = sr * INFERENCE_WINDOW_SECONDS
window_hop = sr * INFERENCE_HOP_SECONDS

scores = []
times = []

print("\nRunning real-time style monitoring...")
for start in range(0, len(y) - window_size, window_hop):
    window = y[start:start + window_size]

    mel = librosa.feature.melspectrogram(
        y=window,
        sr=sr,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)

    if mel_db.shape[1] > MAX_FRAMES:
        mel_db = mel_db[:, :MAX_FRAMES]
    else:
        pad_width = MAX_FRAMES - mel_db.shape[1]
        mel_db = np.pad(mel_db, pad_width=((0, 0), (0, pad_width)), mode="constant")

    mel_db = (mel_db - DB_MIN) / DB_SCALE
    input_tensor = torch.tensor(mel_db, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)

    with torch.no_grad():
        reconstructed = model(input_tensor)
        loss = nn.MSELoss()(reconstructed, input_tensor).item()

    scores.append(loss)
    current_time = start / sr
    times.append(current_time)

    status = "[ABNORMAL]" if loss > INFERENCE_THRESHOLD else "[NORMAL]"
    print(f"Time: {current_time:4.1f}s | Anomaly Score: {loss:.4f} | Status: {status}")

plt.figure(figsize=INFERENCE_FIGSIZE)
plt.plot(times, scores, marker="o", label="Anomaly Score")
plt.axhline(y=INFERENCE_THRESHOLD, color="red", linestyle="--", label="Detection Threshold")
plt.title("Machine Status Monitoring over Time")
plt.xlabel("Time (sec)")
plt.ylabel("Reconstruction Error (MSE)")
plt.legend()
plt.show()

