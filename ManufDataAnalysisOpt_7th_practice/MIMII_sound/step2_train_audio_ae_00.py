# %% [1] Library imports and device setup
import glob
import os

import librosa
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

from step0_config_00 import (
    DB_MIN,
    DB_SCALE,
    MAX_FRAMES,
    MODEL_DIR,
    MODEL_PATH,
    N_FFT,
    N_MELS,
    NORMAL_DIR,
    SAMPLE_RATE,
    TRAIN_BATCH_SIZE,
    TRAIN_EPOCHS,
    TRAIN_LR,
    HOP_LENGTH,
)
from step0_model_00 import AudioAutoencoder

device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
print(f"Training device ready: {device}")

normal_files = glob.glob(os.path.join(NORMAL_DIR, "*.wav"))
if not normal_files:
    print(f"Error: no .wav files found in '{NORMAL_DIR}'.")
    raise SystemExit(1)

print(f"Loaded normal training audio files: {len(normal_files)}")


class MIMIIMelDataset(Dataset):
    def __init__(self, file_paths, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS, max_frames=MAX_FRAMES):
        self.file_paths = file_paths
        self.sr = sr
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.max_frames = max_frames

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        path = self.file_paths[idx]
        y, _ = librosa.load(path, sr=self.sr)

        mel = librosa.feature.melspectrogram(
            y=y,
            sr=self.sr,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            n_mels=self.n_mels,
        )
        mel_db = librosa.power_to_db(mel, ref=np.max)
        mel_db = (mel_db - DB_MIN) / DB_SCALE

        if mel_db.shape[1] > self.max_frames:
            mel_db = mel_db[:, :self.max_frames]
        else:
            pad_width = self.max_frames - mel_db.shape[1]
            mel_db = np.pad(mel_db, pad_width=((0, 0), (0, pad_width)), mode="constant")

        mel_tensor = torch.tensor(mel_db, dtype=torch.float32).unsqueeze(0)
        return mel_tensor, mel_tensor


train_dataset = MIMIIMelDataset(normal_files)
train_loader = DataLoader(train_dataset, batch_size=TRAIN_BATCH_SIZE, shuffle=True)
print("Training DataLoader ready with fixed mel inputs.")

model = AudioAutoencoder().to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=TRAIN_LR)

print("\n[Training start: normal valve sounds]")
model.train()

for epoch in range(TRAIN_EPOCHS):
    epoch_loss = 0.0
    for batch_x, batch_target in train_loader:
        batch_x = batch_x.to(device)
        batch_target = batch_target.to(device)

        outputs = model(batch_x)
        loss = criterion(outputs, batch_target)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()

    avg_loss = epoch_loss / len(train_loader)
    if (epoch + 1) % 2 == 0 or epoch == 0:
        print(f"Epoch [{epoch + 1:2d}/{TRAIN_EPOCHS}] | Reconstruction Loss (MSE): {avg_loss:.4f}")

print("Training complete.")

os.makedirs(MODEL_DIR, exist_ok=True)
torch.save(model.state_dict(), MODEL_PATH)
print(f"\n[Saved] Trained model written to '{MODEL_PATH}'.")

