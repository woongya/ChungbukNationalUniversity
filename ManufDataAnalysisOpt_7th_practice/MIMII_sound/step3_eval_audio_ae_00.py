# %% [1] Library imports and model loading
import glob
import os

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import ConfusionMatrixDisplay, auc, confusion_matrix, precision_recall_curve, roc_curve

from step0_config_00 import (
    ABNORMAL_DIR,
    DB_MIN,
    DB_SCALE,
    EVAL_CM_FIGSIZE,
    EVAL_HIST_FIGSIZE,
    EVAL_MAX_ABNORMAL_FILES,
    EVAL_MAX_NORMAL_FILES,
    EVAL_ABNORMAL_START_INDEX,
    EVAL_NORMAL_START_INDEX,
    EVAL_RECON_FIGSIZE,
    EVAL_ROC_FIGSIZE,
    HOP_LENGTH,
    MAX_FRAMES,
    MODEL_PATH,
    N_FFT,
    N_MELS,
    NORMAL_DIR,
    SAMPLE_RATE,
)
from step0_model_00 import AudioAutoencoder

device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
model = AudioAutoencoder().to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()
print("Real valve model loaded.")

normal_all_files = sorted(glob.glob(os.path.join(NORMAL_DIR, "*.wav")))
abnormal_all_files = sorted(glob.glob(os.path.join(ABNORMAL_DIR, "*.wav")))

normal_test_files = normal_all_files[EVAL_NORMAL_START_INDEX:EVAL_NORMAL_START_INDEX + EVAL_MAX_NORMAL_FILES]
abnormal_test_files = abnormal_all_files[EVAL_ABNORMAL_START_INDEX:EVAL_ABNORMAL_START_INDEX + EVAL_MAX_ABNORMAL_FILES]

if not normal_test_files:
    print(f"Error: no normal evaluation files selected. Check EVAL_NORMAL_START_INDEX={EVAL_NORMAL_START_INDEX}.")
    raise SystemExit(1)

if not abnormal_test_files:
    print(f"Error: no abnormal evaluation files selected. Check EVAL_ABNORMAL_START_INDEX={EVAL_ABNORMAL_START_INDEX}.")
    raise SystemExit(1)


def compute_errors(file_list, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS, max_frames=MAX_FRAMES):
    errors = []
    criterion = nn.MSELoss()

    with torch.no_grad():
        for path in file_list:
            y, _ = librosa.load(path, sr=sr)
            mel = librosa.feature.melspectrogram(
                y=y,
                sr=sr,
                n_fft=n_fft,
                hop_length=hop_length,
                n_mels=n_mels,
            )
            mel_db = librosa.power_to_db(mel, ref=np.max)
            mel_db = (mel_db - DB_MIN) / DB_SCALE

            if mel_db.shape[1] >= max_frames:
                mel_input = mel_db[:, :max_frames]
            else:
                mel_input = np.pad(mel_db, ((0, 0), (0, max_frames - mel_db.shape[1])))

            input_tensor = torch.tensor(mel_input, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
            reconstructed = model(input_tensor)
            loss = criterion(reconstructed, input_tensor)
            errors.append(loss.item())

    return np.array(errors)


print("Computing reconstruction errors for normal and abnormal data...")
normal_errors = compute_errors(normal_test_files)
abnormal_errors = compute_errors(abnormal_test_files)

plt.figure(figsize=EVAL_HIST_FIGSIZE)
sns.histplot(normal_errors, kde=True, color="blue", label="Normal (Valve)")
sns.histplot(abnormal_errors, kde=True, color="red", label="Abnormal (Valve)")
plt.title("Reconstruction Error Distribution (MIMII Valve ID02)")
plt.xlabel("Mean Squared Error (MSE)")
plt.legend()
plt.show()

y_true = np.concatenate([np.zeros(len(normal_errors)), np.ones(len(abnormal_errors))])
y_scores = np.concatenate([normal_errors, abnormal_errors])

fpr, tpr, _ = roc_curve(y_true, y_scores)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=EVAL_ROC_FIGSIZE)
plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (AUC = {roc_auc:.4f})")
plt.plot([0, 1], [0, 1], color="navy", linestyle="--")
plt.title("Receiver Operating Characteristic (ROC)")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.show()

precision, recall, thresholds = precision_recall_curve(y_true, y_scores)
f1_scores = 2 * (precision * recall) / (precision + recall + 1e-8)
optimal_idx = np.argmax(f1_scores)
optimal_threshold = thresholds[optimal_idx]
optimal_f1 = f1_scores[optimal_idx]

print(f"\nOptimal threshold: {optimal_threshold:.4f}")
print(f"Best F1 score: {optimal_f1:.4f}")

y_pred = (y_scores >= optimal_threshold).astype(int)

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=EVAL_CM_FIGSIZE)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Normal", "Abnormal"])
disp.plot(cmap="Blues", values_format="d", ax=plt.gca())
plt.title(f"Confusion Matrix (Optimal Threshold: {optimal_threshold:.4f})")
plt.show()


def visualize_reconstruction(file_path, title):
    y, sr = librosa.load(file_path, sr=SAMPLE_RATE)
    mel = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    mel_db_norm = (mel_db - DB_MIN) / DB_SCALE

    if mel_db_norm.shape[1] >= MAX_FRAMES:
        mel_input = mel_db_norm[:, :MAX_FRAMES]
    else:
        mel_input = np.pad(mel_db_norm, ((0, 0), (0, MAX_FRAMES - mel_db_norm.shape[1])))

    input_tensor = torch.tensor(mel_input, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)

    with torch.no_grad():
        reconstructed_tensor = model(input_tensor)

    original_img = input_tensor.cpu().squeeze().numpy()
    reconstructed_img = reconstructed_tensor.cpu().squeeze().numpy()

    original_db = original_img * DB_SCALE + DB_MIN
    reconstructed_db = reconstructed_img * DB_SCALE + DB_MIN

    plt.figure(figsize=EVAL_RECON_FIGSIZE)
    plt.subplot(1, 2, 1)
    librosa.display.specshow(original_db, sr=SAMPLE_RATE, hop_length=HOP_LENGTH, x_axis="time", y_axis="mel")
    plt.title(f"{title} - Original (Input)")
    plt.colorbar(format="%+2.0f dB")

    plt.subplot(1, 2, 2)
    librosa.display.specshow(reconstructed_db, sr=SAMPLE_RATE, hop_length=HOP_LENGTH, x_axis="time", y_axis="mel")
    plt.title(f"{title} - Reconstructed (Output)")
    plt.colorbar(format="%+2.0f dB")

    plt.tight_layout()
    plt.show()


print("\nVisualizing reconstruction results for normal and abnormal audio...")
visualize_reconstruction(normal_test_files[0], "Normal Valve Sound")
visualize_reconstruction(abnormal_test_files[0], "Abnormal Valve Sound")
