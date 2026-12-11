import os

import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.tensorboard import SummaryWriter


try:
    from step2_data_prep import X_train, scaler, test_loader, train_loader, y_train

    print("Data prep module(step2_data_prep) loaded successfully.")
except ModuleNotFoundError:
    print("Error: step2_data_prep.py was not found in the current directory.")
    raise SystemExit(1)


device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)
print(f"Using device: {device}")


class FaultDiagnosisMLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.BatchNorm1d(32),
            nn.Dropout(0.3),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.BatchNorm1d(16),
            nn.Dropout(0.3),
            nn.Linear(16, 1),
        )

    def forward(self, x):
        return self.network(x)


def threshold_tag(basetag, threshold):
    return f"{threshold:.1f}".replace(".", basetag)


def train_model(model, train_loader, test_loader, criterion, optimizer, device, input_dim, threshold, epochs=30):
    tag = threshold_tag("TH", threshold)
    log_dir = os.path.join("runs", f"fault_diagnosis_experiment_{tag}_MLP2_pwgt")
    writer = SummaryWriter(log_dir)
    print(f"TensorBoard log directory: {log_dir}")

    dummy_input = torch.randn(1, input_dim).to(device)
    writer.add_graph(model, dummy_input)

    print(f"\n[Training started | threshold={threshold:.1f}]")
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0

        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)

            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)

        model.eval()
        val_loss = 0.0
        all_preds, all_targets = [], []

        with torch.no_grad():
            for batch_X, batch_y in test_loader:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)

                outputs = model(batch_X)
                v_loss = criterion(outputs, batch_y)
                val_loss += v_loss.item()

                probs = torch.sigmoid(outputs)
                preds = (probs >= threshold).float()

                all_preds.extend(preds.cpu().numpy().ravel())
                all_targets.extend(batch_y.cpu().numpy().ravel())

        avg_val_loss = val_loss / len(test_loader)
        val_f1 = f1_score(all_targets, all_preds, zero_division=0)

        writer.add_scalars("Loss", {"Train": avg_train_loss, "Validation": avg_val_loss}, epoch)
        writer.add_scalar("Metrics/Validation_F1", val_f1, epoch)

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(
                f"Epoch [{epoch + 1:2d}/{epochs}] | "
                f"Threshold: {threshold:.1f} | "
                f"Train Loss: {avg_train_loss:.4f} | "
                f"Val Loss: {avg_val_loss:.4f} | "
                f"Val F1: {val_f1:.4f}"
            )

    writer.close()
    print(f"Training and TensorBoard logging finished for threshold={threshold:.1f}.")


def evaluate_model(model, test_loader, device, threshold):
    model.eval()
    all_preds, all_probs, all_targets = [], [], []

    with torch.no_grad():
        for batch_X, batch_y in test_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)

            outputs = model(batch_X)
            probs = torch.sigmoid(outputs)
            preds = (probs >= threshold).float()

            all_probs.extend(probs.cpu().numpy().ravel())
            all_preds.extend(preds.cpu().numpy().ravel())
            all_targets.extend(batch_y.cpu().numpy().ravel())

    return all_preds, all_probs, all_targets


def save_evaluation_plot(all_targets, all_preds, all_probs, threshold, acc, prec, rec, f1, auc, model_dir):
    tag = threshold_tag("TH", threshold)
    plot_path = os.path.join(model_dir, f"evaluation_{tag}_MLP2_pwgt.png")

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    cm = confusion_matrix(all_targets, all_preds)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        ax=axes[0],
        xticklabels=["Normal (0)", "Fault (1)"],
        yticklabels=["Normal (0)", "Fault (1)"],
        cbar=False,
        annot_kws={"size": 14},
    )
    axes[0].set_title(f"Confusion Matrix (th={threshold:.1f})", fontsize=14, pad=10)
    axes[0].set_ylabel("Actual Status", fontsize=12)
    axes[0].set_xlabel("Predicted Status", fontsize=12)

    metrics_names = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    metrics_values = [acc, prec, rec, f1, auc]
    sns.barplot(
        x=metrics_names,
        y=metrics_values,
        hue=metrics_names,
        ax=axes[1],
        palette="viridis",
        legend=False,
    )
    axes[1].set_title(f"Evaluation Metrics (th={threshold:.1f})", fontsize=14, pad=10)
    axes[1].set_ylim(0, 1.1)

    for i, value in enumerate(metrics_values):
        axes[1].text(
            i,
            value + 0.02,
            f"{value:.4f}",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=11,
        )

    fpr, tpr, _ = roc_curve(all_targets, all_probs)
    axes[2].plot(fpr, tpr, color="crimson", lw=2, label=f"ROC curve (AUC = {auc:.4f})")
    axes[2].plot([0, 1], [0, 1], color="navy", lw=1.5, linestyle="--", alpha=0.7)
    axes[2].set_xlim([-0.02, 1.0])
    axes[2].set_ylim([0.0, 1.05])
    axes[2].set_xlabel("False Positive Rate (FPR)", fontsize=12)
    axes[2].set_ylabel("True Positive Rate (TPR)", fontsize=12)
    axes[2].set_title(f"ROC (th={threshold:.1f})", fontsize=14, pad=10)
    axes[2].legend(loc="lower right", fontsize=11)

    plt.tight_layout()
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] evaluation plot -> {plot_path}")


input_dim = X_train.shape[1]
model_dir = "models"
os.makedirs(model_dir, exist_ok=True)

num_positive = int(y_train.sum())
num_negative = int(len(y_train) - num_positive)
# pos_weight = torch.tensor([num_negative / num_positive], dtype=torch.float32, device=device)  # F1=0.2
# pos_weight = torch.tensor([10.0], dtype=torch.float, device=device)                           # F1=0.38
pos_weight = torch.tensor([2.0], dtype=torch.float, device=device)                         # F1=0.64
print(f"Using pos_weight: {pos_weight.item():.4f}")     # Using pos_weight: 28.5203


thresholds = [round(threshold, 1) for threshold in torch.arange(0.1, 1.0, 0.1).tolist()]
results = []

for threshold in thresholds:
    tag = threshold_tag("TH", threshold)
    model_path = os.path.join(model_dir, f"fault_diagnosis_{tag}_MLP2_pwgt.pth")
    scaler_path = os.path.join(model_dir, f"sensor_scaler_{tag}_MLP2_pwgt.pkl")

    model = FaultDiagnosisMLP(input_dim).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    print(f"\n[Model | threshold={threshold:.1f}]\n{model}")

    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"[Checkpoint loaded] {model_path}")
        print("Saved model found, so training is skipped and evaluation starts immediately.")
    else:
        train_model(model, train_loader, test_loader, criterion, optimizer, device, input_dim, threshold)
        torch.save(model.state_dict(), model_path)
        joblib.dump(scaler, scaler_path)
        print(f"[Saved] model -> {model_path}")
        print(f"[Saved] scaler -> {scaler_path}")

    all_preds, all_probs, all_targets = evaluate_model(model, test_loader, device, threshold)

    acc = accuracy_score(all_targets, all_preds)
    prec = precision_score(all_targets, all_preds, zero_division=0)
    rec = recall_score(all_targets, all_preds, zero_division=0)
    f1 = f1_score(all_targets, all_preds, zero_division=0)
    auc = roc_auc_score(all_targets, all_probs)

    print(f"\n[Final test-set evaluation | threshold={threshold:.1f}]")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print(f"ROC-AUC:   {auc:.4f}")

    save_evaluation_plot(all_targets, all_preds, all_probs, threshold, acc, prec, rec, f1, auc, model_dir)
    results.append((threshold, acc, prec, rec, f1, auc, model_path))

print("\n[Threshold sweep summary]")
for threshold, acc, prec, rec, f1, auc, model_path in results:
    print(
        f"threshold={threshold:.1f} | "
        f"Accuracy={acc:.4f} | Precision={prec:.4f} | Recall={rec:.4f} | "
        f"F1={f1:.4f} | ROC-AUC={auc:.4f} | model={model_path}"
    )

best_threshold, best_acc, best_prec, best_rec, best_f1, best_auc, best_model_path = max(
    results, key=lambda item: item[4]
)
print("\n[Best threshold by F1]")
print(
    f"threshold={best_threshold:.1f} | Accuracy={best_acc:.4f} | Precision={best_prec:.4f} | "
    f"Recall={best_rec:.4f} | F1={best_f1:.4f} | ROC-AUC={best_auc:.4f} | model={best_model_path}"
)
