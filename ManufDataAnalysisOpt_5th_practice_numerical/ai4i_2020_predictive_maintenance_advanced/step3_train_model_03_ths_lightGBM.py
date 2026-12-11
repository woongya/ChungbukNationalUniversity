import os
import re

import joblib
import lightgbm as lgb
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


try:
    from step2_data_prep import X_test, X_train, scaler, y_test, y_train

    print("Data prep module(step2_data_prep) loaded successfully.")
except ModuleNotFoundError:
    print("Error: step2_data_prep.py was not found in the current directory.")
    raise SystemExit(1)


def threshold_tag(basetag, threshold):
    return f"{threshold:.1f}".replace(".", basetag)


def sanitize_feature_names(df):
    renamed_columns = []
    used_names = set()

    for idx, col in enumerate(df.columns):
        safe_col = re.sub(r"[^0-9a-zA-Z_]", "_", str(col))
        safe_col = re.sub(r"_+", "_", safe_col).strip("_")
        if not safe_col:
            safe_col = f"feature_{idx}"
        if safe_col[0].isdigit():
            safe_col = f"f_{safe_col}"

        base_name = safe_col
        suffix = 1
        while safe_col in used_names:
            safe_col = f"{base_name}_{suffix}"
            suffix += 1

        used_names.add(safe_col)
        renamed_columns.append(safe_col)

    sanitized_df = df.copy()
    sanitized_df.columns = renamed_columns
    return sanitized_df


def build_model():
    return lgb.LGBMClassifier(
        objective="binary",      # Binary classification task
        n_estimators=300,        # Number of boosting trees
        learning_rate=0.05,      # Step size for each boosting update
        num_leaves=31,           # Maximum leaves per tree
        max_depth=-1,            # Unlimited tree depth
        subsample=0.8,           # Row sampling ratio per tree
        colsample_bytree=0.8,    # Feature sampling ratio per tree
        random_state=42,         # Fixed seed for reproducibility
        verbose=-1,              # Suppress LightGBM training logs
    )


def train_model(model, X_train, y_train, threshold):
    print(f"\n[Training started | threshold={threshold:.1f}]")
    model.fit(X_train, y_train)
    print(f"Training finished for threshold={threshold:.1f}.")


def evaluate_model(model, X_test, y_test, threshold):
    all_probs = model.predict_proba(X_test)[:, 1]
    all_preds = (all_probs >= threshold).astype(int)
    all_targets = y_test.to_numpy()
    return all_preds, all_probs, all_targets


def save_evaluation_plot(all_targets, all_preds, all_probs, threshold, acc, prec, rec, f1, auc, model_dir):
    tag = threshold_tag("TH", threshold)
    plot_path = os.path.join(model_dir, f"evaluation_{tag}_LightGBM.png")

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


X_train_lgb = sanitize_feature_names(X_train)
X_test_lgb = X_test.copy()
X_test_lgb.columns = X_train_lgb.columns

model_dir = "models"
os.makedirs(model_dir, exist_ok=True)

thresholds = [round(i / 10, 1) for i in range(1, 10)]
results = []

for threshold in thresholds:
    tag = threshold_tag("TH", threshold)
    model_path = os.path.join(model_dir, f"fault_diagnosis_{tag}_LightGBM.pkl")
    scaler_path = os.path.join(model_dir, f"sensor_scaler_{tag}_LightGBM.pkl")

    model = build_model()
    print(f"\n[Model | threshold={threshold:.1f}]\n{model}")

    if os.path.exists(model_path):
        model = joblib.load(model_path)
        print(f"[Checkpoint loaded] {model_path}")
        print("Saved model found, so training is skipped and evaluation starts immediately.")
    else:
        train_model(model, X_train_lgb, y_train, threshold)
        joblib.dump(model, model_path)
        joblib.dump(scaler, scaler_path)
        print(f"[Saved] model -> {model_path}")
        print(f"[Saved] scaler -> {scaler_path}")

    all_preds, all_probs, all_targets = evaluate_model(model, X_test_lgb, y_test, threshold)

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
