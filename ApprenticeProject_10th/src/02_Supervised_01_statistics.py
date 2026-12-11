"""File-level supervised anomaly-detection baseline using rolling statistics."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


RANDOM_STATE = 42


def rolling_feature_columns(frame: pd.DataFrame) -> list[str]:
    return [
        column
        for column in frame.columns
        if column.endswith("_rolling_mean") or column.endswith("_rolling_variance")
    ]


def experiment_category(name: str) -> str:
    return name.split("_", maxsplit=1)[0] if "_" in name else "normal"


def load_dataset(input_dir: Path) -> tuple[pd.DataFrame, list[str]]:
    files = sorted(input_dir.glob("*_rolling_statistics.csv"))
    if not files:
        raise FileNotFoundError(f"No rolling-statistics CSV files found in: {input_dir}")

    first = pd.read_csv(files[0])
    features = rolling_feature_columns(first)
    if not features:
        raise ValueError("No rolling mean/variance columns were found.")

    frames = []
    for path in files:
        frame = pd.read_csv(path)
        name = path.name.removesuffix("_rolling_statistics.csv")
        frame["experiment"] = name
        frame["category"] = experiment_category(name)
        # Rows before a full rolling window are not valid feature observations.
        frames.append(frame.dropna(subset=features))
    return pd.concat(frames, ignore_index=True), features


def split_experiments(data: pd.DataFrame) -> pd.DataFrame:
    """Split complete fault experiments by category; no file contributes to multiple sets."""
    rng = np.random.default_rng(RANDOM_STATE)
    rows = [{"experiment": "anomaly-free", "category": "normal", "split": "train"}]
    for category in ("valve1", "valve2", "other"):
        experiments = np.sort(data.loc[data["category"].eq(category), "experiment"].drop_duplicates().to_numpy())
        rng.shuffle(experiments)
        count = len(experiments)
        train_end = max(1, round(count * 0.6))
        validation_end = min(count - 1, train_end + max(1, round(count * 0.2)))
        for index, experiment in enumerate(experiments):
            split = "train" if index < train_end else "validation" if index < validation_end else "test"
            rows.append({"experiment": experiment, "category": category, "split": split})
    return pd.DataFrame(rows)


def best_f1_threshold(labels: pd.Series, probability: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(labels, probability)
    f1_values = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[np.nanargmax(f1_values)])


def evaluate_model(name: str, labels: pd.Series, probability: np.ndarray, threshold: float) -> dict[str, float | int | str]:
    prediction = (probability >= threshold).astype(int)
    true_negative, false_positive, false_negative, true_positive = confusion_matrix(labels, prediction, labels=[0, 1]).ravel()
    return {
        "model": name,
        "threshold": threshold,
        "true_negative": int(true_negative),
        "false_positive": int(false_positive),
        "false_negative": int(false_negative),
        "true_positive": int(true_positive),
        "precision": precision_score(labels, prediction, zero_division=0),
        "recall": recall_score(labels, prediction, zero_division=0),
        "f1": f1_score(labels, prediction, zero_division=0),
        "roc_auc": roc_auc_score(labels, probability),
        "pr_auc": average_precision_score(labels, probability),
        "alert_rate": float(prediction.mean()),
    }


def save_plots(metrics: pd.DataFrame, output_dir: Path) -> None:
    metric_columns = ["precision", "recall", "f1", "roc_auc", "pr_auc", "alert_rate"]
    fig, axis = plt.subplots(figsize=(12, 6), constrained_layout=True)
    positions = np.arange(len(metric_columns))
    width = 0.35
    for index, (_, row) in enumerate(metrics.iterrows()):
        axis.bar(positions + (index - 0.5) * width, row[metric_columns], width, label=row["model"])
    axis.set_xticks(positions, [column.replace("_", " ").upper() for column in metric_columns])
    axis.set_ylim(0, 1.05)
    axis.set_title("Supervised Model Performance on Unseen Test Experiments")
    axis.legend()
    fig.savefig(output_dir / "model_metric_comparison.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(metrics), figsize=(6 * len(metrics), 5), squeeze=False, constrained_layout=True)
    for axis, (_, row) in zip(axes.ravel(), metrics.iterrows()):
        matrix = np.array([[row["true_negative"], row["false_positive"]], [row["false_negative"], row["true_positive"]]])
        image = axis.imshow(matrix, cmap="Blues")
        for r in range(2):
            for c in range(2):
                label = (("TN", "FP"), ("FN", "TP"))[r][c]
                axis.text(c, r, f"{label}\n{int(matrix[r, c]):,}", ha="center", va="center", fontsize=13)
        axis.set_xticks([0, 1], ["Predicted normal", "Predicted anomaly"])
        axis.set_yticks([0, 1], ["Actual normal", "Actual anomaly"])
        axis.set_title(row["model"])
        fig.colorbar(image, ax=axis, shrink=0.8)
    fig.suptitle("Supervised Model Confusion Matrices", fontsize=16)
    fig.savefig(output_dir / "model_confusion_matrices.png", dpi=160)
    plt.close(fig)


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Train supervised baselines on rolling-statistics features.")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=project_root / "outputs" / "data_review" / "rolling_statistics_window_60",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "outputs" / "supervised_base_statistics_window_60",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    data, features = load_dataset(args.input_dir)
    split_table = split_experiments(data)
    data = data.merge(split_table[["experiment", "split"]], on="experiment", how="inner")
    split_table.to_csv(args.output_dir / "experiment_split.csv", index=False)

    train = data.loc[data["split"].eq("train")]
    validation = data.loc[data["split"].eq("validation")]
    test = data.loc[data["split"].eq("test")]
    models = {
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE)
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=3, class_weight="balanced_subsample", n_jobs=-1, random_state=RANDOM_STATE
        ),
    }

    metrics = []
    test_scores = test[["experiment", "anomaly"]].copy()
    for name, model in models.items():
        model.fit(train[features], train["anomaly"])
        validation_probability = model.predict_proba(validation[features])[:, 1]
        threshold = best_f1_threshold(validation["anomaly"], validation_probability)
        test_probability = model.predict_proba(test[features])[:, 1]
        metrics.append(evaluate_model(name, test["anomaly"], test_probability, threshold))
        test_scores[f"{name}_probability"] = test_probability
        test_scores[f"{name}_prediction"] = (test_probability >= threshold).astype(int)

    metrics_frame = pd.DataFrame(metrics).sort_values("f1", ascending=False)
    metrics_frame.to_csv(args.output_dir / "model_metrics.csv", index=False)
    test_scores.to_csv(args.output_dir / "test_predictions.csv", index=False)
    save_plots(metrics_frame, args.output_dir)
    print(f"Features used ({len(features)}): {', '.join(features)}")
    print("\nFile-level split counts:")
    print(split_table.groupby(["split", "category"]).size().unstack(fill_value=0).to_string())
    print("\nTest metrics:")
    print(metrics_frame.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nOutputs saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
