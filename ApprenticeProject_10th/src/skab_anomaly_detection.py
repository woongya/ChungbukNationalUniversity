"""Reproducible SKAB EDA and anomaly-detection comparison.

Models are trained only on anomaly-free.csv.  Labeled fault experiments are
reserved for evaluation, so their labels never affect model fitting or the
decision threshold.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler


SENSOR_COLUMNS = [
    "Accelerometer1RMS",
    "Accelerometer2RMS",
    "Current",
    "Pressure",
    "Temperature",
    "Thermocouple",
    "Voltage",
    "Volume Flow RateRMS",
]


def load_csv(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, sep=";")
    frame["datetime"] = pd.to_datetime(frame["datetime"])
    return frame


def collect_evaluation_data(data_dir: Path) -> pd.DataFrame:
    files = sorted(
        path
        for folder in ("valve1", "valve2", "other")
        for path in (data_dir / folder).glob("*.csv")
    )
    frames = []
    for path in files:
        frame = load_csv(path)
        frame["experiment"] = f"{path.parent.name}/{path.stem}"
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def save_eda(normal: pd.DataFrame, evaluation: pd.DataFrame, output_dir: Path) -> None:
    summary = pd.DataFrame(
        {
            "normal_rows": [len(normal)],
            "evaluation_rows": [len(evaluation)],
            "experiments": [evaluation["experiment"].nunique()],
            "anomaly_rate": [evaluation["anomaly"].mean()],
            "changepoint_rate": [evaluation["changepoint"].mean() if "changepoint" in evaluation else np.nan],
            "missing_sensor_values": [evaluation[SENSOR_COLUMNS].isna().sum().sum()],
        }
    )
    summary.to_csv(output_dir / "data_summary.csv", index=False)
    normal[SENSOR_COLUMNS].describe().T.to_csv(output_dir / "normal_sensor_statistics.csv")

    rows = (len(SENSOR_COLUMNS) + 1) // 2
    fig, axes = plt.subplots(rows, 2, figsize=(14, 3 * rows), constrained_layout=True, squeeze=False)
    for axis, column in zip(axes.ravel(), SENSOR_COLUMNS):
        axis.hist(normal[column], bins=50, color="#2563eb", alpha=0.8)
        axis.set_title(column)
        axis.set_ylabel("Count")
    for axis in axes.ravel()[len(SENSOR_COLUMNS):]:
        axis.set_visible(False)
    fig.suptitle("SKAB Normal-Operation Sensor Distributions", fontsize=16)
    fig.savefig(output_dir / "normal_sensor_distributions.png", dpi=160)
    plt.close(fig)


def score_models(normal: pd.DataFrame, evaluation: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    # The final 20% of normal data calibrates a 99.5th-percentile alert threshold.
    split = int(len(normal) * 0.8)
    train, calibration = normal.iloc[:split], normal.iloc[split:]
    scaler = StandardScaler().fit(train[SENSOR_COLUMNS])
    x_train = scaler.transform(train[SENSOR_COLUMNS])
    x_calibration = scaler.transform(calibration[SENSOR_COLUMNS])
    x_evaluation = scaler.transform(evaluation[SENSOR_COLUMNS])

    pca = PCA(n_components=0.95, random_state=42).fit(x_train)
    pca_calibration_error = np.mean((x_calibration - pca.inverse_transform(pca.transform(x_calibration))) ** 2, axis=1)
    pca_score = np.mean((x_evaluation - pca.inverse_transform(pca.transform(x_evaluation))) ** 2, axis=1)

    isolation_forest = IsolationForest(n_estimators=300, random_state=42, n_jobs=-1).fit(x_train)
    if_calibration_score = -isolation_forest.score_samples(x_calibration)
    if_score = -isolation_forest.score_samples(x_evaluation)

    thresholds = {
        "PCA reconstruction error": float(np.quantile(pca_calibration_error, 0.995)),
        "Isolation Forest": float(np.quantile(if_calibration_score, 0.995)),
    }
    scores = pd.DataFrame(
        {
            "experiment": evaluation["experiment"].to_numpy(),
            "datetime": evaluation["datetime"].to_numpy(),
            "anomaly": evaluation["anomaly"].astype(int).to_numpy(),
            "PCA reconstruction error": pca_score,
            "Isolation Forest": if_score,
        }
    )
    return scores, thresholds


def evaluate(scores: pd.DataFrame, thresholds: dict[str, float]) -> pd.DataFrame:
    truth = scores["anomaly"]
    rows = []
    for model, threshold in thresholds.items():
        prediction = (scores[model] >= threshold).astype(int)
        true_positive = int(((prediction == 1) & (truth == 1)).sum())
        false_negative = int(((prediction == 0) & (truth == 1)).sum())
        false_positive = int(((prediction == 1) & (truth == 0)).sum())
        true_negative = int(((prediction == 0) & (truth == 0)).sum())
        rows.append(
            {
                "model": model,
                "threshold": threshold,
                "true_positive": true_positive,
                "false_negative": false_negative,
                "actual_anomaly_count": true_positive + false_negative,
                "recall_formula": f"{true_positive} / ({true_positive} + {false_negative})",
                "precision": precision_score(truth, prediction, zero_division=0),
                "recall": recall_score(truth, prediction, zero_division=0),
                "false_positive": false_positive,
                "true_negative": true_negative,
                "f1": f1_score(truth, prediction, zero_division=0),
                "roc_auc": roc_auc_score(truth, scores[model]),
                "pr_auc": average_precision_score(truth, scores[model]),
                "alert_rate": prediction.mean(),
            }
        )
    return pd.DataFrame(rows).sort_values("f1", ascending=False)


def save_example_plot(scores: pd.DataFrame, thresholds: dict[str, float], output_dir: Path) -> None:
    experiment = scores["experiment"].iloc[0]
    example = scores.loc[scores["experiment"] == experiment]
    fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True, constrained_layout=True)
    for axis, model in zip(axes, thresholds):
        axis.plot(example["datetime"], example[model], linewidth=0.8, label="Anomaly score")
        axis.axhline(thresholds[model], color="#dc2626", linestyle="--", label="Threshold")
        anomaly_times = example.loc[example["anomaly"] == 1, "datetime"]
        axis.scatter(anomaly_times, np.full(len(anomaly_times), axis.get_ylim()[1]), s=5, color="#f59e0b", label="True anomaly")
        axis.set_title(f"{model}: {experiment}")
        axis.legend(loc="upper left")
    fig.savefig(output_dir / "example_anomaly_scores.png", dpi=160)
    plt.close(fig)


def save_csv_visualizations(metrics: pd.DataFrame, scores: pd.DataFrame, output_dir: Path) -> None:
    metric_columns = ["precision", "recall", "f1", "roc_auc", "pr_auc", "alert_rate"]
    fig, axis = plt.subplots(figsize=(12, 6), constrained_layout=True)
    positions = np.arange(len(metric_columns))
    width = 0.35
    for index, (_, row) in enumerate(metrics.reset_index(drop=True).iterrows()):
        axis.bar(positions + (index - 0.5) * width, row[metric_columns], width, label=row["model"])
    axis.set_xticks(positions, [column.replace("_", " ").upper() for column in metric_columns])
    axis.set_ylim(0, 1.05)
    axis.set_ylabel("Score")
    axis.set_title("Anomaly Detection Model Metrics")
    axis.legend()
    fig.savefig(output_dir / "model_metric_comparison.png", dpi=160)
    plt.close(fig)

    models = [column for column in scores.columns if column not in {"experiment", "datetime", "anomaly"}]
    fig, axes = plt.subplots(1, len(models), figsize=(14, 5), constrained_layout=True)
    for axis, model in zip(np.atleast_1d(axes), models):
        normal_scores = scores.loc[scores["anomaly"].eq(0), model]
        anomaly_scores = scores.loc[scores["anomaly"].eq(1), model]
        axis.hist(normal_scores, bins=60, density=True, alpha=0.65, color="#0f766e", label="Normal label")
        axis.hist(anomaly_scores, bins=60, density=True, alpha=0.65, color="#dc2626", label="Anomaly label")
        axis.set_title(model)
        axis.set_xlabel("Anomaly score")
        axis.set_ylabel("Density")
        axis.legend()
    fig.suptitle("Anomaly Score Distribution by Ground-Truth Label", fontsize=15)
    fig.savefig(output_dir / "anomaly_score_distributions.png", dpi=160)
    plt.close(fig)


def save_confusion_matrices(scores: pd.DataFrame, thresholds: dict[str, float], output_dir: Path) -> None:
    models = list(thresholds)
    fig, axes = plt.subplots(1, len(models), figsize=(6 * len(models), 5), squeeze=False, constrained_layout=True)
    rows = []
    truth = scores["anomaly"]
    for axis, model in zip(axes.ravel(), models):
        prediction = (scores[model] >= thresholds[model]).astype(int)
        true_negative = int(((truth == 0) & (prediction == 0)).sum())
        false_positive = int(((truth == 0) & (prediction == 1)).sum())
        false_negative = int(((truth == 1) & (prediction == 0)).sum())
        true_positive = int(((truth == 1) & (prediction == 1)).sum())
        matrix = np.array([[true_negative, false_positive], [false_negative, true_positive]])
        image = axis.imshow(matrix, cmap="Blues")
        for row in range(2):
            for column in range(2):
                label = (("TN", "FP"), ("FN", "TP"))[row][column]
                axis.text(column, row, f"{label}\n{matrix[row, column]:,}", ha="center", va="center", fontsize=13)
        axis.set_xticks([0, 1], ["Predicted normal", "Predicted anomaly"])
        axis.set_yticks([0, 1], ["Actual normal", "Actual anomaly"])
        axis.set_title(model)
        fig.colorbar(image, ax=axis, shrink=0.8)
        rows.append(
            {
                "model": model,
                "true_negative": true_negative,
                "false_positive": false_positive,
                "false_negative": false_negative,
                "true_positive": true_positive,
            }
        )
    fig.suptitle("Model Confusion Matrices", fontsize=16)
    fig.savefig(output_dir / "model_confusion_matrices.png", dpi=160)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(output_dir / "model_confusion_matrices.csv", index=False)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Compare two unsupervised anomaly detectors on SKAB.")
    parser.add_argument("--data-dir", type=Path, default=root / "SKAB-master" / "data")
    parser.add_argument("--output-dir", type=Path, default=root / "outputs")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    normal = load_csv(args.data_dir / "anomaly-free" / "anomaly-free.csv")
    evaluation = collect_evaluation_data(args.data_dir)
    save_eda(normal, evaluation, args.output_dir)
    scores, thresholds = score_models(normal, evaluation)
    metrics = evaluate(scores, thresholds)
    metrics.to_csv(args.output_dir / "model_metrics.csv", index=False)
    scores.to_csv(args.output_dir / "anomaly_scores.csv", index=False)
    save_example_plot(scores, thresholds, args.output_dir)
    save_csv_visualizations(metrics, scores, args.output_dir)
    save_confusion_matrices(scores, thresholds, args.output_dir)
    print(metrics.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nOutputs saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
