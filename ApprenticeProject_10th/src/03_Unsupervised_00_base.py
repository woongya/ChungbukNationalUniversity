"""File-level unsupervised anomaly-detection baseline using raw SKAB sensors."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

import skab_anomaly_detection as detector


SENSORS = [
    "Accelerometer1RMS",
    "Accelerometer2RMS",
    "Current",
    "Pressure",
    "Temperature",
    "Thermocouple",
    "Voltage",
    "Volume Flow RateRMS",
]
RANDOM_STATE = 42


def load_supervised_helpers():
    path = Path(__file__).with_name("02_Supervised_01_statistics.py")
    spec = importlib.util.spec_from_file_location("supervised_statistics", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import file-split helper from: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sort_key(path: Path) -> int:
    return int(path.stem) if path.stem.isdigit() else -1


def load_raw_dataset(data_dir: Path) -> pd.DataFrame:
    files = [("normal", data_dir / "anomaly-free" / "anomaly-free.csv", "anomaly-free")]
    for category in ("valve1", "valve2", "other"):
        files.extend((category, path, f"{category}_{path.stem}") for path in sorted((data_dir / category).glob("*.csv"), key=sort_key))
    frames = []
    for category, path, experiment in files:
        frame = pd.read_csv(path, sep=";")
        frame["datetime"] = pd.to_datetime(frame["datetime"])
        frame["anomaly"] = 0 if category == "normal" else frame["anomaly"].astype(int)
        frame["experiment"] = experiment
        frame["category"] = category
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def score_models(train_normal: pd.DataFrame, validation_normal: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    scaler = StandardScaler().fit(train_normal[SENSORS])
    x_train = scaler.transform(train_normal[SENSORS])
    x_validation = scaler.transform(validation_normal[SENSORS])
    x_test = scaler.transform(test[SENSORS])

    pca = PCA(n_components=0.95, random_state=RANDOM_STATE).fit(x_train)
    pca_validation = np.mean((x_validation - pca.inverse_transform(pca.transform(x_validation))) ** 2, axis=1)
    pca_test = np.mean((x_test - pca.inverse_transform(pca.transform(x_test))) ** 2, axis=1)

    isolation_forest = IsolationForest(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1).fit(x_train)
    forest_validation = -isolation_forest.score_samples(x_validation)
    forest_test = -isolation_forest.score_samples(x_test)

    thresholds = {
        "PCA reconstruction error": float(np.quantile(pca_validation, 0.995)),
        "Isolation Forest": float(np.quantile(forest_validation, 0.995)),
    }
    scores = test[["experiment", "datetime", "anomaly"]].copy()
    scores["PCA reconstruction error"] = pca_test
    scores["Isolation Forest"] = forest_test
    return scores, thresholds


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Train unsupervised baselines on raw SKAB sensor features.")
    parser.add_argument("--data-dir", type=Path, default=project_root / "SKAB-master" / "data")
    parser.add_argument("--output-dir", type=Path, default=project_root / "outputs" / "unsupervised_base_raw")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    helpers = load_supervised_helpers()
    data = load_raw_dataset(args.data_dir)
    split_table = helpers.split_experiments(data)
    data = data.merge(split_table[["experiment", "split"]], on="experiment", how="inner")
    split_table.to_csv(args.output_dir / "experiment_split.csv", index=False)

    train_normal = data.loc[data["split"].eq("train") & data["anomaly"].eq(0)]
    validation_normal = data.loc[data["split"].eq("validation") & data["anomaly"].eq(0)]
    test = data.loc[data["split"].eq("test")]
    detector.SENSOR_COLUMNS = SENSORS
    detector.save_eda(train_normal, test, args.output_dir)
    scores, thresholds = score_models(train_normal, validation_normal, test)
    metrics = detector.evaluate(scores, thresholds)
    metrics.to_csv(args.output_dir / "model_metrics.csv", index=False)
    scores.to_csv(args.output_dir / "test_anomaly_scores.csv", index=False)
    detector.save_example_plot(scores, thresholds, args.output_dir)
    detector.save_csv_visualizations(metrics, scores, args.output_dir)
    detector.save_confusion_matrices(scores, thresholds, args.output_dir)
    print(f"Normal rows used for unsupervised training: {len(train_normal):,}")
    print(f"Normal rows used to calibrate thresholds: {len(validation_normal):,}")
    print("\nTest metrics:")
    print(metrics.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nOutputs saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
