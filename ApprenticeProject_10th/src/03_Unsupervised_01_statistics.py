"""File-level unsupervised anomaly detection using rolling-statistics features."""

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


RANDOM_STATE = 42


def load_supervised_helpers():
    path = Path(__file__).with_name("02_Supervised_01_statistics.py")
    spec = importlib.util.spec_from_file_location("supervised_statistics", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import file-split helper from: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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
    features = rolling_feature_columns(pd.read_csv(files[0]))
    if not features:
        raise ValueError("No rolling mean/variance columns were found.")

    frames = []
    for path in files:
        frame = pd.read_csv(path)
        name = path.name.removesuffix("_rolling_statistics.csv")
        # The older rolling output is row-based and has no timestamp. This is
        # only a display axis for plots; the model uses rolling-statistic features.
        frame["datetime"] = pd.to_datetime(frame["observation_index"], unit="s")
        frame["experiment"] = name
        frame["category"] = experiment_category(name)
        frames.append(frame.dropna(subset=features))
    return pd.concat(frames, ignore_index=True), features


def score_models(
    train_normal: pd.DataFrame, validation_normal: pd.DataFrame, test: pd.DataFrame, features: list[str]
) -> tuple[pd.DataFrame, dict[str, float]]:
    scaler = StandardScaler().fit(train_normal[features])
    x_train = scaler.transform(train_normal[features])
    x_validation = scaler.transform(validation_normal[features])
    x_test = scaler.transform(test[features])

    pca = PCA(n_components=0.95, random_state=RANDOM_STATE).fit(x_train)
    pca_validation = np.mean((x_validation - pca.inverse_transform(pca.transform(x_validation))) ** 2, axis=1)
    pca_test = np.mean((x_test - pca.inverse_transform(pca.transform(x_test))) ** 2, axis=1)

    forest = IsolationForest(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1).fit(x_train)
    forest_validation = -forest.score_samples(x_validation)
    forest_test = -forest.score_samples(x_test)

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
    parser = argparse.ArgumentParser(description="Train unsupervised models on rolling-statistics features.")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=project_root / "outputs" / "data_review" / "rolling_statistics_window_60",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "outputs" / "unsupervised_statistics_window_60",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    helpers = load_supervised_helpers()
    data, features = load_dataset(args.input_dir)
    split_table = helpers.split_experiments(data)
    data = data.merge(split_table[["experiment", "split"]], on="experiment", how="inner")
    split_table.to_csv(args.output_dir / "experiment_split.csv", index=False)

    train_normal = data.loc[data["split"].eq("train") & data["anomaly"].eq(0)]
    validation_normal = data.loc[data["split"].eq("validation") & data["anomaly"].eq(0)]
    test = data.loc[data["split"].eq("test")]
    detector.SENSOR_COLUMNS = features
    detector.save_eda(train_normal, test, args.output_dir)
    scores, thresholds = score_models(train_normal, validation_normal, test, features)
    metrics = detector.evaluate(scores, thresholds)
    metrics.to_csv(args.output_dir / "model_metrics.csv", index=False)
    scores.to_csv(args.output_dir / "test_anomaly_scores.csv", index=False)
    detector.save_example_plot(scores, thresholds, args.output_dir)
    detector.save_csv_visualizations(metrics, scores, args.output_dir)
    detector.save_confusion_matrices(scores, thresholds, args.output_dir)
    print(f"Features used ({len(features)}): {', '.join(features)}")
    print(f"Normal rows used for unsupervised training: {len(train_normal):,}")
    print(f"Normal rows used to calibrate thresholds: {len(validation_normal):,}")
    print("\nTest metrics:")
    print(metrics.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nOutputs saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
