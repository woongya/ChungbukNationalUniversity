"""Run the SKAB anomaly-detection workflow using rolling-statistics features."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

import skab_anomaly_detection as detector


def rolling_feature_columns(frame: pd.DataFrame) -> list[str]:
    return [
        column
        for column in frame.columns
        if column.endswith("_rolling_mean") or column.endswith("_rolling_variance")
    ]


def load_rolling_file(path: Path, feature_columns: list[str]) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if "datetime" in frame:
        frame["datetime"] = pd.to_datetime(frame["datetime"])
    else:
        # The older row-based rolling output stores observation_index, not datetime.
        # Convert it only for score-plot display; model features remain unchanged.
        frame["datetime"] = pd.to_datetime(frame["observation_index"], unit="s")
    # Early observations do not have a complete rolling window and cannot be model inputs.
    return frame.dropna(subset=feature_columns).copy()


def collect_evaluation_data(input_dir: Path, feature_columns: list[str]) -> pd.DataFrame:
    files = sorted(input_dir.glob("*_rolling_statistics.csv"))
    files = [path for path in files if path.name != "anomaly-free_rolling_statistics.csv"]
    frames = []
    for path in files:
        frame = load_rolling_file(path, feature_columns)
        frame["experiment"] = path.name.removesuffix("_rolling_statistics.csv")
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Compare PCA and Isolation Forest using rolling mean and variance features."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=project_root / "outputs" / "data_review" / "rolling_statistics_window_60",
        help="Directory produced by the rolling-statistics analysis script.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "outputs" / "detection_statistics_window_60",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    normal_path = args.input_dir / "anomaly-free_rolling_statistics.csv"
    raw_normal = pd.read_csv(normal_path)
    feature_columns = rolling_feature_columns(raw_normal)
    if not feature_columns:
        raise ValueError(f"No rolling-statistic feature columns found in: {normal_path}")

    normal = load_rolling_file(normal_path, feature_columns)
    evaluation = collect_evaluation_data(args.input_dir, feature_columns)

    # Reuse the exact preprocessing, models, threshold policy, metrics, and plots
    # from the raw-sensor workflow, substituting rolling statistics as the features.
    detector.SENSOR_COLUMNS = feature_columns
    detector.save_eda(normal, evaluation, args.output_dir)
    scores, thresholds = detector.score_models(normal, evaluation)
    metrics = detector.evaluate(scores, thresholds)
    metrics.to_csv(args.output_dir / "model_metrics.csv", index=False)
    scores.to_csv(args.output_dir / "anomaly_scores.csv", index=False)
    detector.save_example_plot(scores, thresholds, args.output_dir)
    detector.save_csv_visualizations(metrics, scores, args.output_dir)
    detector.save_confusion_matrices(scores, thresholds, args.output_dir)
    print(f"Features used ({len(feature_columns)}): {', '.join(feature_columns)}")
    print(metrics.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nOutputs saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
