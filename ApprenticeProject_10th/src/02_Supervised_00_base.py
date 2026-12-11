"""File-level supervised anomaly-detection baseline using raw sensor values."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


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


def load_statistics_helpers():
    """Reuse the identical split, threshold, metric, and plotting policy."""
    path = Path(__file__).with_name("02_Supervised_01_statistics.py")
    spec = importlib.util.spec_from_file_location("supervised_statistics", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import shared helpers from: {path}")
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
        frame["anomaly"] = 0 if category == "normal" else frame["anomaly"].astype(int)
        frame["experiment"] = experiment
        frame["category"] = category
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Train supervised baselines on raw SKAB sensor features.")
    parser.add_argument("--data-dir", type=Path, default=project_root / "SKAB-master" / "data")
    parser.add_argument("--output-dir", type=Path, default=project_root / "outputs" / "supervised_base_raw")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    helpers = load_statistics_helpers()
    data = load_raw_dataset(args.data_dir)
    split_table = helpers.split_experiments(data)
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
        model.fit(train[SENSORS], train["anomaly"])
        validation_probability = model.predict_proba(validation[SENSORS])[:, 1]
        threshold = helpers.best_f1_threshold(validation["anomaly"], validation_probability)
        test_probability = model.predict_proba(test[SENSORS])[:, 1]
        metrics.append(helpers.evaluate_model(name, test["anomaly"], test_probability, threshold))
        test_scores[f"{name}_probability"] = test_probability
        test_scores[f"{name}_prediction"] = (test_probability >= threshold).astype(int)

    metrics_frame = pd.DataFrame(metrics).sort_values("f1", ascending=False)
    metrics_frame.to_csv(args.output_dir / "model_metrics.csv", index=False)
    test_scores.to_csv(args.output_dir / "test_predictions.csv", index=False)
    helpers.save_plots(metrics_frame, args.output_dir)
    print(f"Features used ({len(SENSORS)}): {', '.join(SENSORS)}")
    print("\nFile-level split counts:")
    print(split_table.groupby(["split", "category"]).size().unstack(fill_value=0).to_string())
    print("\nTest metrics:")
    print(metrics_frame.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nOutputs saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
