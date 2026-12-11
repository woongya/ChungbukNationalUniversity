"""Compare mean, variance, and value range between normal and anomaly labels."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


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
COLORS = {"Normal": "#0f766e", "Anomaly": "#dc2626"}


def sort_key(path: Path) -> int:
    return int(path.stem) if path.stem.isdigit() else -1


def load_labeled_data(data_dir: Path) -> pd.DataFrame:
    frames = []
    for group in ("valve1", "valve2", "other"):
        for path in sorted((data_dir / group).glob("*.csv"), key=sort_key):
            frame = pd.read_csv(path, sep=";")
            frame["experiment"] = f"{group}/{path.stem}"
            frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    data["state"] = np.where(data["anomaly"].eq(1), "Anomaly", "Normal")
    return data


def make_summary(data: pd.DataFrame, group_columns: list[str]) -> pd.DataFrame:
    rows = []
    for keys, group in data.groupby(group_columns, sort=False):
        keys = (keys,) if isinstance(keys, str) else keys
        key_values = dict(zip(group_columns, keys))
        for sensor in SENSORS:
            values = group[sensor]
            rows.append(
                {
                    **key_values,
                    "sensor": sensor,
                    "count": len(values),
                    "mean": values.mean(),
                    "variance": values.var(ddof=1),
                    "minimum": values.min(),
                    "maximum": values.max(),
                    "range": values.max() - values.min(),
                }
            )
    return pd.DataFrame(rows)


def plot_mean(summary: pd.DataFrame, output_path: Path) -> None:
    fig, axes = plt.subplots(4, 2, figsize=(16, 14), constrained_layout=True)
    for axis, sensor in zip(axes.ravel(), SENSORS):
        rows = summary.loc[summary["sensor"].eq(sensor)].set_index("state")
        states = ["Normal", "Anomaly"]
        axis.bar(states, [rows.loc[state, "mean"] for state in states], color=[COLORS[state] for state in states])
        axis.set_title(sensor)
        axis.set_ylabel("Mean")
    fig.suptitle("Sensor Mean: Normal vs. Anomaly", fontsize=16)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_variance(summary: pd.DataFrame, output_path: Path) -> None:
    fig, axes = plt.subplots(4, 2, figsize=(16, 14), constrained_layout=True)
    for axis, sensor in zip(axes.ravel(), SENSORS):
        rows = summary.loc[summary["sensor"].eq(sensor)].set_index("state")
        states = ["Normal", "Anomaly"]
        axis.bar(states, [rows.loc[state, "variance"] for state in states], color=[COLORS[state] for state in states])
        axis.set_title(sensor)
        axis.set_ylabel("Variance")
    fig.suptitle("Sensor Variance: Normal vs. Anomaly", fontsize=16)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_range(summary: pd.DataFrame, output_path: Path) -> None:
    fig, axes = plt.subplots(4, 2, figsize=(16, 14), constrained_layout=True)
    for axis, sensor in zip(axes.ravel(), SENSORS):
        rows = summary.loc[summary["sensor"].eq(sensor)].set_index("state")
        for x, state in enumerate(("Normal", "Anomaly")):
            minimum, maximum = rows.loc[state, ["minimum", "maximum"]]
            axis.vlines(x, minimum, maximum, color=COLORS[state], linewidth=5)
            axis.scatter(x, minimum, color=COLORS[state], marker="_", s=180, zorder=2)
            axis.scatter(x, maximum, color=COLORS[state], marker="_", s=180, zorder=2)
            axis.scatter(x, rows.loc[state, "mean"], color="#111827", s=25, zorder=3)
        axis.set_xticks([0, 1], ["Normal", "Anomaly"])
        axis.set_title(sensor)
        axis.set_ylabel("Value (line: min-max, dot: mean)")
    fig.suptitle("Sensor Value Range: Normal vs. Anomaly", fontsize=16)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    data = load_labeled_data(project_root / "SKAB-master" / "data")
    output_dir = project_root / "outputs" / "data_review" / "statistics"
    output_dir.mkdir(parents=True, exist_ok=True)

    overall = make_summary(data, ["state"])
    by_experiment = make_summary(data, ["experiment", "state"])
    overall.to_csv(output_dir / "sensor_statistics_normal_vs_anomaly.csv", index=False)
    by_experiment.to_csv(output_dir / "sensor_statistics_by_experiment.csv", index=False)
    plot_mean(overall, output_dir / "sensor_mean_normal_vs_anomaly.png")
    plot_variance(overall, output_dir / "sensor_variance_normal_vs_anomaly.png")
    plot_range(overall, output_dir / "sensor_range_normal_vs_anomaly.png")
    print(f"Saved statistics and graphs to: {output_dir}")


if __name__ == "__main__":
    main()
