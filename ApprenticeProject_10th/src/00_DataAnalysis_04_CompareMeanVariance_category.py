"""Compare normal and anomaly statistics separately for each SKAB category."""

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


def load_category(data_dir: Path, category: str) -> pd.DataFrame:
    frames = []
    for path in sorted((data_dir / category).glob("*.csv"), key=sort_key):
        frame = pd.read_csv(path, sep=";")
        frame["experiment"] = path.stem
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    data["state"] = np.where(data["anomaly"].eq(1), "Anomaly", "Normal")
    return data


def summarize(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for state, group in data.groupby("state", sort=False):
        for sensor in SENSORS:
            values = group[sensor]
            rows.append(
                {
                    "state": state,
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


def plot_bars(summary: pd.DataFrame, category: str, metric: str, output_path: Path) -> None:
    fig, axes = plt.subplots(4, 2, figsize=(16, 14), constrained_layout=True)
    rows = summary.pivot(index="sensor", columns="state", values=metric)
    for axis, sensor in zip(axes.ravel(), SENSORS):
        axis.bar(
            ["Normal", "Anomaly"],
            [rows.loc[sensor, "Normal"], rows.loc[sensor, "Anomaly"]],
            color=[COLORS["Normal"], COLORS["Anomaly"]],
        )
        axis.set_title(sensor)
        axis.set_ylabel(metric.capitalize())
    fig.suptitle(f"{category}: Sensor {metric.capitalize()} (Normal vs. Anomaly)", fontsize=16)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_ranges(summary: pd.DataFrame, category: str, output_path: Path) -> None:
    fig, axes = plt.subplots(4, 2, figsize=(16, 14), constrained_layout=True)
    rows = summary.set_index(["sensor", "state"])
    for axis, sensor in zip(axes.ravel(), SENSORS):
        for x, state in enumerate(("Normal", "Anomaly")):
            minimum, maximum = rows.loc[(sensor, state), ["minimum", "maximum"]]
            axis.vlines(x, minimum, maximum, color=COLORS[state], linewidth=5)
            axis.scatter(x, minimum, color=COLORS[state], marker="_", s=180)
            axis.scatter(x, maximum, color=COLORS[state], marker="_", s=180)
            axis.scatter(x, rows.loc[(sensor, state), "mean"], color="#111827", s=25, zorder=2)
        axis.set_xticks([0, 1], ["Normal", "Anomaly"])
        axis.set_title(sensor)
        axis.set_ylabel("Value (line: min-max, dot: mean)")
    fig.suptitle(f"{category}: Sensor Range (Normal vs. Anomaly)", fontsize=16)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    data_dir = project_root / "SKAB-master" / "data"
    output_dir = project_root / "outputs" / "data_review" / "statistics_by_category"
    output_dir.mkdir(parents=True, exist_ok=True)

    normal_data = pd.read_csv(data_dir / "anomaly-free" / "anomaly-free.csv", sep=";")
    normal_data[SENSORS].describe().T.to_csv(output_dir / "anomaly_free_sensor_statistics.csv")

    for category in ("valve1", "valve2", "other"):
        summary = summarize(load_category(data_dir, category))
        summary.to_csv(output_dir / f"{category}_sensor_statistics.csv", index=False)
        plot_bars(summary, category, "mean", output_dir / f"{category}_sensor_mean.png")
        plot_bars(summary, category, "variance", output_dir / f"{category}_sensor_variance.png")
        plot_ranges(summary, category, output_dir / f"{category}_sensor_range.png")
        print(f"Saved {category} statistics and graphs")


if __name__ == "__main__":
    main()
