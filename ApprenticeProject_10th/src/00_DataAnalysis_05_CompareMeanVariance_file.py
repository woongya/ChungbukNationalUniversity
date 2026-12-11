"""Compare normal and anomaly statistics within every individual SKAB CSV file."""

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


def summarize(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["state"] = np.where(frame["anomaly"].eq(1), "Anomaly", "Normal")
    rows = []
    for state, group in frame.groupby("state", sort=False):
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


def plot_metric(summary: pd.DataFrame, name: str, metric: str, output_path: Path) -> None:
    rows = summary.set_index(["sensor", "state"])
    fig, axes = plt.subplots(1, 8, figsize=(28, 4.5), constrained_layout=True)
    for column, sensor in enumerate(SENSORS):
        normal = rows.loc[(sensor, "Normal")]
        anomaly = rows.loc[(sensor, "Anomaly")]
        states = ["Normal", "Anomaly"]
        colors = [COLORS[state] for state in states]

        axis = axes[column]
        axis.set_title(sensor, fontsize=10)
        if metric == "range":
            for x, (state, values) in enumerate((("Normal", normal), ("Anomaly", anomaly))):
                axis.vlines(x, values["minimum"], values["maximum"], color=COLORS[state], linewidth=5)
                axis.scatter(x, values["minimum"], color=COLORS[state], marker="_", s=120)
                axis.scatter(x, values["maximum"], color=COLORS[state], marker="_", s=120)
                axis.scatter(x, values["mean"], color="#111827", s=18, zorder=2)
            axis.set_ylabel("Value (line: min-max, dot: mean)" if column == 0 else "")
        else:
            axis.bar(states, [normal[metric], anomaly[metric]], color=colors)
            axis.set_ylabel(metric.capitalize() if column == 0 else "")
        axis.set_xticks([0, 1], states)
        axis.tick_params(axis="x", labelrotation=25, labelsize=8)

    fig.suptitle(f"SKAB {name}: {metric.capitalize()} by Sensor (Normal vs. Anomaly)", fontsize=16)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    data_dir = project_root / "SKAB-master" / "data"
    output_dir = project_root / "outputs" / "data_review" / "statistics_by_file" / "split_metrics"
    output_dir.mkdir(parents=True, exist_ok=True)

    normal = pd.read_csv(data_dir / "anomaly-free" / "anomaly-free.csv", sep=";")
    normal[SENSORS].describe().T.to_csv(output_dir / "anomaly_free_sensor_statistics.csv")

    total = 0
    for category in ("valve1", "valve2", "other"):
        for path in sorted((data_dir / category).glob("*.csv"), key=sort_key):
            frame = pd.read_csv(path, sep=";")
            name = f"{category}_{path.stem}"
            summary = summarize(frame)
            summary.to_csv(output_dir / f"{name}_statistics.csv", index=False)
            for metric in ("mean", "variance", "range"):
                plot_metric(summary, name, metric, output_dir / f"{name}_{metric}.png")
            total += 1
    print(f"Saved {total * 3} split per-file statistics images and CSV files to: {output_dir}")


if __name__ == "__main__":
    main()
