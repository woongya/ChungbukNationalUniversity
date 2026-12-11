"""Save mean, variance, and range comparisons for every file-sensor pair."""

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


def state_statistics(frame: pd.DataFrame, sensor: str) -> pd.DataFrame:
    frame = frame.copy()
    frame["state"] = np.where(frame["anomaly"].eq(1), "Anomaly", "Normal")
    return (
        frame.groupby("state")[sensor]
        .agg(count="count", mean="mean", variance="var", minimum="min", maximum="max")
        .reindex(["Normal", "Anomaly"])
    )


def plot_sensor(stats: pd.DataFrame, file_name: str, sensor: str, output_path: Path) -> None:
    states = ["Normal", "Anomaly"]
    colors = [COLORS[state] for state in states]
    fig, axes = plt.subplots(3, 1, figsize=(6, 10), constrained_layout=True)

    axes[0].bar(states, stats["mean"], color=colors)
    axes[0].set_title("Mean")
    axes[0].set_ylabel(sensor)

    axes[1].bar(states, stats["variance"], color=colors)
    axes[1].set_title("Variance")
    axes[1].set_ylabel(sensor + " variance")

    for x, state in enumerate(states):
        values = stats.loc[state]
        axes[2].vlines(x, values["minimum"], values["maximum"], color=COLORS[state], linewidth=6)
        axes[2].scatter(x, values["minimum"], color=COLORS[state], marker="_", s=200)
        axes[2].scatter(x, values["maximum"], color=COLORS[state], marker="_", s=200)
        axes[2].scatter(x, values["mean"], color="#111827", s=30, zorder=2)
    axes[2].set_xticks([0, 1], states)
    axes[2].set_title("Range")
    axes[2].set_ylabel("Value (line: min-max, dot: mean)")

    fig.suptitle(f"{file_name}: {sensor}", fontsize=14)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    data_dir = project_root / "SKAB-master" / "data"
    output_dir = project_root / "outputs" / "data_review" / "statistics_by_file_sensor"
    output_dir.mkdir(parents=True, exist_ok=True)

    image_count = 0
    for category in ("valve1", "valve2", "other"):
        for path in sorted((data_dir / category).glob("*.csv"), key=sort_key):
            frame = pd.read_csv(path, sep=";")
            file_name = f"{category}_{path.stem}"
            file_output_dir = output_dir / category / path.stem
            file_output_dir.mkdir(parents=True, exist_ok=True)
            for sensor in SENSORS:
                output_path = file_output_dir / f"{sensor}.png"
                if output_path.exists():
                    continue
                stats = state_statistics(frame, sensor)
                plot_sensor(stats, file_name, sensor, output_path)
                image_count += 1
    print(f"Saved {image_count} new file-sensor comparison images to: {output_dir}")


if __name__ == "__main__":
    main()
