"""Compare one sensor across all experiments in each SKAB file category."""

from __future__ import annotations

from math import ceil
from pathlib import Path

import matplotlib.pyplot as plt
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
def sort_key(path: Path) -> int:
    return int(path.stem) if path.stem.isdigit() else -1


def load_experiments(data_dir: Path) -> dict[str, list[tuple[str, pd.DataFrame]]]:
    paths_by_category = {
        "normal": [data_dir / "anomaly-free" / "anomaly-free.csv"],
        "valve1": sorted((data_dir / "valve1").glob("*.csv"), key=sort_key),
        "valve2": sorted((data_dir / "valve2").glob("*.csv"), key=sort_key),
        "other": sorted((data_dir / "other").glob("*.csv"), key=sort_key),
    }
    experiments_by_category = {}
    for category, paths in paths_by_category.items():
        experiments = []
        for path in paths:
            frame = pd.read_csv(path, sep=";")
            frame["datetime"] = pd.to_datetime(frame["datetime"])
            frame["anomaly"] = 0 if category == "normal" else frame["anomaly"].astype(int)
            experiments.append((path.stem if category != "normal" else "anomaly-free", frame))
        experiments_by_category[category] = experiments
    return experiments_by_category


def plot_sensor_category(
    sensor: str, category: str, experiments: list[tuple[str, pd.DataFrame]], output_dir: Path
) -> None:
    columns = min(4, len(experiments))
    rows = ceil(len(experiments) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(5 * columns, 3.8 * rows), squeeze=False, constrained_layout=True)
    for axis, (name, frame) in zip(axes.ravel(), experiments):
        anomaly = frame["anomaly"].eq(1)
        axis.plot(frame["datetime"], frame[sensor], color="#64748b", linewidth=0.7, label="Sensor value")
        if anomaly.any():
            axis.scatter(
                frame.loc[anomaly, "datetime"],
                frame.loc[anomaly, sensor],
                color="#dc2626",
                s=7,
                alpha=0.7,
                label="Labeled anomaly",
                zorder=2,
            )
        axis.set_title(f"{category}/{name}" if category != "normal" else "normal")
        axis.set_ylabel(sensor)
        axis.tick_params(axis="x", labelrotation=25, labelsize=8)

    for axis in axes.ravel()[len(experiments):]:
        axis.set_visible(False)
    axes[0, 0].legend(loc="upper right")
    fig.suptitle(f"SKAB {sensor}: {category} Experiments ({len(experiments)} files)", fontsize=16)
    safe_sensor = sensor.replace(" ", "_")
    fig.savefig(output_dir / f"{safe_sensor}_{category}.png", dpi=180)
    plt.close(fig)


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    data_dir = project_root / "SKAB-master" / "data"
    output_dir = project_root / "outputs" / "data_review" / "by_sensor_category"
    output_dir.mkdir(parents=True, exist_ok=True)
    experiments_by_category = load_experiments(data_dir)

    for sensor in SENSORS:
        for category, experiments in experiments_by_category.items():
            plot_sensor_category(sensor, category, experiments, output_dir)
        print(f"Saved {sensor} category comparison images")


if __name__ == "__main__":
    main()
