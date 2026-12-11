"""Save one raw-sensor plot per SKAB experiment file."""

from __future__ import annotations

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


def experiment_files(data_dir: Path) -> list[Path]:
    files = [data_dir / "anomaly-free" / "anomaly-free.csv"]
    for group in ("valve1", "valve2", "other"):
        files.extend(sorted((data_dir / group).glob("*.csv"), key=sort_key))
    return files


def plot_experiment(path: Path, output_dir: Path) -> None:
    frame = pd.read_csv(path, sep=";")
    frame["datetime"] = pd.to_datetime(frame["datetime"])
    name = "normal" if path.parent.name == "anomaly-free" else f"{path.parent.name}_{path.stem}"
    anomaly = pd.Series(False, index=frame.index) if name == "normal" else frame["anomaly"].eq(1)

    fig, axes = plt.subplots(4, 2, figsize=(20, 15), sharex=True, constrained_layout=True)
    for axis, sensor in zip(axes.ravel(), SENSORS):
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
        axis.set_title(sensor)
        axis.set_ylabel("Measured value")

    axes[0, 0].legend(loc="upper right")
    axes[-1, 0].set_xlabel("Timestamp")
    axes[-1, 1].set_xlabel("Timestamp")
    fig.suptitle(f"SKAB Raw Sensor Measurements: {name}", fontsize=16)
    fig.savefig(output_dir / f"{name}.png", dpi=180)
    plt.close(fig)


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    data_dir = project_root / "SKAB-master" / "data"
    output_dir = project_root / "outputs" / "data_review" / "by_experiment"
    output_dir.mkdir(parents=True, exist_ok=True)

    files = experiment_files(data_dir)
    for index, path in enumerate(files, start=1):
        plot_experiment(path, output_dir)
        print(f"[{index}/{len(files)}] Saved: {path.parent.name}/{path.name}")


if __name__ == "__main__":
    main()
