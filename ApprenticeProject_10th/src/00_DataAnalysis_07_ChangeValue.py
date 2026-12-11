"""Plot first-order sensor changes across all SKAB experiment files."""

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


def input_files(data_dir: Path) -> list[Path]:
    files = [data_dir / "anomaly-free" / "anomaly-free.csv"]
    for category in ("valve1", "valve2", "other"):
        files.extend(sorted((data_dir / category).glob("*.csv"), key=sort_key))
    return files


def load_changes(data_dir: Path) -> tuple[pd.DataFrame, list[int]]:
    frames = []
    boundaries = []
    start = 0
    for path in input_files(data_dir):
        frame = pd.read_csv(path, sep=";")
        frame["anomaly"] = 0 if path.parent.name == "anomaly-free" else frame["anomaly"].astype(int)
        # Difference is calculated only inside one experiment, never across file boundaries.
        frame[SENSORS] = frame[SENSORS].diff()
        frame["global_index"] = range(start, start + len(frame))
        boundaries.append(start)
        start += len(frame)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True), boundaries


def plot_changes(data: pd.DataFrame, boundaries: list[int], output_path: Path) -> None:
    fig, axes = plt.subplots(4, 2, figsize=(20, 15), sharex=True, constrained_layout=True)
    anomaly = data["anomaly"].eq(1)
    for axis, sensor in zip(axes.ravel(), SENSORS):
        axis.plot(data["global_index"], data[sensor], color="#64748b", linewidth=0.35, label="Change from previous sample")
        axis.scatter(
            data.loc[anomaly, "global_index"],
            data.loc[anomaly, sensor],
            color="#dc2626",
            s=1.5,
            alpha=0.65,
            label="Labeled anomaly",
            zorder=2,
        )
        for boundary in boundaries[1:]:
            axis.axvline(boundary, color="#94a3b8", linewidth=0.4, alpha=0.45)
        axis.axhline(0, color="#111827", linewidth=0.5, alpha=0.6)
        axis.set_title(sensor)
        axis.set_ylabel("Change")
    axes[0, 0].legend(loc="upper right", markerscale=4)
    axes[-1, 0].set_xlabel("Global observation index (files concatenated in experiment order)")
    axes[-1, 1].set_xlabel("Global observation index (files concatenated in experiment order)")
    fig.suptitle("SKAB: First-Order Sensor Changes (red = anomaly label)", fontsize=16)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    output_dir = project_root / "outputs" / "data_review" / "change_values"
    output_dir.mkdir(parents=True, exist_ok=True)
    data, boundaries = load_changes(project_root / "SKAB-master" / "data")
    plot_changes(data, boundaries, output_dir / "all_sensor_change_values.png")
    data.to_csv(output_dir / "all_sensor_change_values.csv", index=False)
    print(f"Saved change-value graph and data to: {output_dir}")


if __name__ == "__main__":
    main()
