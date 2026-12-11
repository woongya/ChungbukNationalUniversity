"""Plot every SKAB observation to inspect the raw multivariate time series."""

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


def load_all_data(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    files = [data_dir / "anomaly-free" / "anomaly-free.csv"]
    files.extend(
        sorted((data_dir / group).glob("*.csv"), key=sort_key)
        for group in ("valve1", "valve2", "other")
    )
    # Flatten the three sorted experiment-file lists.
    experiment_files = [path for group_files in files[1:] for path in group_files]
    frames: list[pd.DataFrame] = []
    segments: list[dict[str, object]] = []
    start = 0

    for path in [files[0], *experiment_files]:
        frame = pd.read_csv(path, sep=";")
        is_normal_file = path.parent.name == "anomaly-free"
        frame["anomaly"] = 0 if is_normal_file else frame["anomaly"].astype(int)
        frame["source"] = "normal" if is_normal_file else f"{path.parent.name}/{path.stem}"
        frame["global_index"] = range(start, start + len(frame))
        segments.append(
            {
                "source": frame["source"].iat[0],
                "start_index": start,
                "end_index": start + len(frame) - 1,
                "rows": len(frame),
                "anomaly_rows": int(frame["anomaly"].sum()),
            }
        )
        start += len(frame)
        frames.append(frame)

    return pd.concat(frames, ignore_index=True), pd.DataFrame(segments)


def plot_all_sensors(data: pd.DataFrame, segments: pd.DataFrame, output_path: Path) -> None:
    fig, axes = plt.subplots(4, 2, figsize=(20, 15), sharex=True, constrained_layout=True)
    anomaly = data["anomaly"].eq(1)

    for axis, sensor in zip(axes.ravel(), SENSORS):
        axis.plot(data["global_index"], data[sensor], color="#64748b", linewidth=0.35, label="Sensor value")
        axis.scatter(
            data.loc[anomaly, "global_index"],
            data.loc[anomaly, sensor],
            color="#dc2626",
            s=1.5,
            alpha=0.65,
            label="Labeled anomaly",
            zorder=2,
        )
        for boundary in segments["start_index"].iloc[1:]:
            axis.axvline(boundary, color="#94a3b8", linewidth=0.4, alpha=0.45)
        axis.set_title(sensor)
        axis.set_ylabel("Measured value")

    axes[0, 0].legend(loc="upper right", markerscale=4)
    axes[-1, 0].set_xlabel("Global observation index (files concatenated in experiment order)")
    axes[-1, 1].set_xlabel("Global observation index (files concatenated in experiment order)")
    fig.suptitle(
        "SKAB: All Raw Sensor Measurements (red = anomaly label, vertical line = experiment boundary)",
        fontsize=16,
    )
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    data_dir = project_root / "SKAB-master" / "data"
    output_dir = project_root / "outputs" / "data_review"
    output_dir.mkdir(parents=True, exist_ok=True)

    data, segments = load_all_data(data_dir)
    plot_all_sensors(data, segments, output_dir / "all_sensor_timeseries.png")
    segments.to_csv(output_dir / "experiment_segments.csv", index=False)
    print(f"Total rows: {len(data):,}")
    print(f"Sensor columns: {len(SENSORS)}")
    print(f"Anomaly rows: {int(data['anomaly'].sum()):,} ({data['anomaly'].mean():.2%})")
    print(f"Saved graph: {output_dir / 'all_sensor_timeseries.png'}")


if __name__ == "__main__":
    main()
