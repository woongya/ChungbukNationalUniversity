"""Visualize per-file rolling mean and variance with a time-based window."""

from __future__ import annotations

import argparse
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
# Change this value to set the default rolling-window duration in seconds.
DEFAULT_WINDOW_SECONDS = 60


def sort_key(path: Path) -> int:
    return int(path.stem) if path.stem.isdigit() else -1


def input_files(data_dir: Path) -> list[tuple[str, Path]]:
    files = [("normal", data_dir / "anomaly-free" / "anomaly-free.csv")]
    for category in ("valve1", "valve2", "other"):
        files.extend((category, path) for path in sorted((data_dir / category).glob("*.csv"), key=sort_key))
    return files


def anomaly_intervals(timestamps: pd.Series, anomaly: pd.Series) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    intervals = []
    start = None
    previous_timestamp = None
    for timestamp, is_anomaly in zip(timestamps, anomaly):
        if is_anomaly and start is None:
            start = timestamp
        elif not is_anomaly and start is not None:
            intervals.append((start, previous_timestamp))
            start = None
        previous_timestamp = timestamp
    if start is not None:
        intervals.append((start, timestamps.iloc[-1]))
    return intervals


def plot_rolling_statistics(frame: pd.DataFrame, name: str, window_seconds: int, output_path: Path) -> pd.DataFrame:
    timestamps = pd.to_datetime(frame["datetime"])
    time_indexed_sensors = frame.assign(datetime=timestamps).set_index("datetime")[SENSORS]
    window = f"{window_seconds}s"
    # Each statistic uses only observations whose timestamp is within the preceding window duration.
    rolling_mean = time_indexed_sensors.rolling(window=window, closed="both").mean()
    rolling_variance = time_indexed_sensors.rolling(window=window, closed="both").var()
    intervals = anomaly_intervals(timestamps, frame["anomaly"].eq(1))
    x = timestamps

    fig, axes = plt.subplots(4, 2, figsize=(20, 15), sharex=True, constrained_layout=True)
    for axis, sensor in zip(axes.ravel(), SENSORS):
        for start, end in intervals:
            axis.axvspan(start, end, color="#fecaca", alpha=0.5, zorder=0)
        mean_line = axis.plot(x, rolling_mean[sensor], color="#2563eb", linewidth=0.8, label="Rolling mean")
        axis.set_title(sensor)
        axis.set_ylabel("Mean", color="#2563eb")
        axis.tick_params(axis="y", labelcolor="#2563eb")

        variance_axis = axis.twinx()
        variance_line = variance_axis.plot(x, rolling_variance[sensor], color="#ea580c", linewidth=0.7, alpha=0.85, label="Rolling variance")
        variance_axis.set_ylabel("Variance", color="#ea580c")
        variance_axis.tick_params(axis="y", labelcolor="#ea580c")
        if sensor == SENSORS[0]:
            axis.legend(mean_line + variance_line, ["Rolling mean", "Rolling variance"], loc="upper left")

    axes[-1, 0].set_xlabel("Timestamp")
    axes[-1, 1].set_xlabel("Timestamp")
    fig.suptitle(f"SKAB {name}: Rolling Mean and Variance (window = {window_seconds} seconds)", fontsize=16)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)

    result = pd.DataFrame({"datetime": x, "anomaly": frame["anomaly"]})
    for sensor in SENSORS:
        result[f"{sensor}_rolling_mean"] = rolling_mean[sensor].to_numpy()
        result[f"{sensor}_rolling_variance"] = rolling_variance[sensor].to_numpy()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot rolling mean and variance for every SKAB CSV file.")
    parser.add_argument(
        "--window-seconds",
        type=int,
        default=DEFAULT_WINDOW_SECONDS,
        help=f"Rolling window duration in seconds (default: {DEFAULT_WINDOW_SECONDS}).",
    )
    args = parser.parse_args()
    if args.window_seconds < 1:
        raise ValueError("--window-seconds must be at least 1.")

    project_root = Path(__file__).resolve().parents[1]
    data_dir = project_root / "SKAB-master" / "data"
    output_dir = project_root / "outputs" / "data_review" / f"rolling_statistics_{args.window_seconds}_seconds"
    output_dir.mkdir(parents=True, exist_ok=True)

    for category, path in input_files(data_dir):
        frame = pd.read_csv(path, sep=";")
        frame["anomaly"] = 0 if category == "normal" else frame["anomaly"].astype(int)
        name = "anomaly-free" if category == "normal" else f"{category}_{path.stem}"
        result = plot_rolling_statistics(frame, name, args.window_seconds, output_dir / f"{name}.png")
        result.to_csv(output_dir / f"{name}_rolling_statistics.csv", index=False)
        print(f"Saved: {name}")

    print(f"\nWindow duration: {args.window_seconds} seconds")
    print(f"Output directory: {output_dir}")


if __name__ == "__main__":
    main()
