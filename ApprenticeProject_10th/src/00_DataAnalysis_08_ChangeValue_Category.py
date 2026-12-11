"""Plot first-order sensor changes separately for each SKAB category."""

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


def category_files(data_dir: Path, category: str) -> list[Path]:
    if category == "normal":
        return [data_dir / "anomaly-free" / "anomaly-free.csv"]
    return sorted((data_dir / category).glob("*.csv"), key=sort_key)


def load_category_changes(data_dir: Path, category: str) -> tuple[pd.DataFrame, list[int]]:
    frames = []
    boundaries = []
    start = 0
    for path in category_files(data_dir, category):
        frame = pd.read_csv(path, sep=";")
        frame["anomaly"] = 0 if category == "normal" else frame["anomaly"].astype(int)
        # Preserve experiment independence: do not calculate changes across CSV boundaries.
        frame[SENSORS] = frame[SENSORS].diff()
        frame["global_index"] = range(start, start + len(frame))
        boundaries.append(start)
        start += len(frame)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True), boundaries


def load_file_changes(path: Path, category: str) -> pd.DataFrame:
    frame = pd.read_csv(path, sep=";")
    frame["anomaly"] = 0 if category == "normal" else frame["anomaly"].astype(int)
    frame[SENSORS] = frame[SENSORS].diff()
    frame["global_index"] = range(len(frame))
    return frame


def plot_category(data: pd.DataFrame, boundaries: list[int], category: str, output_path: Path) -> None:
    fig, axes = plt.subplots(4, 2, figsize=(20, 15), sharex=True, constrained_layout=True)
    anomaly = data["anomaly"].eq(1)
    for axis, sensor in zip(axes.ravel(), SENSORS):
        axis.plot(data["global_index"], data[sensor], color="#64748b", linewidth=0.35, label="Change from previous sample")
        if anomaly.any():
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
            axis.axvline(boundary, color="#94a3b8", linewidth=0.5, alpha=0.55)
        axis.axhline(0, color="#111827", linewidth=0.5, alpha=0.6)
        axis.set_title(sensor)
        axis.set_ylabel("Change")
    axes[0, 0].legend(loc="upper right", markerscale=4)
    axes[-1, 0].set_xlabel("Observation index within category")
    axes[-1, 1].set_xlabel("Observation index within category")
    fig.suptitle(f"SKAB: First-Order Sensor Changes - {category}", fontsize=16)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    data_dir = project_root / "SKAB-master" / "data"
    output_dir = project_root / "outputs" / "data_review" / "change_values_by_category"
    output_dir.mkdir(parents=True, exist_ok=True)

    for category in ("normal", "valve1", "valve2", "other"):
        data, boundaries = load_category_changes(data_dir, category)
        plot_category(data, boundaries, category, output_dir / f"{category}_change_values.png")
        data.to_csv(output_dir / f"{category}_change_values.csv", index=False)
        print(f"Saved {category} change-value graph and data")

    by_file_dir = output_dir / "by_file"
    for category in ("normal", "valve1", "valve2", "other"):
        for path in category_files(data_dir, category):
            name = "anomaly-free" if category == "normal" else path.stem
            data = load_file_changes(path, category)
            file_output_dir = by_file_dir / category
            file_output_dir.mkdir(parents=True, exist_ok=True)
            plot_category(data, [], f"{category}/{name}", file_output_dir / f"{name}_change_values.png")
    print(f"Saved per-file change-value graphs to: {by_file_dir}")


if __name__ == "__main__":
    main()
