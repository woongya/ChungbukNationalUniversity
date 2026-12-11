"""Create a Pearson correlation heatmap from all SKAB sensor observations."""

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


def load_all_sensors(data_dir: Path) -> pd.DataFrame:
    paths = [data_dir / "anomaly-free" / "anomaly-free.csv"]
    for category in ("valve1", "valve2", "other"):
        paths.extend(sorted((data_dir / category).glob("*.csv"), key=sort_key))
    return pd.concat([pd.read_csv(path, sep=";")[SENSORS] for path in paths], ignore_index=True)


def plot_heatmap(correlation: pd.DataFrame, output_path: Path) -> None:
    fig, axis = plt.subplots(figsize=(11, 9), constrained_layout=True)
    image = axis.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)
    axis.set_xticks(range(len(SENSORS)), SENSORS, rotation=35, ha="right")
    axis.set_yticks(range(len(SENSORS)), SENSORS)
    for row in range(len(SENSORS)):
        for column in range(len(SENSORS)):
            value = correlation.iloc[row, column]
            color = "white" if abs(value) > 0.55 else "black"
            axis.text(column, row, f"{value:.2f}", ha="center", va="center", color=color, fontsize=9)
    fig.colorbar(image, ax=axis, label="Pearson correlation coefficient")
    axis.set_title("SKAB All Data: Sensor Correlation Heatmap")
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    output_dir = project_root / "outputs" / "data_review" / "correlation"
    output_dir.mkdir(parents=True, exist_ok=True)
    data = load_all_sensors(project_root / "SKAB-master" / "data")
    correlation = data.corr(method="pearson")
    correlation.to_csv(output_dir / "all_sensor_correlation.csv")
    plot_heatmap(correlation, output_dir / "all_sensor_correlation_heatmap.png")
    print(f"Rows used: {len(data):,}")
    print(f"Saved heatmap and correlation matrix to: {output_dir}")


if __name__ == "__main__":
    main()
