"""Create a correlation heatmap between the anomaly label and SKAB sensors."""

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
COLUMNS = ["anomaly", *SENSORS]


def sort_key(path: Path) -> int:
    return int(path.stem) if path.stem.isdigit() else -1


def load_data(data_dir: Path) -> pd.DataFrame:
    frames = []
    for category in ("valve1", "valve2", "other"):
        for path in sorted((data_dir / category).glob("*.csv"), key=sort_key):
            frames.append(pd.read_csv(path, sep=";")[COLUMNS])
    return pd.concat(frames, ignore_index=True)


def plot_heatmap(correlation: pd.DataFrame, output_path: Path) -> None:
    fig, axis = plt.subplots(figsize=(12, 10), constrained_layout=True)
    image = axis.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)
    axis.set_xticks(range(len(COLUMNS)), COLUMNS, rotation=35, ha="right")
    axis.set_yticks(range(len(COLUMNS)), COLUMNS)
    for row in range(len(COLUMNS)):
        for column in range(len(COLUMNS)):
            value = correlation.iloc[row, column]
            axis.text(column, row, f"{value:.2f}", ha="center", va="center", color="white" if abs(value) > 0.55 else "black", fontsize=9)
    fig.colorbar(image, ax=axis, label="Pearson correlation coefficient")
    axis.set_title("SKAB Fault Experiments: Anomaly Label and Sensor Correlation")
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    output_dir = project_root / "outputs" / "data_review" / "correlation"
    output_dir.mkdir(parents=True, exist_ok=True)
    data = load_data(project_root / "SKAB-master" / "data")
    correlation = data.corr(method="pearson")
    correlation.to_csv(output_dir / "anomaly_sensor_correlation.csv")
    correlation.loc[["anomaly"], SENSORS].T.sort_values("anomaly", key=lambda values: values.abs(), ascending=False).to_csv(
        output_dir / "anomaly_sensor_correlation_ranked.csv"
    )
    plot_heatmap(correlation, output_dir / "anomaly_sensor_correlation_heatmap.png")
    print(f"Rows used: {len(data):,}")
    print(f"Saved anomaly correlation outputs to: {output_dir}")


if __name__ == "__main__":
    main()
