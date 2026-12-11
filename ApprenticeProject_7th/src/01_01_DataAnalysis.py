import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


FEATURE_COLUMNS = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL"]
TARGET_COLUMN = "OT"
ALL_VALUE_COLUMNS = FEATURE_COLUMNS + [TARGET_COLUMN]
DEFAULT_DATA_DIR = Path(__file__).resolve().parents[1] / "ETDataset-main" / "ETT-small"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "data_analysis"


def parse_args():
    parser = argparse.ArgumentParser(description="Analyze ETT CSV files for feature/target selection.")
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR), help="Directory containing ETTh1/ETTh2/ETTm1/ETTm2 CSV files.")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="Directory for analysis charts and summary CSV files.")
    parser.add_argument("--target", default=TARGET_COLUMN, help="Prediction target column.")
    parser.add_argument("--max-points", type=int, default=1500, help="Maximum points to show in time-series plots.")
    parser.add_argument("--lags", default="1,2,3,6,12,24,48,96", help="Lag steps for lag-correlation analysis.")
    return parser.parse_args()


def find_csv_files(data_dir):
    csv_files = sorted(Path(data_dir).glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {data_dir}")
    return csv_files


def load_dataset(csv_path):
    df = pd.read_csv(csv_path, parse_dates=["date"])
    missing_columns = [col for col in ["date"] + ALL_VALUE_COLUMNS if col not in df.columns]
    if missing_columns:
        raise ValueError(f"{csv_path.name} is missing columns: {missing_columns}")
    return df


def save_missing_plot(df, dataset_name, output_dir):
    missing_rate = df.isna().mean().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(missing_rate.index, missing_rate.values)
    ax.set_title(f"{dataset_name} Missing Value Rate")
    ax.set_ylabel("Missing rate")
    ax.set_ylim(0, max(0.01, missing_rate.max() * 1.2))
    ax.tick_params(axis="x", rotation=35)
    fig.tight_layout()
    fig.savefig(output_dir / f"{dataset_name}_missing_values.png", dpi=150)
    plt.close(fig)


def save_timeseries_plot(df, dataset_name, output_dir, max_points):
    plot_df = df.iloc[:max_points].copy()
    fig, axes = plt.subplots(len(ALL_VALUE_COLUMNS), 1, figsize=(14, 11), sharex=True)
    for ax, column in zip(axes, ALL_VALUE_COLUMNS):
        ax.plot(plot_df["date"], plot_df[column], linewidth=0.9)
        ax.set_ylabel(column)
        ax.grid(alpha=0.25)
    axes[0].set_title(f"{dataset_name} Time Series Preview")
    axes[-1].set_xlabel("Date")
    fig.tight_layout()
    fig.savefig(output_dir / f"{dataset_name}_time_series.png", dpi=150)
    plt.close(fig)


def save_full_timeseries_plot(df, dataset_name, output_dir):
    start_date = df["date"].min()
    end_date = df["date"].max()
    plot_df = df.copy()

    fig, axes = plt.subplots(len(ALL_VALUE_COLUMNS), 1, figsize=(15, 11), sharex=True)
    for ax, column in zip(axes, ALL_VALUE_COLUMNS):
        ax.plot(plot_df["date"], plot_df[column], linewidth=0.45)
        ax.set_ylabel(column)
        ax.grid(alpha=0.25)
    axes[0].set_title(f"{dataset_name} Full Time Series ({start_date.date()} to {end_date.date()})")
    axes[-1].set_xlabel("Date")
    fig.tight_layout()
    fig.savefig(output_dir / f"{dataset_name}_full_time_series.png", dpi=150)
    plt.close(fig)


def save_distribution_plot(df, dataset_name, output_dir):
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    axes = axes.ravel()
    for ax, column in zip(axes, ALL_VALUE_COLUMNS):
        ax.hist(df[column].dropna(), bins=50, color="#4c78a8", alpha=0.85)
        ax.set_title(column)
        ax.grid(alpha=0.2)
    axes[-1].axis("off")
    fig.suptitle(f"{dataset_name} Value Distributions", y=1.02)
    fig.tight_layout()
    fig.savefig(output_dir / f"{dataset_name}_distributions.png", dpi=150)
    plt.close(fig)


def save_correlation_heatmap(df, dataset_name, output_dir):
    corr = df[ALL_VALUE_COLUMNS].corr()
    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(corr.values, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(corr.columns)), corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr.index)), corr.index)
    for i in range(len(corr.index)):
        for j in range(len(corr.columns)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=9)
    ax.set_title(f"{dataset_name} Correlation Heatmap")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_dir / f"{dataset_name}_correlation_heatmap.png", dpi=150)
    plt.close(fig)
    return corr


def save_target_correlation_plot(corr, dataset_name, output_dir, target):
    target_corr = corr[target].drop(target).sort_values(key=lambda values: values.abs(), ascending=False)
    colors = np.where(target_corr.values >= 0, "#4c78a8", "#f58518")
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(target_corr.index, target_corr.values, color=colors)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylim(-1, 1)
    ax.set_title(f"{dataset_name} Feature Correlation with {target}")
    ax.set_ylabel("Pearson correlation")
    ax.tick_params(axis="x", rotation=35)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / f"{dataset_name}_target_correlation.png", dpi=150)
    plt.close(fig)
    return target_corr


def calculate_lag_correlations(df, target, lags):
    rows = []
    for feature in FEATURE_COLUMNS + [target]:
        for lag in lags:
            corr = df[feature].shift(lag).corr(df[target])
            rows.append({"feature": feature, "lag": lag, "correlation": corr, "abs_correlation": abs(corr)})
    return pd.DataFrame(rows)


def save_lag_correlation_plot(lag_df, dataset_name, output_dir, target):
    pivot = lag_df.pivot(index="feature", columns="lag", values="correlation")
    fig, ax = plt.subplots(figsize=(11, 5))
    image = ax.imshow(pivot.values, vmin=-1, vmax=1, cmap="coolwarm", aspect="auto")
    ax.set_xticks(range(len(pivot.columns)), pivot.columns)
    ax.set_yticks(range(len(pivot.index)), pivot.index)
    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            ax.text(j, i, f"{pivot.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    ax.set_title(f"{dataset_name} Lag Correlation with Future {target}")
    ax.set_xlabel("Lag steps")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_dir / f"{dataset_name}_lag_correlation.png", dpi=150)
    plt.close(fig)


def analyze_dataset(csv_path, output_dir, target, max_points, lags):
    dataset_name = csv_path.stem
    df = load_dataset(csv_path)
    dataset_dir = output_dir / dataset_name
    dataset_dir.mkdir(parents=True, exist_ok=True)

    summary = df[ALL_VALUE_COLUMNS].describe().T
    summary["missing_count"] = df[ALL_VALUE_COLUMNS].isna().sum()
    summary["missing_rate"] = df[ALL_VALUE_COLUMNS].isna().mean()
    summary.to_csv(dataset_dir / f"{dataset_name}_summary.csv")

    save_missing_plot(df, dataset_name, dataset_dir)
    save_timeseries_plot(df, dataset_name, dataset_dir, max_points)
    save_full_timeseries_plot(df, dataset_name, dataset_dir)
    save_distribution_plot(df, dataset_name, dataset_dir)
    corr = save_correlation_heatmap(df, dataset_name, dataset_dir)
    target_corr = save_target_correlation_plot(corr, dataset_name, dataset_dir, target)

    lag_df = calculate_lag_correlations(df, target, lags)
    lag_df.to_csv(dataset_dir / f"{dataset_name}_lag_correlations.csv", index=False)
    save_lag_correlation_plot(lag_df, dataset_name, dataset_dir, target)

    top_lag = lag_df.sort_values("abs_correlation", ascending=False).head(15)
    top_lag.to_csv(dataset_dir / f"{dataset_name}_top_lag_features.csv", index=False)

    return {
        "dataset": dataset_name,
        "rows": len(df),
        "start_date": df["date"].min(),
        "end_date": df["date"].max(),
        "best_current_feature": target_corr.index[0],
        "best_current_corr": target_corr.iloc[0],
        "best_lag_feature": top_lag.iloc[0]["feature"],
        "best_lag": int(top_lag.iloc[0]["lag"]),
        "best_lag_corr": top_lag.iloc[0]["correlation"],
    }


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    lags = [int(value.strip()) for value in args.lags.split(",") if value.strip()]

    rows = []
    for csv_path in find_csv_files(args.data_dir):
        print(f"Analyzing {csv_path.name}...")
        rows.append(analyze_dataset(csv_path, output_dir, args.target, args.max_points, lags))

    comparison = pd.DataFrame(rows)
    comparison.to_csv(output_dir / "dataset_comparison_summary.csv", index=False)
    print(f"Saved analysis outputs to: {output_dir}")
    print(f"Saved summary: {output_dir / 'dataset_comparison_summary.csv'}")


if __name__ == "__main__":
    main()
