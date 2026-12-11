import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BASE_COLUMNS = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]
CHANGE_COLUMNS = [f"{column}_change" for column in BASE_COLUMNS]
FEATURE_COLUMNS = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL"] + CHANGE_COLUMNS
TARGET_COLUMN = "OT"
CHANGE_COLUMN = "OT_change"
VALUE_COLUMNS = BASE_COLUMNS + CHANGE_COLUMNS
DEFAULT_INPUT_PATH = (
    Path(__file__).resolve().parents[1]
    / "outputs"
    / "processed"
    / "ETTm2_with_changes.csv"
)
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "data_analysis_changes"


def parse_args():
    parser = argparse.ArgumentParser(description="Analyze ETTm2 data including all change columns.")
    parser.add_argument("--input", default=str(DEFAULT_INPUT_PATH), help="CSV file with change columns.")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="Directory for analysis outputs.")
    parser.add_argument("--max-points", type=int, default=1500, help="Maximum points for time-series preview plots.")
    parser.add_argument("--lags", default="1,2,3,6,12,24,48,96", help="Lag steps for lag-correlation analysis.")
    return parser.parse_args()


def load_dataset(input_path):
    df = pd.read_csv(input_path, parse_dates=["date"])
    missing_columns = [column for column in ["date"] + VALUE_COLUMNS if column not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")
    return df


def save_summary(df, output_dir):
    summary = df[VALUE_COLUMNS].describe().T
    summary["missing_count"] = df[VALUE_COLUMNS].isna().sum()
    summary["missing_rate"] = df[VALUE_COLUMNS].isna().mean()
    summary.to_csv(output_dir / "ETTm2_CHG_summary.csv")


def save_timeseries_plot(df, output_dir, max_points):
    plot_df = df.iloc[:max_points].copy()
    fig, axes = plt.subplots(len(VALUE_COLUMNS), 1, figsize=(14, 18), sharex=True)
    for ax, column in zip(axes, VALUE_COLUMNS):
        ax.plot(plot_df["date"], plot_df[column], linewidth=0.9)
        ax.set_ylabel(column)
        ax.grid(alpha=0.25)
    axes[0].set_title("ETTm2 Time Series Preview with Change Columns")
    axes[-1].set_xlabel("Date")
    fig.tight_layout()
    fig.savefig(output_dir / "ETTm2_CHG_time_series.png", dpi=150)
    plt.close(fig)


def save_full_timeseries_plot(df, output_dir):
    start_date = df["date"].min()
    end_date = df["date"].max()
    plot_df = df.copy()

    fig, axes = plt.subplots(len(VALUE_COLUMNS), 1, figsize=(15, 18), sharex=True)
    for ax, column in zip(axes, VALUE_COLUMNS):
        ax.plot(plot_df["date"], plot_df[column], linewidth=0.45)
        ax.set_ylabel(column)
        ax.grid(alpha=0.25)
    axes[0].set_title(f"ETTm2 Full Time Series with Change Columns ({start_date.date()} to {end_date.date()})")
    axes[-1].set_xlabel("Date")
    fig.tight_layout()
    fig.savefig(output_dir / "ETTm2_CHG_full_time_series.png", dpi=150)
    plt.close(fig)


def save_change_columns_plot(df, output_dir, max_points):
    plot_df = df.iloc[:max_points].copy()
    fig, axes = plt.subplots(len(CHANGE_COLUMNS), 1, figsize=(14, 11), sharex=True)
    for ax, column in zip(axes, CHANGE_COLUMNS):
        ax.plot(plot_df["date"], plot_df[column], linewidth=0.8)
        ax.axhline(0, color="black", linewidth=0.7)
        ax.set_ylabel(column)
        ax.grid(alpha=0.25)

    axes[0].set_title("Previous-Step Change Columns Preview")
    axes[-1].set_xlabel("Date")
    fig.tight_layout()
    fig.savefig(output_dir / "ETTm2_CHG_change_columns.png", dpi=150)
    plt.close(fig)


def save_distribution_plot(df, output_dir):
    fig, axes = plt.subplots(4, 4, figsize=(16, 12))
    axes = axes.ravel()
    for ax, column in zip(axes, VALUE_COLUMNS):
        ax.hist(df[column].dropna(), bins=60, color="#4c78a8", alpha=0.85)
        ax.set_title(column)
        ax.grid(alpha=0.2)
    for ax in axes[len(VALUE_COLUMNS):]:
        ax.axis("off")
    fig.suptitle("ETTm2 Value Distributions with Change Columns", y=1.02)
    fig.tight_layout()
    fig.savefig(output_dir / "ETTm2_CHG_distributions.png", dpi=150)
    plt.close(fig)


def save_correlation_heatmap(df, output_dir):
    corr = df[VALUE_COLUMNS].corr()
    fig, ax = plt.subplots(figsize=(12, 11))
    image = ax.imshow(corr.values, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(corr.columns)), corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr.index)), corr.index)
    for i in range(len(corr.index)):
        for j in range(len(corr.columns)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=6)
    ax.set_title("ETTm2 Correlation Heatmap with Change Columns")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_dir / "ETTm2_CHG_correlation_heatmap.png", dpi=150)
    plt.close(fig)
    corr.to_csv(output_dir / "ETTm2_CHG_correlation_matrix.csv")
    return corr


def save_target_correlation_plot(corr, output_dir):
    target_corr = corr[TARGET_COLUMN].drop(TARGET_COLUMN).sort_values(
        key=lambda values: values.abs(),
        ascending=False,
    )
    colors = np.where(target_corr.values >= 0, "#4c78a8", "#f58518")
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(target_corr.index, target_corr.values, color=colors)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylim(-1, 1)
    ax.set_title("Feature Correlation with OT")
    ax.set_ylabel("Pearson correlation")
    ax.tick_params(axis="x", rotation=35)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "ETTm2_CHG_target_correlation.png", dpi=150)
    plt.close(fig)
    target_corr.to_csv(output_dir / "ETTm2_CHG_target_correlation.csv", header=["correlation"])
    return target_corr


def calculate_lag_correlations(df, lags):
    rows = []
    for feature in FEATURE_COLUMNS + [TARGET_COLUMN]:
        for lag in lags:
            corr = df[feature].shift(lag).corr(df[TARGET_COLUMN])
            rows.append(
                {
                    "feature": feature,
                    "lag": lag,
                    "correlation": corr,
                    "abs_correlation": abs(corr),
                }
            )
    return pd.DataFrame(rows)


def save_lag_correlation_plot(lag_df, output_dir):
    pivot = lag_df.pivot(index="feature", columns="lag", values="correlation")
    fig, ax = plt.subplots(figsize=(12, 5))
    image = ax.imshow(pivot.values, vmin=-1, vmax=1, cmap="coolwarm", aspect="auto")
    ax.set_xticks(range(len(pivot.columns)), pivot.columns)
    ax.set_yticks(range(len(pivot.index)), pivot.index)
    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            ax.text(j, i, f"{pivot.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    ax.set_title("Lag Correlation with Future OT")
    ax.set_xlabel("Lag steps")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_dir / "ETTm2_CHG_lag_correlation.png", dpi=150)
    plt.close(fig)


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    lags = [int(value.strip()) for value in args.lags.split(",") if value.strip()]

    df = load_dataset(args.input)
    save_summary(df, output_dir)
    save_timeseries_plot(df, output_dir, args.max_points)
    save_full_timeseries_plot(df, output_dir)
    save_change_columns_plot(df, output_dir, args.max_points)
    save_distribution_plot(df, output_dir)
    corr = save_correlation_heatmap(df, output_dir)
    target_corr = save_target_correlation_plot(corr, output_dir)

    lag_df = calculate_lag_correlations(df, lags)
    lag_df.to_csv(output_dir / "ETTm2_CHG_lag_correlations.csv", index=False)
    lag_df.sort_values("abs_correlation", ascending=False).head(20).to_csv(
        output_dir / "ETTm2_CHG_top_lag_features.csv",
        index=False,
    )
    save_lag_correlation_plot(lag_df, output_dir)

    print(f"rows={len(df)}")
    print(f"input={args.input}")
    print(f"saved_dir={output_dir}")
    print("Top current correlations with OT:")
    print(target_corr.head(5))


if __name__ == "__main__":
    main()
