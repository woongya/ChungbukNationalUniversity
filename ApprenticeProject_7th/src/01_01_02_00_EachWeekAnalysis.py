"""Create monthly overlay graphs that compare each calendar week's ETTm2 pattern."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_PATH = PROJECT_DIR / "ETDataset-main" / "ETT-small" / "ETTm2.csv"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "outputs" / "each_week_graphs"
COLUMNS = ["HULL", "MULL", "OT"]
DEFAULT_START = "2017-01-01"
DEFAULT_END = "2017-12-31"


def parse_args():
    parser = argparse.ArgumentParser(description="Save monthly overlays of weekly ETTm2 time series.")
    parser.add_argument("--input", default=str(DEFAULT_INPUT_PATH))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--start", default=DEFAULT_START, help="First date, inclusive.")
    parser.add_argument("--end", default=DEFAULT_END, help="Last date, inclusive.")
    return parser.parse_args()


def load_and_filter(input_path, start, end):
    df = pd.read_csv(input_path, parse_dates=["date"])
    missing = [column for column in ["date", *COLUMNS] if column not in df.columns]
    if missing:
        raise ValueError(f"Input CSV is missing columns: {', '.join(missing)}")
    df = df.sort_values("date").reset_index(drop=True)
    if start:
        df = df[df["date"] >= pd.to_datetime(start)]
    if end:
        end_time = pd.to_datetime(end)
        if len(end) == 10:
            end_time += pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)
        df = df[df["date"] <= end_time]
    if df.empty:
        raise ValueError("No data remains after applying the selected date range.")
    return df


def save_monthly_week_overlay(weeks, month, output_dir):
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    for ax, column in zip(axes, COLUMNS):
        for week, week_df in weeks:
            # Align every calendar week to a common 0-7 day axis.
            x = (week_df["date"] - week.start_time).dt.total_seconds() / 86400
            ax.plot(x, week_df[column], linewidth=0.8, label=week.start_time.strftime("%m-%d"))
        ax.set_ylabel(column)
        ax.grid(alpha=0.25)
    axes[0].set_title(f"ETTm2 Monthly Weekly Overlay: {month}")
    axes[0].legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
    axes[-1].set_xlabel("Day within week")
    axes[-1].set_xlim(0, 7)
    axes[-1].set_xticks(range(0, 8))
    fig.tight_layout(rect=(0, 0, 0.86, 1))
    fig.savefig(output_dir / f"ETTm2_weekly_overlay_{month}.png", dpi=150)
    plt.close(fig)


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    df = load_and_filter(args.input, args.start, args.end)

    monthly_weeks = {}
    for week, week_df in df.groupby(df["date"].dt.to_period("W-SUN"), sort=True):
        month = week_df["date"].iloc[0].to_period("M")
        monthly_weeks.setdefault(month, []).append((week, week_df))
    for month, weeks in monthly_weeks.items():
        save_monthly_week_overlay(weeks, month, output_dir)

    print(f"saved_monthly_weekly_overlays={len(monthly_weeks)}")
    print(f"output_dir={output_dir}")


if __name__ == "__main__":
    main()
