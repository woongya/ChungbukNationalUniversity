"""Save daily, weekly, and monthly HULL, MULL, and OT graphs for ETTm2."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


DEFAULT_INPUT_PATH = (
    Path(__file__).resolve().parents[1]
    / "ETDataset-main"
    / "ETT-small"
    / "ETTm2.csv"
)
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "each_day_graphs"
COLUMNS = ["HULL", "MULL", "OT"]

# Change these values to set the default analysis period when running from an IDE.
# None means the full ETTm2 date range.
DEFAULT_START = "2017-01-01"
DEFAULT_END = "2017-12-31"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Save daily HULL, MULL, and OT graphs from ETTm2."
    )
    parser.add_argument("--input", default=str(DEFAULT_INPUT_PATH), help="Source CSV path.")
    parser.add_argument(
        "--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="Directory for daily PNG files."
    )
    parser.add_argument(
        "--start",
        default=DEFAULT_START,
        help="First date to save, inclusive. Example: 2017-01-01",
    )
    parser.add_argument(
        "--end",
        default=DEFAULT_END,
        help="Last date to save, inclusive. Example: 2017-01-31",
    )
    return parser.parse_args()


def load_data(input_path):
    df = pd.read_csv(input_path, parse_dates=["date"])
    required_columns = ["date", *COLUMNS]
    missing_columns = [column for column in required_columns if column not in df.columns]
    if missing_columns:
        raise ValueError(f"Input CSV is missing columns: {', '.join(missing_columns)}")
    if df["date"].isna().any():
        raise ValueError("The 'date' column contains invalid values.")
    return df.sort_values("date").reset_index(drop=True)


def filter_dates(df, start, end):
    if start:
        df = df[df["date"] >= pd.to_datetime(start)]
    if end:
        # A date-only end value includes its full day.
        end_timestamp = pd.to_datetime(end)
        if len(end) == 10:
            end_timestamp += pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)
        df = df[df["date"] <= end_timestamp]
    if df.empty:
        raise ValueError("No data remains after applying the selected date range.")
    return df


def save_daily_graph(day, output_dir):
    date_text = day["date"].iloc[0].strftime("%Y-%m-%d")
    fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)

    for ax, column in zip(axes, COLUMNS):
        ax.plot(day["date"], day[column], linewidth=1.1, color="tab:blue")
        ax.set_ylabel(column)
        ax.grid(alpha=0.25)

    axes[0].set_title(f"ETTm2 Daily Time Series: {date_text}")
    axes[-1].set_xlabel("Time")
    fig.tight_layout()
    fig.savefig(output_dir / f"ETTm2_{date_text}.png", dpi=150)
    plt.close(fig)


def save_overlay_graph(period_data, output_path, title, label_format):
    """Overlay each day's values over the common 24-hour time axis."""
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    days = list(period_data.groupby(period_data["date"].dt.normalize(), sort=True))

    for ax, column in zip(axes, COLUMNS):
        for day_date, day in days:
            hour = day["date"].dt.hour + day["date"].dt.minute / 60
            ax.plot(hour, day[column], linewidth=0.9, label=day_date.strftime(label_format))
        ax.set_ylabel(column)
        ax.grid(alpha=0.25)

    axes[0].set_title(title)
    axes[0].legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=7)
    axes[-1].set_xlabel("Hour of day")
    axes[-1].set_xlim(0, 24)
    axes[-1].set_xticks(range(0, 25, 3))
    fig.tight_layout(rect=(0, 0, 0.86, 1))
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_weekly_graph(week_days, week, output_dir):
    week_data = pd.concat(week_days, ignore_index=True)
    start_date = week.start_time.strftime("%Y-%m-%d")
    end_date = week.end_time.strftime("%Y-%m-%d")
    save_overlay_graph(
        week_data,
        output_dir / f"ETTm2_week_{start_date}_to_{end_date}.png",
        f"ETTm2 Weekly Daily Overlay: {start_date} to {end_date}",
        "%a %m-%d",
    )


def save_monthly_graph(month_days, month, output_dir):
    month_data = pd.concat(month_days, ignore_index=True)
    month_text = str(month)
    save_overlay_graph(
        month_data,
        output_dir / f"ETTm2_month_{month_text}.png",
        f"ETTm2 Monthly Daily Overlay: {month_text}",
        "%m-%d",
    )


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = filter_dates(load_data(args.input), args.start, args.end)
    daily_dir = output_dir / "daily"
    weekly_dir = output_dir / "weekly"
    monthly_dir = output_dir / "monthly"
    daily_dir.mkdir(parents=True, exist_ok=True)
    weekly_dir.mkdir(parents=True, exist_ok=True)
    monthly_dir.mkdir(parents=True, exist_ok=True)
    daily_count = 0
    weekly_count = 0
    monthly_count = 0
    current_week = None
    current_month = None
    week_days = []
    month_days = []

    for _, day in df.groupby(df["date"].dt.date, sort=True):
        day_timestamp = day["date"].iloc[0]
        week = day_timestamp.to_period("W-SUN")
        month = day_timestamp.to_period("M")

        # Finalize the previous period when the first day of a new one arrives.
        if current_week is not None and week != current_week:
            save_weekly_graph(week_days, current_week, weekly_dir)
            weekly_count += 1
            week_days = []
        if current_month is not None and month != current_month:
            save_monthly_graph(month_days, current_month, monthly_dir)
            monthly_count += 1
            month_days = []

        save_daily_graph(day, daily_dir)
        daily_count += 1
        week_days.append(day)
        month_days.append(day)
        current_week = week
        current_month = month

    # Save the final (possibly partial) week and month after the loop.
    save_weekly_graph(week_days, current_week, weekly_dir)
    save_monthly_graph(month_days, current_month, monthly_dir)
    weekly_count += 1
    monthly_count += 1

    print(f"input={args.input}")
    print(f"saved_daily_graphs={daily_count}")
    print(f"saved_weekly_graphs={weekly_count}")
    print(f"saved_monthly_graphs={monthly_count}")
    print(f"output_dir={output_dir}")


if __name__ == "__main__":
    main()
