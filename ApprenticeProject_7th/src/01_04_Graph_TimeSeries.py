import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


DEFAULT_INPUT_PATH = (
    Path(__file__).resolve().parents[1]
    / "outputs"
    / "processed"
    / "ETTm2_with_changes.csv"
)
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "time_series_graphs"

# Edit these default arguments when running this file directly from the IDE.
DEFAULT_COLUMNS = ["OT", "MULL", "HULL", "OT_change"]
DEFAULT_START = None
DEFAULT_END = None
DEFAULT_SINGLE_AXIS = False
DEFAULT_NORMALIZE = False
DEFAULT_SHOW_POINTS = False
if True:
    # Example settings:
    DEFAULT_COLUMNS = ["OT", "MULL", "HULL"]
    DEFAULT_START = "2017-01-01"
    DEFAULT_END = "2017-01-01 23:45:00"
    DEFAULT_SINGLE_AXIS = True
    DEFAULT_NORMALIZE = True
elif False:
    # Example settings:
    DEFAULT_COLUMNS = ["OT_change", "MULL_change", "HULL_change"]
    DEFAULT_START = "2017-01-01"
    DEFAULT_END = "2017-01-01 23:45:00"
    DEFAULT_SINGLE_AXIS = True
    DEFAULT_NORMALIZE = True
elif False:
    # Example settings:
    DEFAULT_COLUMNS = ["OT", "MULL_change", "HULL_change"]
    DEFAULT_START = "2017-01-01"
    DEFAULT_END = "2017-01-01 23:45:00"
    DEFAULT_SINGLE_AXIS = True
    DEFAULT_NORMALIZE = True
    


def parse_args():
    parser = argparse.ArgumentParser(
        description="Draw time-series graphs for selected columns and date ranges."
    )
    parser.add_argument("--input", default=str(DEFAULT_INPUT_PATH), help="Input CSV path.")
    parser.add_argument(
        "--columns",
        default=",".join(DEFAULT_COLUMNS),
        help="Comma-separated columns to plot. Example: OT,MULL,HULL,OT_change",
    )
    parser.add_argument(
        "--start",
        default=DEFAULT_START,
        help="Start datetime. Example: 2017-01-01 or 2017-01-01 00:00:00",
    )
    parser.add_argument(
        "--end",
        default=DEFAULT_END,
        help="End datetime. Example: 2017-02-01 or 2017-02-01 23:45:00",
    )
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="Output directory.")
    parser.add_argument(
        "--single-axis",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_SINGLE_AXIS,
        help="Plot all selected columns on one axis. Default uses separate subplots.",
    )
    parser.add_argument(
        "--normalize",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_NORMALIZE,
        help="Normalize each selected column with z-score before plotting.",
    )
    parser.add_argument(
        "--show-points",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_SHOW_POINTS,
        help="Show markers on the line plot. Useful for short periods.",
    )
    return parser.parse_args()


def parse_columns(columns_text):
    return [column.strip() for column in columns_text.split(",") if column.strip()]


def load_data(input_path):
    df = pd.read_csv(input_path, parse_dates=["date"])
    if "date" not in df.columns:
        raise ValueError("Input CSV must contain a 'date' column.")
    return df.sort_values("date").reset_index(drop=True)


def filter_period(df, start, end):
    filtered = df.copy()
    if start:
        filtered = filtered[filtered["date"] >= pd.to_datetime(start)]
    if end:
        filtered = filtered[filtered["date"] <= pd.to_datetime(end)]
    if filtered.empty:
        raise ValueError("No rows remain after applying the selected period.")
    return filtered


def validate_columns(df, columns):
    missing_columns = [column for column in columns if column not in df.columns]
    if missing_columns:
        available = ", ".join(df.columns)
        raise ValueError(f"Missing columns: {missing_columns}\nAvailable columns: {available}")


def normalize_columns(df, columns):
    plot_df = df.copy()
    for column in columns:
        std = plot_df[column].std()
        if std == 0:
            plot_df[column] = 0.0
        else:
            plot_df[column] = (plot_df[column] - plot_df[column].mean()) / std
    return plot_df


def make_output_name(columns, start, end, single_axis, normalize):
    column_part = "_".join(columns)
    start_part = "start" if start is None else pd.to_datetime(start).strftime("%Y%m%d")
    end_part = "end" if end is None else pd.to_datetime(end).strftime("%Y%m%d")
    axis_part = "single" if single_axis else "multi"
    scale_part = "normalized" if normalize else "raw"
    return f"time_series_{column_part}_{start_part}_{end_part}_{axis_part}_{scale_part}.png"


def plot_single_axis(df, columns, output_path, title, ylabel, marker):
    fig, ax = plt.subplots(figsize=(15, 6))
    for column in columns:
        ax.plot(df["date"], df[column], linewidth=1.0, marker=marker, markersize=2, label=column)
    ax.set_title(title)
    ax.set_xlabel("Date")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_multi_axis(df, columns, output_path, title, ylabel, marker):
    fig, axes = plt.subplots(len(columns), 1, figsize=(15, max(3, 2.4 * len(columns))), sharex=True)
    if len(columns) == 1:
        axes = [axes]
    for ax, column in zip(axes, columns):
        ax.plot(df["date"], df[column], linewidth=1.0, marker=marker, markersize=2)
        ax.set_ylabel(column)
        ax.grid(alpha=0.25)
    axes[0].set_title(title)
    axes[-1].set_xlabel("Date")
    if ylabel:
        fig.supylabel(ylabel)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_summary(df, columns, output_path):
    summary = df[columns].describe().T
    summary["missing_count"] = df[columns].isna().sum()
    summary["missing_rate"] = df[columns].isna().mean()
    summary.to_csv(output_path)


def main():
    args = parse_args()
    columns = parse_columns(args.columns)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_data(args.input)
    validate_columns(df, columns)
    period_df = filter_period(df, args.start, args.end)
    plot_df = normalize_columns(period_df, columns) if args.normalize else period_df

    output_name = make_output_name(columns, args.start, args.end, args.single_axis, args.normalize)
    output_path = output_dir / output_name
    summary_path = output_path.with_suffix(".csv")
    marker = "o" if args.show_points else None
    scale_text = "Normalized" if args.normalize else "Raw"
    start_date = period_df["date"].min()
    end_date = period_df["date"].max()
    title = f"{scale_text} Time Series ({start_date} to {end_date})"
    ylabel = "z-score" if args.normalize else "value"

    if args.single_axis:
        plot_single_axis(plot_df, columns, output_path, title, ylabel, marker)
    else:
        plot_multi_axis(plot_df, columns, output_path, title, ylabel, marker)
    save_summary(period_df, columns, summary_path)

    print(f"rows={len(period_df)}")
    print(f"columns={columns}")
    print(f"period={start_date} to {end_date}")
    print(f"saved_graph={output_path}")
    print(f"saved_summary={summary_path}")


if __name__ == "__main__":
    main()
