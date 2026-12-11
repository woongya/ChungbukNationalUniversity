"""Create daily, weekly, and monthly mean versions of the ETTm2 dataset.

The output files keep the same columns as the source CSV.  ``date`` identifies
the start of the aggregation period, and every other column is averaged.
"""

import argparse
from pathlib import Path

import pandas as pd


DEFAULT_INPUT_PATH = (
    Path(__file__).resolve().parents[1]
    / "ETDataset-main"
    / "ETT-small"
    / "ETTm2.csv"
)
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "aggregated"

# The labels are the starts of the periods: daily midnight, Monday, and the
# first day of each month, respectively.
FREQUENCIES = {
    "daily": "D",
    "weekly": "W-MON",
    "monthly": "MS",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Create daily, weekly, and monthly mean CSV files from ETTm2."
    )
    parser.add_argument(
        "--input",
        default=str(DEFAULT_INPUT_PATH),
        help="Source ETTm2 CSV path.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory in which ETTm2_daily/weekly/monthly.csv are saved.",
    )
    return parser.parse_args()


def load_source(input_path):
    """Load and validate a time-series CSV without changing its column order."""
    df = pd.read_csv(input_path, parse_dates=["date"])
    if "date" not in df.columns:
        raise ValueError("The input CSV must contain a 'date' column.")
    if df["date"].isna().any():
        raise ValueError("The 'date' column contains values that cannot be parsed.")

    value_columns = [column for column in df.columns if column != "date"]
    if not value_columns:
        raise ValueError("The input CSV must contain at least one value column.")

    # Mean aggregation only makes sense for numeric data.  Fail clearly instead
    # of silently dropping a non-numeric column and changing the schema.
    for column in value_columns:
        df[column] = pd.to_numeric(df[column], errors="raise")

    return df.sort_values("date")


def aggregate_means(input_path, output_dir):
    """Save daily, Monday-start weekly, and month-start mean CSV files."""
    df = load_source(input_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    source_name = Path(input_path).stem
    indexed = df.set_index("date")
    output_paths = {}

    for period, frequency in FREQUENCIES.items():
        aggregated = indexed.resample(
            frequency,
            label="left",
            closed="left",
        ).mean().reset_index()
        # Restore the original source-column order explicitly.
        aggregated = aggregated[df.columns]

        output_path = output_dir / f"{source_name}_{period}.csv"
        aggregated.to_csv(output_path, index=False)
        output_paths[period] = output_path

    return output_paths


def main():
    args = parse_args()
    output_paths = aggregate_means(args.input, args.output_dir)

    for period, output_path in output_paths.items():
        rows = len(pd.read_csv(output_path))
        print(f"{period}: rows={rows}, saved={output_path}")


if __name__ == "__main__":
    main()
