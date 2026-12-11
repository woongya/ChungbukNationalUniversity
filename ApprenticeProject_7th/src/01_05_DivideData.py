import argparse
from pathlib import Path

import pandas as pd


DEFAULT_INPUT_PATH = (
    Path(__file__).resolve().parents[1]
    / "ETDataset-main"
    / "ETT-small"
    / "ETTm2.csv"
)
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "divided_data_raw"

SPLIT_PERIODS = {
    "train": ("2016-07-01", "2017-07-01"),
    "validation": ("2017-07-01", "2018-01-01"),
    "test": ("2018-01-01", "2018-06-27"),
}


def parse_args():
    parser = argparse.ArgumentParser(description="Split ETTm2 data by fixed date periods.")
    parser.add_argument("--input", default=str(DEFAULT_INPUT_PATH), help="Input CSV path.")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="Output directory.")
    return parser.parse_args()


def load_data(input_path):
    df = pd.read_csv(input_path, parse_dates=["date"])
    if "date" not in df.columns:
        raise ValueError("Input CSV must contain a 'date' column.")
    return df.sort_values("date").reset_index(drop=True)


def split_by_period(df, split_periods):
    splits = {}
    for split_name, (start, end_exclusive) in split_periods.items():
        start_date = pd.to_datetime(start)
        end_date = pd.to_datetime(end_exclusive)
        split_df = df[(df["date"] >= start_date) & (df["date"] < end_date)].copy()
        if split_df.empty:
            raise ValueError(f"{split_name} split is empty. Check period: {start} ~ {end_exclusive}")
        splits[split_name] = split_df
    return splits


def save_splits(splits, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    for split_name, split_df in splits.items():
        output_path = output_dir / f"ETTm2_{split_name}.csv"
        split_df.to_csv(output_path, index=False)
        summary_rows.append(
            {
                "split": split_name,
                "rows": len(split_df),
                "start_date": split_df["date"].min(),
                "end_date": split_df["date"].max(),
                "output_path": output_path,
            }
        )

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(output_dir / "split_summary.csv", index=False)
    return summary


def main():
    args = parse_args()
    df = load_data(args.input)
    splits = split_by_period(df, SPLIT_PERIODS)
    summary = save_splits(splits, args.output_dir)

    print(f"input={args.input}")
    print(f"output_dir={args.output_dir}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
