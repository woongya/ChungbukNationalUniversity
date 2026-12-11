import argparse
from pathlib import Path

import pandas as pd


VALUE_COLUMNS = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]
CHANGE_SUFFIX = "_change"
DEFAULT_INPUT_PATH = (
    Path(__file__).resolve().parents[1]
    / "ETDataset-main"
    / "ETT-small"
    / "ETTm2.csv"
)
DEFAULT_OUTPUT_PATH = (
    Path(__file__).resolve().parents[1]
    / "outputs"
    / "processed"
    / "ETTm2_with_changes.csv"
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Add previous-step change columns to ETTm2 numeric variables."
    )
    parser.add_argument(
        "--input",
        default=str(DEFAULT_INPUT_PATH),
        help="Input CSV path. Default uses ETTm2.csv.",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT_PATH),
        help="Output CSV path for data with change columns.",
    )
    parser.add_argument(
        "--fill-first",
        type=float,
        default=0.0,
        help="Value used for the first row because it has no previous value.",
    )
    return parser.parse_args()


def add_change_columns(input_path, output_path, fill_first):
    input_path = Path(input_path)
    output_path = Path(output_path)

    df = pd.read_csv(input_path, parse_dates=["date"])
    missing_columns = [column for column in VALUE_COLUMNS if column not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    change_columns = []
    for column in VALUE_COLUMNS:
        change_column = f"{column}{CHANGE_SUFFIX}"
        df[change_column] = df[column].diff().fillna(fill_first)
        change_columns.append(change_column)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df, output_path, change_columns


def main():
    args = parse_args()
    df, output_path, change_columns = add_change_columns(args.input, args.output, args.fill_first)

    print(f"rows={len(df)}")
    print(f"added_columns={change_columns}")
    print(f"saved={output_path}")
    print(df[["date"] + VALUE_COLUMNS + change_columns].head())


if __name__ == "__main__":
    main()
