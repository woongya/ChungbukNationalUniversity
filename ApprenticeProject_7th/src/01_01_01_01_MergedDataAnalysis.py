"""Analyze the daily, weekly, and monthly aggregated ETTm2 CSV files.

This script uses the same analysis functions as ``01_01_DataAnalysis.py`` but
provides defaults for the three files created by ``01_01_01_MergeOneDay.py``.
"""

import argparse
import importlib.util
from pathlib import Path

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_FILES = [
    PROJECT_DIR / "outputs" / "aggregated" / "ETTm2_daily.csv",
    PROJECT_DIR / "outputs" / "aggregated" / "ETTm2_weekly.csv",
    PROJECT_DIR / "outputs" / "aggregated" / "ETTm2_monthly.csv",
]
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "outputs" / "merged_data_analysis"
ANALYSIS_SCRIPT_PATH = Path(__file__).with_name("01_01_DataAnalysis.py")


def load_analysis_module():
    """Load the shared analysis functions from the original analysis script."""
    spec = importlib.util.spec_from_file_location("ett_data_analysis", ANALYSIS_SCRIPT_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load analysis script: {ANALYSIS_SCRIPT_PATH}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_args():
    parser = argparse.ArgumentParser(
        description="Analyze daily, weekly, and monthly mean ETTm2 CSV files."
    )
    parser.add_argument(
        "--input-files",
        nargs="+",
        default=[str(path) for path in DEFAULT_INPUT_FILES],
        metavar="CSV",
        help="CSV files to analyze. Defaults to ETTm2 daily, weekly, and monthly files.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory for analysis charts and summary CSV files.",
    )
    parser.add_argument("--target", default="OT", help="Prediction target column.")
    parser.add_argument(
        "--max-points",
        type=int,
        default=1500,
        help="Maximum points to show in time-series preview plots.",
    )
    parser.add_argument(
        "--lags",
        default="1,2,3,6,12,24,48,96",
        help="Comma-separated lag steps for lag-correlation analysis.",
    )
    return parser.parse_args()


def parse_lags(lag_text):
    lags = [int(value.strip()) for value in lag_text.split(",") if value.strip()]
    if not lags or any(lag <= 0 for lag in lags):
        raise ValueError("--lags must contain one or more positive integers.")
    return lags


def main():
    args = parse_args()
    input_files = [Path(path) for path in args.input_files]
    missing_files = [str(path) for path in input_files if not path.is_file()]
    if missing_files:
        raise FileNotFoundError(f"Input CSV file(s) not found: {', '.join(missing_files)}")

    analysis = load_analysis_module()
    if args.target not in analysis.ALL_VALUE_COLUMNS:
        raise ValueError(f"--target must be one of: {', '.join(analysis.ALL_VALUE_COLUMNS)}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    lags = parse_lags(args.lags)

    rows = []
    for csv_path in input_files:
        print(f"Analyzing {csv_path.name}...")
        rows.append(
            analysis.analyze_dataset(
                csv_path, output_dir, args.target, args.max_points, lags
            )
        )

    comparison_path = output_dir / "dataset_comparison_summary.csv"
    pd.DataFrame(rows).to_csv(comparison_path, index=False)
    print(f"Saved analysis outputs to: {output_dir}")
    print(f"Saved summary: {comparison_path}")


if __name__ == "__main__":
    main()
