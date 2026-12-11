import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_DIR = PROJECT_DIR / "outputs" / "02_01_model_comparison"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "outputs" / "03_03_ablation_each_model"
DEFAULT_FILENAME_TEMPLATE = (
    "feat_MULL-HULL__in{input_length}__lr1em03__hs64__layers1__drop0p0__ep40__max8000__seed42__{model}_test_predictions.csv"
)


def parse_args():
    parser = argparse.ArgumentParser(description="Analyze input-length changes for RNN, LSTM, and GRU.")
    parser.add_argument("--input-dir", default=str(DEFAULT_INPUT_DIR))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--input-lengths", default="48,96,672,1344")
    parser.add_argument("--models", default="RNN,LSTM,GRU")
    parser.add_argument("--filename-template", default=DEFAULT_FILENAME_TEMPLATE)
    return parser.parse_args()


def parse_list(text, cast=str):
    return [cast(value.strip()) for value in text.split(",") if value.strip()]


def calculate_metrics(path, model, input_length):
    prediction_df = pd.read_csv(path)
    required = {"actual", "predicted"}
    missing = required - set(prediction_df.columns)
    if missing:
        raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")
    mse = mean_squared_error(prediction_df["actual"], prediction_df["predicted"])
    return {
        "model": model,
        "input_length": input_length,
        "input_period": f"{input_length / 4:g} hours",
        "MAE": mean_absolute_error(prediction_df["actual"], prediction_df["predicted"]),
        "MSE": mse,
        "RMSE": math.sqrt(mse),
        "R2": r2_score(prediction_df["actual"], prediction_df["predicted"]),
        "prediction_file": path.name,
    }


def save_plots(metrics_df, output_dir):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, metric in zip(axes.flat, ["MAE", "MSE", "RMSE", "R2"]):
        for model, model_df in metrics_df.groupby("model"):
            ax.plot(model_df["input_length"], model_df[metric], marker="o", linewidth=2, label=model)
        ax.set_title(f"Input Length vs {metric}")
        ax.set_xlabel("Input length (15-minute steps)")
        ax.set_ylabel(metric)
        ax.set_xticks(sorted(metrics_df["input_length"].unique()))
        ax.grid(alpha=0.25)
    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(output_dir / "each_model_input_length_all_metrics.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    for model, model_df in metrics_df.groupby("model"):
        ax.plot(model_df["input_length"], model_df["RMSE"], marker="o", linewidth=2, label=model)
    ax.set_title("RNN / LSTM / GRU: Input Length vs Test RMSE")
    ax.set_xlabel("Input length (15-minute steps)")
    ax.set_ylabel("RMSE (lower is better)")
    ax.set_xticks(sorted(metrics_df["input_length"].unique()))
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "each_model_input_length_rmse.png", dpi=150)
    plt.close(fig)


def markdown_table(dataframe, columns):
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join(["---"] * len(columns)) + "|"]
    for _, row in dataframe.iterrows():
        values = []
        for column in columns:
            value = row[column]
            values.append(f"{value:.4f}" if isinstance(value, float) else str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def save_summary(metrics_df, output_dir):
    report = [
        "# 모델별 Input Length Ablation Test 결과",
        "",
        "## 실험 조건",
        "",
        "- 입력 변수: MULL, HULL",
        "- 예측 변수: OT",
        "- Hidden size: 64",
        "- Layer 수: 1",
        "- Epoch: 40",
        "- Seed: 42",
        "- 변경 조건: input_length = 48, 96, 672, 1344",
        "",
        "## 성능 비교",
        "",
        markdown_table(metrics_df, ["model", "input_length", "input_period", "MAE", "MSE", "RMSE", "R2"]),
        "",
        "## 모델별 해석",
        "",
    ]
    summary_rows = []
    for model, model_df in metrics_df.groupby("model"):
        model_df = model_df.sort_values("input_length")
        best = model_df.loc[model_df["RMSE"].idxmin()]
        baseline = model_df.loc[model_df["input_length"] == 96]
        baseline_rmse = baseline.iloc[0]["RMSE"] if not baseline.empty else None
        report.append(
            f"- {model}: 최적 input_length는 {int(best['input_length'])} ({best['input_period']})이며, RMSE는 {best['RMSE']:.4f}이다."
        )
        for _, row in model_df.iterrows():
            change = None if baseline_rmse is None else row["RMSE"] - baseline_rmse
            summary_rows.append(
                {
                    "model": model,
                    "input_length": int(row["input_length"]),
                    "RMSE": row["RMSE"],
                    "RMSE_change_from_96": change,
                    "RMSE_change_percent_from_96": None if change is None else change / baseline_rmse * 100,
                }
            )
    overall_best = metrics_df.loc[metrics_df["RMSE"].idxmin()]
    report.extend(
        [
            "",
            "## 전체 결론",
            "",
            f"모든 조건 중 최저 RMSE는 **{overall_best['model']}**, input_length **{int(overall_best['input_length'])}** "
            f"({overall_best['input_period']})에서의 **{overall_best['RMSE']:.4f}**이다.",
            "이 분석은 모델별로 과거 입력 길이를 바꾸었을 때의 성능 변화이며, 다른 하이퍼파라미터는 고정된 조건에서 해석해야 한다.",
        ]
    )
    pd.DataFrame(summary_rows).to_csv(output_dir / "each_model_input_length_rmse_change.csv", index=False)
    (output_dir / "each_model_input_length_summary.md").write_text("\n".join(report), encoding="utf-8")


def main():
    args = parse_args()
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    input_lengths = parse_list(args.input_lengths, int)
    models = parse_list(args.models)
    results = []
    missing_files = []

    for model in models:
        for input_length in input_lengths:
            filename = args.filename_template.format(model=model, input_length=input_length)
            path = input_dir / filename
            if path.exists():
                results.append(calculate_metrics(path, model, input_length))
            else:
                missing_files.append(path)
    if missing_files:
        raise FileNotFoundError("Missing prediction files:\n" + "\n".join(str(path) for path in missing_files))

    metrics_df = pd.DataFrame(results).sort_values(["model", "input_length"])
    metrics_df.to_csv(output_dir / "each_model_input_length_metrics.csv", index=False)
    pd.pivot_table(metrics_df, index="input_length", columns="model", values="RMSE").to_csv(
        output_dir / "each_model_input_length_rmse_pivot.csv"
    )
    save_plots(metrics_df, output_dir)
    save_summary(metrics_df, output_dir)
    print(f"Saved analysis results to {output_dir}")


if __name__ == "__main__":
    main()
