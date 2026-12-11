import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_DIR = PROJECT_DIR / "outputs" / "03_02_ablation_input_length"
DEFAULT_METRICS = DEFAULT_INPUT_DIR / "input_length_ablation_metrics.csv"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "outputs" / "04_02_result_analysis_input_length"


def parse_args():
    parser = argparse.ArgumentParser(description="Create a Korean report for input-length ablation results.")
    parser.add_argument("--metrics", default=str(DEFAULT_METRICS))
    parser.add_argument("--prediction-dir", default=str(DEFAULT_INPUT_DIR))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--baseline-input-length", type=int, default=96)
    return parser.parse_args()


def markdown_table(dataframe, columns):
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join(["---"] * len(columns)) + "|"]
    for _, row in dataframe.iterrows():
        values = []
        for column in columns:
            value = row[column]
            values.append(f"{value:.4f}" if isinstance(value, float) else str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def save_plots(metrics_df, output_dir):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, metric in zip(axes.flat, ["MAE", "MSE", "RMSE", "R2"]):
        ax.plot(metrics_df["input_length"], metrics_df[metric], marker="o", linewidth=2, color="#4c78a8")
        ax.set_title(f"Input Length vs {metric}")
        ax.set_xlabel("Input length (15-minute steps)")
        ax.set_ylabel(metric)
        ax.set_xticks(metrics_df["input_length"])
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "input_length_test_metrics.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(metrics_df["input_length"].astype(str), metrics_df["RMSE"], color="#4c78a8")
    best_index = metrics_df["RMSE"].idxmin()
    bars[list(metrics_df.index).index(best_index)].set_color("#54a24b")
    for bar, value in zip(bars, metrics_df["RMSE"]):
        ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.3f}", ha="center", va="bottom")
    ax.set_title("GRU Input Length Ablation: Test RMSE")
    ax.set_xlabel("Input length (15-minute steps)")
    ax.set_ylabel("RMSE (lower is better)")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "input_length_rmse_comparison.png", dpi=150)
    plt.close(fig)


def save_prediction_plot(prediction_path, input_length, output_dir):
    prediction_df = pd.read_csv(prediction_path, parse_dates=["date"])
    fig, ax = plt.subplots(figsize=(16, 5))
    ax.plot(prediction_df["date"], prediction_df["actual"], label="Actual OT", linewidth=1.2)
    ax.plot(prediction_df["date"], prediction_df["predicted"], label="Predicted OT (GRU)", linewidth=1.0)
    ax.set_title(f"Best Input Length Test Prediction: {input_length} steps")
    ax.set_xlabel("Date")
    ax.set_ylabel("OT")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "best_input_length_prediction.png", dpi=150)
    plt.close(fig)


def save_report(metrics_df, baseline, best, prediction_available, output_dir):
    report = [
        "# Input Length Ablation Test 결과 분석",
        "",
        "## 1. 실험 목적과 고정 조건",
        "",
        "과거 정보를 얼마나 길게 입력할 때 OT 예측 성능이 달라지는지 확인하기 위해 input_length만 변경하였다.",
        "",
        "- 고정 모델: GRU",
        "- 입력 변수: MULL, HULL",
        "- 예측 변수: OT",
        "- Hidden size: 64",
        "- Layer 수: 1",
        "- Epoch: 40",
        "- 변경 조건: input_length = 24, 96, 288, 672",
        "",
        "## 2. 테스트 성능 비교",
        "",
        "MAE, MSE, RMSE는 낮을수록 좋고 R2는 높을수록 좋다.",
        "",
        markdown_table(metrics_df, ["input_length", "input_period", "MAE", "MSE", "RMSE", "R2"]),
        "",
        "## 3. 기준 조건 대비 변화",
        "",
        f"기준 조건은 input_length={int(baseline['input_length'])} ({baseline['input_period']})이며 RMSE는 {baseline['RMSE']:.4f}이다.",
    ]
    for _, row in metrics_df.iterrows():
        if row["input_length"] == baseline["input_length"]:
            continue
        difference = row["RMSE"] - baseline["RMSE"]
        percentage = difference / baseline["RMSE"] * 100
        result = "개선" if difference < 0 else "악화"
        report.append(
            f"- input_length={int(row['input_length'])} ({row['input_period']}): RMSE {row['RMSE']:.4f}, "
            f"기준 대비 {abs(difference):.4f} ({abs(percentage):.2f}%) {result}."
        )

    report.extend(
        [
            "",
            "## 4. 해석",
            "",
            f"가장 낮은 RMSE는 input_length={int(best['input_length'])} ({best['input_period']})에서 나타났다. "
            "따라서 본 데이터와 GRU 설정에서는 해당 길이의 과거 정보가 가장 효과적이었다.",
            "이 결과는 입력 길이 범위에 따른 예측 성능의 차이를 보여주는 것이며, 장기 의존성 자체를 직접 측정한 결과로 단정할 수는 없다.",
            "입력 길이가 길어질수록 항상 성능이 좋아진다면 더 긴 과거 정보가 도움이 된다고 해석할 수 있고, 성능이 악화된다면 오래된 정보 또는 모델 복잡도가 일반화에 불리하게 작용했을 가능성이 있다.",
            "",
            "## 5. 시각화와 결론",
            "",
            "`input_length_test_metrics.png`와 `input_length_rmse_comparison.png`에서 조건별 성능 변화를 확인할 수 있다.",
        ]
    )
    if prediction_available:
        report.append("`best_input_length_prediction.png`은 최적 입력 길이 조건에서 실제 OT와 예측 OT를 비교한 그래프이다.")
    report.append(
        f"최종적으로 GRU의 input_length는 **{int(best['input_length'])} ({best['input_period']})**를 선택하는 것이 가장 적절하다."
    )
    (output_dir / "input_length_result_report.md").write_text("\n".join(report), encoding="utf-8")


def main():
    args = parse_args()
    metrics_df = pd.read_csv(args.metrics).sort_values("input_length").reset_index(drop=True)
    required = {"input_length", "input_period", "MAE", "MSE", "RMSE", "R2"}
    missing = required - set(metrics_df.columns)
    if missing:
        raise ValueError(f"Metrics file is missing columns: {sorted(missing)}")
    baseline_rows = metrics_df[metrics_df["input_length"] == args.baseline_input_length]
    if baseline_rows.empty:
        raise ValueError(f"Baseline input_length={args.baseline_input_length} was not found.")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    baseline = baseline_rows.iloc[0]
    best = metrics_df.loc[metrics_df["RMSE"].idxmin()]
    metrics_df["RMSE_change_from_96"] = metrics_df["RMSE"] - baseline["RMSE"]
    metrics_df["RMSE_change_percent_from_96"] = metrics_df["RMSE_change_from_96"] / baseline["RMSE"] * 100
    metrics_df.to_csv(output_dir / "input_length_result_metrics.csv", index=False)
    save_plots(metrics_df, output_dir)

    prediction_path = Path(args.prediction_dir) / f"GRU_input_length_{int(best['input_length'])}_test_predictions.csv"
    prediction_available = prediction_path.exists()
    if prediction_available:
        save_prediction_plot(prediction_path, int(best["input_length"]), output_dir)
    save_report(metrics_df, baseline, best, prediction_available, output_dir)

    print("Saved:")
    print(output_dir / "input_length_result_metrics.csv")
    print(output_dir / "input_length_test_metrics.png")
    print(output_dir / "input_length_rmse_comparison.png")
    if prediction_available:
        print(output_dir / "best_input_length_prediction.png")
    print(output_dir / "input_length_result_report.md")


if __name__ == "__main__":
    main()
