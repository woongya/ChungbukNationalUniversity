import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_EXPERIMENT_PREFIX = "feat_MULL-HULL__in96__lr1em03__hs64__layers1__drop0p0__ep40__max8000__seed42"
DEFAULT_MODEL_DIR = PROJECT_DIR / "outputs" / "02_01_model_comparison"
DEFAULT_MODEL_METRICS = DEFAULT_MODEL_DIR / f"{DEFAULT_EXPERIMENT_PREFIX}__model_metrics.csv"
DEFAULT_CONFIG = DEFAULT_MODEL_DIR / f"{DEFAULT_EXPERIMENT_PREFIX}__experiment_config.csv"
DEFAULT_LAYER_METRICS = PROJECT_DIR / "outputs" / "03_01_ablation_layer" / "layer_ablation_metrics.csv"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "outputs" / "04_01_result_analysis"


def parse_args():
    parser = argparse.ArgumentParser(description="Create final test evaluation and report materials.")
    parser.add_argument("--model-metrics", default=str(DEFAULT_MODEL_METRICS))
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--layer-metrics", default=str(DEFAULT_LAYER_METRICS))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    return parser.parse_args()


def markdown_table(dataframe, columns):
    headers = "| " + " | ".join(columns) + " |"
    separator = "|" + "|".join(["---"] * len(columns)) + "|"
    rows = []
    for _, row in dataframe.iterrows():
        values = []
        for column in columns:
            value = row[column]
            values.append(f"{value:.4f}" if isinstance(value, float) else str(value))
        rows.append("| " + " | ".join(values) + " |")
    return "\n".join([headers, separator] + rows)


def save_metric_plots(metrics_df, output_dir):
    ordered = metrics_df.sort_values("RMSE")
    colors = ["#54a24b" if rank == 0 else "#4c78a8" for rank in range(len(ordered))]
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(ordered["model"], ordered["RMSE"], color=colors)
    for bar, value in zip(bars, ordered["RMSE"]):
        ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.3f}", ha="center", va="bottom")
    ax.set_title("Test RMSE Comparison")
    ax.set_ylabel("RMSE (lower is better)")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "test_rmse_comparison.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for ax, metric in zip(axes.flat, ["MAE", "MSE", "RMSE", "R2"]):
        ax.bar(metrics_df["model"], metrics_df[metric], color=["#4c78a8", "#f58518", "#54a24b"])
        ax.set_title(f"Test {metric}")
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "test_all_metrics_comparison.png", dpi=150)
    plt.close(fig)


def save_best_prediction_plot(prediction_path, best_model, output_dir):
    prediction_df = pd.read_csv(prediction_path, parse_dates=["date"])
    fig, ax = plt.subplots(figsize=(16, 5))
    ax.plot(prediction_df["date"], prediction_df["actual"], label="Actual OT", linewidth=1.2)
    ax.plot(prediction_df["date"], prediction_df["predicted"], label=f"Predicted OT ({best_model})", linewidth=1.0)
    ax.set_title(f"Best Model Test Prediction: {best_model}")
    ax.set_xlabel("Date")
    ax.set_ylabel("OT")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "best_model_test_prediction.png", dpi=150)
    plt.close(fig)


def model_comment(model, rank, row):
    if rank == 1:
        return (
            f"{model}은(는) RMSE {row['RMSE']:.4f}, R2 {row['R2']:.4f}로 이번 실험에서 가장 우수했다. "
            "게이트 기반 순환 구조가 현재 입력 데이터의 시간적 패턴을 가장 효과적으로 학습한 것으로 해석할 수 있다."
        )
    if model == "RNN":
        return (
            f"RNN은(는) RMSE {row['RMSE']:.4f}로 {rank}위였다. 구조가 단순하고 계산 복잡도가 낮지만, "
            "장기 의존성을 유지하는 데 한계가 있을 수 있다."
        )
    if model == "LSTM":
        return (
            f"LSTM은(는) RMSE {row['RMSE']:.4f}로 {rank}위였다. 게이트를 통해 장기 의존성을 모델링할 수 있으나, "
            "이번 설정에서는 더 많은 파라미터가 일반화 성능 향상으로 이어지지 않았다."
        )
    return f"{model}은(는) RMSE {row['RMSE']:.4f}로 {rank}위였다."


def save_report(metrics_df, config_df, layer_metrics_path, output_dir, prediction_available):
    ranked = metrics_df.sort_values("RMSE").reset_index(drop=True)
    best = ranked.iloc[0]
    config = dict(zip(config_df["key"], config_df["value"])) if config_df is not None else {}
    report = [
        "# 최종 성능평가 및 결과 분석",
        "",
        "## 1. 실험 설정",
        "",
        f"- 입력 변수: `{config.get('features', 'MULL,HULL')}`",
        f"- 예측 변수: `{config.get('target', 'OT')}`",
        f"- 입력 길이: `{config.get('input_length', '96')}` (15분 단위 데이터의 과거 24시간)",
        f"- Hidden size: `{config.get('hidden_size', '64')}`",
        f"- 기준 layer 수: `{config.get('num_layers', '1')}`",
        f"- Epoch: `{config.get('epochs', '40')}`",
        f"- Seed: `{config.get('seed', '42')}`",
        "",
        "## 2. 최종 테스트 성능",
        "",
        "학습에 사용하지 않은 테스트 데이터로 최종 성능을 평가하였다. MAE, MSE, RMSE는 낮을수록 좋고 R2는 높을수록 좋다.",
        "",
        markdown_table(ranked, ["model", "MAE", "MSE", "RMSE", "R2"]),
        "",
        f"결론: **{best['model']}**이(가) RMSE **{best['RMSE']:.4f}**, R2 **{best['R2']:.4f}**로 가장 우수한 최종 성능을 보였다.",
        "",
        "관련 시각화 파일: `test_rmse_comparison.png`, `test_all_metrics_comparison.png`",
        "",
        "## 3. 모델별 장단점 분석",
        "",
    ]
    for rank, (_, row) in enumerate(ranked.iterrows(), start=1):
        report.append(f"- {model_comment(row['model'], rank, row)}")

    report.extend(["", "## 4. 예측 결과 시각화", ""])
    if prediction_available:
        report.append(
            "`best_model_test_prediction.png`은 전체 테스트 기간에서 실제 OT와 최고 성능 모델의 예측 OT를 비교한 그래프이다."
        )
    else:
        report.append("최고 성능 모델의 예측 CSV를 찾지 못하여 예측 그래프를 생성하지 못했다.")

    report.extend(["", "## 5. Layer Ablation Test", ""])
    if layer_metrics_path.exists():
        layer_df = pd.read_csv(layer_metrics_path)
        layer_best = layer_df.loc[layer_df["RMSE"].idxmin()]
        report.extend(
            [
                "다른 하이퍼파라미터는 고정하고 layer 수만 변경하여 성능 변화를 분석하였다.",
                "",
                markdown_table(layer_df.sort_values(["model", "layers"]), ["model", "layers", "MAE", "RMSE", "R2"]),
                "",
                f"Layer ablation에서 가장 좋은 조건은 **{layer_best['model']}의 layer {int(layer_best['layers'])}개**이며, RMSE는 **{layer_best['RMSE']:.4f}**이다.",
                "상세 변화 그래프는 `../03_01_ablation_layer/layer_ablation_rmse.png`에서 확인할 수 있다.",
            ]
        )
    else:
        report.append("Layer ablation 성능 지표 파일을 찾지 못했다.")

    report.extend(
        [
            "",
            "## 6. 최종 결론",
            "",
            f"ETTm2 OT 예측 문제에서 테스트 RMSE가 가장 낮은 **{best['model']}**을 최종 모델로 선정한다. "
            "이 결과는 입력 변수 MULL, HULL, 입력 길이 96, 그리고 본 실험에서 사용한 학습 조건을 기준으로 해석해야 한다.",
        ]
    )
    (output_dir / "final_report.md").write_text("\n".join(report), encoding="utf-8")


def main():
    args = parse_args()
    metrics_path = Path(args.model_metrics)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics_df = pd.read_csv(metrics_path)
    required_columns = {"model", "MAE", "MSE", "RMSE", "R2"}
    missing = required_columns - set(metrics_df.columns)
    if missing:
        raise ValueError(f"Model metrics file is missing columns: {sorted(missing)}")
    metrics_df = metrics_df[list(required_columns)].sort_values("RMSE")
    metrics_df.to_csv(output_dir / "final_test_metrics.csv", index=False)
    save_metric_plots(metrics_df, output_dir)

    best_model = metrics_df.iloc[0]["model"]
    prediction_filename = metrics_path.name.replace("model_metrics.csv", f"{best_model}_test_predictions.csv")
    prediction_path = metrics_path.parent / prediction_filename
    prediction_available = prediction_path.exists()
    if prediction_available:
        save_best_prediction_plot(prediction_path, best_model, output_dir)

    config_path = Path(args.config)
    config_df = pd.read_csv(config_path) if config_path.exists() else None
    save_report(metrics_df, config_df, Path(args.layer_metrics), output_dir, prediction_available)

    print("Saved:")
    print(output_dir / "final_test_metrics.csv")
    print(output_dir / "test_rmse_comparison.png")
    print(output_dir / "test_all_metrics_comparison.png")
    if prediction_available:
        print(output_dir / "best_model_test_prediction.png")
    print(output_dir / "final_report.md")


if __name__ == "__main__":
    main()
