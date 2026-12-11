import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_DIR = PROJECT_DIR / "outputs" / "02_01_model_comparison"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "outputs" / "03_01_ablation_layer"
DEFAULT_FILENAME_TEMPLATE = (
    "feat_MULL-HULL__in96__lr1em03__hs64__layers{layer}__drop0p0__ep40__max8000__seed42__{model}_test_predictions.csv"
)


def parse_args():
    parser = argparse.ArgumentParser(description="Analyze the effect of RNN/LSTM/GRU layer count.")
    parser.add_argument("--input-dir", default=str(DEFAULT_INPUT_DIR))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--layers", default="1,2,3", help="Comma-separated layer counts to analyze.")
    parser.add_argument("--models", default="RNN,LSTM,GRU", help="Comma-separated model names to analyze.")
    parser.add_argument(
        "--filename-template",
        default=DEFAULT_FILENAME_TEMPLATE,
        help="Prediction filename pattern. It must contain {layer} and {model}.",
    )
    return parser.parse_args()


def parse_list(text, value_type=str):
    return [value_type(item.strip()) for item in text.split(",") if item.strip()]


def calculate_metrics(path, model, layer):
    prediction_df = pd.read_csv(path)
    required_columns = {"actual", "predicted"}
    missing_columns = required_columns - set(prediction_df.columns)
    if missing_columns:
        raise ValueError(f"{path.name} is missing columns: {sorted(missing_columns)}")

    actual = prediction_df["actual"]
    predicted = prediction_df["predicted"]
    mse = mean_squared_error(actual, predicted)
    return {
        "model": model,
        "layers": layer,
        "MAE": mean_absolute_error(actual, predicted),
        "MSE": mse,
        "RMSE": mse**0.5,
        "R2": r2_score(actual, predicted),
        "prediction_file": path.name,
    }


def save_metric_plot(metrics_df, output_dir):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, metric in zip(axes.flat, ["MAE", "MSE", "RMSE", "R2"]):
        for model, model_df in metrics_df.groupby("model"):
            ax.plot(model_df["layers"], model_df[metric], marker="o", linewidth=2, label=model)
        ax.set_title(f"Layer Count vs {metric}")
        ax.set_xlabel("Number of Layers")
        ax.set_ylabel(metric)
        ax.set_xticks(sorted(metrics_df["layers"].unique()))
        ax.grid(alpha=0.25)
    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(output_dir / "layer_ablation_all_metrics.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    for model, model_df in metrics_df.groupby("model"):
        ax.plot(model_df["layers"], model_df["RMSE"], marker="o", linewidth=2, label=model)
    ax.set_title("Layer Ablation Test: Test RMSE")
    ax.set_xlabel("Number of Layers")
    ax.set_ylabel("RMSE (lower is better)")
    ax.set_xticks(sorted(metrics_df["layers"].unique()))
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "layer_ablation_rmse.png", dpi=150)
    plt.close(fig)


def save_summary(metrics_df, output_dir):
    baseline_layer = metrics_df["layers"].min()
    rows = []
    report_lines = ["# Layer Ablation Test Result", "", f"Baseline layer count: {baseline_layer}", ""]

    for model, model_df in metrics_df.groupby("model"):
        model_df = model_df.sort_values("layers")
        baseline_rmse = model_df.loc[model_df["layers"] == baseline_layer, "RMSE"].iloc[0]
        best_row = model_df.loc[model_df["RMSE"].idxmin()]
        report_lines.append(f"## {model}")
        report_lines.append(
            f"Best result: layer {int(best_row['layers'])}, RMSE {best_row['RMSE']:.4f}, R2 {best_row['R2']:.4f}."
        )
        for _, row in model_df.iterrows():
            rmse_change = row["RMSE"] - baseline_rmse
            rmse_change_percent = rmse_change / baseline_rmse * 100
            rows.append(
                {
                    "model": model,
                    "layers": int(row["layers"]),
                    "RMSE": row["RMSE"],
                    "baseline_layer": baseline_layer,
                    "baseline_RMSE": baseline_rmse,
                    "RMSE_change": rmse_change,
                    "RMSE_change_percent": rmse_change_percent,
                }
            )
            if row["layers"] != baseline_layer:
                direction = "improved" if rmse_change < 0 else "worsened"
                report_lines.append(
                    f"- Layer {int(row['layers'])}: RMSE {row['RMSE']:.4f} "
                    f"({abs(rmse_change):.4f}, {abs(rmse_change_percent):.2f}% {direction} vs layer {baseline_layer})."
                )
        report_lines.append("")

    pd.DataFrame(rows).to_csv(output_dir / "layer_ablation_rmse_change.csv", index=False)
    (output_dir / "layer_ablation_summary.md").write_text("\n".join(report_lines), encoding="utf-8")


def main():
    args = parse_args()
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    layers = parse_list(args.layers, int)
    models = parse_list(args.models, str)

    results = []
    missing_files = []
    for layer in layers:
        for model in models:
            filename = args.filename_template.format(layer=layer, model=model)
            path = input_dir / filename
            if not path.exists():
                missing_files.append(path)
                continue
            results.append(calculate_metrics(path, model, layer))

    if missing_files:
        missing_text = "\n".join(str(path) for path in missing_files)
        raise FileNotFoundError(f"Missing prediction files:\n{missing_text}")

    metrics_df = pd.DataFrame(results).sort_values(["model", "layers"])
    metrics_df.to_csv(output_dir / "layer_ablation_metrics.csv", index=False)
    save_metric_plot(metrics_df, output_dir)
    save_summary(metrics_df, output_dir)

    print("Saved:")
    print(output_dir / "layer_ablation_metrics.csv")
    print(output_dir / "layer_ablation_rmse_change.csv")
    print(output_dir / "layer_ablation_all_metrics.png")
    print(output_dir / "layer_ablation_rmse.png")
    print(output_dir / "layer_ablation_summary.md")


if __name__ == "__main__":
    main()
