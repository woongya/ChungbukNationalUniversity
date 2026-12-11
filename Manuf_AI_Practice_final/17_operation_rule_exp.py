from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_curve

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False


def select_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    prec, rec, ths = precision_recall_curve(y_true, scores)
    if len(ths) == 0:
        return float(np.median(scores))
    f1s = (2.0 * prec[:-1] * rec[:-1]) / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    return float(ths[int(np.argmax(f1s))])


def select_high_recall_threshold(y_true: np.ndarray, scores: np.ndarray, target_recall: float = 0.96) -> float:
    prec, rec, ths = precision_recall_curve(y_true, scores)
    if len(ths) == 0:
        return float(np.median(scores))
    valid = np.where(rec[:-1] >= target_recall)[0]
    if len(valid) == 0:
        return float(ths[0])
    # Among thresholds achieving target recall, choose the highest threshold (lowest FP)
    best_idx = int(valid[-1])
    return float(ths[best_idx])


def eval_single_rule(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    fn_cost: float,
    fp_cost: float,
) -> dict[str, float | int]:
    y_pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    total_cost = float(fn * fn_cost + fp * fp_cost)
    total_defects = max(int((y_true == 1).sum()), 1)
    total_goods = max(int((y_true == 0).sum()), 1)
    return {
        "T1": round(threshold, 6),
        "T2": round(threshold, 6),
        "auto_pass": int(tn + fn),
        "reinspect_count": 0,
        "reinspect_rate_pct": 0.0,
        "auto_reject": int(tp + fp),
        "FN_escape": int(fn),
        "FP_scrap": int(fp),
        "TP_caught": int(tp),
        "effective_recall": round(float(tp / total_defects), 4),
        "auto_fpr": round(float(fp / total_goods), 4),
        "fn_cost_sum": round(float(fn * fn_cost), 2),
        "fp_cost_sum": round(float(fp * fp_cost), 2),
        "reinspect_cost_sum": 0.0,
        "total_cost": round(total_cost, 2),
    }


def eval_two_stage_rule(
    y_true: np.ndarray,
    scores: np.ndarray,
    t1: float,
    t2: float,
    fn_cost: float,
    fp_cost: float,
    reinspect_cost: float,
) -> dict[str, float | int]:
    auto_pass_mask = scores < t1
    auto_reject_mask = scores >= t2
    reinspect_mask = (~auto_pass_mask) & (~auto_reject_mask)

    fn_escape = int(((y_true == 1) & auto_pass_mask).sum())
    fp_scrap = int(((y_true == 0) & auto_reject_mask).sum())
    tp_auto = int(((y_true == 1) & auto_reject_mask).sum())
    tp_re = int(((y_true == 1) & reinspect_mask).sum())
    reinspect_cnt = int(reinspect_mask.sum())

    total_cost = float(fn_escape * fn_cost + fp_scrap * fp_cost + reinspect_cnt * reinspect_cost)
    total_defects = max(int((y_true == 1).sum()), 1)
    total_goods = max(int((y_true == 0).sum()), 1)

    return {
        "T1": round(t1, 6),
        "T2": round(t2, 6),
        "auto_pass": int(auto_pass_mask.sum()),
        "reinspect_count": reinspect_cnt,
        "reinspect_rate_pct": round(float(reinspect_cnt / max(len(y_true), 1) * 100.0), 2),
        "auto_reject": int(auto_reject_mask.sum()),
        "FN_escape": fn_escape,
        "FP_scrap": fp_scrap,
        "TP_caught": int(tp_auto + tp_re),
        "effective_recall": round(float((tp_auto + tp_re) / total_defects), 4),
        "auto_fpr": round(float(fp_scrap / total_goods), 4),
        "fn_cost_sum": round(float(fn_escape * fn_cost), 2),
        "fp_cost_sum": round(float(fp_scrap * fp_cost), 2),
        "reinspect_cost_sum": round(float(reinspect_cnt * reinspect_cost), 2),
        "total_cost": round(total_cost, 2),
    }


def optimize_two_stage_thresholds(
    y_val: np.ndarray,
    val_scores: np.ndarray,
    fn_cost: float,
    fp_cost: float,
    reinspect_cost: float,
    max_reinspect_rate: float = 0.20,
) -> tuple[float, float]:
    quantiles = np.linspace(0.50, 0.995, 65)
    grid = np.unique(np.quantile(val_scores, quantiles))
    best_cost = float("inf")
    best_pair = (float(grid[0]), float(grid[-1]))
    n = max(len(y_val), 1)

    for i, t1 in enumerate(grid):
        for t2 in grid[i:]:
            re_rate = float(((val_scores >= t1) & (val_scores < t2)).sum() / n)
            if re_rate > max_reinspect_rate:
                continue
            fn_escape = int(((y_val == 1) & (val_scores < t1)).sum())
            fp_scrap = int(((y_val == 0) & (val_scores >= t2)).sum())
            re_cnt = int(((val_scores >= t1) & (val_scores < t2)).sum())
            cost = fn_escape * fn_cost + fp_scrap * fp_cost + re_cnt * reinspect_cost
            if cost < best_cost:
                best_cost = cost
                best_pair = (float(t1), float(t2))
    return best_pair


def plot_score_distributions(
    test_df: pd.DataFrame,
    model_rules: dict[str, dict[str, dict[str, float | int]]],
    models_to_plot: list[str],
    out_path: Path,
) -> None:
    n_models = len(models_to_plot)
    fig, axes = plt.subplots(1, n_models, figsize=(7.0 * n_models, 5.0), dpi=140)
    if n_models == 1:
        axes = [axes]

    y_test = test_df["y_true"].to_numpy(dtype=int)
    for ax, model_name in zip(axes, models_to_plot):
        scores = test_df[f"score_{model_name}"].to_numpy(dtype=float)
        good_sc = scores[y_test == 0]
        def_sc = scores[y_test == 1]

        lo = float(np.percentile(scores, 1))
        hi = float(np.percentile(scores, 99.5))
        bins = np.linspace(lo, hi, 38)

        ax.hist(good_sc, bins=bins, alpha=0.65, color="#16a34a", label=f"Normal (n={len(good_sc)})", density=True)
        ax.hist(def_sc, bins=bins, alpha=0.65, color="#dc2626", label=f"Defect (n={len(def_sc)})", density=True)

        two_stage = model_rules[model_name]["TwoStage_CostOpt"]
        t1 = float(two_stage["T1"])
        t2 = float(two_stage["T2"])

        ax.axvspan(t1, t2, color="#f59e0b", alpha=0.18, label=f"Re-inspect Zone ({two_stage['reinspect_rate_pct']}%)")
        ax.axvline(t1, color="#d97706", linestyle="--", linewidth=2.0, label=f"T1={t1:.4f}")
        ax.axvline(t2, color="#991b1b", linestyle="-", linewidth=2.0, label=f"T2={t2:.4f}")

        disp_name = model_name.replace("TAD_", "FeatAD_")
        ax.set_title(f"{disp_name}\n(Test FN={two_stage['FN_escape']}, FP={two_stage['FP_scrap']}, Cost={two_stage['total_cost']})")
        ax.set_xlabel("Anomaly Score")
        ax.set_ylabel("Density")
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(alpha=0.25)

    fig.suptitle("Anomaly Score Distribution & Two-Stage Operation Thresholds (T1 / T2)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_cost_comparison(comp_df: pd.DataFrame, target_model: str, out_path: Path) -> None:
    sub = comp_df[comp_df["model"] == target_model].copy()
    if sub.empty:
        return

    rules = sub["rule"].tolist()
    fn_c = sub["fn_cost_sum"].to_numpy(dtype=float)
    fp_c = sub["fp_cost_sum"].to_numpy(dtype=float)
    re_c = sub["reinspect_cost_sum"].to_numpy(dtype=float)
    totals = sub["total_cost"].to_numpy(dtype=float)
    fns = sub["FN_escape"].to_numpy(dtype=int)

    x = np.arange(len(rules))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=140)

    ax1.bar(x, fn_c, color="#dc2626", label="FN 유출 비용 (×10)")
    ax1.bar(x, fp_c, bottom=fn_c, color="#3b82f6", label="FP 오폐기 비용 (×3)")
    ax1.bar(x, re_c, bottom=fn_c + fp_c, color="#f59e0b", label="재검사 비용 (×1)")
    for i, tot in enumerate(totals):
        ax1.text(i, tot + max(totals.max() * 0.02, 2.0), f"{tot:.1f}", ha="center", va="bottom", fontweight="bold")
    ax1.set_ylim(0, max(totals.max() * 1.16, 10.0))
    ax1.set_xticks(x)
    ax1.set_xticklabels(rules, rotation=15, ha="right")
    ax1.set_ylabel("Total Operational Cost")
    ax1.set_title(f"[{target_model}] 운영 규칙별 총 비용 비교")
    ax1.legend(fontsize=8)
    ax1.grid(axis="y", alpha=0.3)

    colors = ["#94a3b8", "#64748b", "#3b82f6", "#16a34a"]
    ax2.bar(x, fns, color=colors[: len(x)])
    for i, fn_val in enumerate(fns):
        ax2.text(i, fn_val + max(fns.max() * 0.03, 0.3), f"{fn_val}건", ha="center", va="bottom", fontweight="bold")
    ax2.set_ylim(0, max(fns.max() * 1.18, 2.0))
    ax2.set_xticks(x)
    ax2.set_xticklabels(rules, rotation=15, ha="right")
    ax2.set_ylabel("Escaped Defects (FN 건수)")
    ax2.set_title(f"[{target_model}] 운영 규칙별 불량 유출(FN) 건수")
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_confusion_matrices(
    test_df: pd.DataFrame,
    model_rules: dict[str, dict[str, dict[str, float | int]]],
    models_to_plot: list[str],
    out_path: Path,
) -> None:
    y_test = test_df["y_true"].to_numpy(dtype=int)
    n_models = len(models_to_plot)
    fig, axes = plt.subplots(1, n_models, figsize=(5.2 * n_models, 4.4), dpi=140)
    if n_models == 1:
        axes = [axes]

    for ax, model_name in zip(axes, models_to_plot):
        scores = test_df[f"score_{model_name}"].to_numpy(dtype=float)
        t_f1 = float(model_rules[model_name]["Single_F1Max"]["T1"])
        y_pred = (scores >= t_f1).astype(int)
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

        ax.imshow(cm, cmap="Blues")
        for r in range(2):
            for c in range(2):
                ax.text(
                    c,
                    r,
                    f"{cm[r, c]}",
                    ha="center",
                    va="center",
                    fontsize=13,
                    fontweight="bold",
                    color="white" if cm[r, c] > cm.max() * 0.5 else "black",
                )
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred Good", "Pred Defect"])
        ax.set_yticklabels(["True Good", "True Defect"])
        disp_name = model_name.replace("TAD_", "FeatAD_")
        ax.set_title(f"{disp_name}\n(Single_F1Max)")

    fig.suptitle("Test Confusion Matrices (F1-Max Threshold on Val)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="VI. 운영 규칙 설계 실험 (단일 임계값 vs 2단계 T1/T2 비용 최적화)")
    parser.add_argument("--benchmark-dir", type=Path, default=Path("outputs/experiments/scale_1.5/16_benchmark"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/experiments/scale_1.5/17_operation_rules"))
    parser.add_argument("--fn-cost", type=float, default=10.0, help="불량 유출(FN) 건당 손실 비용")
    parser.add_argument("--fp-cost", type=float, default=3.0, help="양품 오폐기(FP) 건당 손실 비용")
    parser.add_argument("--reinspect-cost", type=float, default=1.0, help="주의 구간 재검사 건당 비용")
    parser.add_argument("--max-reinspect-rate", type=float, default=0.20, help="허용 최대 재검사 비율 (기본 20%%)")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    val_df = pd.read_csv(args.benchmark_dir / "val_predictions.csv")
    test_df = pd.read_csv(args.benchmark_dir / "test_predictions.csv")
    y_val = val_df["y_true"].to_numpy(dtype=int)
    y_test = test_df["y_true"].to_numpy(dtype=int)

    score_cols = [c for c in val_df.columns if c.startswith("score_")]
    candidate_models = [c.replace("score_", "", 1) for c in score_cols]

    # Pick key representative models (including any Hybrid_* dynamically)
    hybrid_models = [m for m in candidate_models if m.startswith("Hybrid_")]
    preferred = [
        "VAD_ConvAE",
        *hybrid_models,
        "TAD_LOF_12feat",
        "TAD_OCSVM_12feat",
        "TAD_Mahalanobis_12feat",
    ]
    selected_models = [m for m in preferred if m in candidate_models]
    if not selected_models:
        selected_models = candidate_models[:3]

    rows: list[dict[str, object]] = []
    model_rules: dict[str, dict[str, dict[str, float | int]]] = {}

    for model_name in selected_models:
        va_sc = val_df[f"score_{model_name}"].to_numpy(dtype=float)
        te_sc = test_df[f"score_{model_name}"].to_numpy(dtype=float)

        t_p99 = float(np.quantile(va_sc[y_val == 0], 0.99))
        t_f1 = select_f1_threshold(y_val, va_sc)
        t_hi_rec = select_high_recall_threshold(y_val, va_sc, target_recall=0.96)
        t1_opt, t2_opt = optimize_two_stage_thresholds(
            y_val,
            va_sc,
            fn_cost=args.fn_cost,
            fp_cost=args.fp_cost,
            reinspect_cost=args.reinspect_cost,
            max_reinspect_rate=args.max_reinspect_rate,
        )

        rule_evals = {
            "Single_P99": eval_single_rule(y_test, te_sc, t_p99, args.fn_cost, args.fp_cost),
            "Single_F1Max": eval_single_rule(y_test, te_sc, t_f1, args.fn_cost, args.fp_cost),
            "Single_HighRecall": eval_single_rule(y_test, te_sc, t_hi_rec, args.fn_cost, args.fp_cost),
            "TwoStage_CostOpt": eval_two_stage_rule(
                y_test, te_sc, t1_opt, t2_opt, args.fn_cost, args.fp_cost, args.reinspect_cost
            ),
        }
        model_rules[model_name] = rule_evals

        base_cost = float(rule_evals["Single_F1Max"]["total_cost"])
        for rule_name, metrics in rule_evals.items():
            cur_cost = float(metrics["total_cost"])
            saving_pct = ((base_cost - cur_cost) / base_cost * 100.0) if base_cost > 0 else 0.0
            rec: dict[str, object] = {
                "model": model_name,
                "rule": rule_name,
                **metrics,
                "cost_saving_vs_f1max_pct": round(saving_pct, 1),
            }
            rows.append(rec)

    comp_df = pd.DataFrame(rows)
    comp_df.to_csv(args.output_dir / "operation_rule_comparison.csv", index=False, encoding="utf-8-sig")

    plot_models = [m for m in ("VAD_ConvAE", *hybrid_models[:1]) if m in model_rules]
    if plot_models:
        plot_score_distributions(test_df, model_rules, plot_models, args.output_dir / "score_distribution_t1_t2.png")

    if "VAD_ConvAE" in model_rules:
        plot_cost_comparison(comp_df, "VAD_ConvAE", args.output_dir / "cost_comparison_chart.png")

    cm_models = [m for m in ("VAD_ConvAE", *hybrid_models[:1], "TAD_Mahalanobis_12feat") if m in model_rules]
    if cm_models:
        plot_confusion_matrices(test_df, model_rules, cm_models, args.output_dir / "confusion_matrices.png")

    summary = {
        "cost_params": {
            "fn_cost": args.fn_cost,
            "fp_cost": args.fp_cost,
            "reinspect_cost": args.reinspect_cost,
            "max_reinspect_rate": args.max_reinspect_rate,
        },
        "models_evaluated": selected_models,
        "best_by_total_cost": comp_df.sort_values("total_cost").head(5).to_dict(orient="records"),
    }
    with (args.output_dir / "operation_rule_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("[DONE] Operation rule experiment saved to:", args.output_dir)
    print(
        comp_df[
            [
                "model",
                "rule",
                "FN_escape",
                "FP_scrap",
                "reinspect_count",
                "reinspect_rate_pct",
                "effective_recall",
                "total_cost",
                "cost_saving_vs_f1max_pct",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
