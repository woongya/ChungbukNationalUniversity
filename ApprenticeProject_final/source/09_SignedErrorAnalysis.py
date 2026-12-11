import importlib
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# 기존 04_, 05_, 06_ 모듈 재사용
p04 = importlib.import_module("04_DecelStartPredictor")
p05 = importlib.import_module("05_DecelResidualPredictor")
p06 = importlib.import_module("06_DecelPhysicsFeatures")

OUTPUT_DIR = Path(__file__).resolve().parent / "analysis_output" / "09_signed_error_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False


def compute_signed_stats(name: str, signed_err: np.ndarray) -> Dict[str, object]:
    """
    부호 포함 정지 오차 통계 계산
    - signed_err < 0 : Overshoot (목표 위치 지나침)
    - signed_err > 0 : Undershoot (목표 위치 못 미침)
    """
    abs_err = np.abs(signed_err)
    return {
        "method": name,
        "count": len(signed_err),
        "mae_pos": float(abs_err.mean()),
        "rmse_pos": float(np.sqrt(np.mean(signed_err ** 2))),
        "p95_abs_err_pos": float(np.percentile(abs_err, 95)),
        "mean_bias_pos": float(signed_err.mean()),
        "median_err_pos": float(np.median(signed_err)),
        "max_overshoot_pos": float(signed_err.min()),
        "max_undershoot_pos": float(signed_err.max()),
        "overshoot_pct": float((signed_err < 0).mean() * 100.0),
        "undershoot_pct": float((signed_err > 0).mean() * 100.0),
    }


def plot_signed_distributions(
    err_dict: Dict[str, np.ndarray], save_path: Path
) -> None:
    """부호 포함 오차 분포 히스토그램 (Overshoot vs Undershoot 영역 구분)"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    fig.suptitle(
        "Hold-out Test (TEST_01~04) 부호 포함 정지 오차 분포 (음수=Overshoot, 양수=Undershoot)",
        fontsize=12.5,
        fontweight="bold",
    )

    bins = np.linspace(-350, 120, 48)
    items = [
        ("Original", "#C44E52", "기존 고정 제어"),
        ("04_MLP", "#4C72B0", "04_ MLP(Small) (13피처, 직접)"),
        ("06_MLP", "#55A868", "06_ MLP(Small) (33피처, 잔차)"),
    ]
    for ax, (key, color, title) in zip(axes, items):
        e = err_dict[key]
        ax.axvspan(-360, 0, color="#FEE2E2", alpha=0.45, label="Overshoot (지나침)")
        ax.axvspan(0, 130, color="#DCFCE7", alpha=0.45, label="Undershoot (못 미침)")
        ax.hist(e, bins=bins, color=color, alpha=0.85, edgecolor="white", linewidth=0.5)
        ax.axvline(0, color="red", linestyle="--", linewidth=1.3)
        ax.axvline(e.mean(), color="black", linestyle="-", linewidth=1.3, label=f"Bias={e.mean():+.1f}")
        ax.set_title(
            f"{title}\nMAE={np.abs(e).mean():.1f}, Over={(e<0).mean()*100:.1f}%, MaxOver={e.min():.1f}",
            fontsize=10,
            fontweight="bold",
        )
        ax.set_xlabel("Signed Stop Error (pos)")
        ax.set_xlim(-360, 130)
        ax.legend(loc="upper left", fontsize=8)
        ax.grid(True, linestyle="--", alpha=0.35)

    axes[0].set_ylabel("주행 횟수 (건)")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close(fig)


def main() -> None:
    print("[1] Hold-out Test 부호 포함 정지 오차(Overshoot / Undershoot) 분석 중...")

    # 1) 04_ MLP(Small) (직접 예측)
    tr4 = p04.build_dataset(p04.RAW_DATA_DIR)
    te4 = p04.build_dataset(p04.RAW_TEST_DIR)
    mdl4 = p04.get_models()["MLP(Small)"]
    mdl4.fit(tr4[p04.FEATURE_COLS].values, tr4["decel_distance"].values)
    pred4 = mdl4.predict(te4[p04.FEATURE_COLS].values)
    err4 = pred4 - te4["decel_distance"].values

    # 2) 05_ MLP(Small) (잔차 예측, 13피처)
    tr5 = tr4.copy()
    te5 = te4.copy()
    tr5["extra_coast_distance"] = tr5["decel_distance"] - tr5["planned_decel_ramp_pos"]
    mdl5 = p05.get_models()["MLP(Small)"]
    mdl5.fit(tr5[p05.FEATURE_COLS].values, tr5["extra_coast_distance"].values)
    pred5 = te5["planned_decel_ramp_pos"].values + mdl5.predict(te5[p05.FEATURE_COLS].values)
    err5 = pred5 - te5["decel_distance"].values

    # 3) 06_ MLP(Small) (잔차 예측, 33피처)
    tr6 = p06.build_dataset(p06.RAW_DATA_DIR)
    te6 = p06.build_dataset(p06.RAW_TEST_DIR)
    mdl6 = p06.get_models()["MLP(Small)"]
    mdl6.fit(tr6[p06.FEATURE_COLS].values, tr6["extra_coast_distance"].values)
    pred6 = te6["planned_decel_ramp_pos"].values + mdl6.predict(te6[p06.FEATURE_COLS].values)
    err6 = pred6 - te6["decel_distance"].values

    orig_err = te4["actual_stop_error"].values

    # 전체 부호 포함 오차 요약
    err_dict = {
        "Original": orig_err,
        "04_MLP": err4,
        "05_MLP": err5,
        "06_MLP": err6,
    }
    summary_rows = [compute_signed_stats(k, v) for k, v in err_dict.items()]
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(OUTPUT_DIR / "01_signed_error_summary.csv", index=False, encoding="utf-8-sig")

    print("\n[2] Hold-out Test 전체 부호 포함 오차 요약 (음수=Overshoot, 양수=Undershoot)")
    print(summary_df.to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    # 물체별 부호 포함 오차 요약 (04_ MLP vs 06_ MLP)
    te4["err_orig"] = orig_err
    te4["err_04_mlp"] = err4
    te6["err_06_mlp"] = err6

    obj_rows: List[Dict[str, object]] = []
    for oid in sorted(te4["object_id"].unique()):
        sub4 = te4[te4["object_id"] == oid]
        sub6 = te6[te6["object_id"] == oid]
        obj_rows.append({
            "object_id": oid,
            "count": len(sub4),
            "orig_bias": sub4["err_orig"].mean(),
            "orig_max_over": sub4["err_orig"].min(),
            "mlp04_mae": sub4["err_04_mlp"].abs().mean(),
            "mlp04_bias": sub4["err_04_mlp"].mean(),
            "mlp04_max_over": sub4["err_04_mlp"].min(),
            "mlp04_over_pct": (sub4["err_04_mlp"] < 0).mean() * 100.0,
            "mlp06_mae": sub6["err_06_mlp"].abs().mean(),
            "mlp06_bias": sub6["err_06_mlp"].mean(),
            "mlp06_max_over": sub6["err_06_mlp"].min(),
            "mlp06_over_pct": (sub6["err_06_mlp"] < 0).mean() * 100.0,
        })
    obj_df = pd.DataFrame(obj_rows)
    obj_df.to_csv(OUTPUT_DIR / "02_signed_error_by_object.csv", index=False, encoding="utf-8-sig")

    print("\n[3] 물체별 부호 포함 오차 상세 (04_ MLP vs 06_ MLP)")
    print(obj_df.to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    # 안전 마진(Safety Margin) 적용 시 Overshoot 감소 효과 시뮬레이션 (04_ MLP 기준)
    margin_rows = []
    for margin in [0, 5, 10, 15, 20, 30]:
        # 감속 거리를 margin만큼 더 길게 예측 = margin만큼 일찍 감속 시작 (+margin 방향 이동)
        shifted_err = err4 + margin
        margin_rows.append({
            "safety_margin_pos": f"+{margin} pos",
            "mae_pos": float(np.abs(shifted_err).mean()),
            "mean_bias_pos": float(shifted_err.mean()),
            "overshoot_pct": float((shifted_err < 0).mean() * 100.0),
            "severe_over_gt20_pct": float((shifted_err < -20).mean() * 100.0),
            "max_overshoot_pos": float(shifted_err.min()),
        })
    margin_df = pd.DataFrame(margin_rows)
    margin_df.to_csv(OUTPUT_DIR / "03_safety_margin_simulation.csv", index=False, encoding="utf-8-sig")

    print("\n[4] 04_ MLP 안전 마진(Safety Margin) 적용 시 Overshoot 억제 효과")
    print(margin_df.to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    # 분포 시각화 저장
    plot_signed_distributions(err_dict, OUTPUT_DIR / "fig01_signed_error_distribution.png")
    print(f"\n[5] 결과 저장 완료: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
