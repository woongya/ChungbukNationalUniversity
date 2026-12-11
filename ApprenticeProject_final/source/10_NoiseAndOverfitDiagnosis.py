import importlib
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import LeaveOneGroupOut

# 기존 01_, 06_ 모듈 재사용
da = importlib.import_module("01_DataAnalysis")
p06 = importlib.import_module("06_DecelPhysicsFeatures")

OUTPUT_DIR = Path(__file__).resolve().parent / "analysis_output" / "10_noise_overfit_diagnosis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

# 분석 대상 연속형 관측 피처 (고정 설정값 5개 제외)
OBSERVED_FEATURES = [c for c in p06.FEATURE_COLS if c not in p06.DRIVE_OPTION_COLS]

NOISE_PRONE_FEATURES = {
    "early_dv_dt", "late_dv_dt", "dv_dt_mean",
    "inertia_proxy", "tau_proxy", "coast_proxy_pos",
    "accel_q1_dv_dt", "accel_q2_dv_dt", "accel_q3_dv_dt", "accel_q4_dv_dt",
    "accel_curvature_mean", "accel_mid_curvature",
}


def compute_repeatability_noise(df: pd.DataFrame) -> pd.DataFrame:
    """
    동일 조건 (object_id, max_pwm, pwm_up, pwm_down)의 반복 측정(cycle 1, 2, 3) 간
    변동성(노이즈)을 피처별로 정량 측정합니다.
    - repeat_cv_pct: 동일 조건 반복 간 (std / (|mean| + eps)) * 100 의 중앙값(%)
    - repeat_nrmse_pct: 동일 조건 반복 간 std / 전체 IQR * 100 (스케일 정규화 노이즈 비율)
    - train_test_shift_ratio: Train 대비 Test 분포 분산/범위 이탈 정도
    """
    cond_cols = ["object_id", "max_pwm", "pwm_up", "pwm_down"]
    grouped = df.groupby(cond_cols)

    rows: List[Dict[str, object]] = []
    for feat in OBSERVED_FEATURES:
        q75, q25 = np.percentile(df[feat].values, [75, 25])
        iqr = max(q75 - q25, 1e-6)

        cvs = []
        nrmses = []
        for _, grp in grouped:
            if len(grp) < 2:
                continue
            vals = grp[feat].values.astype(float)
            s = float(np.std(vals, ddof=1))
            m = float(np.mean(np.abs(vals)))
            if m > 1e-6:
                cvs.append((s / m) * 100.0)
            nrmses.append((s / iqr) * 100.0)

        category = "미분/나눗셈 (노이즈 민감)" if feat in NOISE_PRONE_FEATURES else "적분/평균/비율 (안정)"
        rows.append({
            "feature": feat,
            "category": category,
            "repeat_cv_median_pct": float(np.median(cvs)) if cvs else np.nan,
            "repeat_cv_p90_pct": float(np.percentile(cvs, 90)) if cvs else np.nan,
            "repeat_noise_to_iqr_pct": float(np.median(nrmses)) if nrmses else np.nan,
        })

    return pd.DataFrame(rows).sort_values("repeat_cv_median_pct", ascending=False)


def plot_feature_noise_ranking(noise_df: pd.DataFrame, save_path: Path) -> None:
    """피처별 반복 측정 노이즈(CV%) 비교 막대 그래프"""
    df_p = noise_df.sort_values("repeat_cv_median_pct", ascending=True)
    colors = ["#C44E52" if "미분" in c else "#4C72B0" for c in df_p["category"]]

    fig, ax = plt.subplots(figsize=(10.5, 8.2))
    bars = ax.barh(df_p["feature"], df_p["repeat_cv_median_pct"], color=colors, alpha=0.9)
    for bar, v in zip(bars, df_p["repeat_cv_median_pct"]):
        ax.text(v + 0.5, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", fontsize=8.2)

    from matplotlib.patches import Patch
    ax.legend(
        handles=[
            Patch(facecolor="#C44E52", label="미분 · 나눗셈 기반 피처 (노이즈 증폭)"),
            Patch(facecolor="#4C72B0", label="적분 · 평균 · 비율 기반 피처 (안정적)"),
        ],
        loc="lower right",
    )
    ax.set_title(
        "동일 조건 3회 반복 주행 간 피처별 노이즈 증폭도 (변동계수 CV%, 낮을수록 안정)",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel("동일 조건 반복 간 변동계수 중앙값 CV (%)")
    ax.grid(True, axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close(fig)


def plot_timeseries_noise_amplification(save_path: Path) -> None:
    """
    동일 조건 3회 반복 CSV(_001, _002, _003)의 가속 구간을 나란히 겹쳐서
    [누적 시간(적분)] -> [속도] -> [1차 미분 dv/dt] -> [2차 미분 d2v/dt2] 순으로
    노이즈가 어떻게 증폭되는지 시각적으로 보여줍니다.
    """
    # 동일 조건 3회 반복 파일 자동 탐색 (중간~무거운 물체 우선)
    candidates = sorted(p06.RAW_DATA_DIR.glob("01_SP03_0500_a0001_d0001_*.csv"))
    if len(candidates) < 3:
        candidates = sorted(p06.RAW_DATA_DIR.glob("*_0500_a0001_d0001_*.csv"))[:3]
    if len(candidates) < 2:
        candidates = sorted(p06.RAW_DATA_DIR.glob("*.csv"))[:3]

    fig, axes = plt.subplots(4, 1, figsize=(12, 10.5), sharex=True)
    fig.suptitle(
        f"동일 조건 3회 반복 주행의 가속 구간 비교: 적분(안정) vs 1·2차 미분(노이즈 폭증)\n"
        f"(샘플: {candidates[0].name} 외 {len(candidates)-1}건)",
        fontsize=12,
        fontweight="bold",
    )

    colors = ["#2563EB", "#D97706", "#059669"]
    for idx, fp in enumerate(candidates[:3]):
        meta, df = da.load_csv_with_metadata(fp)
        df = da.add_derived_features(df, meta)
        acc = df[df["phase"] == "accel"].copy()
        if len(acc) > 8:
            acc = acc.iloc[3:].copy()

        pos = acc["position"].values
        cum_t_ms = acc["delta_us"].cumsum().values / 1000.0
        spd = acc["speed_ma3"].values
        dt_s = np.maximum(acc["delta_us"].values / 1e6, 1e-4)

        # 1차 미분 (시간당 가속도 dv/dt) 및 2차 미분 (곡률 d2v/dt2)
        dv_dt = np.gradient(spd, cum_t_ms / 1000.0)
        d2v_dt2 = np.gradient(dv_dt, cum_t_ms / 1000.0)

        lbl = f"Cycle {idx + 1} ({fp.name})"
        c = colors[idx % len(colors)]
        axes[0].plot(pos, cum_t_ms, color=c, linewidth=1.8, alpha=0.85, label=lbl)
        axes[1].plot(pos, spd, color=c, linewidth=1.6, alpha=0.85, label=lbl)
        axes[2].plot(pos, dv_dt, color=c, linewidth=1.3, alpha=0.8, label=lbl)
        axes[3].plot(pos, d2v_dt2, color=c, linewidth=1.1, alpha=0.75, label=lbl)

    axes[0].set_ylabel("누적 시간 (ms)")
    axes[0].set_title("① 적분/누적 (accel_time_s): 3회 반복 곡선이 거의 1줄로 겹침 (노이즈 상쇄)", fontsize=10, fontweight="bold")
    axes[0].legend(loc="upper left", fontsize=8.5)

    axes[1].set_ylabel("속도 (edge/s)")
    axes[1].set_title("② 속도 (speed_ma3): 미세한 Hall 리플만 존재", fontsize=10, fontweight="bold")

    axes[2].set_ylabel("1차 미분 (edge/s²)")
    axes[2].set_title("③ 1차 미분 (dv/dt): Hall 리플이 미분되면서 급격히 요동침", fontsize=10, fontweight="bold")

    axes[3].set_ylabel("2차 미분 (edge/s³)")
    axes[3].set_xlabel("Position (Hall rising edge count)")
    axes[3].set_title("④ 2차 미분 (곡률 d²v/dt²): 반복마다 완전히 다른 랜덤 노이즈로 폭증", fontsize=10, fontweight="bold")

    for ax in axes:
        ax.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close(fig)


def run_ablation_experiment(tr_df: pd.DataFrame, te_df: pd.DataFrame) -> pd.DataFrame:
    """
    피처 그룹별 제거/결합(Ablation) 실험 (MLP(Small) 기준):
    노이즈가 큰 미분/나눗셈 피처를 제거했을 때 Hold-out Test와 LOOO가 어떻게 변하는지 직접 검증
    """
    base13 = p06.DRIVE_OPTION_COLS + p06.BASE_HALL_COLS
    stable_extra = [c for c in (p06.PHYSICS_JB_COLS + p06.ACCEL_PROFILE_COLS) if c not in NOISE_PRONE_FEATURES]
    noisy_extra = [c for c in (p06.PHYSICS_JB_COLS + p06.ACCEL_PROFILE_COLS) if c in NOISE_PRONE_FEATURES]

    feature_sets = {
        "A. 기본 13피처 (05_ 기준)": base13,
        "B. 기본 13 + 안정 피처만 (+8개, 총21)": base13 + stable_extra,
        "C. 기본 13 + 미분/나눗셈만 (+12개, 총25)": base13 + noisy_extra,
        "D. 전체 33피처 (06_ 기준)": p06.FEATURE_COLS,
    }

    y_tr_total = tr_df["decel_distance"].values
    y_tr_res = tr_df["extra_coast_distance"].values
    planned_tr = tr_df["planned_decel_ramp_pos"].values
    groups_tr = tr_df["object_id"].values

    y_te_total = te_df["decel_distance"].values
    planned_te = te_df["planned_decel_ramp_pos"].values

    logo = LeaveOneGroupOut()
    rows = []
    for name, cols in feature_sets.items():
        X_tr = tr_df[cols].values
        X_te = te_df[cols].values
        mdl = p06.get_models()["MLP(Small)"]

        p_looo = p06.cv_predict_residual(mdl, X_tr, y_tr_res, planned_tr, groups_tr, logo, use_groups=True)
        mdl_full = p06.fit_with_weights(mdl, X_tr, y_tr_res, p06.compute_balanced_weights(groups_tr))
        p_test = planned_te + mdl_full.predict(X_te)

        rows.append({
            "feature_set": name,
            "num_features": len(cols),
            "looo_mae_pos": mean_absolute_error(y_tr_total, p_looo),
            "looo_r2": r2_score(y_tr_total, p_looo),
            "test_mae_pos": mean_absolute_error(y_te_total, p_test),
            "test_r2": r2_score(y_te_total, p_test),
        })

    return pd.DataFrame(rows)


def main() -> None:
    print("[1] 33개 피처 데이터셋 로드 중...")
    tr_df = p06.build_dataset(p06.RAW_DATA_DIR)
    te_df = p06.build_dataset(p06.RAW_TEST_DIR)

    # 1) 동일 조건 반복 간 피처별 노이즈(CV%) 측정
    noise_df = compute_repeatability_noise(tr_df)
    noise_df.to_csv(OUTPUT_DIR / "01_feature_repeatability_noise.csv", index=False, encoding="utf-8-sig")

    print("\n[2] 동일 조건 3회 반복 간 피처별 노이즈 증폭도 Top 12 (높을수록 노이즈 심함)")
    print(noise_df.head(12).to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print("\n[2-2] 가장 안정적인 피처 Bottom 8 (낮을수록 안정)")
    print(noise_df.tail(8).to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    # 2) 시각화 1: 피처별 노이즈 순위 막대 그래프
    plot_feature_noise_ranking(noise_df, OUTPUT_DIR / "fig01_feature_noise_ranking.png")

    # 3) 시각화 2: 동일 조건 3회 반복 시계열의 적분 -> 속도 -> 1차 미분 -> 2차 미분 노이즈 폭증
    plot_timeseries_noise_amplification(OUTPUT_DIR / "fig02_timeseries_noise_amplification.png")

    # 4) Ablation 실험: 안정 피처만 vs 미분/나눗셈 피처만
    print("\n[3] 피처 그룹별 Ablation 실험 실행 중 (MLP Small)...")
    ablation_df = run_ablation_experiment(tr_df, te_df)
    ablation_df.to_csv(OUTPUT_DIR / "02_feature_group_ablation.csv", index=False, encoding="utf-8-sig")
    print(ablation_df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    print(f"\n[4] 노이즈 및 과적합 진단 결과 저장 완료: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
