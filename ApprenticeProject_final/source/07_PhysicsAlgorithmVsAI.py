import importlib
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, LeaveOneGroupOut

# 04_, 06_ 데이터셋 및 AI 평가 함수 재사용
p04 = importlib.import_module("04_DecelStartPredictor")
p06 = importlib.import_module("06_DecelPhysicsFeatures")

OUTPUT_DIR = Path(__file__).resolve().parent / "analysis_output" / "07_physics_algo_vs_ai"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["font.size"] = 10


# ======================== 순수 알고리즘 (No AI) 3종 ========================

def algo1_pwm_ramp_only(df: pd.DataFrame) -> np.ndarray:
    """
    [알고리즘 1] 이론적 PWM 램프 공식만 사용 (학습 0%)
    d = (max_pwm - pwm_start) / pwm_down
    """
    return df["planned_decel_ramp_pos"].values.astype(float)


def algo2_accel_mirror(df: pd.DataFrame) -> np.ndarray:
    """
    [알고리즘 2] 가속 거리 대칭 근사 (학습 0%)
    d = accel_pos_span * (pwm_up / pwm_down)
    """
    return (df["accel_pos_span"] * (df["pwm_up"] / df["pwm_down"].replace(0, 1.0))).values.astype(float)


def _simulate_ode_decel_distance(row: pd.Series) -> float:
    """
    [알고리즘 3] 온라인 운동방정식(ODE) 시뮬레이터 (학습 0%, 순수 물리 알고리즘)
    1) 정속 주행 구간에서 마찰 계수 b = B/K = max_pwm / v_cruise 추정
    2) 가속 구간에서 관성 계수 j = J/K = (pwm_mid - b * v_mid) / dv_dt 추정
    3) 감속 시작 시점(v = v_last, pwm = max_pwm)부터
       j * dv/dt = pwm(pos) - b * v 를 1ms 단위로 수치 적분하여
       PWM이 pwm_start 이하로 떨어지면 coast(pwm=0)로 전환 후 정지(v <= v_stop)까지 이동한 pos 계산
    """
    v_cruise = max(float(row["cruise_speed_mean"]), 1.0)
    v_init = max(float(row["cruise_speed_last"]), 1.0)
    max_pwm = float(row["max_pwm"])
    pwm_start = float(row["pwm_start"])
    pwm_down = max(float(row["pwm_down"]), 0.1)

    # 1) 마찰 계수 b = B / K
    b = max_pwm / v_cruise

    # 2) 관성 계수 j = J / K (가속 구간 중간점 근사)
    pwm_mid = 0.5 * (pwm_start + max_pwm)
    v_mid = 0.5 * v_cruise
    net_drive = max(pwm_mid - b * v_mid, 1.0)
    dv_dt = max(float(row["dv_dt_mean"]), float(row["early_dv_dt"]), 10.0)
    j = net_drive / dv_dt

    # 3) 수치 적분 (Euler method, dt = 0.001 s)
    dt = 0.001
    v = v_init
    pos_travel = 0.0
    v_stop_thresh = 25.0  # 정지 판정 임계 속도 (edge/s)

    for _ in range(5000):  # 최대 5초 시뮬레이션
        if v <= v_stop_thresh:
            break
        curr_pwm = max_pwm - pwm_down * pos_travel
        if curr_pwm < pwm_start:
            curr_pwm = 0.0  # coast 정지 (전원 차단)
        dv = ((curr_pwm - b * v) / j) * dt
        v = max(v + dv, 0.0)
        # Hall rising edge는 2 pos당 1회 기록되므로(position이 2씩 증가) 2 * v * dt
        pos_travel += 2.0 * v * dt

    return pos_travel


def algo3_online_ode_physics(df: pd.DataFrame) -> np.ndarray:
    """[알고리즘 3] 순수 물리 운동방정식 온라인 적분 알고리즘 (학습 0%)"""
    return np.array([_simulate_ode_decel_distance(row) for _, row in df.iterrows()], dtype=float)


def algo4_calibrated_physics_formula_looo(df: pd.DataFrame) -> np.ndarray:
    """
    [알고리즘 4] 4-파라미터 물리 공식 최소자승 캘리브레이션 (전통 공학 수식 피팅, LOOO 검증)
    d = c0 + c1 * planned_ramp + c2 * (v^2 / pwm_down) + c3 * (v * accel_time)
    """
    X_phys = np.column_stack([
        np.ones(len(df)),
        df["planned_decel_ramp_pos"].values,
        df["energy_per_pwm_down"].values,
        (df["cruise_speed_mean"] * df["accel_time_s"]).values,
    ])
    y = df["decel_distance"].values
    groups = df["object_id"].values
    logo = LeaveOneGroupOut()
    preds = np.zeros(len(df), dtype=float)

    for tr_idx, te_idx in logo.split(X_phys, y, groups):
        w = p06.compute_balanced_weights(groups[tr_idx])
        W = np.sqrt(w)[:, None]
        coef, *_ = np.linalg.lstsq(X_phys[tr_idx] * W, y[tr_idx] * np.sqrt(w), rcond=None)
        preds[te_idx] = X_phys[te_idx] @ coef
    return preds


# ======================== 시각화 ========================

def plot_overall_comparison(res_df: pd.DataFrame, save_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    fig.suptitle("순수 물리 알고리즘 vs AI 모델 성능 비교 (전체 1,271건, 물체 10종)", fontsize=12.5, fontweight="bold")

    labels = res_df["method"].tolist()
    maes = res_df["mae_pos"].values
    acc15 = res_df["within_15pos_pct"].values
    colors = ["#8C8C8C" if "Algo" in m or "기존" in m else ("#DD8452" if "LOOO" in m else "#4C72B0") for m in labels]

    # 좌: MAE 비교
    bars1 = axes[0].barh(labels, maes, color=colors, alpha=0.9)
    for bar, v in zip(bars1, maes):
        axes[0].text(v + 0.6, bar.get_y() + bar.get_height() / 2, f"{v:.2f} pos", va="center", fontsize=9)
    axes[0].invert_yaxis()
    axes[0].set_title("평균 절대 정지 오차 MAE (낮을수록 우수)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("MAE (pos)")
    axes[0].grid(True, axis="x", linestyle="--", alpha=0.4)

    # 우: ±15 pos 이내 달성률
    bars2 = axes[1].barh(labels, acc15, color=colors, alpha=0.9)
    for bar, v in zip(bars2, acc15):
        axes[1].text(v + 1.0, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", fontsize=9)
    axes[1].invert_yaxis()
    axes[1].set_xlim(0, 112)
    axes[1].set_title("±15 pos 이내 정지 달성률 (높을수록 우수)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("달성률 (%)")
    axes[1].grid(True, axis="x", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close(fig)


def plot_by_object_comparison(obj_df: pd.DataFrame, save_path: Path) -> None:
    df_p = obj_df.sort_values("Algo1_PWM_Ramp", ascending=False)
    labels = df_p.index.tolist()
    x = np.arange(len(labels))
    w = 0.20

    fig, ax = plt.subplots(figsize=(13, 5.5))
    ax.bar(x - 1.5 * w, df_p["Algo1_PWM_Ramp"], width=w, color="#A6A6A6", label="Algo1: 이론 PWM 램프 (학습 0%)")
    ax.bar(x - 0.5 * w, df_p["Algo3_Online_ODE"], width=w, color="#55A868", label="Algo3: 물리 운동방정식 적분 (학습 0%)")
    ax.bar(x + 0.5 * w, df_p["AI_MLP_LOOO"], width=w, color="#DD8452", label="AI: MLP(Small) 미지 물체 (LOOO)")
    ax.bar(x + 1.5 * w, df_p["AI_MLP_5Fold"], width=w, color="#4C72B0", label="AI: MLP(Small) 학습 물체 (5-Fold)")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("물체별 평균 절대 오차 MAE (pos)")
    ax.set_title("물체별 오차 비교: 순수 물리 알고리즘 vs AI 모델", fontsize=12.5, fontweight="bold")
    ax.legend(loc="upper right")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close(fig)


def main() -> None:
    print("[1] 데이터셋 로드 중...")
    dataset = p06.build_dataset()
    y_true = dataset["decel_distance"].values
    y_res = dataset["extra_coast_distance"].values
    planned_ramp = dataset["planned_decel_ramp_pos"].values
    X = dataset[p06.FEATURE_COLS].values
    groups = dataset["object_id"].values

    print(f"- 전체 샘플: {len(dataset)}건, 물체: {len(np.unique(groups))}종")

    # 1) 순수 알고리즘 4종 예측
    preds: Dict[str, np.ndarray] = {
        "Algo1: 이론 PWM 램프 (학습0%)": algo1_pwm_ramp_only(dataset),
        "Algo2: 가속거리 대칭 근사 (학습0%)": algo2_accel_mirror(dataset),
        "Algo3: 물리 운동방정식 적분 (학습0%)": algo3_online_ode_physics(dataset),
        "Algo4: 4-계수 물리공식 피팅 (LOOO)": algo4_calibrated_physics_formula_looo(dataset),
    }

    # 2) AI 벤치마크 (MLP(Small), 5-Fold & LOOO)
    mlp_model = p06.get_models()["MLP(Small)"]
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    logo = LeaveOneGroupOut()
    preds["AI: MLP(Small) 미지물체 (LOOO)"] = p06.cv_predict_residual(
        mlp_model, X, y_res, planned_ramp, groups, logo, use_groups=True
    )
    preds["AI: MLP(Small) 학습물체 (5-Fold)"] = p06.cv_predict_residual(
        mlp_model, X, y_res, planned_ramp, groups, kf, use_groups=False
    )

    # 3) 전체 성능 비교표
    rows: List[Dict[str, object]] = []
    for name, y_pred in preds.items():
        abs_err = np.abs(y_true - y_pred)
        rows.append({
            "method": name,
            "mae_pos": mean_absolute_error(y_true, y_pred),
            "rmse_pos": root_mean_squared_error(y_true, y_pred),
            "r2": r2_score(y_true, y_pred),
            "within_10pos_pct": float((abs_err <= 10).mean() * 100.0),
            "within_15pos_pct": float((abs_err <= 15).mean() * 100.0),
            "within_20pos_pct": float((abs_err <= 20).mean() * 100.0),
        })

    res_df = pd.DataFrame(rows).sort_values("mae_pos")
    res_df.to_csv(OUTPUT_DIR / "01_algo_vs_ai_summary.csv", index=False, encoding="utf-8-sig")

    print("\n[2] 순수 물리 알고리즘 vs AI 전체 성능 비교 (단위: pos)")
    print(res_df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # 4) 물체별 MAE 비교표
    dataset["Algo1_PWM_Ramp"] = np.abs(y_true - preds["Algo1: 이론 PWM 램프 (학습0%)"])
    dataset["Algo2_Accel_Mirror"] = np.abs(y_true - preds["Algo2: 가속거리 대칭 근사 (학습0%)"])
    dataset["Algo3_Online_ODE"] = np.abs(y_true - preds["Algo3: 물리 운동방정식 적분 (학습0%)"])
    dataset["Algo4_4Param_Phys"] = np.abs(y_true - preds["Algo4: 4-계수 물리공식 피팅 (LOOO)"])
    dataset["AI_MLP_LOOO"] = np.abs(y_true - preds["AI: MLP(Small) 미지물체 (LOOO)"])
    dataset["AI_MLP_5Fold"] = np.abs(y_true - preds["AI: MLP(Small) 학습물체 (5-Fold)"])

    obj_cols = [
        "Algo1_PWM_Ramp", "Algo2_Accel_Mirror", "Algo3_Online_ODE",
        "Algo4_4Param_Phys", "AI_MLP_LOOO", "AI_MLP_5Fold"
    ]
    obj_df = dataset.groupby("object_id")[obj_cols].mean()
    obj_df.to_csv(OUTPUT_DIR / "02_algo_vs_ai_by_object.csv", encoding="utf-8-sig")

    print("\n[3] 물체별 MAE 비교 (단위: pos)")
    print(obj_df.round(2))

    # 5) 그래프 저장
    plot_overall_comparison(res_df, OUTPUT_DIR / "fig01_algo_vs_ai_comparison.png")
    plot_by_object_comparison(obj_df, OUTPUT_DIR / "fig02_algo_vs_ai_by_object.png")

    # 6) Hold-out Test(RAW_TEST_DIR) 기준 순수 알고리즘 vs AI 직접 비교
    if p06.RAW_TEST_DIR is not None and p06.RAW_TEST_DIR.exists():
        test_df = p06.build_dataset(p06.RAW_TEST_DIR)
        if not test_df.empty:
            y_t = test_df["decel_distance"].values
            X_t = test_df[p06.FEATURE_COLS].values
            planned_t = test_df["planned_decel_ramp_pos"].values
            w_all = p06.compute_balanced_weights(groups)
            ai_06_full = p06.fit_with_weights(mlp_model, X, y_res, w_all)

            # 04_ MLP(Small) (13피처 직접 예측)도 함께 비교
            tr04 = p04.build_dataset(p04.RAW_DATA_DIR)
            te04 = p04.build_dataset(p04.RAW_TEST_DIR)
            ai_04_full = p04.get_models()["MLP(Small)"]
            ai_04_full.fit(tr04[p04.FEATURE_COLS].values, tr04["decel_distance"].values)

            # Algo4: 학습 데이터 전체로 4-계수 물리 공식 피팅 후 Test 평가
            X_phys_tr = np.column_stack([
                np.ones(len(dataset)), dataset["planned_decel_ramp_pos"].values,
                dataset["energy_per_pwm_down"].values, (dataset["cruise_speed_mean"] * dataset["accel_time_s"]).values,
            ])
            X_phys_te = np.column_stack([
                np.ones(len(test_df)), test_df["planned_decel_ramp_pos"].values,
                test_df["energy_per_pwm_down"].values, (test_df["cruise_speed_mean"] * test_df["accel_time_s"]).values,
            ])
            W_tr = np.sqrt(w_all)[:, None]
            coef4, *_ = np.linalg.lstsq(X_phys_tr * W_tr, y_true * np.sqrt(w_all), rcond=None)

            test_preds = {
                "AI: 04_ MLP(Small) Hold-out Test": ai_04_full.predict(te04[p04.FEATURE_COLS].values),
                "AI: 06_ MLP(Small) Hold-out Test": planned_t + ai_06_full.predict(X_t),
                "Algo1: 이론 PWM 램프 (학습0%)": algo1_pwm_ramp_only(test_df),
                "Algo2: 가속거리 대칭 근사 (학습0%)": algo2_accel_mirror(test_df),
                "Algo3: 물리 운동방정식 적분 (학습0%)": algo3_online_ode_physics(test_df),
                "Algo4: 4-계수 물리공식 피팅": X_phys_te @ coef4,
            }
            t_rows = []
            for name, yp in test_preds.items():
                ae = np.abs(y_t - yp)
                t_rows.append({
                    "method": name,
                    "mae_pos": mean_absolute_error(y_t, yp),
                    "rmse_pos": root_mean_squared_error(y_t, yp),
                    "r2": r2_score(y_t, yp),
                    "within_10pos_pct": float((ae <= 10).mean() * 100.0),
                    "within_15pos_pct": float((ae <= 15).mean() * 100.0),
                    "within_20pos_pct": float((ae <= 20).mean() * 100.0),
                })
            t_res_df = pd.DataFrame(t_rows).sort_values("mae_pos")
            t_res_df.to_csv(OUTPUT_DIR / "03_holdout_test_algo_vs_ai.csv", index=False, encoding="utf-8-sig")
            plot_overall_comparison(t_res_df, OUTPUT_DIR / "fig03_holdout_test_algo_vs_ai.png")
            print(f"\n[4] Hold-out Test({p06.RAW_TEST_DIR}, {len(test_df)}건) 순수 알고리즘 vs AI 비교")
            print(t_res_df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    print(f"\n[5] 비교 결과 저장 완료: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
