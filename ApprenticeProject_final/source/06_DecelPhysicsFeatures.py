import importlib
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, LeaveOneGroupOut
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

# 기존 설정 및 로더 재사용
config = importlib.import_module("00_config")
da = importlib.import_module("01_DataAnalysis")

RAW_DATA_DIR = Path(config.RAW_DATA_DIR)
RAW_TEST_DIR = Path(getattr(config, "RAW_TEST_DIR", "")) if getattr(config, "RAW_TEST_DIR", None) else None
OUTPUT_DIR = Path(__file__).resolve().parent / "analysis_output" / "06_decel_physics_features"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 발표/보고서용 깔끔한 그래프 스타일
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["font.size"] = 10

DRIVE_OPTION_COLS = [
    "pwm_up",
    "max_pwm",
    "pwm_down",
    "inv_pwm_down",
    "planned_decel_ramp_pos",
]

BASE_HALL_COLS = [
    "accel_pos_span",
    "accel_slope",
    "cruise_speed_mean",
    "cruise_speed_last",
    "cruise_speed_std",
    "cruise_speed_sq",
    "speed_per_pwm",
    "energy_per_pwm_down",
]

PHYSICS_JB_COLS = [
    "accel_time_s",          # 가속 소요 시간 (sec)
    "dv_dt_mean",            # 가속 전체 시간당 가속도 (edge/s^2)
    "early_dv_dt",           # 가속 전반부(저속) 시간당 가속도 -> 순수 관성(J) 민감
    "late_dv_dt",            # 가속 후반부(고속) 시간당 가속도 -> J + B 혼합
    "friction_proxy",        # 마찰 지표 (max_pwm / cruise_speed) ~ B
    "inertia_proxy",         # 관성 지표 (early_pwm / early_dv_dt) ~ J
    "tau_proxy",             # 기계적 시상수 지표 (J / B)
    "coast_proxy_pos",       # 관성 이동 거리 근사치 (v * J / B)
]

ACCEL_PROFILE_COLS = [
    "accel_q1_speed_ratio",  # 가속 1/4 구간 평균 속도 / 정속 속도
    "accel_q2_speed_ratio",  # 가속 2/4 구간 평균 속도 / 정속 속도
    "accel_q3_speed_ratio",  # 가속 3/4 구간 평균 속도 / 정속 속도
    "accel_q1_dv_dt",        # 가속 1/4 구간 시간당 가속도
    "accel_q2_dv_dt",        # 가속 2/4 구간 시간당 가속도
    "accel_q3_dv_dt",        # 가속 3/4 구간 시간당 가속도
    "accel_q4_dv_dt",        # 가속 4/4 구간 시간당 가속도
    "accel_curvature_mean",  # 가속 곡률 (2차 미분 d2v/dt2: q4 - q1 / T)
    "accel_mid_curvature",   # 중반부 곡률 (q3 - q2 / 0.5T)
    "t50_s",                 # 정속 속도의 50% 도달 시간 (sec)
    "t80_s",                 # 정속 속도의 80% 도달 시간 (sec)
    "t50_to_t80_ratio",      # t50 / t80 (곡선 형태 지표)
]

FEATURE_COLS = DRIVE_OPTION_COLS + BASE_HALL_COLS + PHYSICS_JB_COLS + ACCEL_PROFILE_COLS


def _safe_dv_dt(seg: pd.DataFrame) -> float:
    if len(seg) < 2:
        return 0.0
    dt_s = float(seg["delta_us"].iloc[1:].sum()) / 1e6
    dv = float(seg["speed_ma3"].iloc[-1] - seg["speed_ma3"].iloc[0])
    return dv / dt_s if dt_s > 0 else 0.0


def extract_physics_features(meta: Dict[str, object], df: pd.DataFrame) -> Optional[Dict[str, object]]:
    """CSV 메타데이터 우선 + 가속/주행 Hall 데이터로 관성(J)/마찰(B) 분리 피처를 추출합니다."""
    accel_df = df[df["phase"] == "accel"]
    cruise_df = df[df["phase"] == "cruise"]
    decel_df = df[df["phase"] == "decel"]

    if decel_df.empty or (accel_df.empty and cruise_df.empty):
        return None

    target_pos = float(meta.get("move_target_position", df["position"].max()))
    final_pos = float(meta.get("final_position", df["position"].max()))
    decel_start_pos = float(decel_df["position"].min())
    decel_distance = final_pos - decel_start_pos

    if pd.isna(decel_distance) or decel_distance <= 0:
        return None

    ref_cruise = cruise_df if not cruise_df.empty else accel_df.tail(5)
    ref_accel = accel_df if not accel_df.empty else cruise_df.head(5)

    # 기동 직후 초기 Hall 엣지 노이즈(초기 delta_us 튐) 제거
    clean_accel = ref_accel.iloc[3:] if len(ref_accel) > 8 else (ref_accel.iloc[2:] if len(ref_accel) > 6 else ref_accel)

    # BLDC 구동 옵션 (CSV # 메타데이터 우선)
    pwm_start = float(meta["pwm_start_0p1pct"]) if "pwm_start_0p1pct" in meta else float(df["pwm_duty"].iloc[0])
    max_pwm = float(meta["pwm_max_0p1pct"]) if "pwm_max_0p1pct" in meta else float(df["pwm_duty"].max())
    default_ramp = float(meta.get("pwm_ramp_0p1pct_per_position", 1))
    pwm_up = float(meta.get("pwm_up_0p1pct_per_position", default_ramp))
    pwm_down = float(meta.get("pwm_down_0p1pct_per_position", default_ramp))

    planned_decel_ramp_pos = max(max_pwm - pwm_start, 0.0) / pwm_down if pwm_down > 0 else 0.0

    # 기존 Hall 피처
    cruise_speed_mean = float(ref_cruise["speed_ma3"].mean())
    cruise_speed_last = float(ref_cruise["speed_ma3"].iloc[-1])
    cruise_speed_std = float(ref_cruise["speed_ma3"].std()) if len(ref_cruise) > 1 else 0.0

    accel_pos_span = float(clean_accel["position"].max() - clean_accel["position"].min())
    accel_speed_gain = float(clean_accel["speed_ma3"].iloc[-1] - clean_accel["speed_ma3"].iloc[0])
    accel_slope = accel_speed_gain / accel_pos_span if accel_pos_span > 0 else 0.0

    # 신규 관성(J) · 마찰(B) 분리 물리 피처
    accel_time_s = float(clean_accel["delta_us"].sum()) / 1e6
    dv_dt_mean = _safe_dv_dt(clean_accel)

    mid = max(len(clean_accel) // 2, 1)
    early_seg = clean_accel.iloc[: max(mid, 2)]
    late_seg = clean_accel.iloc[mid:] if len(clean_accel) > mid + 1 else clean_accel

    early_dv_dt = _safe_dv_dt(early_seg)
    late_dv_dt = _safe_dv_dt(late_seg)

    friction_proxy = max_pwm / max(cruise_speed_mean, 1.0)
    early_pwm_mean = float(early_seg["pwm_duty"].mean())
    eff_early_dv_dt = max(early_dv_dt, dv_dt_mean, 1.0)
    inertia_proxy = early_pwm_mean / eff_early_dv_dt
    tau_proxy = inertia_proxy / max(friction_proxy, 1e-6)
    coast_proxy_pos = cruise_speed_mean * tau_proxy

    # 신규 가속 곡선 4등분 다중 구간 프로파일링 & 곡률(2차 미분) 추출
    n_acc = len(clean_accel)
    q_bounds = [0, max(n_acc // 4, 1), max(n_acc // 2, 2), max((3 * n_acc) // 4, 3), n_acc]
    q_segs = [
        clean_accel.iloc[q_bounds[i] : max(q_bounds[i + 1], q_bounds[i] + 1)]
        for i in range(4)
    ]
    denom_v = max(cruise_speed_mean, 1.0)
    accel_q1_speed_ratio = float(q_segs[0]["speed_ma3"].mean()) / denom_v
    accel_q2_speed_ratio = float(q_segs[1]["speed_ma3"].mean()) / denom_v
    accel_q3_speed_ratio = float(q_segs[2]["speed_ma3"].mean()) / denom_v

    accel_q1_dv_dt = _safe_dv_dt(q_segs[0])
    accel_q2_dv_dt = _safe_dv_dt(q_segs[1])
    accel_q3_dv_dt = _safe_dv_dt(q_segs[2])
    accel_q4_dv_dt = _safe_dv_dt(q_segs[3])

    eff_t = max(accel_time_s, 1e-3)
    accel_curvature_mean = (accel_q4_dv_dt - accel_q1_dv_dt) / eff_t
    accel_mid_curvature = (accel_q3_dv_dt - accel_q2_dv_dt) / max(eff_t * 0.5, 1e-3)

    # 정속 속도의 50% / 80% 도달 시간 (t50_s, t80_s)
    cum_t_s = clean_accel["delta_us"].cumsum().values / 1e6
    spd_arr = clean_accel["speed_ma3"].values
    idx50 = np.where(spd_arr >= 0.5 * cruise_speed_mean)[0]
    idx80 = np.where(spd_arr >= 0.8 * cruise_speed_mean)[0]
    t50_s = float(cum_t_s[idx50[0]]) if len(idx50) > 0 else accel_time_s
    t80_s = float(cum_t_s[idx80[0]]) if len(idx80) > 0 else accel_time_s
    t50_to_t80_ratio = t50_s / max(t80_s, 1e-4)

    return {
        "filename": meta["filename"],
        "object_id": str(meta.get("test_name", meta.get("object_id", "UNKNOWN"))),
        "pwm_start": pwm_start,
        "target_pos": target_pos,
        "actual_decel_start_pos": decel_start_pos,
        "actual_final_pos": final_pos,
        "actual_stop_error": target_pos - final_pos,
        "decel_distance": decel_distance,
        "extra_coast_distance": decel_distance - planned_decel_ramp_pos,
        # --- 입력 피처 ---
        "pwm_up": pwm_up,
        "max_pwm": max_pwm,
        "pwm_down": pwm_down,
        "inv_pwm_down": 1.0 / pwm_down if pwm_down > 0 else 0.0,
        "planned_decel_ramp_pos": planned_decel_ramp_pos,
        "accel_pos_span": accel_pos_span,
        "accel_slope": accel_slope,
        "cruise_speed_mean": cruise_speed_mean,
        "cruise_speed_last": cruise_speed_last,
        "cruise_speed_std": cruise_speed_std,
        "cruise_speed_sq": cruise_speed_mean ** 2,
        "speed_per_pwm": cruise_speed_mean / max_pwm if max_pwm > 0 else 0.0,
        "energy_per_pwm_down": (cruise_speed_mean ** 2) / pwm_down if pwm_down > 0 else 0.0,
        "accel_time_s": accel_time_s,
        "dv_dt_mean": dv_dt_mean,
        "early_dv_dt": early_dv_dt,
        "late_dv_dt": late_dv_dt,
        "friction_proxy": friction_proxy,
        "inertia_proxy": inertia_proxy,
        "tau_proxy": tau_proxy,
        "coast_proxy_pos": coast_proxy_pos,
        "accel_q1_speed_ratio": accel_q1_speed_ratio,
        "accel_q2_speed_ratio": accel_q2_speed_ratio,
        "accel_q3_speed_ratio": accel_q3_speed_ratio,
        "accel_q1_dv_dt": accel_q1_dv_dt,
        "accel_q2_dv_dt": accel_q2_dv_dt,
        "accel_q3_dv_dt": accel_q3_dv_dt,
        "accel_q4_dv_dt": accel_q4_dv_dt,
        "accel_curvature_mean": accel_curvature_mean,
        "accel_mid_curvature": accel_mid_curvature,
        "t50_s": t50_s,
        "t80_s": t80_s,
        "t50_to_t80_ratio": t50_to_t80_ratio,
    }


def build_dataset(data_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    csv_files = sorted(data_dir.glob("*.csv"))
    rows: List[Dict[str, object]] = []
    for path in csv_files:
        meta, df = da.load_csv_with_metadata(path)
        df = da.add_derived_features(df, meta)
        row = extract_physics_features(meta, df)
        if row is not None:
            rows.append(row)
    return pd.DataFrame(rows)


def compute_balanced_weights(groups: np.ndarray) -> np.ndarray:
    unique, counts = np.unique(groups, return_counts=True)
    count_map = dict(zip(unique, counts))
    w = np.array([1.0 / count_map[g] for g in groups], dtype=float)
    return w / w.mean()


def fit_with_weights(model, X_tr: np.ndarray, y_tr: np.ndarray, w_tr: np.ndarray):
    m = clone(model)
    try:
        if isinstance(m, Pipeline):
            m.fit(X_tr, y_tr, model__sample_weight=w_tr)
        else:
            m.fit(X_tr, y_tr, sample_weight=w_tr)
    except TypeError:
        # MLPRegressor 등 sample_weight를 지원하지 않는 모델 대응
        m.fit(X_tr, y_tr)
    return m


def cv_predict_residual(model, X, y_res, planned_ramp, groups, splitter, use_groups=False) -> np.ndarray:
    preds = np.zeros(len(X), dtype=float)
    splits = splitter.split(X, y_res, groups) if use_groups else splitter.split(X, y_res)
    for tr_idx, te_idx in splits:
        w_tr = compute_balanced_weights(groups[tr_idx])
        m = fit_with_weights(model, X[tr_idx], y_res[tr_idx], w_tr)
        preds[te_idx] = planned_ramp[te_idx] + m.predict(X[te_idx])
    return preds


def get_models() -> Dict[str, object]:
    return {
        "GBR(Huber)": GradientBoostingRegressor(
            loss="huber", n_estimators=250, learning_rate=0.05, max_depth=4, random_state=42
        ),
        "GBR(Squared)": GradientBoostingRegressor(
            loss="squared_error", n_estimators=250, learning_rate=0.05, max_depth=4, random_state=42
        ),
        "RandomForest": RandomForestRegressor(
            n_estimators=250, max_depth=12, random_state=42, n_jobs=-1
        ),
        "Poly2_Ridge": Pipeline([
            ("scaler", StandardScaler()),
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("model", Ridge(alpha=10.0)),
        ]),
        "Ridge(Linear)": Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=1.0)),
        ]),
        "MLP(Small)": Pipeline([
            ("scaler", StandardScaler()),
            ("model", MLPRegressor(hidden_layer_sizes=(32, 16), max_iter=3000, random_state=42)),
        ]),
    }


# ======================== 발표/보고서용 시각화 함수 ========================

def plot_feature_importance(model, feature_names: List[str], save_path: Path) -> None:
    imp = model.feature_importances_
    idx = np.argsort(imp)[-15:]  # 상위 15개
    names = [feature_names[i] for i in idx]
    vals = imp[idx]

    colors = []
    for n in names:
        if n in DRIVE_OPTION_COLS:
            colors.append("#4C72B0")   # 구동 옵션 (파랑)
        elif n in PHYSICS_JB_COLS:
            colors.append("#DD8452")   # 관성/마찰 물리 피처 (주황)
        elif n in ACCEL_PROFILE_COLS:
            colors.append("#8172B2")   # 가속 다중구간/곡률 피처 (보라)
        else:
            colors.append("#55A868")   # 기본 Hall 속도 피처 (초록)

    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    bars = ax.barh(names, vals, color=colors, alpha=0.9)
    for bar, v in zip(bars, vals):
        ax.text(v + 0.005, bar.get_y() + bar.get_height() / 2, f"{v:.3f}", va="center", fontsize=8.5)

    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor="#4C72B0", label="BLDC 구동 옵션 (ACC/속도/DEC)"),
        Patch(facecolor="#55A868", label="Hall 속도/가속 피처"),
        Patch(facecolor="#DD8452", label="관성(J)·마찰(B) 물리 피처"),
        Patch(facecolor="#8172B2", label="신규 가속 4구간/곡률(2차미분) 피처"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", frameon=True)
    ax.set_title("Top-15 Feature Importance (추가 밀림 거리 예측)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Importance")
    ax.grid(True, axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close(fig)


def plot_pred_vs_actual(
    dataset: pd.DataFrame, y_pred_kf: np.ndarray, y_pred_looo: np.ndarray, model_name: str, save_path: Path
) -> None:
    y_true = dataset["decel_distance"].values
    obj_ids = sorted(dataset["object_id"].unique())
    cmap = plt.get_cmap("tab10")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    fig.suptitle(f"실제 감속 거리 vs AI 예측 감속 거리 ({model_name})", fontsize=13, fontweight="bold")

    for ax, y_pred, title in [
        (axes[0], y_pred_kf, "5-Fold CV (알려진 물체)"),
        (axes[1], y_pred_looo, "Leave-One-Object-Out (처음 보는 미지 물체)"),
    ]:
        for i, oid in enumerate(obj_ids):
            mask = dataset["object_id"].values == oid
            ax.scatter(
                y_true[mask], y_pred[mask], s=22, alpha=0.7, color=cmap(i % 10), label=oid
            )
        lo = min(y_true.min(), y_pred.min()) - 15
        hi = max(y_true.max(), y_pred.max()) + 15
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=1.2, label="이상선 (y = x)")
        mae = mean_absolute_error(y_true, y_pred)
        rmse = root_mean_squared_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        ax.text(
            0.04, 0.94,
            f"MAE = {mae:.2f} pos\nRMSE = {rmse:.2f} pos\nR² = {r2:.4f}",
            transform=ax.transAxes, va="top", fontsize=9.5,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.9, edgecolor="gray"),
        )
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("실제 감속 거리 (pos)")
        ax.set_ylabel("AI 예측 감속 거리 (pos)")
        ax.grid(True, linestyle="--", alpha=0.4)

    axes[1].legend(title="물체 ID", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close(fig)


def plot_object_mae_comparison(obj_summary: pd.DataFrame, model_name: str, save_path: Path) -> None:
    df_p = obj_summary.sort_values("orig_mae", ascending=False)
    labels = df_p.index.tolist()
    x = np.arange(len(labels))
    w = 0.27

    fig, ax = plt.subplots(figsize=(12.5, 5.5))
    b1 = ax.bar(x - w, df_p["orig_mae"], width=w, color="#C44E52", label="기존 고정 제어 오차")
    b2 = ax.bar(x, df_p["looo_mae"], width=w, color="#DD8452", label=f"AI 예측 오차 - 미지 물체 (LOOO, {model_name})")
    b3 = ax.bar(x + w, df_p["kf_mae"], width=w, color="#4C72B0", label=f"AI 예측 오차 - 학습 물체 (5-Fold, {model_name})")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("평균 절대 정지 오차 MAE (pos)")
    ax.set_title("물체(부하)별 정지 오차 비교: 기존 제어 vs AI 감속 시점 예측", fontsize=12.5, fontweight="bold")
    ax.legend(loc="upper right")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close(fig)


def plot_error_distribution_and_cdf(
    orig_abs_err: np.ndarray, kf_abs_err: np.ndarray, looo_abs_err: np.ndarray, model_name: str, save_path: Path
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    fig.suptitle(f"정지 오차 분포 및 허용 오차 달성률 ({model_name})", fontsize=13, fontweight="bold")

    # 좌: 절대 오차 히스토그램 (0~60 pos 클리핑 표시)
    bins = np.linspace(0, 60, 31)
    axes[0].hist(np.clip(orig_abs_err, 0, 60), bins=bins, alpha=0.45, color="#C44E52", label=f"기존 제어 (MAE={orig_abs_err.mean():.1f})")
    axes[0].hist(np.clip(looo_abs_err, 0, 60), bins=bins, alpha=0.55, color="#DD8452", label=f"AI LOOO (MAE={looo_abs_err.mean():.1f})")
    axes[0].hist(np.clip(kf_abs_err, 0, 60), bins=bins, alpha=0.65, color="#4C72B0", label=f"AI 5-Fold (MAE={kf_abs_err.mean():.1f})")
    axes[0].set_title("절대 정지 오차 분포 (60+ pos는 우측 끝 통합)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("절대 정지 오차 |Error| (pos)")
    axes[0].set_ylabel("주행 횟수 (건)")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.4)

    # 우: 누적 분포 곡선 (CDF)
    for err, color, label in [
        (orig_abs_err, "#C44E52", "기존 고정 제어"),
        (looo_abs_err, "#DD8452", "AI 미지 물체 (LOOO)"),
        (kf_abs_err, "#4C72B0", "AI 학습 물체 (5-Fold)"),
    ]:
        s = np.sort(err)
        cdf = np.arange(1, len(s) + 1) / len(s) * 100.0
        axes[1].plot(s, cdf, linewidth=2.2, color=color, label=label)

    for th in (5, 10, 15):
        axes[1].axvline(th, color="gray", linestyle=":", linewidth=1)
    axes[1].set_xlim(0, 60)
    axes[1].set_ylim(0, 102)
    axes[1].set_title("허용 오차 이내 정지 달성률 (누적 분포 CDF)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("허용 정지 오차 (pos)")
    axes[1].set_ylabel("달성 비율 (%)")
    axes[1].legend(loc="lower right")
    axes[1].grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close(fig)


def plot_physics_and_simulation(
    dataset: pd.DataFrame, final_model, save_path: Path
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    fig.suptitle("물리적 타당성 분석: 가속 시간과 관성 밀림 & 설정 감속도 시뮬레이션", fontsize=12.5, fontweight="bold")

    # 좌: 물체별 평균 가속 시간 vs 추가 밀림 거리
    grp = dataset.groupby("object_id")[["accel_time_s", "extra_coast_distance"]].mean()
    axes[0].scatter(grp["accel_time_s"], grp["extra_coast_distance"], s=85, color="#4C72B0", edgecolors="k", zorder=3)
    for oid, row in grp.iterrows():
        axes[0].annotate(oid, (row["accel_time_s"], row["extra_coast_distance"]),
                         textcoords="offset points", xytext=(6, 4), fontsize=8.5)
    axes[0].axhline(0, color="gray", linestyle="--", linewidth=1)
    axes[0].set_title("물체별 평균 가속 시간 vs 추가 밀림 거리", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("평균 가속 소요 시간 accel_time_s (sec)")
    axes[0].set_ylabel("평균 추가 밀림 거리 extra_coast_distance (pos)")
    axes[0].grid(True, linestyle="--", alpha=0.4)

    # 우: 설정 감속도(pwm_down) 변화에 따른 추천 감속 시작 위치 (가장 가벼운/중간/가장 무거운 물체 자동 선택)
    pwm_downs = np.arange(1, 8)
    sorted_objs = grp.sort_values("extra_coast_distance").index.tolist()
    pick_objs = [sorted_objs[0], sorted_objs[len(sorted_objs) // 2], sorted_objs[-1]] if len(sorted_objs) >= 3 else sorted_objs
    pick_colors = ["#4C72B0", "#55A868", "#C44E52"]
    for oid, color in zip(pick_objs, pick_colors):
        sub = dataset[(dataset["object_id"] == oid) & (dataset["max_pwm"] == 400)]
        if sub.empty:
            sub = dataset[dataset["object_id"] == oid]
        if sub.empty:
            continue
        rep = sub.iloc[0]
        start_positions = []
        for pd_val in pwm_downs:
            planned = max(rep["max_pwm"] - rep["pwm_start"], 0.0) / pd_val
            feat_row = rep[FEATURE_COLS].copy()
            feat_row["pwm_down"] = float(pd_val)
            feat_row["inv_pwm_down"] = 1.0 / pd_val
            feat_row["planned_decel_ramp_pos"] = planned
            feat_row["energy_per_pwm_down"] = (rep["cruise_speed_mean"] ** 2) / pd_val
            pred_extra = float(final_model.predict(feat_row.values.reshape(1, -1))[0])
            start_positions.append(rep["target_pos"] - (planned + pred_extra))
        axes[1].plot(pwm_downs, start_positions, marker="o", linewidth=2, color=color,
                     label=f"{oid} (max_pwm={rep['max_pwm']:.0f})")

    axes[1].set_title("설정 감속도(pwm_down)에 따른 AI 추천 감속 시작 위치", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("설정 감속도 pwm_down (0.1% / pos)")
    axes[1].set_ylabel("추천 감속 시작 위치 (pos, target=2000)")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close(fig)


def plot_stop_error_boxplot(
    df: pd.DataFrame,
    model_name: str,
    save_path: Path,
    ai_col: str,
    right_title_prefix: str,
    suptitle_suffix: str,
) -> None:
    """기존 제어 정지 오차 vs AI 예측 정지 오차 박스플롯 (좌·우 동일 Y축)"""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(
        f"Physics + Accel Curve Predictor ({model_name}, {suptitle_suffix})",
        fontsize=12,
        fontweight="bold",
    )

    obj_ids = sorted(df["object_id"].unique())
    orig_err = [df[df["object_id"] == oid]["actual_stop_error"] for oid in obj_ids]
    ai_err = [df[df["object_id"] == oid][ai_col] for oid in obj_ids]

    axes[0].boxplot(orig_err, tick_labels=obj_ids)
    axes[0].axhline(0, color="red", linestyle="--", linewidth=1)
    axes[0].set_title(f"Original Stop Error\n(Overall MAE={df['actual_stop_error'].abs().mean():.2f} pos)")
    axes[0].set_ylabel("Stop Error (pos)")
    axes[0].grid(True, linestyle="--", alpha=0.5)

    axes[1].boxplot(ai_err, tick_labels=obj_ids)
    axes[1].axhline(0, color="red", linestyle="--", linewidth=1)
    axes[1].set_title(f"{right_title_prefix}\n(Overall MAE={df[ai_col].abs().mean():.2f} pos)")
    axes[1].set_ylabel("Expected Stop Error (pos)")
    axes[1].grid(True, linestyle="--", alpha=0.5)

    # 좌·우 Y축 범위를 -500 ~ 100 으로 통일
    axes[0].set_ylim(-500, 100)
    axes[1].set_ylim(-500, 100)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close(fig)


def main() -> None:
    print("[1] 관성(J) · 마찰(B) 분리 물리 피처 추출 중 (초기 노이즈 제거 포함)...")
    dataset = build_dataset()
    X = dataset[FEATURE_COLS].values
    y_total = dataset["decel_distance"].values
    y_res = dataset["extra_coast_distance"].values
    planned_ramp = dataset["planned_decel_ramp_pos"].values
    groups = dataset["object_id"].values

    print(f"- 유효 샘플 수: {len(dataset)}건, 피처 수: {len(FEATURE_COLS)}개, 물체 수: {len(np.unique(groups))}종")

    # Table 1: 데이터셋 물체별 개요
    overview = dataset.groupby("object_id").agg(
        count=("decel_distance", "count"),
        cruise_speed_mean=("cruise_speed_mean", "mean"),
        accel_time_s=("accel_time_s", "mean"),
        early_dv_dt=("early_dv_dt", "mean"),
        planned_ramp_pos=("planned_decel_ramp_pos", "mean"),
        actual_decel_dist=("decel_distance", "mean"),
        extra_coast_dist=("extra_coast_distance", "mean"),
        orig_stop_mae=("actual_stop_error", lambda s: s.abs().mean()),
    ).round(3)
    overview.to_csv(OUTPUT_DIR / "01_dataset_overview_by_object.csv", encoding="utf-8-sig")

    print("\n[2] 물체별 주요 물리 지표 및 기존 정지 오차 요약")
    print(overview[["count", "accel_time_s", "early_dv_dt", "extra_coast_dist", "orig_stop_mae"]].round(2))

    # 모델별 5-Fold, LOOO 및 Hold-out Test(RAW_TEST_DIR) 평가
    test_df = build_dataset(RAW_TEST_DIR) if (RAW_TEST_DIR is not None and RAW_TEST_DIR.exists()) else pd.DataFrame()
    has_test = not test_df.empty
    if has_test:
        X_test = test_df[FEATURE_COLS].values
        y_test_total = test_df["decel_distance"].values
        planned_test = test_df["planned_decel_ramp_pos"].values
        orig_test_mae = float(test_df["actual_stop_error"].abs().mean())
        print(f"- Hold-out Test 샘플 수: {len(test_df)}건 ({RAW_TEST_DIR}), 물체 수: {test_df['object_id'].nunique()}종")

    models = get_models()
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    logo = LeaveOneGroupOut()

    orig_overall_mae = float(dataset["actual_stop_error"].abs().mean())
    w_all = compute_balanced_weights(groups)
    results = []
    preds_kf: Dict[str, np.ndarray] = {}
    preds_looo: Dict[str, np.ndarray] = {}
    preds_test: Dict[str, np.ndarray] = {}

    for name, model in models.items():
        p_kf = cv_predict_residual(model, X, y_res, planned_ramp, groups, kf, use_groups=False)
        p_looo = cv_predict_residual(model, X, y_res, planned_ramp, groups, logo, use_groups=True)
        preds_kf[name] = p_kf
        preds_looo[name] = p_looo

        kf_mae = mean_absolute_error(y_total, p_kf)
        looo_mae = mean_absolute_error(y_total, p_looo)
        row = {
            "model": name,
            "kf_mae_pos": kf_mae,
            "kf_rmse_pos": root_mean_squared_error(y_total, p_kf),
            "kf_r2": r2_score(y_total, p_kf),
            "kf_improv_pct": (1.0 - kf_mae / orig_overall_mae) * 100.0,
            "looo_mae_pos": looo_mae,
            "looo_rmse_pos": root_mean_squared_error(y_total, p_looo),
            "looo_r2": r2_score(y_total, p_looo),
            "looo_improv_pct": (1.0 - looo_mae / orig_overall_mae) * 100.0,
        }
        if has_test:
            m_full = fit_with_weights(model, X, y_res, w_all)
            p_test = planned_test + m_full.predict(X_test)
            preds_test[name] = p_test
            t_mae = mean_absolute_error(y_test_total, p_test)
            row["test_mae_pos"] = t_mae
            row["test_rmse_pos"] = root_mean_squared_error(y_test_total, p_test)
            row["test_r2"] = r2_score(y_test_total, p_test)
            row["test_improv_pct"] = (1.0 - t_mae / orig_test_mae) * 100.0 if orig_test_mae > 0 else np.nan
        results.append(row)

    # 미지 물체 일반화(looo_mae_pos) 기준 정렬
    res_df = pd.DataFrame(results).sort_values("looo_mae_pos")
    res_df.to_csv(OUTPUT_DIR / "02_cv_model_comparison.csv", index=False, encoding="utf-8-sig")

    print(f"\n[3] 모델별 검증 성능 비교 (기존 제어 전체 MAE={orig_overall_mae:.2f} pos)")
    print(res_df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    best_name = res_df.iloc[0]["model"]
    dataset["err_kf"] = preds_kf[best_name] - y_total
    dataset["err_looo"] = preds_looo[best_name] - y_total

    # Table 3: 물체별 정지 오차 개선율
    obj_summary = dataset.groupby("object_id").agg(
        count=("decel_distance", "count"),
        orig_mae=("actual_stop_error", lambda s: s.abs().mean()),
        kf_mae=("err_kf", lambda s: s.abs().mean()),
        looo_mae=("err_looo", lambda s: s.abs().mean()),
        looo_max_err=("err_looo", lambda s: s.abs().max()),
    )
    obj_summary["looo_improv_pct"] = (1.0 - obj_summary["looo_mae"] / obj_summary["orig_mae"].replace(0, np.nan)) * 100.0
    obj_summary.to_csv(OUTPUT_DIR / "03_object_error_improvement.csv", encoding="utf-8-sig")

    print(f"\n[4] 최고 일반화 모델({best_name})의 물체별 오차 및 개선율")
    print(obj_summary.round(2))

    # Table 4: 허용 오차 이내 정지 달성률
    orig_abs = dataset["actual_stop_error"].abs().values
    kf_abs = dataset["err_kf"].abs().values
    looo_abs = dataset["err_looo"].abs().values
    th_rows = []
    for th in [3, 5, 10, 15, 20]:
        th_rows.append({
            "threshold_pos": f"<= {th} pos",
            "orig_control_pct": float((orig_abs <= th).mean() * 100.0),
            "ai_looo_pct": float((looo_abs <= th).mean() * 100.0),
            "ai_5fold_pct": float((kf_abs <= th).mean() * 100.0),
        })
    th_df = pd.DataFrame(th_rows)
    th_df.to_csv(OUTPUT_DIR / "04_error_threshold_accuracy.csv", index=False, encoding="utf-8-sig")

    print("\n[5] 허용 정지 오차 이내 달성률 (%)")
    print(th_df.to_string(index=False, float_format=lambda v: f"{v:.1f}%"))

    # 전체 학습 모델 생성 (특성 중요도 & 시뮬레이션 그래프용)
    final_model = fit_with_weights(get_models()[best_name], X, y_res, w_all)

    # 발표/보고서용 5종 고해상도 그래프(300 DPI) 생성
    if hasattr(final_model, "feature_importances_"):
        plot_feature_importance(final_model, FEATURE_COLS, OUTPUT_DIR / "fig01_feature_importance.png")
    plot_pred_vs_actual(dataset, preds_kf[best_name], preds_looo[best_name], best_name, OUTPUT_DIR / "fig02_pred_vs_actual.png")
    plot_object_mae_comparison(obj_summary, best_name, OUTPUT_DIR / "fig03_object_mae_comparison.png")
    plot_error_distribution_and_cdf(orig_abs, kf_abs, looo_abs, best_name, OUTPUT_DIR / "fig04_error_distribution_cdf.png")
    plot_physics_and_simulation(dataset, final_model, OUTPUT_DIR / "fig05_physics_inertia_relationship.png")
    plot_stop_error_boxplot(
        dataset,
        best_name,
        OUTPUT_DIR / "fig07_looo_error_boxplot.png",
        ai_col="err_looo",
        right_title_prefix="AI Physics + Accel Curve (LOOO)",
        suptitle_suffix="Unseen Object LOOO",
    )
    plot_stop_error_boxplot(
        dataset,
        best_name,
        OUTPUT_DIR / "fig09_5fold_error_boxplot.png",
        ai_col="err_kf",
        right_title_prefix="AI Physics + Accel Curve (5-Fold CV)",
        suptitle_suffix="5-Fold CV (Known Objects)",
    )

    # Hold-out Test(RAW_TEST_DIR) 상세 테이블 및 발표용 그래프 저장
    if has_test:
        test_df["pred_decel_distance"] = preds_test[best_name]
        test_df["err_test"] = test_df["pred_decel_distance"] - y_test_total
        test_obj = test_df.groupby("object_id").agg(
            count=("decel_distance", "count"),
            orig_mae=("actual_stop_error", lambda s: s.abs().mean()),
            ai_test_mae=("err_test", lambda s: s.abs().mean()),
            ai_test_max_err=("err_test", lambda s: s.abs().max()),
        )
        test_obj["improv_pct"] = (1.0 - test_obj["ai_test_mae"] / test_obj["orig_mae"].replace(0, np.nan)) * 100.0
        test_obj.to_csv(OUTPUT_DIR / "05_holdout_test_by_object.csv", encoding="utf-8-sig")

        t_orig_abs = test_df["actual_stop_error"].abs().values
        t_ai_abs = test_df["err_test"].abs().values
        t_th = pd.DataFrame([
            {
                "threshold_pos": f"<= {th} pos",
                "orig_control_pct": float((t_orig_abs <= th).mean() * 100.0),
                "ai_holdout_test_pct": float((t_ai_abs <= th).mean() * 100.0),
            }
            for th in [3, 5, 10, 15, 20]
        ])
        t_th.to_csv(OUTPUT_DIR / "06_holdout_test_threshold_accuracy.csv", index=False, encoding="utf-8-sig")

        print(f"\n[6] Hold-out Test({RAW_TEST_DIR}) 물체별 성능 ({best_name})")
        print(test_obj.round(2))
        print("\n[6-2] Hold-out Test 허용 오차 이내 달성률 (%)")
        print(t_th.to_string(index=False, float_format=lambda v: f"{v:.1f}%"))

        # Hold-out Test 전용 2-panel 그래프
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
        fig.suptitle(f"Hold-out Test 평가 결과 ({best_name}, {len(test_df)}건)", fontsize=13, fontweight="bold")
        axes[0].scatter(y_test_total, preds_test[best_name], alpha=0.7, color="#4C72B0", edgecolors="k", linewidths=0.3)
        lo = min(y_test_total.min(), preds_test[best_name].min()) - 10
        hi = max(y_test_total.max(), preds_test[best_name].max()) + 10
        axes[0].plot([lo, hi], [lo, hi], "r--", linewidth=1.2, label="Ideal (y=x)")
        axes[0].set_title(f"실제 vs AI 예측 (MAE={mean_absolute_error(y_test_total, preds_test[best_name]):.2f} pos, R²={r2_score(y_test_total, preds_test[best_name]):.4f})")
        axes[0].set_xlabel("실제 감속 거리 (pos)")
        axes[0].set_ylabel("AI 예측 감속 거리 (pos)")
        axes[0].legend()
        axes[0].grid(True, linestyle="--", alpha=0.4)

        x = np.arange(len(test_obj))
        w = 0.35
        axes[1].bar(x - w / 2, test_obj["orig_mae"], width=w, color="#C44E52", label="기존 고정 제어")
        axes[1].bar(x + w / 2, test_obj["ai_test_mae"], width=w, color="#4C72B0", label=f"AI ({best_name})")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(test_obj.index.tolist(), rotation=20, ha="right")
        axes[1].set_title("Hold-out Test 물체별 정지 오차 비교")
        axes[1].set_ylabel("MAE (pos)")
        axes[1].legend()
        axes[1].grid(True, axis="y", linestyle="--", alpha=0.4)
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "fig06_holdout_test_results.png", dpi=300)
        plt.close(fig)

        # Hold-out Test 좌·우 동일 Y축 박스플롯 (05_의 02_holdout_test_error_comparison_residual.png와 동일 형식)
        plot_stop_error_boxplot(
            test_df,
            best_name,
            OUTPUT_DIR / "fig08_holdout_test_error_boxplot.png",
            ai_col="err_test",
            right_title_prefix="AI Physics + Accel Curve (Hold-out Test)",
            suptitle_suffix="Hold-out Test (TEST_01~04)",
        )

    print(f"\n[7] 보고서용 테이블 및 고해상도 그래프 저장 완료: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
