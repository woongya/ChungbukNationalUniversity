import importlib
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, LeaveOneGroupOut, cross_val_predict
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

# 기존 설정 및 데이터 로더 재사용
config = importlib.import_module("00_config")
da = importlib.import_module("01_DataAnalysis")

RAW_DATA_DIR = Path(config.RAW_DATA_DIR)
RAW_TEST_DIR = Path(getattr(config, "RAW_TEST_DIR", "")) if getattr(config, "RAW_TEST_DIR", None) else None
OUTPUT_DIR = Path(__file__).resolve().parent / "analysis_output" / "experiment"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False


def extract_pre_decel_features(meta: Dict[str, object], df: pd.DataFrame) -> Optional[Dict[str, object]]:
    """
    감속 시작 이전(accel + cruise 구간)의 정보만 사용하여 입력 피처(X)를 추출합니다.
    정답(y)은 실제 감속 거리(final_position - decel_start_pos)입니다.
    """
    accel_df = df[df["phase"] == "accel"]
    cruise_df = df[df["phase"] == "cruise"]
    decel_df = df[df["phase"] == "decel"]

    if decel_df.empty or (accel_df.empty and cruise_df.empty):
        return None

    final_pos = meta.get("final_position", df["position"].max())
    decel_start_pos = decel_df["position"].min()
    decel_distance = final_pos - decel_start_pos

    if pd.isna(decel_distance) or decel_distance <= 0:
        return None

    # 정속 구간이 없는 삼각형 프로파일의 경우 가속 말단 구간으로 대체
    ref_cruise = cruise_df if not cruise_df.empty else accel_df.tail(5)
    ref_accel = accel_df if not accel_df.empty else cruise_df.head(5)

    max_pwm = float(meta.get("pwm_max_0p1pct", df["pwm_duty"].max()))
    pwm_step = float(
        meta.get(
            "pwm_down_0p1pct_per_position",
            meta.get("pwm_ramp_0p1pct_per_position", 1),
        )
    )

    cruise_speed_mean = float(ref_cruise["speed_ma3"].mean())
    cruise_speed_last = float(ref_cruise["speed_ma3"].iloc[-1])
    cruise_speed_std = float(ref_cruise["speed_ma3"].std()) if len(ref_cruise) > 1 else 0.0

    accel_pos_span = float(ref_accel["position"].max() - ref_accel["position"].min())
    accel_speed_gain = float(ref_accel["speed_ma3"].iloc[-1] - ref_accel["speed_ma3"].iloc[0])
    accel_slope = accel_speed_gain / accel_pos_span if accel_pos_span > 0 else 0.0

    c1_accel = float(ref_accel["estimated_current_1q_a"].mean())
    c1_cruise = float(ref_cruise["estimated_current_1q_a"].mean())
    c3_accel = float(ref_accel["estimated_current_3q_a"].mean()) if "estimated_current_3q_a" in df.columns else c1_accel
    c3_cruise = float(ref_cruise["estimated_current_3q_a"].mean()) if "estimated_current_3q_a" in df.columns else c1_cruise
    c3_accel_max = float(ref_accel["estimated_current_3q_a"].max()) if "estimated_current_3q_a" in df.columns else c1_accel

    return {
        "filename": meta["filename"],
        "object_id": str(meta.get("test_name", meta.get("object_id", "UNKNOWN"))),
        # --- 입력 피처 (감속 시작 이전 정보만 사용) ---
        "max_pwm": max_pwm,
        "pwm_step": pwm_step,
        "inv_pwm_step": 1.0 / pwm_step,
        "accel_pos_span": accel_pos_span,
        "accel_slope": accel_slope,
        "accel_current_1q_mean": c1_accel,
        "accel_current_3q_mean": c3_accel,
        "accel_current_3q_max": c3_accel_max,
        "cruise_speed_mean": cruise_speed_mean,
        "cruise_speed_last": cruise_speed_last,
        "cruise_speed_std": cruise_speed_std,
        "cruise_speed_sq": cruise_speed_mean ** 2,
        "cruise_current_1q_mean": c1_cruise,
        "cruise_current_3q_mean": c3_cruise,
        "speed_per_pwm": cruise_speed_mean / max_pwm if max_pwm > 0 else 0.0,
        "energy_per_step": (cruise_speed_mean ** 2) / pwm_step,
        # --- 정답 타깃 ---
        "decel_distance": float(decel_distance),
    }


def build_dataset(data_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    csv_files = sorted(data_dir.glob("*.csv"))
    rows: List[Dict[str, object]] = []
    for path in csv_files:
        meta, df = da.load_csv_with_metadata(path)
        df = da.add_derived_features(df, meta)
        row = extract_pre_decel_features(meta, df)
        if row is not None:
            rows.append(row)
    return pd.DataFrame(rows)


def get_models() -> Dict[str, object]:
    return {
        "Ridge(Linear)": Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=1.0)),
        ]),
        "Poly2_Ridge": Pipeline([
            ("scaler", StandardScaler()),
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("model", Ridge(alpha=10.0)),
        ]),
        "RandomForest": RandomForestRegressor(
            n_estimators=200, max_depth=10, random_state=42, n_jobs=-1
        ),
        "GradientBoosting": GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.05, max_depth=4, random_state=42
        ),
        "MLP(Small)": Pipeline([
            ("scaler", StandardScaler()),
            ("model", MLPRegressor(hidden_layer_sizes=(32, 16), max_iter=1500, random_state=42)),
        ]),
    }


def plot_predictions(y_true: np.ndarray, y_pred_kf: np.ndarray, y_pred_looo: np.ndarray, model_name: str, save_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f"Best Model ({model_name}) - Decel Distance Prediction", fontsize=12, fontweight="bold")

    for ax, y_pred, title in [
        (axes[0], y_pred_kf, "5-Fold CV (Known Objects)"),
        (axes[1], y_pred_looo, "Leave-One-Object-Out (Unseen Object)"),
    ]:
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        ax.scatter(y_true, y_pred, alpha=0.65, edgecolors="k", linewidths=0.3)
        lim_min = min(y_true.min(), y_pred.min()) - 10
        lim_max = max(y_true.max(), y_pred.max()) + 10
        ax.plot([lim_min, lim_max], [lim_min, lim_max], "r--", linewidth=1.2, label="Ideal (y=x)")
        ax.set_title(f"{title}\nMAE={mae:.2f} pos, R2={r2:.3f}")
        ax.set_xlabel("Actual Decel Distance (pos)")
        ax.set_ylabel("Predicted Decel Distance (pos)")
        ax.legend()
        ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_feature_importance(model: GradientBoostingRegressor, feature_names: List[str], save_path: Path) -> None:
    importances = model.feature_importances_
    idx = np.argsort(importances)

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh([feature_names[i] for i in idx], importances[idx], color="tab:blue", alpha=0.85)
    ax.set_title("Feature Importance (GradientBoosting)")
    ax.set_xlabel("Importance")
    ax.grid(True, axis="x", linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def main() -> None:
    print("[1] 가속/주행 구간 피처 추출 중...")
    dataset = build_dataset()
    feature_cols = [c for c in dataset.columns if c not in ("filename", "object_id", "decel_distance")]

    X = dataset[feature_cols].values
    y = dataset["decel_distance"].values
    groups = dataset["object_id"].values

    print(f"- 학습 유효 샘플 수: {len(dataset)}건, 피처 수: {len(feature_cols)}개, 물체 수: {len(np.unique(groups))}종")

    test_df = build_dataset(RAW_TEST_DIR) if (RAW_TEST_DIR is not None and RAW_TEST_DIR.exists()) else pd.DataFrame()
    has_test = not test_df.empty
    if has_test:
        X_test = test_df[feature_cols].values
        y_test = test_df["decel_distance"].values
        print(f"- Hold-out Test 샘플 수: {len(test_df)}건 ({RAW_TEST_DIR}), 물체 수: {test_df['object_id'].nunique()}종")

    models = get_models()
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    logo = LeaveOneGroupOut()

    results = []
    preds_kf: Dict[str, np.ndarray] = {}
    preds_looo: Dict[str, np.ndarray] = {}

    for name, model in models.items():
        y_pred_kf = cross_val_predict(model, X, y, cv=kf)
        y_pred_looo = cross_val_predict(model, X, y, groups=groups, cv=logo)

        preds_kf[name] = y_pred_kf
        preds_looo[name] = y_pred_looo

        row = {
            "model": name,
            "kf_mae_pos": mean_absolute_error(y, y_pred_kf),
            "kf_rmse_pos": root_mean_squared_error(y, y_pred_kf),
            "kf_r2": r2_score(y, y_pred_kf),
            "looo_mae_pos": mean_absolute_error(y, y_pred_looo),
            "looo_rmse_pos": root_mean_squared_error(y, y_pred_looo),
            "looo_r2": r2_score(y, y_pred_looo),
        }
        if has_test:
            model.fit(X, y)
            y_pred_test = model.predict(X_test)
            row["test_mae_pos"] = mean_absolute_error(y_test, y_pred_test)
            row["test_rmse_pos"] = root_mean_squared_error(y_test, y_pred_test)
            row["test_r2"] = r2_score(y_test, y_pred_test)
        results.append(row)

    res_df = pd.DataFrame(results).sort_values("looo_mae_pos")
    res_df.to_csv(OUTPUT_DIR / "cv_results.csv", index=False, encoding="utf-8-sig")

    print("\n[2] 모델별 검증 성능 비교 (단위: pos, 낮을수록 정확)")
    print(res_df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # LOOO 기준 최고 모델의 물체별 오차 분석
    best_name = res_df.iloc[0]["model"]
    best_looo_pred = preds_looo[best_name]
    dataset["pred_looo"] = best_looo_pred
    dataset["abs_err_looo"] = np.abs(dataset["decel_distance"] - dataset["pred_looo"])

    obj_err = dataset.groupby("object_id").agg(
        count=("decel_distance", "count"),
        actual_mean=("decel_distance", "mean"),
        pred_mean=("pred_looo", "mean"),
        mae_pos=("abs_err_looo", "mean"),
        max_err_pos=("abs_err_looo", "max"),
    )
    obj_err.to_csv(OUTPUT_DIR / "looo_by_object.csv", encoding="utf-8-sig")

    print(f"\n[3] 최고 일반화 모델({best_name})의 미지 물체(LOOO)별 예측 오차")
    print(obj_err.round(2))

    # 시각화 저장
    plot_predictions(
        y, preds_kf[best_name], preds_looo[best_name], best_name,
        OUTPUT_DIR / "01_pred_vs_actual.png"
    )

    # 특성 중요도 시각화 (GradientBoosting 전체 학습 기준)
    gb = GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=4, random_state=42)
    gb.fit(X, y)
    plot_feature_importance(gb, feature_cols, OUTPUT_DIR / "02_feature_importance.png")

    print(f"\n[4] 실험 결과 저장 완료: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
