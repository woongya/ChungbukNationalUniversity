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
OUTPUT_DIR = Path(__file__).resolve().parent / "analysis_output" / "04_decel_start_predictor"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

FEATURE_COLS = [
    # 1) BLDC 기본 구동 옵션 (가속도 / 주행속도 / 감속도)
    "pwm_up",                  # 설정 가속도 (0.1% / pos)
    "max_pwm",                 # 설정 주행 PWM (0.1%)
    "pwm_down",                # 설정 감속도 (0.1% / pos)
    "inv_pwm_down",            # 1 / pwm_down
    "planned_decel_ramp_pos",  # 이론적 PWM 감속 구간 길이 = (max_pwm - pwm_start) / pwm_down
    # 2) 가속/주행 구간 Hall 센서 관측값 (전류 제외)
    "accel_pos_span",          # 가속 구간 이동 거리
    "accel_slope",             # 가속 기울기 (관성/부하 지표)
    "cruise_speed_mean",       # 정속 주행 평균 속도 (edge/s)
    "cruise_speed_last",       # 감속 직전 속도 (edge/s)
    "cruise_speed_std",        # 주행 속도 변동성
    "cruise_speed_sq",         # 주행 속도 제곱 (운동에너지 비례)
    "speed_per_pwm",           # PWM당 속도 효율 (부하/마찰 지표)
    "energy_per_pwm_down",     # 설정 감속도 대비 운동에너지 = v^2 / pwm_down
]


def extract_features(meta: Dict[str, object], df: pd.DataFrame) -> Optional[Dict[str, object]]:
    """
    BLDC 구동 옵션(가속도 pwm_up, 주행속도 max_pwm, 감속도 pwm_down)과
    감속 시작 이전(accel + cruise)의 Hall 센서 관측값만으로 피처를 생성합니다.
    """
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

    # BLDC 기본 구동 옵션 추출 (CSV 상단 # 메타데이터 우선 사용)
    pwm_start = float(meta["pwm_start_0p1pct"]) if "pwm_start_0p1pct" in meta else float(df["pwm_duty"].iloc[0])
    max_pwm = float(meta["pwm_max_0p1pct"]) if "pwm_max_0p1pct" in meta else float(df["pwm_duty"].max())
    default_ramp = float(meta.get("pwm_ramp_0p1pct_per_position", 1))
    pwm_up = float(meta.get("pwm_up_0p1pct_per_position", default_ramp))
    pwm_down = float(meta.get("pwm_down_0p1pct_per_position", default_ramp))

    planned_decel_ramp_pos = max(max_pwm - pwm_start, 0.0) / pwm_down if pwm_down > 0 else 0.0

    # Hall 센서 기반 가속/주행 관측값
    cruise_speed_mean = float(ref_cruise["speed_ma3"].mean())
    cruise_speed_last = float(ref_cruise["speed_ma3"].iloc[-1])
    cruise_speed_std = float(ref_cruise["speed_ma3"].std()) if len(ref_cruise) > 1 else 0.0

    accel_pos_span = float(ref_accel["position"].max() - ref_accel["position"].min())
    accel_speed_gain = float(ref_accel["speed_ma3"].iloc[-1] - ref_accel["speed_ma3"].iloc[0])
    accel_slope = accel_speed_gain / accel_pos_span if accel_pos_span > 0 else 0.0

    return {
        "filename": meta["filename"],
        # 파일명이 아닌 CSV 메타데이터(test_name)를 우선 사용
        "object_id": str(meta.get("test_name", meta.get("object_id", "UNKNOWN"))),
        "target_pos": target_pos,
        "actual_decel_start_pos": decel_start_pos,
        "actual_final_pos": final_pos,
        "actual_stop_error": target_pos - final_pos,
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
        # --- 정답 타깃 ---
        "decel_distance": decel_distance,
        # 정지 오차 0을 만들기 위한 이상적 감속 시작 위치
        "ideal_decel_start_pos": target_pos - decel_distance,
    }


def build_dataset(data_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    csv_files = sorted(data_dir.glob("*.csv"))
    rows: List[Dict[str, object]] = []
    for path in csv_files:
        meta, df = da.load_csv_with_metadata(path)
        df = da.add_derived_features(df, meta)
        row = extract_features(meta, df)
        if row is not None:
            rows.append(row)
    return pd.DataFrame(rows)


def predict_decel_start_position(
    model,
    target_pos: float,
    pwm_start: float,
    pwm_up: float,
    max_pwm: float,
    pwm_down: float,
    accel_pos_span: float,
    accel_slope: float,
    cruise_speed_mean: float,
    cruise_speed_last: float,
    cruise_speed_std: float,
) -> Dict[str, float]:
    """
    실제 제어 시나리오용 추론 함수:
    설정된 구동 옵션(pwm_up, max_pwm, pwm_down)과 주행 중 관측된 Hall 속도 정보를 넣어
    목표 위치(target_pos)에 정확히 멈추기 위한 감속 시작 위치(decel_start_pos)를 반환합니다.
    """
    feat = np.array([[
        pwm_up,
        max_pwm,
        pwm_down,
        1.0 / pwm_down,
        max(max_pwm - pwm_start, 0.0) / pwm_down,
        accel_pos_span,
        accel_slope,
        cruise_speed_mean,
        cruise_speed_last,
        cruise_speed_std,
        cruise_speed_mean ** 2,
        cruise_speed_mean / max_pwm,
        (cruise_speed_mean ** 2) / pwm_down,
    ]])
    pred_decel_dist = float(model.predict(feat)[0])
    pred_decel_start_pos = target_pos - pred_decel_dist
    return {
        "pred_decel_distance": pred_decel_dist,
        "pred_decel_start_pos": pred_decel_start_pos,
    }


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


def plot_stop_error_comparison(
    df: pd.DataFrame,
    model_name: str,
    save_path: Path,
    ai_col: str = "ai_expected_stop_error_looo",
    right_title_prefix: str = "AI Predicted Decel Start (LOOO)",
    suptitle_suffix: str = "Unseen Object LOOO",
) -> None:
    """기존 제어 정지 오차 vs AI 감속 시작 시점 적용 시 예상 정지 오차 비교 (Y축 -500~100 고정)"""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(
        f"Direct Decel Predictor ({model_name}, {suptitle_suffix})",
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
    axes[0].set_ylim(-500, 100)
    axes[0].grid(True, linestyle="--", alpha=0.5)

    axes[1].boxplot(ai_err, tick_labels=obj_ids)
    axes[1].axhline(0, color="red", linestyle="--", linewidth=1)
    axes[1].set_title(f"{right_title_prefix}\n(Overall MAE={df[ai_col].abs().mean():.2f} pos)")
    axes[1].set_ylabel("Expected Stop Error (pos)")
    axes[1].set_ylim(-500, 100)
    axes[1].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def main() -> None:
    print("[1] BLDC 구동 옵션(가속도/주행속도/감속도) + Hall 관측 피처 추출 중...")
    dataset = build_dataset()
    X = dataset[FEATURE_COLS].values
    y = dataset["decel_distance"].values
    groups = dataset["object_id"].values

    print(f"- 학습 유효 샘플 수: {len(dataset)}건, 피처 수: {len(FEATURE_COLS)}개, 물체 수: {len(np.unique(groups))}종")

    test_df = build_dataset(RAW_TEST_DIR) if (RAW_TEST_DIR is not None and RAW_TEST_DIR.exists()) else pd.DataFrame()
    has_test = not test_df.empty
    if has_test:
        X_test = test_df[FEATURE_COLS].values
        y_test = test_df["decel_distance"].values
        print(f"- Hold-out Test 샘플 수: {len(test_df)}건 ({RAW_TEST_DIR}), 물체 수: {test_df['object_id'].nunique()}종")

    models = get_models()
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    logo = LeaveOneGroupOut()

    results = []
    preds_kf: Dict[str, np.ndarray] = {}
    preds_looo: Dict[str, np.ndarray] = {}
    preds_test: Dict[str, np.ndarray] = {}

    for name, model in models.items():
        y_pred_kf = cross_val_predict(model, X, y, cv=kf)
        y_pred_looo = cross_val_predict(model, X, y, groups=groups, cv=logo)
        preds_kf[name] = y_pred_kf
        preds_looo[name] = y_pred_looo

        row = {
            "model": name,
            "kf_mae_pos": mean_absolute_error(y, y_pred_kf),
            "kf_r2": r2_score(y, y_pred_kf),
            "looo_mae_pos": mean_absolute_error(y, y_pred_looo),
            "looo_rmse_pos": root_mean_squared_error(y, y_pred_looo),
            "looo_r2": r2_score(y, y_pred_looo),
        }
        if has_test:
            model.fit(X, y)
            y_pred_t = model.predict(X_test)
            preds_test[name] = y_pred_t
            row["test_mae_pos"] = mean_absolute_error(y_test, y_pred_t)
            row["test_rmse_pos"] = root_mean_squared_error(y_test, y_pred_t)
            row["test_r2"] = r2_score(y_test, y_pred_t)
        results.append(row)

    res_df = pd.DataFrame(results).sort_values("looo_mae_pos")
    res_df.to_csv(OUTPUT_DIR / "cv_results.csv", index=False, encoding="utf-8-sig")

    print("\n[2] 모델별 검증 성능 (감속 시작 위치 오차 = 감속 거리 오차, 단위: pos)")
    print(res_df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    best_name = res_df.iloc[0]["model"]
    dataset["pred_decel_distance_looo"] = preds_looo[best_name]
    dataset["pred_decel_start_pos_looo"] = dataset["target_pos"] - dataset["pred_decel_distance_looo"]
    # AI가 제안한 위치에서 감속을 시작했다면 예상되는 정지 오차 = (실제 감속 거리 - 예측 감속 거리)
    dataset["ai_expected_stop_error_looo"] = dataset["pred_decel_distance_looo"] - dataset["decel_distance"]

    comparison = dataset.groupby("object_id").agg(
        count=("decel_distance", "count"),
        orig_mae_pos=("actual_stop_error", lambda s: s.abs().mean()),
        ai_looo_mae_pos=("ai_expected_stop_error_looo", lambda s: s.abs().mean()),
        pred_start_pos_mean=("pred_decel_start_pos_looo", "mean"),
    )
    comparison.to_csv(OUTPUT_DIR / "stop_error_comparison.csv", encoding="utf-8-sig")

    print(f"\n[3] 기존 정지 오차 vs AI({best_name}, 미지 물체 LOOO) 감속 시작 시점 적용 시 예상 오차")
    print(comparison.round(2))

    dataset["ai_expected_stop_error_kf"] = preds_kf[best_name] - dataset["decel_distance"]
    plot_stop_error_comparison(dataset, best_name, OUTPUT_DIR / "01_stop_error_comparison.png")
    plot_stop_error_comparison(
        dataset,
        best_name,
        OUTPUT_DIR / "03_5fold_stop_error_comparison.png",
        ai_col="ai_expected_stop_error_kf",
        right_title_prefix="AI Predicted Decel Start (5-Fold CV)",
        suptitle_suffix="5-Fold CV (Known Objects)",
    )

    if has_test:
        test_df["ai_expected_stop_error_test"] = preds_test[best_name] - y_test
        plot_stop_error_comparison(
            test_df,
            best_name,
            OUTPUT_DIR / "02_holdout_test_stop_error_comparison.png",
            ai_col="ai_expected_stop_error_test",
            right_title_prefix="AI Predicted Decel Start (Hold-out Test)",
            suptitle_suffix="Hold-out Test (TEST_01~04)",
        )

        # 06_의 fig06_holdout_test_results.png와 동일한 2-panel Hold-out Test 결과 그래프
        test_obj = test_df.groupby("object_id").agg(
            count=("decel_distance", "count"),
            orig_mae=("actual_stop_error", lambda s: s.abs().mean()),
            ai_test_mae=("ai_expected_stop_error_test", lambda s: s.abs().mean()),
        )
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
        fig.suptitle(f"Hold-out Test 평가 결과 ({best_name}, {len(test_df)}건)", fontsize=13, fontweight="bold")
        axes[0].scatter(y_test, preds_test[best_name], alpha=0.7, color="#4C72B0", edgecolors="k", linewidths=0.3)
        lo = min(y_test.min(), preds_test[best_name].min()) - 10
        hi = max(y_test.max(), preds_test[best_name].max()) + 10
        axes[0].plot([lo, hi], [lo, hi], "r--", linewidth=1.2, label="Ideal (y=x)")
        axes[0].set_title(
            f"실제 vs AI 예측 (MAE={mean_absolute_error(y_test, preds_test[best_name]):.2f} pos, "
            f"R²={r2_score(y_test, preds_test[best_name]):.4f})"
        )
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
        plt.savefig(OUTPUT_DIR / "04_holdout_test_results.png", dpi=300)
        plt.close(fig)

    # 전체 데이터로 최종 모델 학습 후, 설정 감속도(pwm_down) 변화에 따른 감속 시작 시점 시뮬레이션
    final_model = get_models()[best_name]
    final_model.fit(X, y)

    sample = dataset.iloc[0]
    print(f"\n[4] 시뮬레이션 예시 (샘플: {sample['filename']}, target={sample['target_pos']:.0f}, max_pwm={sample['max_pwm']:.0f})")
    for test_pwm_down in [1, 2, 3, 4, 5, 6]:
        out = predict_decel_start_position(
            final_model,
            target_pos=sample["target_pos"],
            pwm_start=100.0,
            pwm_up=sample["pwm_up"],
            max_pwm=sample["max_pwm"],
            pwm_down=float(test_pwm_down),
            accel_pos_span=sample["accel_pos_span"],
            accel_slope=sample["accel_slope"],
            cruise_speed_mean=sample["cruise_speed_mean"],
            cruise_speed_last=sample["cruise_speed_last"],
            cruise_speed_std=sample["cruise_speed_std"],
        )
        print(
            f"  - 설정 감속도 pwm_down={test_pwm_down}: "
            f"예측 감속 거리={out['pred_decel_distance']:.1f} pos -> "
            f"추천 감속 시작 위치={out['pred_decel_start_pos']:.1f} pos"
        )

    print(f"\n[5] 결과 저장 완료: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
