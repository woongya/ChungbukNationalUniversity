import importlib
from pathlib import Path
from typing import Dict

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

# 04_DecelStartPredictor의 메타데이터 우선 데이터셋 로더 재사용
p04 = importlib.import_module("04_DecelStartPredictor")
da = importlib.import_module("01_DataAnalysis")

OUTPUT_DIR = Path(__file__).resolve().parent / "analysis_output" / "05_decel_residual_predictor"
TRACE_DIR = OUTPUT_DIR / "data_trace"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
TRACE_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

FEATURE_COLS = p04.FEATURE_COLS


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


def compute_balanced_weights(groups: np.ndarray) -> np.ndarray:
    """물체(object_id)별 데이터 개수 불균형을 보정하는 샘플 가중치를 계산합니다."""
    unique, counts = np.unique(groups, return_counts=True)
    count_map = dict(zip(unique, counts))
    weights = np.array([1.0 / count_map[g] for g in groups], dtype=float)
    return weights / weights.mean()


def fit_with_weights(model, X_tr: np.ndarray, y_tr: np.ndarray, w_tr: np.ndarray):
    m = clone(model)
    try:
        if isinstance(m, Pipeline):
            m.fit(X_tr, y_tr, model__sample_weight=w_tr)
        else:
            m.fit(X_tr, y_tr, sample_weight=w_tr)
    except TypeError:
        m.fit(X_tr, y_tr)
    return m


def cv_predict_residual(
    model,
    X: np.ndarray,
    y_residual: np.ndarray,
    planned_ramp: np.ndarray,
    groups: np.ndarray,
    splitter,
    use_groups: bool = False,
) -> np.ndarray:
    """
    잔차(extra_coast_distance = decel_distance - planned_decel_ramp_pos)를
    물체별 균형 가중치로 학습한 뒤, 최종 감속 거리(planned_ramp + pred_residual)를 복원합니다.
    """
    preds_total = np.zeros(len(X), dtype=float)
    splits = splitter.split(X, y_residual, groups) if use_groups else splitter.split(X, y_residual)

    for tr_idx, te_idx in splits:
        w_tr = compute_balanced_weights(groups[tr_idx])
        m = fit_with_weights(model, X[tr_idx], y_residual[tr_idx], w_tr)
        pred_res = m.predict(X[te_idx])
        preds_total[te_idx] = planned_ramp[te_idx] + pred_res

    return preds_total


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
    잔차 모델 추론 함수:
    1) 이론적 PWM 감속 구간 길이(planned_decel_ramp_pos)를 계산하고
    2) AI로 관성/부하에 의한 추가 밀림 거리(extra_coast_distance)를 예측해 합산합니다.
    """
    planned_ramp = max(max_pwm - pwm_start, 0.0) / pwm_down
    feat = np.array([[
        pwm_up,
        max_pwm,
        pwm_down,
        1.0 / pwm_down,
        planned_ramp,
        accel_pos_span,
        accel_slope,
        cruise_speed_mean,
        cruise_speed_last,
        cruise_speed_std,
        cruise_speed_mean ** 2,
        cruise_speed_mean / max_pwm,
        (cruise_speed_mean ** 2) / pwm_down,
    ]])
    pred_extra = float(model.predict(feat)[0])
    pred_decel_dist = planned_ramp + pred_extra
    pred_decel_start_pos = target_pos - pred_decel_dist
    return {
        "planned_decel_ramp_pos": planned_ramp,
        "pred_extra_coast_distance": pred_extra,
        "pred_decel_distance": pred_decel_dist,
        "pred_decel_start_pos": pred_decel_start_pos,
    }


def plot_residual_comparison(
    df: pd.DataFrame,
    model_name: str,
    save_path: Path,
    ai_col: str = "ai_expected_stop_error_looo",
    right_title_prefix: str = "AI Residual + Balanced Weight (LOOO)",
    suptitle_suffix: str = "Unseen Object LOOO",
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(
        f"Residual(Extra Coast) Predictor ({model_name}, {suptitle_suffix})",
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

    # 왼쪽과 오른쪽 Y축 범위를 -500 ~ 100 으로 통일
    axes[0].set_ylim(-500, 100)
    axes[1].set_ylim(-500, 100)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def main() -> None:
    print("[1] 데이터셋 로드 및 추가 밀림 거리(extra_coast_distance) 타깃 생성 중...")
    dataset = p04.build_dataset()
    dataset["extra_coast_distance"] = dataset["decel_distance"] - dataset["planned_decel_ramp_pos"]

    # [Trace 1] 대표 원본 CSV 1건의 전처리(속도/가속도/구간 라벨링) 시계열 변화 저장
    sample_csv = p04.RAW_DATA_DIR / str(dataset.iloc[0]["filename"])
    if sample_csv.exists():
        s_meta, s_df = da.load_csv_with_metadata(sample_csv)
        s_df = da.add_derived_features(s_df, s_meta)
        s_df.to_csv(TRACE_DIR / "01_sample_run_phase_timeseries.csv", index=False, encoding="utf-8-sig")

    X = dataset[FEATURE_COLS].values
    y_total = dataset["decel_distance"].values
    y_residual = dataset["extra_coast_distance"].values
    planned_ramp = dataset["planned_decel_ramp_pos"].values
    groups = dataset["object_id"].values

    # [Trace 2] 전체 데이터셋에 계산된 피처 + 잔차 타깃 + 물체 균형 가중치 저장
    dataset["sample_weight_balanced"] = compute_balanced_weights(groups)
    dataset.to_csv(TRACE_DIR / "02_extracted_features_and_weights.csv", index=False, encoding="utf-8-sig")

    # [Trace 3] 물체별 샘플 수, 균형 가중치, 이론/실제/추가 밀림 거리 요약 저장
    obj_trace = dataset.groupby("object_id").agg(
        count=("decel_distance", "count"),
        sample_weight=("sample_weight_balanced", "first"),
        planned_decel_ramp_mean=("planned_decel_ramp_pos", "mean"),
        actual_decel_dist_mean=("decel_distance", "mean"),
        extra_coast_mean=("extra_coast_distance", "mean"),
        extra_coast_std=("extra_coast_distance", "std"),
    ).round(3)
    obj_trace.to_csv(TRACE_DIR / "03_object_residual_and_weights.csv", encoding="utf-8-sig")

    print(f"- 유효 샘플 수: {len(dataset)}건, 물체 수: {len(np.unique(groups))}종")
    print("\n[2] 물체별 이론 감속 거리 대비 추가 밀림 거리(extra_coast_distance) 및 균형 가중치")
    print(obj_trace)

    models = get_models()
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    logo = LeaveOneGroupOut()

    test_df = (
        p04.build_dataset(p04.RAW_TEST_DIR)
        if (p04.RAW_TEST_DIR is not None and p04.RAW_TEST_DIR.exists())
        else pd.DataFrame()
    )
    has_test = not test_df.empty
    if has_test:
        test_df["extra_coast_distance"] = test_df["decel_distance"] - test_df["planned_decel_ramp_pos"]
        X_test = test_df[FEATURE_COLS].values
        y_test_total = test_df["decel_distance"].values
        planned_test = test_df["planned_decel_ramp_pos"].values
        print(f"- Hold-out Test 샘플 수: {len(test_df)}건 ({p04.RAW_TEST_DIR}), 물체 수: {test_df['object_id'].nunique()}종")

    results = []
    preds_kf: Dict[str, np.ndarray] = {}
    preds_looo: Dict[str, np.ndarray] = {}
    preds_test: Dict[str, np.ndarray] = {}
    w_all = compute_balanced_weights(groups)

    for name, model in models.items():
        y_pred_kf = cv_predict_residual(model, X, y_residual, planned_ramp, groups, kf, use_groups=False)
        y_pred_looo = cv_predict_residual(model, X, y_residual, planned_ramp, groups, logo, use_groups=True)
        preds_kf[name] = y_pred_kf
        preds_looo[name] = y_pred_looo

        row = {
            "model": name,
            "kf_mae_pos": mean_absolute_error(y_total, y_pred_kf),
            "kf_r2": r2_score(y_total, y_pred_kf),
            "looo_mae_pos": mean_absolute_error(y_total, y_pred_looo),
            "looo_rmse_pos": root_mean_squared_error(y_total, y_pred_looo),
            "looo_r2": r2_score(y_total, y_pred_looo),
        }
        if has_test:
            m_full = fit_with_weights(model, X, y_residual, w_all)
            y_pred_t = planned_test + m_full.predict(X_test)
            preds_test[name] = y_pred_t
            row["test_mae_pos"] = mean_absolute_error(y_test_total, y_pred_t)
            row["test_rmse_pos"] = root_mean_squared_error(y_test_total, y_pred_t)
            row["test_r2"] = r2_score(y_test_total, y_pred_t)
        results.append(row)

    res_df = pd.DataFrame(results).sort_values("looo_mae_pos")
    res_df.to_csv(OUTPUT_DIR / "cv_results_residual.csv", index=False, encoding="utf-8-sig")

    print("\n[3] 모델별 검증 성능 - 잔차 학습 + 물체 균형 가중치 (단위: pos)")
    print(res_df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    best_name = res_df.iloc[0]["model"]
    # 5-Fold 예측 변화 컬럼 추가
    dataset["pred_decel_distance_kf"] = preds_kf[best_name]
    dataset["pred_extra_coast_kf"] = dataset["pred_decel_distance_kf"] - dataset["planned_decel_ramp_pos"]
    dataset["pred_decel_start_pos_kf"] = dataset["target_pos"] - dataset["pred_decel_distance_kf"]
    dataset["ai_expected_stop_error_kf"] = dataset["pred_decel_distance_kf"] - dataset["decel_distance"]

    # LOOO 예측 변화 컬럼 추가
    dataset["pred_decel_distance_looo"] = preds_looo[best_name]
    dataset["pred_extra_coast_looo"] = dataset["pred_decel_distance_looo"] - dataset["planned_decel_ramp_pos"]
    dataset["pred_decel_start_pos_looo"] = dataset["target_pos"] - dataset["pred_decel_distance_looo"]
    dataset["ai_expected_stop_error_looo"] = dataset["pred_decel_distance_looo"] - dataset["decel_distance"]

    # [Trace 4] 전체 주행별 예측 전/후 변화 상세 테이블 저장
    trace_cols = [
        "filename", "object_id", "max_pwm", "pwm_up", "pwm_down", "target_pos",
        "actual_decel_start_pos", "actual_final_pos", "actual_stop_error",
        "planned_decel_ramp_pos", "decel_distance", "extra_coast_distance", "sample_weight_balanced",
        "pred_extra_coast_kf", "pred_decel_distance_kf", "pred_decel_start_pos_kf", "ai_expected_stop_error_kf",
        "pred_extra_coast_looo", "pred_decel_distance_looo", "pred_decel_start_pos_looo", "ai_expected_stop_error_looo",
    ]
    dataset[trace_cols].round(3).to_csv(
        TRACE_DIR / "04_predictions_detail_all_runs.csv", index=False, encoding="utf-8-sig"
    )

    comparison = dataset.groupby("object_id").agg(
        count=("decel_distance", "count"),
        orig_mae_pos=("actual_stop_error", lambda s: s.abs().mean()),
        ai_kf_mae_pos=("ai_expected_stop_error_kf", lambda s: s.abs().mean()),
        ai_looo_mae_pos=("ai_expected_stop_error_looo", lambda s: s.abs().mean()),
        ai_looo_bias_pos=("ai_expected_stop_error_looo", "mean"),
    )
    comparison.to_csv(OUTPUT_DIR / "stop_error_comparison_residual.csv", encoding="utf-8-sig")

    print(f"\n[4] 최고 모델({best_name})의 물체별 정지 오차 비교 (5-Fold & LOOO)")
    print(comparison.round(2))

    plot_residual_comparison(dataset, best_name, OUTPUT_DIR / "01_stop_error_comparison_residual.png")
    plot_residual_comparison(
        dataset,
        best_name,
        OUTPUT_DIR / "03_5fold_error_comparison_residual.png",
        ai_col="ai_expected_stop_error_kf",
        right_title_prefix="AI Residual + Balanced Weight (5-Fold CV)",
        suptitle_suffix="5-Fold CV (Known Objects)",
    )

    if has_test:
        test_df["pred_decel_distance_test"] = preds_test[best_name]
        test_df["pred_extra_coast_test"] = test_df["pred_decel_distance_test"] - test_df["planned_decel_ramp_pos"]
        test_df["pred_decel_start_pos_test"] = test_df["target_pos"] - test_df["pred_decel_distance_test"]
        test_df["ai_expected_stop_error_test"] = test_df["pred_decel_distance_test"] - test_df["decel_distance"]
        test_df.round(3).to_csv(TRACE_DIR / "05_test_predictions_detail.csv", index=False, encoding="utf-8-sig")
        test_comp = test_df.groupby("object_id").agg(
            count=("decel_distance", "count"),
            orig_mae_pos=("actual_stop_error", lambda s: s.abs().mean()),
            ai_test_mae_pos=("ai_expected_stop_error_test", lambda s: s.abs().mean()),
            ai_test_bias_pos=("ai_expected_stop_error_test", "mean"),
        )
        test_comp.to_csv(OUTPUT_DIR / "holdout_test_comparison_residual.csv", encoding="utf-8-sig")
        plot_residual_comparison(
            test_df,
            best_name,
            OUTPUT_DIR / "02_holdout_test_error_comparison_residual.png",
            ai_col="ai_expected_stop_error_test",
            right_title_prefix="AI Residual + Balanced Weight (Hold-out Test)",
            suptitle_suffix="Hold-out Test (TEST_01/02/03)",
        )
        print(f"\n[4-2] Hold-out Test({p04.RAW_TEST_DIR}) 물체별 정지 오차 비교 ({best_name})")
        print(test_comp.round(2))

    print(f"\n[5] 결과 저장 완료: {OUTPUT_DIR}")
    print(f"[5] 단계별 데이터 변화 추적 파일 저장 완료: {TRACE_DIR}")


if __name__ == "__main__":
    main()
