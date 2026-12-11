import importlib
import os
import re
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# 00_config.py에서 RAW_DATA_DIR, RAW_TEST_DIR 로드 (숫자로 시작하는 모듈명 대응)
config = importlib.import_module("00_config")
RAW_DATA_DIR = Path(config.RAW_DATA_DIR)
RAW_TEST_DIR = Path(getattr(config, "RAW_TEST_DIR", "")) if getattr(config, "RAW_TEST_DIR", None) else None

# 분석 결과(요약 CSV, 그래프 PNG) 저장 경로
OUTPUT_DIR = Path(__file__).resolve().parent / "analysis_output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 한글 폰트 깨짐 방지 (Windows 기본 맑은 고딕)
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

# 파일명 패턴: 예) 00_NO_0300_p0001_001.csv
FILENAME_PATTERN = re.compile(
    r"^(?P<object_id>.+)_(?P<max_pwm>\d{4})_p(?P<pwm_step>\d{4})_(?P<cycle>\d{3})\.csv$"
)


def parse_filename(file_path: Path) -> Dict[str, object]:
    """파일명에서 물건 ID, max_pwm, pwm_step, cycle 정보를 추출합니다."""
    match = FILENAME_PATTERN.match(file_path.name)
    if not match:
        return {
            "object_id": "UNKNOWN",
            "fn_max_pwm": np.nan,
            "fn_pwm_step": np.nan,
            "fn_cycle": np.nan,
        }
    return {
        "object_id": match.group("object_id"),
        "fn_max_pwm": int(match.group("max_pwm")),
        "fn_pwm_step": int(match.group("pwm_step")),
        "fn_cycle": int(match.group("cycle")),
    }


def load_csv_with_metadata(file_path: Path) -> Tuple[Dict[str, object], pd.DataFrame]:
    """CSV 상단의 `# key=value` 메타데이터와 본문 DataFrame을 함께 로드합니다."""
    meta: Dict[str, object] = {"filename": file_path.name}
    meta.update(parse_filename(file_path))

    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.startswith("#"):
                break
            content = line[1:].strip()
            if "=" in content:
                k, v = content.split("=", 1)
                k, v = k.strip(), v.strip()
                # 숫자형 변환 시도
                try:
                    if "." in v:
                        meta[k] = float(v)
                    else:
                        meta[k] = int(v)
                except ValueError:
                    meta[k] = v

    df = pd.read_csv(file_path, comment="#")
    return meta, df


def add_derived_features(df: pd.DataFrame, meta: Dict[str, object]) -> pd.DataFrame:
    """
    AI 학습 및 구간(가속/주행/감속) 분석에 필요한 파생 변수를 생성합니다.
    - speed_edge_per_s: 1e6 / delta_us (Hall rising edge / sec)
    - speed_ma3: 6-step commutation 3상 1전기주기(3 rising edges) 이동평균 속도
    - pwm_diff: 이전 샘플 대비 PWM duty 변화량
    - phase: accel / cruise / decel 구간 라벨
    """
    df = df.copy()

    # 0 이하의 비정상 delta_us 방어
    valid_delta = df["delta_us"].replace(0, np.nan)
    df["speed_edge_per_s"] = 1e6 / valid_delta
    df["speed_ma3"] = df["speed_edge_per_s"].rolling(window=3, min_periods=1).mean()
    df["speed_ma6"] = df["speed_edge_per_s"].rolling(window=6, min_periods=1).mean()

    # 위치 기반 가속도 (속도 변화 / 위치 변화)
    d_pos = df["position"].diff().replace(0, np.nan)
    df["accel_per_pos"] = df["speed_ma3"].diff() / d_pos

    # 목표 위치까지 남은 거리
    target_pos = meta.get("move_target_position", df["position"].max())
    df["remaining_pos"] = target_pos - df["position"]

    # PWM 기반 구간(accel / cruise / decel) 라벨링
    pwm_max = meta.get("pwm_max_0p1pct", df["pwm_duty"].max())
    pwm_peak = df["pwm_duty"].max()
    # 실제 최대 PWM에 도달한 구간(±1 여유)
    peak_mask = df["pwm_duty"] >= (min(pwm_max, pwm_peak) - 1)

    if peak_mask.any():
        first_peak_idx = df.index[peak_mask][0]
        last_peak_idx = df.index[peak_mask][-1]

        phases = np.full(len(df), "cruise", dtype=object)
        phases[df.index < first_peak_idx] = "accel"
        phases[df.index > last_peak_idx] = "decel"
        df["phase"] = phases
    else:
        # 최대 PWM에 도달하지 못하고 바로 감속한 경우(삼각형 프로파일)
        peak_idx = df["pwm_duty"].idxmax()
        phases = np.full(len(df), "decel", dtype=object)
        phases[df.index <= peak_idx] = "accel"
        df["phase"] = phases

    return df


def summarize_single_run(meta: Dict[str, object], df: pd.DataFrame) -> Dict[str, object]:
    """단일 주행 로그에서 AI 모델 설계에 필요한 핵심 요약 지표를 추출합니다."""
    accel_df = df[df["phase"] == "accel"]
    cruise_df = df[df["phase"] == "cruise"]
    decel_df = df[df["phase"] == "decel"]

    target_pos = meta.get("move_target_position", np.nan)
    final_pos = meta.get("final_position", df["position"].max())
    stop_error = meta.get("target_minus_final_position", target_pos - final_pos)

    accel_end_pos = accel_df["position"].max() if not accel_df.empty else np.nan
    decel_start_pos = decel_df["position"].min() if not decel_df.empty else np.nan
    decel_start_speed = (
        decel_df["speed_ma3"].iloc[0] if not decel_df.empty else np.nan
    )
    decel_distance = (
        final_pos - decel_start_pos
        if pd.notna(final_pos) and pd.notna(decel_start_pos)
        else np.nan
    )

    return {
        "filename": meta["filename"],
        "object_id": str(meta.get("test_name", meta.get("object_id", "UNKNOWN"))),
        "max_pwm": meta.get("pwm_max_0p1pct", meta.get("fn_max_pwm")),
        "pwm_step": meta.get(
            "pwm_down_0p1pct_per_position",
            meta.get("pwm_ramp_0p1pct_per_position", meta.get("fn_pwm_step")),
        ),
        "cycle": meta.get("cycle", meta.get("fn_cycle")),
        "num_samples": len(df),
        "missing_count": int(df.isna().sum().sum()),
        "invalid_delta_count": int((df["delta_us"] <= 0).sum()),
        "target_pos": target_pos,
        "final_pos": final_pos,
        "stop_error": stop_error,  # target - final (+면 덜 감, -면 오버슈트)
        "settle_time_ms": meta.get("settle_time_ms", np.nan),
        "accel_samples": len(accel_df),
        "cruise_samples": len(cruise_df),
        "decel_samples": len(decel_df),
        "accel_end_pos": accel_end_pos,
        "decel_start_pos": decel_start_pos,
        "decel_distance": decel_distance,
        "decel_start_speed": decel_start_speed,
        "cruise_speed_mean": cruise_df["speed_ma3"].mean() if not cruise_df.empty else np.nan,
        "cruise_speed_std": cruise_df["speed_ma3"].std() if not cruise_df.empty else np.nan,
        "accel_current_1q_mean": accel_df["estimated_current_1q_a"].mean() if not accel_df.empty else np.nan,
        "cruise_current_1q_mean": cruise_df["estimated_current_1q_a"].mean() if not cruise_df.empty else np.nan,
        "max_speed_ma3": df["speed_ma3"].max(),
    }


def plot_sample_trajectory(df: pd.DataFrame, meta: Dict[str, object], save_path: Path) -> None:
    """대표 로그 1건의 위치별 속도, PWM, 전류 및 가속/주행/감속 구간을 시각화합니다."""
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    title = (
        f"Sample Trajectory: {meta['filename']} "
        f"(obj={meta.get('object_id')}, max_pwm={meta.get('pwm_max_0p1pct')}, "
        f"step={meta.get('pwm_ramp_0p1pct_per_position')}, stop_err={meta.get('target_minus_final_position')})"
    )
    fig.suptitle(title, fontsize=12, fontweight="bold")

    phase_colors = {"accel": "#d4edda", "cruise": "#d1ecf1", "decel": "#f8d7da"}
    for ax in axes:
        for phase, color in phase_colors.items():
            sub = df[df["phase"] == phase]
            if not sub.empty:
                ax.axvspan(sub["position"].min(), sub["position"].max(), color=color, alpha=0.4)

    # 1) 속도 프로파일
    axes[0].plot(df["position"], df["speed_edge_per_s"], alpha=0.35, label="Raw Speed (edge/s)")
    axes[0].plot(df["position"], df["speed_ma3"], linewidth=1.8, label="Speed MA3 (1 elec cycle)")
    axes[0].set_ylabel("Speed (edge/s)")
    axes[0].legend(loc="upper right")
    axes[0].grid(True, linestyle="--", alpha=0.5)

    # 2) PWM Duty
    axes[1].plot(df["position"], df["pwm_duty"], color="tab:orange", linewidth=1.8, label="PWM Duty (0.1%)")
    axes[1].set_ylabel("PWM Duty (0.1%)")
    axes[1].legend(loc="upper right")
    axes[1].grid(True, linestyle="--", alpha=0.5)

    # 3) 전류 센서 추정치
    axes[2].plot(df["position"], df["estimated_current_1q_a"], alpha=0.5, label="Current 1q (A)")
    if "estimated_current_3q_a" in df.columns:
        axes[2].plot(df["position"], df["estimated_current_3q_a"], linewidth=1.8, label="Current 3q (A)")
    axes[2].set_ylabel("Current (A)")
    axes[2].set_xlabel("Position (Hall rising edge count)")
    axes[2].legend(loc="upper right")
    axes[2].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_object_comparison(
    summary_df: pd.DataFrame, loaded_runs: Dict[str, pd.DataFrame], save_path: Path
) -> None:
    """동일 (max_pwm, pwm_step) 조건에서 물건(부하)별 속도 및 전류 차이를 비교합니다."""
    # 가장 많은 물건 ID가 공통으로 존재하는 (max_pwm, pwm_step) 조건 선택
    combo_counts = (
        summary_df.groupby(["max_pwm", "pwm_step"])["object_id"].nunique().sort_values(ascending=False)
    )
    if combo_counts.empty:
        return

    target_pwm, target_step = combo_counts.index[0]
    subset = (
        summary_df[(summary_df["max_pwm"] == target_pwm) & (summary_df["pwm_step"] == target_step)]
        .drop_duplicates(subset=["object_id"])
        .sort_values("object_id")
    )

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    fig.suptitle(
        f"Object(Load) Comparison (max_pwm={target_pwm}, pwm_step={target_step})",
        fontsize=12,
        fontweight="bold",
    )

    for _, row in subset.iterrows():
        df = loaded_runs[row["filename"]]
        label = f"{row['object_id']} (decel_dist={row['decel_distance']:.0f}, err={row['stop_error']})"
        axes[0].plot(df["position"], df["speed_ma3"], linewidth=1.5, label=label)
        axes[1].plot(df["position"], df["estimated_current_1q_a"].rolling(3, min_periods=1).mean(), linewidth=1.3, label=row["object_id"])

    axes[0].set_ylabel("Speed MA3 (edge/s)")
    axes[0].legend(loc="best", fontsize=8)
    axes[0].grid(True, linestyle="--", alpha=0.5)

    axes[1].set_ylabel("Current 1q MA3 (A)")
    axes[1].set_xlabel("Position")
    axes[1].legend(loc="best", fontsize=8)
    axes[1].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_decel_and_error_analysis(summary_df: pd.DataFrame, save_path: Path) -> None:
    """감속 거리(decel_distance)와 정지 오차(stop_error) 분포를 시각화합니다."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # 1) 감속 시작 속도 vs 실제 감속 거리 (물건 ID별 색상)
    for obj_id, grp in summary_df.groupby("object_id"):
        axes[0].scatter(
            grp["decel_start_speed"],
            grp["decel_distance"],
            alpha=0.75,
            label=str(obj_id),
        )
    axes[0].set_title("Decel Start Speed vs Decel Distance")
    axes[0].set_xlabel("Speed at Decel Start (edge/s)")
    axes[0].set_ylabel("Decel Distance (pos)")
    axes[0].legend(title="Object ID", fontsize=8)
    axes[0].grid(True, linestyle="--", alpha=0.5)

    # 2) 물건 ID별 정지 오차(target - final) 분포
    obj_ids = sorted(summary_df["object_id"].unique())
    error_groups = [summary_df[summary_df["object_id"] == oid]["stop_error"].dropna() for oid in obj_ids]
    axes[1].boxplot(error_groups, tick_labels=obj_ids)
    axes[1].axhline(0, color="red", linestyle="--", linewidth=1, label="Exact Target (0)")
    axes[1].set_title("Stop Error (target - final) by Object ID")
    axes[1].set_xlabel("Object ID")
    axes[1].set_ylabel("Stop Error (pos)")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def main() -> None:
    if not RAW_DATA_DIR.exists():
        raise FileNotFoundError(f"RAW_DATA_DIR 경로가 존재하지 않습니다: {RAW_DATA_DIR}")

    csv_files = sorted(RAW_DATA_DIR.glob("*.csv"))
    print(f"[1] Raw Data 경로: {RAW_DATA_DIR}")
    print(f"[1] 총 CSV 파일 수: {len(csv_files)}개")

    if not csv_files:
        print("분석할 CSV 파일이 없습니다.")
        return

    summaries: List[Dict[str, object]] = []
    loaded_runs: Dict[str, pd.DataFrame] = {}
    sample_meta: Dict[str, object] = {}

    for i, file_path in enumerate(csv_files):
        meta, df = load_csv_with_metadata(file_path)
        df = add_derived_features(df, meta)
        summaries.append(summarize_single_run(meta, df))
        loaded_runs[meta["filename"]] = df
        if i == 0:
            sample_meta = meta

    summary_df = pd.DataFrame(summaries)
    summary_csv_path = OUTPUT_DIR / "dataset_summary.csv"
    summary_df.to_csv(summary_csv_path, index=False, encoding="utf-8-sig")

    print("\n[2] 데이터셋 구성 요약")
    print(f"- 물건 ID(object_id) 목록 ({summary_df['object_id'].nunique()}종): {sorted(summary_df['object_id'].unique())}")
    print(f"- max_pwm 목록: {sorted(summary_df['max_pwm'].dropna().unique().tolist())}")
    print(f"- pwm_step 목록: {sorted(summary_df['pwm_step'].dropna().unique().tolist())}")
    print(f"- 전체 결측치 수: {summary_df['missing_count'].sum()}, 비정상 delta_us(<=0) 수: {summary_df['invalid_delta_count'].sum()}")

    print("\n[3] 물건 ID별 주요 주행/감속 통계 (평균)")
    group_cols = [
        "cruise_speed_mean",
        "accel_current_1q_mean",
        "cruise_current_1q_mean",
        "decel_start_pos",
        "decel_distance",
        "stop_error",
    ]
    print(summary_df.groupby("object_id")[group_cols].mean().round(3))

    print("\n[4] 감속 거리(decel_distance)와의 주요 특성 상관계수")
    corr_cols = [
        "max_pwm",
        "pwm_step",
        "cruise_speed_mean",
        "decel_start_speed",
        "accel_current_1q_mean",
        "cruise_current_1q_mean",
        "decel_distance",
        "stop_error",
    ]
    corr = summary_df[corr_cols].corr(numeric_only=True)["decel_distance"].sort_values(ascending=False)
    print(corr.round(3))

    # 시각화 저장
    plot_sample_trajectory(
        loaded_runs[sample_meta["filename"]],
        sample_meta,
        OUTPUT_DIR / "01_sample_trajectory.png",
    )
    plot_object_comparison(
        summary_df,
        loaded_runs,
        OUTPUT_DIR / "02_object_comparison.png",
    )
    plot_decel_and_error_analysis(
        summary_df,
        OUTPUT_DIR / "03_decel_and_error_analysis.png",
    )

    print(f"\n[5] 분석 결과 저장 완료: {OUTPUT_DIR}")
    print(f"  - {summary_csv_path.name}")
    print("  - 01_sample_trajectory.png")
    print("  - 02_object_comparison.png")
    print("  - 03_decel_and_error_analysis.png")

    # RAW_TEST_DIR가 설정되어 있으면 테스트 데이터 요약도 함께 출력/저장
    if RAW_TEST_DIR is not None and RAW_TEST_DIR.exists():
        test_files = sorted(RAW_TEST_DIR.glob("*.csv"))
        if test_files:
            test_summaries = []
            for fp in test_files:
                t_meta, t_df = load_csv_with_metadata(fp)
                t_df = add_derived_features(t_df, t_meta)
                test_summaries.append(summarize_single_run(t_meta, t_df))
            test_summary_df = pd.DataFrame(test_summaries)
            test_csv_path = OUTPUT_DIR / "test_dataset_summary.csv"
            test_summary_df.to_csv(test_csv_path, index=False, encoding="utf-8-sig")
            print(f"\n[6] Hold-out Test 경로: {RAW_TEST_DIR} (총 {len(test_files)}개 CSV)")
            print(f"- Test 물체 ID 목록 ({test_summary_df['object_id'].nunique()}종): {sorted(test_summary_df['object_id'].unique())}")
            print(test_summary_df.groupby("object_id")[["cruise_speed_mean", "decel_distance", "stop_error"]].mean().round(3))
            print(f"  - 저장 완료: {test_csv_path.name}")


if __name__ == "__main__":
    main()
