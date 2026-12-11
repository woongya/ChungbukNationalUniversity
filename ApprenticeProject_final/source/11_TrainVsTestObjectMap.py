import importlib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# 기존 06_ 데이터 로더 재사용
p06 = importlib.import_module("06_DecelPhysicsFeatures")

OUTPUT_DIR = Path(__file__).resolve().parent / "analysis_output" / "11_train_vs_test_object_map"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["font.size"] = 10.5


def plot_object_map(tr_grp: pd.DataFrame, te_grp: pd.DataFrame, poly_deg: int, save_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 6.5))

    x_tr = tr_grp["extra_coast_mean"].values
    y_tr = tr_grp["cruise_speed_mean"].values
    coef = np.polyfit(x_tr, y_tr, poly_deg)
    x_line = np.linspace(x_tr.min() - 15, x_tr.max() + 15, 200)
    trend_label = "Train 물체(SP 계열) 1차 추세선" if poly_deg == 1 else "Train 물체(SP 계열) 2차 추세 곡선"
    ax.plot(
        x_line, np.polyval(coef, x_line),
        color="#2563EB", linestyle="--", linewidth=2.0, alpha=0.70,
        label=trend_label
    )

    ax.scatter(
        x_tr, y_tr, s=150, color="#2563EB", edgecolors="white", linewidths=1.5,
        marker="o", zorder=4, label="Train 물체 (6종)"
    )

    x_te = te_grp["extra_coast_mean"].values
    y_te = te_grp["cruise_speed_mean"].values
    ax.scatter(
        x_te, y_te, s=220, color="#DC2626", edgecolors="white", linewidths=1.3,
        marker="*", zorder=5, label="Hold-out Test 물체 (4종)"
    )

    label_offsets = {
        "00_NONE": (8, 6),
        "01_SP01": (8, -14),
        "01_SP02": (-10, -26),
        "01_SP03": (-18, 10),
        "01_SP04": (8, -6),
        "01_SP05": (8, -14),
        "TEST_01": (10, 6),
        "TEST_02": (10, -2),
        "TEST_03": (10, 6),
        "TEST_04": (10, -4),
    }

    for _, row in tr_grp.iterrows():
        oid = row["object_id"]
        dx, dy = label_offsets.get(oid, (8, 6))
        ax.annotate(
            f"{oid}\n({row['extra_coast_mean']:+.1f}, {row['cruise_speed_mean']:.0f})",
            (row["extra_coast_mean"], row["cruise_speed_mean"]),
            textcoords="offset points", xytext=(dx, dy),
            fontsize=8.8, color="#1E3A8A", fontweight="bold"
        )

    for _, row in te_grp.iterrows():
        oid = row["object_id"]
        dx, dy = label_offsets.get(oid, (10, 6))
        ax.annotate(
            f"{oid}\n({row['extra_coast_mean']:+.1f}, {row['cruise_speed_mean']:.0f})",
            (row["extra_coast_mean"], row["cruise_speed_mean"]),
            textcoords="offset points", xytext=(dx, dy),
            fontsize=9.2, color="#991B1B", fontweight="bold"
        )

    ax.annotate(
        "Train 추세에서 벗어남\n(속도는 빠른데 관성 밀림 큼)",
        xy=(87, 728), xytext=(125, 785),
        fontsize=9.5, fontweight="bold", color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FEF2F2", edgecolor="#DC2626", alpha=0.9),
        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.6),
        zorder=6
    )

    ax.axvline(0, color="gray", linestyle=":", linewidth=1)
    ax.set_title("학습 물체(Train 6종) vs 테스트 물체(Test 4종) 물리 특성 분포", fontsize=13.5, fontweight="bold")
    ax.set_xlabel("평균 추가 밀림 거리 extra_coast_distance (pos)", fontsize=11.5)
    ax.set_ylabel("평균 정속 속도 cruise_speed_mean (edge/s)", fontsize=11.5)
    ax.set_xlim(-30, 245)
    ax.set_ylim(470, 865)
    ax.legend(loc="lower left", fontsize=10, frameon=True)
    ax.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close(fig)


def plot_3panel_comparison(tr_grp: pd.DataFrame, te_grp: pd.DataFrame, save_path: Path) -> None:
    """
    X축 = 평균 추가 밀림 거리(extra_coast_distance) 기준으로
    1) 평균 정속 속도  2) 평균 가속 소요 시간  3) 초반 가속도
    3종류를 나란히 비교 (2차 추세 곡선 포함)
    """
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.8))
    fig.suptitle(
        "학습 물체(Train 6종) vs 테스트 물체(Test 4종) 3대 물리 특성 비교 (2차 추세 곡선)",
        fontsize=14.5,
        fontweight="bold",
    )

    panels = [
        ("cruise_speed_mean", "평균 정속 속도 (edge/s)", "① 정속 속도 vs 추가 밀림 거리", (470, 865)),
        ("accel_time_s", "평균 가속 소요 시간 (sec)", "② 가속 시간 vs 추가 밀림 거리", (0.25, 0.47)),
        ("early_dv_dt", "초반 가속도 early_dv_dt (edge/s²)", "③ 초반 가속도 vs 추가 밀림 거리", (600, 3250)),
    ]

    x_tr = tr_grp["extra_coast_mean"].values
    x_te = te_grp["extra_coast_mean"].values
    x_line = np.linspace(x_tr.min() - 15, x_tr.max() + 15, 200)

    for ax, (y_col, y_label, title, ylim) in zip(axes, panels):
        y_tr = tr_grp[y_col].values
        y_te = te_grp[y_col].values

        coef = np.polyfit(x_tr, y_tr, 2)
        ax.plot(
            x_line, np.polyval(coef, x_line),
            color="#2563EB", linestyle="--", linewidth=1.9, alpha=0.7,
            label="Train 2차 추세 곡선",
        )
        ax.scatter(
            x_tr, y_tr, s=115, color="#2563EB", edgecolors="white", linewidths=1.3,
            marker="o", zorder=4, label="Train (6종)",
        )
        ax.scatter(
            x_te, y_te, s=185, color="#DC2626", edgecolors="white", linewidths=1.2,
            marker="*", zorder=5, label="Hold-out Test (4종)",
        )

        # 각 점 라벨 (패널별 겹침 최소화)
        for _, row in tr_grp.iterrows():
            oid = row["object_id"]
            dy = -14 if oid in ("01_SP01", "01_SP02", "01_SP05") else 7
            dx = -16 if oid == "01_SP03" else 6
            ax.annotate(
                oid,
                (row["extra_coast_mean"], row[y_col]),
                textcoords="offset points", xytext=(dx, dy),
                fontsize=8.2, color="#1E3A8A", fontweight="bold",
            )

        for _, row in te_grp.iterrows():
            oid = row["object_id"]
            dy = 7 if oid in ("TEST_01", "TEST_03") else -13
            if y_col == "accel_time_s" and oid in ("TEST_01", "TEST_03"):
                dy = -14
            ax.annotate(
                oid,
                (row["extra_coast_mean"], row[y_col]),
                textcoords="offset points", xytext=(7, dy),
                fontsize=8.8, color="#991B1B", fontweight="bold",
            )

        ax.axvline(0, color="gray", linestyle=":", linewidth=1)
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.set_xlabel("평균 추가 밀림 거리 (pos)", fontsize=10.5)
        ax.set_ylabel(y_label, fontsize=10.5)
        ax.set_xlim(-28, 240)
        ax.set_ylim(*ylim)
        ax.grid(True, linestyle="--", alpha=0.4)

    axes[0].legend(loc="lower left", fontsize=8.8, frameon=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close(fig)


def main() -> None:
    print("[1] 학습(Train) 및 테스트(Hold-out Test) 물체별 평균 프로파일 추출 중...")
    tr_df = p06.build_dataset(p06.RAW_DATA_DIR)
    te_df = p06.build_dataset(p06.RAW_TEST_DIR)

    tr_grp = tr_df.groupby("object_id").agg(
        count=("decel_distance", "count"),
        extra_coast_mean=("extra_coast_distance", "mean"),
        cruise_speed_mean=("cruise_speed_mean", "mean"),
        accel_time_s=("accel_time_s", "mean"),
        early_dv_dt=("early_dv_dt", "mean"),
    ).reset_index()
    tr_grp["split"] = "Train"

    te_grp = te_df.groupby("object_id").agg(
        count=("decel_distance", "count"),
        extra_coast_mean=("extra_coast_distance", "mean"),
        cruise_speed_mean=("cruise_speed_mean", "mean"),
        accel_time_s=("accel_time_s", "mean"),
        early_dv_dt=("early_dv_dt", "mean"),
    ).reset_index()
    te_grp["split"] = "Hold-out Test"

    all_grp = pd.concat([tr_grp, te_grp], ignore_index=True)
    all_grp.to_csv(OUTPUT_DIR / "01_train_vs_test_object_profile.csv", index=False, encoding="utf-8-sig")
    print(all_grp.round(2).to_string(index=False))

    p1 = OUTPUT_DIR / "fig01_train_vs_test_object_map.png"
    p2 = OUTPUT_DIR / "fig02_train_vs_test_object_map_curve.png"
    p3 = OUTPUT_DIR / "fig03_train_vs_test_3panel_comparison.png"
    plot_object_map(tr_grp, te_grp, poly_deg=1, save_path=p1)
    plot_object_map(tr_grp, te_grp, poly_deg=2, save_path=p2)
    plot_3panel_comparison(tr_grp, te_grp, save_path=p3)
    print(f"\n[2] 그래프 저장 완료:\n  - {p1}\n  - {p2}\n  - {p3}")


if __name__ == "__main__":
    main()
