from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUTPUT_DIR = Path(__file__).resolve().parent / "analysis_output" / "diagrams"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False


def draw_box(
    ax, x, y, w, h, title, body,
    facecolor="#F8FAFC", edgecolor="#334155", title_bg="#1E293B", title_color="white",
    title_fs=14.5, body_fs=12.5, header_h=0.62
):
    """PPT 발표용 큰 글씨 카드 박스"""
    main = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.16",
        facecolor=facecolor, edgecolor=edgecolor, linewidth=2.0, zorder=2
    )
    ax.add_patch(main)

    header = FancyBboxPatch(
        (x, y + h - header_h), w, header_h,
        boxstyle="round,pad=0.02,rounding_size=0.16",
        facecolor=title_bg, edgecolor=edgecolor, linewidth=1.8, zorder=3
    )
    ax.add_patch(header)

    ax.text(
        x + w / 2, y + h - header_h / 2, title,
        color=title_color, fontsize=title_fs, fontweight="bold",
        ha="center", va="center", zorder=4
    )
    ax.text(
        x + 0.22, y + (h - header_h) / 2, body,
        color="#0F172A", fontsize=body_fs,
        ha="left", va="center", linespacing=1.55, zorder=4
    )


def draw_arrow(ax, x1, y1, x2, y2, color="#334155", lw=2.8, label="", label_offset=(0, 0.25)):
    arrow = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=10,head_width=6.5",
        color=color, linewidth=lw, zorder=5
    )
    ax.add_patch(arrow)
    if label:
        mx, my = (x1 + x2) / 2 + label_offset[0], (y1 + y2) / 2 + label_offset[1]
        ax.text(
            mx, my, label, fontsize=11.5, fontweight="bold", color=color,
            ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="none", alpha=0.9),
            zorder=6
        )


def make_slide01_data_pipeline(save_path: Path) -> None:
    """Slide 1: PPT용 간략 데이터 처리 및 학습 파이프라인"""
    fig, ax = plt.subplots(figsize=(14, 7.5))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 7.5)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    ax.text(0.4, 6.95, "데이터 처리 및 AI 학습 파이프라인",
            fontsize=21, fontweight="bold", color="#0F172A")
    ax.text(0.4, 6.45, "Hall 센서 시계열 로그 → 구간 분리(누수 차단) → 잔차 타깃 학습 → 3단계 검증",
            fontsize=13, color="#475569")

    # 1. Raw CSV
    draw_box(
        ax, 0.35, 2.25, 2.85, 3.6,
        "1. Raw CSV 로그",
        "• Train: 1,477건 (6종)\n"
        "• Test: 182건 (4종)\n"
        "• Hall: pos, delta_us\n"
        "• PWM: up / max / down",
        facecolor="#F1F5F9", edgecolor="#334155", title_bg="#334155"
    )

    # 2. 전처리 & 구간 분리
    draw_box(
        ax, 3.7, 2.25, 3.05, 3.6,
        "2. 전처리 & 구간 분리",
        "• 3-edge 이동평균 속도\n"
        "• 초기 3샘플 노이즈 제거\n"
        "• PWM 기준 자동 라벨링\n"
        "  (가속 / 주행 / 감속)",
        facecolor="#EFF6FF", edgecolor="#2563EB", title_bg="#2563EB"
    )

    # 3-A. 입력 피처 X
    draw_box(
        ax, 7.45, 4.15, 2.95, 1.95,
        "3-A. 입력 X (감속 이전)",
        "• [가속 + 주행]만 사용\n"
        "• 구동옵션 + 물리/곡률\n"
        "  (13 ~ 33개 피처)",
        facecolor="#ECFDF5", edgecolor="#059669", title_bg="#059669", body_fs=12.0
    )

    # 3-B. 정답 타깃 y
    draw_box(
        ax, 7.45, 1.85, 2.95, 1.95,
        "3-B. 정답 y (감속 구간)",
        "• [감속]은 정답에만 사용\n"
        "• 실제 감속 거리 / 잔차\n"
        "• 물체별 균형 가중치",
        facecolor="#FFF7ED", edgecolor="#D97706", title_bg="#D97706", body_fs=12.0
    )

    # 4. 모델 학습 & 검증
    draw_box(
        ax, 10.9, 2.25, 2.75, 3.6,
        "4. AI 학습 & 검증",
        "• 경량 회귀 6종 비교\n"
        "  (최고: MLP 32-16)\n"
        "• 5-Fold / LOOO 검증\n"
        "• Hold-out Test 검증",
        facecolor="#F5F3FF", edgecolor="#7C3AED", title_bg="#7C3AED"
    )

    # 하단 핵심 요약 배너
    banner = FancyBboxPatch(
        (0.35, 0.35), 13.3, 1.0,
        boxstyle="round,pad=0.02,rounding_size=0.14",
        facecolor="#F8FAFC", edgecolor="#94A3B8", linewidth=1.6, zorder=2
    )
    ax.add_patch(banner)
    ax.text(
        7.0, 0.85,
        "핵심 설계:  감속 구간은 입력(X)에서 완전 배제 (Data Leakage 차단)  |  전류 제외, 순수 Hall + PWM만 사용",
        fontsize=12.8, fontweight="bold", color="#1E293B", ha="center", va="center", zorder=3
    )

    # 화살표
    draw_arrow(ax, 3.22, 4.05, 3.68, 4.05, color="#334155")
    draw_arrow(ax, 6.77, 4.90, 7.43, 5.10, color="#059669", label="가속+주행", label_offset=(-0.05, 0.32))
    draw_arrow(ax, 6.77, 3.20, 7.43, 2.85, color="#D97706", label="감속", label_offset=(-0.05, -0.32))
    draw_arrow(ax, 10.42, 5.05, 10.88, 4.45, color="#059669")
    draw_arrow(ax, 10.42, 2.85, 10.88, 3.55, color="#D97706")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_slide02_model_io(save_path: Path) -> None:
    """Slide 2: PPT용 간략 AI 모델 입출력 및 저전력 Coast 제어 구조"""
    fig, ax = plt.subplots(figsize=(14, 7.5))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 7.5)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    ax.text(0.4, 6.95, "AI 모델 입력 · 잔차 예측 · 출력 및 제어 구조",
            fontsize=21, fontweight="bold", color="#0F172A")
    ax.text(0.4, 6.45, "이론 PWM 감속 거리 + AI 추가 밀림 거리 예측 → 브레이크 없는 저전력 Coast 정지",
            fontsize=13, color="#475569")

    # 좌측: 입력 3그룹
    draw_box(
        ax, 0.35, 4.35, 3.9, 1.75,
        "입력 ① BLDC 구동 옵션 (5)",
        "• pwm_up / max_pwm / pwm_down\n"
        "• 이론 감속 거리 (planned_ramp)",
        facecolor="#EFF6FF", edgecolor="#2563EB", title_bg="#2563EB", body_fs=11.8, header_h=0.56
    )

    draw_box(
        ax, 0.35, 2.35, 3.9, 1.75,
        "입력 ② Hall 속도/가속 (8)",
        "• 가속 거리 · 기울기\n"
        "• 정속 속도 (v, v², v/PWM)",
        facecolor="#ECFDF5", edgecolor="#059669", title_bg="#059669", body_fs=11.8, header_h=0.56
    )

    draw_box(
        ax, 0.35, 0.35, 3.9, 1.75,
        "입력 ③ 물리 · 곡률 피처 (20)",
        "• 관성(J) · 마찰(B) · 가속 시간\n"
        "• 4구간 속도/가속 · 곡률 · t50/t80",
        facecolor="#FFF7ED", edgecolor="#D97706", title_bg="#D97706", body_fs=11.8, header_h=0.56
    )

    # 중앙 상단: 이론 공식
    draw_box(
        ax, 5.0, 4.35, 3.7, 1.75,
        "물리 이론 거리 (Base)",
        "planned_ramp\n"
        "= (max_pwm - pwm_start) / pwm_down",
        facecolor="#F1F5F9", edgecolor="#475569", title_bg="#475569", body_fs=11.5, header_h=0.56
    )

    # 중앙 하단: AI 모델
    draw_box(
        ax, 5.0, 1.25, 3.7, 2.55,
        "AI 모델 (MLP 32-16)",
        "• 경량 신경망 (파라미터 ~1.6K)\n"
        "• 비선형 관성·마찰 효과 학습\n"
        "▶ 출력: 추가 밀림 거리 (y_pred)",
        facecolor="#F5F3FF", edgecolor="#7C3AED", title_bg="#7C3AED", body_fs=12.0, header_h=0.58
    )

    # 합산 (+) 노드
    circle = plt.Circle((9.35, 4.10), 0.36, facecolor="#0F172A", edgecolor="#0F172A", zorder=5)
    ax.add_patch(circle)
    ax.text(9.35, 4.10, "+", color="white", fontsize=22, fontweight="bold", ha="center", va="center", zorder=6)

    # 우측 상단: 최종 출력
    draw_box(
        ax, 10.1, 3.45, 3.55, 2.65,
        "최종 출력 (감속 시작점)",
        "• 예측 감속 거리\n"
        "  = planned_ramp + y_pred\n"
        "• 감속 시작 위치\n"
        "  = target - 예측 감속 거리",
        facecolor="#FEF2F2", edgecolor="#DC2626", title_bg="#DC2626", body_fs=12.0, header_h=0.58
    )

    # 우측 하단: 실시간 제어 적용
    draw_box(
        ax, 10.1, 0.35, 3.55, 2.55,
        "저전력 Coast 정지 제어",
        "• 도달 시 설정 pwm_down 감속\n"
        "• 브레이크 없는 관성 정지\n"
        "• Test 오차 75~82% 감소\n"
        "  (91.2 → 16.8~22.2 pos)",
        facecolor="#F0FDF4", edgecolor="#16A34A", title_bg="#16A34A", body_fs=11.8, header_h=0.58
    )

    # 화살표
    draw_arrow(ax, 4.27, 5.22, 4.98, 5.22, color="#2563EB")
    draw_arrow(ax, 4.27, 4.70, 4.98, 3.10, color="#2563EB")
    draw_arrow(ax, 4.27, 3.22, 4.98, 2.65, color="#059669")
    draw_arrow(ax, 4.27, 1.22, 4.98, 2.15, color="#D97706")

    draw_arrow(ax, 8.72, 5.22, 9.15, 4.42, color="#475569")
    draw_arrow(ax, 8.72, 2.55, 9.15, 3.78, color="#7C3AED")
    draw_arrow(ax, 9.73, 4.10, 10.08, 4.65, color="#DC2626")
    draw_arrow(ax, 11.88, 3.43, 11.88, 2.93, color="#16A34A")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p1 = OUTPUT_DIR / "slide01_data_pipeline_flow.png"
    p2 = OUTPUT_DIR / "slide02_model_io_architecture.png"
    make_slide01_data_pipeline(p1)
    make_slide02_model_io(p2)
    print(f"저장 완료:\n  - {p1}\n  - {p2}")


if __name__ == "__main__":
    main()
