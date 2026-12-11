from __future__ import annotations

import math
import tkinter as tk
from dataclasses import dataclass
from tkinter import ttk
from typing import Callable

import numpy as np
import pandas as pd

from tray_ball_analysis_pipeline import Config


@dataclass
class ChartTheme:
    background: str = "#ffffff"
    axis: str = "#94a3b8"
    text: str = "#0f172a"
    muted: str = "#475569"
    grid: str = "#e2e8f0"
    blue: str = "#2563eb"
    blue_soft: str = "#93c5fd"
    green: str = "#16a34a"
    amber: str = "#f59e0b"
    red: str = "#dc2626"
    slate: str = "#64748b"


class ChartCard(ttk.Frame):
    def __init__(self, parent: tk.Widget, title: str, subtitle: str = "") -> None:
        super().__init__(parent, style="Panel.TFrame")
        self.theme = ChartTheme()
        self.title_var = tk.StringVar(value=title)
        self.subtitle_var = tk.StringVar(value=subtitle)
        self.drawer: Callable[[tk.Canvas, int, int], None] | None = None

        header = ttk.Frame(self, style="Panel.TFrame")
        header.pack(fill=tk.X, padx=8, pady=(8, 0))
        ttk.Label(header, textvariable=self.title_var, style="Header.TLabel").pack(anchor=tk.W)
        ttk.Label(
            header,
            textvariable=self.subtitle_var,
            justify=tk.LEFT,
            wraplength=420,
        ).pack(anchor=tk.W, pady=(2, 0))

        self.canvas = tk.Canvas(self, bg=self.theme.background, highlightthickness=1, highlightbackground="#cbd5e1")
        self.canvas.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)
        self.canvas.bind("<Configure>", lambda _event: self.redraw())

    def set_chart(self, drawer: Callable[[tk.Canvas, int, int], None], subtitle: str = "") -> None:
        self.drawer = drawer
        self.subtitle_var.set(subtitle)
        self.redraw()

    def redraw(self) -> None:
        width = max(self.canvas.winfo_width(), 120)
        height = max(self.canvas.winfo_height(), 120)
        self.canvas.delete("all")
        if self.drawer is None:
            self.canvas.create_text(
                width / 2,
                height / 2,
                text="표시할 그래프가 없습니다.",
                fill=self.theme.muted,
                font=("Malgun Gothic", 10),
            )
            return
        self.drawer(self.canvas, width, height)


class StatisticsTab(ttk.Frame):
    def __init__(self, parent: ttk.Notebook) -> None:
        super().__init__(parent, style="Panel.TFrame")
        self.theme = ChartTheme()
        self.ball_df = pd.DataFrame()
        self.chip_df = pd.DataFrame()
        self.diagnostics: dict[str, object] = {}
        self.config: Config | None = None

        self.summary_var = tk.StringVar(value="분석 결과가 없습니다.")
        self.top_risk_var = tk.StringVar(value="")
        self.reinspection_var = tk.StringVar(value="")

        self.cards: list[ChartCard] = []
        self._build_layout()
        self.update_statistics(pd.DataFrame(), pd.DataFrame(), {}, None)

    def _build_layout(self) -> None:
        notebook = ttk.Notebook(self)
        notebook.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        summary_tab = ttk.Frame(notebook, style="Panel.TFrame")
        distribution_tab = ttk.Frame(notebook, style="Panel.TFrame")
        spatial_tab = ttk.Frame(notebook, style="Panel.TFrame")
        feature_tab = ttk.Frame(notebook, style="Panel.TFrame")

        notebook.add(summary_tab, text="요약")
        notebook.add(distribution_tab, text="분포")
        notebook.add(spatial_tab, text="위치")
        notebook.add(feature_tab, text="특징")

        self._build_summary_tab(summary_tab)
        self._build_distribution_tab(distribution_tab)
        self._build_spatial_tab(spatial_tab)
        self._build_feature_tab(feature_tab)

    def _build_summary_tab(self, parent: ttk.Frame) -> None:
        parent.columnconfigure(0, weight=1)
        parent.columnconfigure(1, weight=1)
        parent.rowconfigure(1, weight=1)
        parent.rowconfigure(2, weight=1)

        summary_frame = ttk.Frame(parent, style="Panel.TFrame")
        summary_frame.grid(row=0, column=0, columnspan=2, sticky="nsew", padx=8, pady=8)
        ttk.Label(summary_frame, text="분석 요약", style="Header.TLabel").pack(anchor=tk.W)
        ttk.Label(summary_frame, textvariable=self.summary_var, justify=tk.LEFT, wraplength=1000).pack(
            anchor=tk.W, pady=(6, 0)
        )

        top_risk_frame = ttk.Frame(parent, style="Panel.TFrame")
        top_risk_frame.grid(row=1, column=0, sticky="nsew", padx=8, pady=8)
        ttk.Label(top_risk_frame, text="상위 위험 Chip", style="Header.TLabel").pack(anchor=tk.W)
        ttk.Label(top_risk_frame, textvariable=self.top_risk_var, justify=tk.LEFT, wraplength=460).pack(
            anchor=tk.W, pady=(6, 0)
        )

        grade_card = ChartCard(parent, "등급 분포", "A/B/C 예측 등급 개수")
        grade_card.grid(row=1, column=1, sticky="nsew", padx=8, pady=8)
        self.grade_card = grade_card
        self.cards.append(grade_card)

        reinspection_frame = ttk.Frame(parent, style="Panel.TFrame")
        reinspection_frame.grid(row=2, column=0, sticky="nsew", padx=8, pady=8)
        ttk.Label(reinspection_frame, text="재검사 최적화", style="Header.TLabel").pack(anchor=tk.W)
        ttk.Label(
            reinspection_frame,
            textvariable=self.reinspection_var,
            justify=tk.LEFT,
            wraplength=460,
        ).pack(anchor=tk.W, pady=(6, 0))

        reinspection_card = ChartCard(parent, "재검사 분포", "재검사 권장 Chip과 통과 Chip 개수")
        reinspection_card.grid(row=2, column=1, sticky="nsew", padx=8, pady=8)
        self.reinspection_card = reinspection_card
        self.cards.append(reinspection_card)

    def _build_distribution_tab(self, parent: ttk.Frame) -> None:
        parent.columnconfigure(0, weight=1)
        parent.columnconfigure(1, weight=1)
        parent.rowconfigure(0, weight=1)
        parent.rowconfigure(1, weight=1)

        self.ball_hist_card = ChartCard(parent, "Ball 불량 확률 분포", "전체 Ball의 defect probability 히스토그램")
        self.ball_hist_card.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)
        self.cards.append(self.ball_hist_card)

        self.chip_hist_card = ChartCard(parent, "Chip 위험도 분포", "T1, T2 임계값을 함께 표시")
        self.chip_hist_card.grid(row=0, column=1, sticky="nsew", padx=8, pady=8)
        self.cards.append(self.chip_hist_card)

        self.risk_band_card = ChartCard(parent, "Ball 위험 구간 분포", "정상/주의/고위험 Ball 비율")
        self.risk_band_card.grid(row=1, column=0, sticky="nsew", padx=8, pady=8)
        self.cards.append(self.risk_band_card)

        self.defect_item_card = ChartCard(parent, "불량 Ball 항목별 발생 비율", "고위험 Ball 내부에서 항목별 동반 이상 비율")
        self.defect_item_card.grid(row=1, column=1, sticky="nsew", padx=8, pady=8)
        self.cards.append(self.defect_item_card)

    def _build_spatial_tab(self, parent: ttk.Frame) -> None:
        parent.columnconfigure(0, weight=1)
        parent.columnconfigure(1, weight=1)
        parent.rowconfigure(0, weight=1)

        self.chip_heatmap_card = ChartCard(parent, "Chip Risk Heatmap", "Chip 위치별 risk score")
        self.chip_heatmap_card.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)
        self.cards.append(self.chip_heatmap_card)

        self.ball_grid_heatmap_card = ChartCard(parent, "Ball Grid Heatmap", "Ball 위치별 평균 defect probability")
        self.ball_grid_heatmap_card.grid(row=0, column=1, sticky="nsew", padx=8, pady=8)
        self.cards.append(self.ball_grid_heatmap_card)

    def _build_feature_tab(self, parent: ttk.Frame) -> None:
        parent.columnconfigure(0, weight=1)
        parent.columnconfigure(1, weight=1)
        parent.rowconfigure(0, weight=1)

        self.scatter_card = ChartCard(parent, "Diameter vs Circularity", "색상은 defect probability, 표본 일부만 표시")
        self.scatter_card.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)
        self.cards.append(self.scatter_card)

        self.feature_importance_card = ChartCard(parent, "고위험/정상 평균 특징 비교", "상대 차이 절대값 기준")
        self.feature_importance_card.grid(row=0, column=1, sticky="nsew", padx=8, pady=8)
        self.cards.append(self.feature_importance_card)

    def update_statistics(
        self,
        ball_df: pd.DataFrame,
        chip_df: pd.DataFrame,
        diagnostics: dict[str, object],
        config: Config | None,
    ) -> None:
        self.ball_df = ball_df.copy() if not ball_df.empty else pd.DataFrame()
        self.chip_df = chip_df.copy() if not chip_df.empty else pd.DataFrame()
        self.diagnostics = dict(diagnostics)
        self.config = config

        self.summary_var.set(self._build_summary_text())
        self.top_risk_var.set(self._build_top_risk_text())
        self.reinspection_var.set(self._build_reinspection_text())

        self.grade_card.set_chart(self._draw_grade_distribution)
        self.reinspection_card.set_chart(self._draw_reinspection_distribution)
        self.ball_hist_card.set_chart(self._draw_ball_probability_histogram)
        self.chip_hist_card.set_chart(self._draw_chip_risk_histogram)
        self.risk_band_card.set_chart(self._draw_ball_risk_band_distribution)
        self.defect_item_card.set_chart(self._draw_defect_item_distribution)
        self.chip_heatmap_card.set_chart(self._draw_chip_heatmap)
        self.ball_grid_heatmap_card.set_chart(self._draw_ball_grid_heatmap)
        self.scatter_card.set_chart(self._draw_feature_scatter)
        self.feature_importance_card.set_chart(self._draw_feature_comparison)

    def _has_results(self) -> bool:
        return not self.ball_df.empty and not self.chip_df.empty

    def _build_summary_text(self) -> str:
        if not self._has_results():
            return "분석 결과가 없습니다. 이미지를 분석하면 요약과 그래프가 표시됩니다."

        total_balls = len(self.ball_df)
        total_chips = len(self.chip_df)
        avg_prob = float(self.ball_df["defect_prob"].mean()) if "defect_prob" in self.ball_df else 0.0
        avg_risk = float(self.chip_df["risk_score"].mean()) if "risk_score" in self.chip_df else 0.0
        max_risk = float(self.chip_df["risk_score"].max()) if "risk_score" in self.chip_df else 0.0
        threshold = self.config.high_risk_threshold if self.config else 0.7
        high_risk_count = int((self.ball_df["defect_prob"] >= threshold).sum()) if "defect_prob" in self.ball_df else 0
        t1 = float(self.diagnostics.get("t1", self.chip_df["T1"].iloc[0] if "T1" in self.chip_df else 0.0))
        t2 = float(self.diagnostics.get("t2", self.chip_df["T2"].iloc[0] if "T2" in self.chip_df else 0.0))
        grade_counts = self.chip_df["pred_grade"].value_counts().to_dict() if "pred_grade" in self.chip_df else {}

        return (
            f"총 Ball {total_balls:,}개, 총 Chip {total_chips:,}개를 분석했습니다. "
            f"평균 Ball 불량 확률은 {avg_prob:.2%}, 평균 Chip 위험도는 {avg_risk:.3f}, "
            f"최대 Chip 위험도는 {max_risk:.3f}입니다. "
            f"고위험 Ball 기준({threshold:.2f}) 이상은 {high_risk_count:,}개입니다.\n"
            f"현재 등급 임계값은 T1={t1:.3f}, T2={t2:.3f}이며 "
            f"등급 분포는 A={int(grade_counts.get('A', 0))}, "
            f"B={int(grade_counts.get('B', 0))}, C={int(grade_counts.get('C', 0))}입니다."
        )

    def _build_top_risk_text(self) -> str:
        if self.chip_df.empty or "risk_score" not in self.chip_df:
            return "상위 위험 Chip 정보가 없습니다."

        top = self.chip_df.sort_values("risk_score", ascending=False).head(5)
        lines: list[str] = []
        for index, (_, row) in enumerate(top.iterrows(), start=1):
            tray_name = str(row.get("tray_path", "")).split("\\")[-1].split("/")[-1]
            chip_row = int(row.get("chip_row", 0)) + 1
            chip_col = int(row.get("chip_col", 0)) + 1
            risk = float(row.get("risk_score", 0.0))
            grade = str(row.get("pred_grade", "-"))
            lines.append(f"{index}. {tray_name} / Chip({chip_row}, {chip_col}) / Risk {risk:.3f} / Grade {grade}")
        return "\n".join(lines)

    def _build_reinspection_text(self) -> str:
        summary = self.diagnostics.get("reinspection_summary")
        if not isinstance(summary, dict):
            return "재검사 최적화 결과가 없습니다."

        selected_count = int(summary.get("selected_count", 0) or 0)
        capacity_budget = int(summary.get("capacity_budget", 0) or 0)
        used_budget = int(summary.get("used_budget", 0) or 0)
        baseline_total_cost = float(summary.get("baseline_total_cost", 0.0) or 0.0)
        optimized_total_cost = float(summary.get("optimized_total_cost", 0.0) or 0.0)
        saved_cost = float(summary.get("saved_cost", 0.0) or 0.0)
        selected_escape_cost = float(summary.get("selected_escape_cost", 0.0) or 0.0)
        selected_reinspect_cost = float(summary.get("selected_reinspect_cost", 0.0) or 0.0)

        header = (
            f"- 선택 Chip: {selected_count}개 / 예산 {capacity_budget} / 사용 {used_budget}\n"
            f"- 전체 미검 비용: {baseline_total_cost:.2f}\n"
            f"- 최적화 후 비용: {optimized_total_cost:.2f}\n"
            f"- 예상 절감액: {saved_cost:.2f}\n"
            f"- 방지 예상 손실: {selected_escape_cost:.2f}\n"
            f"- 투입 재검사 비용: {selected_reinspect_cost:.2f}"
        )

        if "selection_rank" not in self.chip_df.columns:
            return header
        selected = self.chip_df[self.chip_df["selection_rank"] > 0].copy()
        if selected.empty:
            return header + "\n- 현재 설정에서 재검사 권장 Chip이 없습니다."

        top = selected.sort_values("selection_rank").head(5)
        lines = []
        for _, row in top.iterrows():
            lines.append(
                f"  {int(row['selection_rank'])}. Chip({int(row['chip_row']) + 1}, {int(row['chip_col']) + 1}) "
                f"/ Risk {float(row.get('risk_score', 0.0)):.3f} "
                f"/ Gain {float(row.get('priority_gain', 0.0)):.2f}"
            )
        return header + "\n- 우선 재검사 권장\n" + "\n".join(lines)

    def _draw_empty(self, canvas: tk.Canvas, width: int, height: int, message: str) -> None:
        canvas.create_text(width / 2, height / 2, text=message, fill=self.theme.muted, font=("Malgun Gothic", 10))

    def _plot_bounds(self, width: int, height: int) -> tuple[int, int, int, int]:
        left = 56
        top = 22
        right = width - 24
        bottom = height - 42
        return left, top, right, bottom

    def _draw_axes(self, canvas: tk.Canvas, width: int, height: int) -> tuple[int, int, int, int]:
        left, top, right, bottom = self._plot_bounds(width, height)
        canvas.create_line(left, bottom, right, bottom, fill=self.theme.axis, width=1)
        canvas.create_line(left, top, left, bottom, fill=self.theme.axis, width=1)
        return left, top, right, bottom

    def _draw_histogram(
        self,
        canvas: tk.Canvas,
        width: int,
        height: int,
        values: np.ndarray,
        bins: int,
        color: str,
        x_min: float = 0.0,
        x_max: float = 1.0,
        threshold_lines: list[tuple[float, str, str]] | None = None,
    ) -> None:
        if values.size == 0:
            self._draw_empty(canvas, width, height, "히스토그램 데이터가 없습니다.")
            return

        left, top, right, bottom = self._draw_axes(canvas, width, height)
        counts, edges = np.histogram(values, bins=bins, range=(x_min, x_max))
        max_count = int(counts.max()) if counts.size else 1
        plot_w = right - left
        plot_h = bottom - top

        for step in range(5):
            y = bottom - plot_h * step / 4
            canvas.create_line(left, y, right, y, fill=self.theme.grid, width=1)
            label_value = int(round(max_count * step / 4))
            canvas.create_text(left - 8, y, text=str(label_value), anchor="e", fill=self.theme.muted, font=("Malgun Gothic", 8))

        bar_gap = 2
        for idx, count in enumerate(counts):
            x1 = left + plot_w * idx / bins + bar_gap / 2
            x2 = left + plot_w * (idx + 1) / bins - bar_gap / 2
            bar_h = 0 if max_count == 0 else plot_h * count / max(max_count, 1)
            y1 = bottom - bar_h
            canvas.create_rectangle(x1, y1, x2, bottom, fill=color, outline="")

        for idx in range(6):
            value = x_min + (x_max - x_min) * idx / 5
            x = left + plot_w * idx / 5
            canvas.create_text(x, bottom + 16, text=f"{value:.2f}", anchor="n", fill=self.theme.muted, font=("Malgun Gothic", 8))

        if threshold_lines:
            for value, label, line_color in threshold_lines:
                x = left + plot_w * ((value - x_min) / max(x_max - x_min, 1e-6))
                canvas.create_line(x, top, x, bottom, fill=line_color, width=2, dash=(4, 3))
                canvas.create_text(x + 4, top + 10, text=label, anchor="w", fill=line_color, font=("Malgun Gothic", 8, "bold"))

    def _draw_bar_chart(
        self,
        canvas: tk.Canvas,
        width: int,
        height: int,
        labels: list[str],
        values: list[float],
        colors: list[str],
        percent: bool = False,
    ) -> None:
        if not labels or not values:
            self._draw_empty(canvas, width, height, "막대그래프 데이터가 없습니다.")
            return

        left, top, right, bottom = self._draw_axes(canvas, width, height)
        plot_w = right - left
        plot_h = bottom - top
        max_value = max(values) if values else 1.0
        max_value = max(max_value, 1e-6)

        for step in range(5):
            y = bottom - plot_h * step / 4
            canvas.create_line(left, y, right, y, fill=self.theme.grid, width=1)
            label_value = max_value * step / 4
            label_text = f"{label_value:.0%}" if percent else f"{label_value:.0f}"
            canvas.create_text(left - 8, y, text=label_text, anchor="e", fill=self.theme.muted, font=("Malgun Gothic", 8))

        count = len(labels)
        bar_width = plot_w / max(count * 1.4, 1)
        gap = bar_width * 0.4
        start_x = left + (plot_w - (count * bar_width + (count - 1) * gap)) / 2

        for idx, (label, value, color) in enumerate(zip(labels, values, colors)):
            x1 = start_x + idx * (bar_width + gap)
            x2 = x1 + bar_width
            y1 = bottom - plot_h * value / max_value
            canvas.create_rectangle(x1, y1, x2, bottom, fill=color, outline="")
            canvas.create_text((x1 + x2) / 2, y1 - 10, text=f"{value:.0%}" if percent else f"{value:.0f}", fill=self.theme.text, font=("Malgun Gothic", 8))
            canvas.create_text((x1 + x2) / 2, bottom + 16, text=label, fill=self.theme.muted, font=("Malgun Gothic", 8))

    def _draw_heatmap(
        self,
        canvas: tk.Canvas,
        width: int,
        height: int,
        data: np.ndarray,
        row_labels: list[str],
        col_labels: list[str],
        value_format: str = ".2f",
    ) -> None:
        if data.size == 0:
            self._draw_empty(canvas, width, height, "Heatmap 데이터가 없습니다.")
            return

        left = 58
        top = 40
        right = width - 16
        bottom = height - 34
        rows, cols = data.shape
        cell_w = (right - left) / max(cols, 1)
        cell_h = (bottom - top) / max(rows, 1)
        finite = data[np.isfinite(data)]
        if finite.size == 0:
            self._draw_empty(canvas, width, height, "Heatmap 데이터가 없습니다.")
            return
        min_value = float(np.min(finite))
        max_value = float(np.max(finite))
        span = max(max_value - min_value, 1e-6)

        for r in range(rows):
            for c in range(cols):
                value = float(data[r, c])
                ratio = (value - min_value) / span
                color = self._interpolate_color("#dbeafe", "#1d4ed8", ratio)
                x1 = left + c * cell_w
                y1 = top + r * cell_h
                x2 = x1 + cell_w
                y2 = y1 + cell_h
                canvas.create_rectangle(x1, y1, x2, y2, fill=color, outline="#e2e8f0")
                if cell_w >= 28 and cell_h >= 18:
                    canvas.create_text(
                        (x1 + x2) / 2,
                        (y1 + y2) / 2,
                        text=format(value, value_format),
                        fill="#0f172a" if ratio < 0.6 else "#eff6ff",
                        font=("Malgun Gothic", 7),
                    )

        for idx, label in enumerate(col_labels):
            x = left + (idx + 0.5) * cell_w
            canvas.create_text(x, bottom + 10, text=label, fill=self.theme.muted, font=("Malgun Gothic", 7))
        for idx, label in enumerate(row_labels):
            y = top + (idx + 0.5) * cell_h
            canvas.create_text(left - 8, y, text=label, anchor="e", fill=self.theme.muted, font=("Malgun Gothic", 7))

        legend_x1 = right - 110
        legend_x2 = right - 10
        legend_y1 = 14
        legend_y2 = 26
        for step in range(100):
            ratio = step / 99
            color = self._interpolate_color("#dbeafe", "#1d4ed8", ratio)
            x1 = legend_x1 + (legend_x2 - legend_x1) * step / 100
            x2 = legend_x1 + (legend_x2 - legend_x1) * (step + 1) / 100
            canvas.create_rectangle(x1, legend_y1, x2, legend_y2, fill=color, outline=color)
        canvas.create_text(legend_x1, legend_y2 + 10, text=f"{min_value:.2f}", anchor="w", fill=self.theme.muted, font=("Malgun Gothic", 7))
        canvas.create_text(legend_x2, legend_y2 + 10, text=f"{max_value:.2f}", anchor="e", fill=self.theme.muted, font=("Malgun Gothic", 7))

    def _draw_scatter(
        self,
        canvas: tk.Canvas,
        width: int,
        height: int,
        x_values: np.ndarray,
        y_values: np.ndarray,
        colors: np.ndarray,
        x_label: str,
        y_label: str,
    ) -> None:
        if x_values.size == 0 or y_values.size == 0:
            self._draw_empty(canvas, width, height, "산점도 데이터가 없습니다.")
            return

        left, top, right, bottom = self._draw_axes(canvas, width, height)
        plot_w = right - left
        plot_h = bottom - top

        x_min = float(np.min(x_values))
        x_max = float(np.max(x_values))
        y_min = float(np.min(y_values))
        y_max = float(np.max(y_values))
        x_span = max(x_max - x_min, 1e-6)
        y_span = max(y_max - y_min, 1e-6)

        for step in range(5):
            x = left + plot_w * step / 4
            y = bottom - plot_h * step / 4
            canvas.create_line(x, top, x, bottom, fill=self.theme.grid, width=1)
            canvas.create_line(left, y, right, y, fill=self.theme.grid, width=1)
            canvas.create_text(x, bottom + 16, text=f"{x_min + x_span * step / 4:.1f}", fill=self.theme.muted, font=("Malgun Gothic", 8))
            canvas.create_text(left - 8, y, text=f"{y_min + y_span * step / 4:.2f}", anchor="e", fill=self.theme.muted, font=("Malgun Gothic", 8))

        for x_value, y_value, color_value in zip(x_values, y_values, colors):
            x = left + plot_w * (float(x_value) - x_min) / x_span
            y = bottom - plot_h * (float(y_value) - y_min) / y_span
            fill = self._interpolate_color("#16a34a", "#dc2626", float(color_value))
            canvas.create_oval(x - 2, y - 2, x + 2, y + 2, fill=fill, outline="")

        canvas.create_text((left + right) / 2, height - 10, text=x_label, fill=self.theme.muted, font=("Malgun Gothic", 8))
        canvas.create_text(16, (top + bottom) / 2, text=y_label, angle=90, fill=self.theme.muted, font=("Malgun Gothic", 8))
        canvas.create_text(right - 72, top + 10, text="low", fill=self.theme.green, font=("Malgun Gothic", 8))
        canvas.create_text(right - 16, top + 10, text="high", fill=self.theme.red, font=("Malgun Gothic", 8))

    def _interpolate_color(self, start_hex: str, end_hex: str, ratio: float) -> str:
        ratio = min(max(ratio, 0.0), 1.0)
        start = tuple(int(start_hex[i : i + 2], 16) for i in (1, 3, 5))
        end = tuple(int(end_hex[i : i + 2], 16) for i in (1, 3, 5))
        rgb = tuple(int(round(s + (e - s) * ratio)) for s, e in zip(start, end))
        return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"

    def _draw_grade_distribution(self, canvas: tk.Canvas, width: int, height: int) -> None:
        if self.chip_df.empty or "pred_grade" not in self.chip_df:
            self._draw_empty(canvas, width, height, "등급 데이터가 없습니다.")
            return
        counts = self.chip_df["pred_grade"].value_counts()
        labels = ["A", "B", "C"]
        values = [float(counts.get(label, 0)) for label in labels]
        colors = [self.theme.green, self.theme.amber, self.theme.red]
        self._draw_bar_chart(canvas, width, height, labels, values, colors)

    def _draw_reinspection_distribution(self, canvas: tk.Canvas, width: int, height: int) -> None:
        if self.chip_df.empty or "reinspect_selected" not in self.chip_df:
            self._draw_empty(canvas, width, height, "재검사 분포 데이터가 없습니다.")
            return
        selected_count = int((self.chip_df["reinspect_selected"] == 1).sum())
        pass_count = int((self.chip_df["reinspect_selected"] != 1).sum())
        self._draw_bar_chart(
            canvas,
            width,
            height,
            ["재검사", "통과"],
            [float(selected_count), float(pass_count)],
            [self.theme.blue, self.theme.slate],
        )

    def _draw_ball_probability_histogram(self, canvas: tk.Canvas, width: int, height: int) -> None:
        if self.ball_df.empty or "defect_prob" not in self.ball_df:
            self._draw_empty(canvas, width, height, "Ball 확률 데이터가 없습니다.")
            return
        warning = self.config.ball_judgment.defect_prob_warning_threshold if self.config else 0.2
        defect = self.config.ball_judgment.defect_prob_defect_threshold if self.config else 0.5
        self._draw_histogram(
            canvas,
            width,
            height,
            self.ball_df["defect_prob"].to_numpy(dtype=float),
            bins=20,
            color=self.theme.blue,
            threshold_lines=[(warning, "warn", self.theme.amber), (defect, "defect", self.theme.red)],
        )

    def _draw_chip_risk_histogram(self, canvas: tk.Canvas, width: int, height: int) -> None:
        if self.chip_df.empty or "risk_score" not in self.chip_df:
            self._draw_empty(canvas, width, height, "Chip 위험도 데이터가 없습니다.")
            return
        t1 = float(self.diagnostics.get("t1", self.chip_df["T1"].iloc[0] if "T1" in self.chip_df else 0.0))
        t2 = float(self.diagnostics.get("t2", self.chip_df["T2"].iloc[0] if "T2" in self.chip_df else 0.0))
        max_risk = float(self.chip_df["risk_score"].max())
        x_max = max(1.0, math.ceil(max_risk * 10) / 10)
        self._draw_histogram(
            canvas,
            width,
            height,
            self.chip_df["risk_score"].to_numpy(dtype=float),
            bins=16,
            color=self.theme.slate,
            x_min=0.0,
            x_max=x_max,
            threshold_lines=[(t1, "T1", self.theme.green), (t2, "T2", self.theme.red)],
        )

    def _draw_ball_risk_band_distribution(self, canvas: tk.Canvas, width: int, height: int) -> None:
        if self.ball_df.empty or "defect_prob" not in self.ball_df:
            self._draw_empty(canvas, width, height, "Ball 구간 데이터가 없습니다.")
            return
        warning = self.config.ball_judgment.defect_prob_warning_threshold if self.config else 0.2
        defect = self.config.ball_judgment.defect_prob_defect_threshold if self.config else 0.5
        values = self.ball_df["defect_prob"].to_numpy(dtype=float)
        total = max(len(values), 1)
        normal = float(np.sum(values < warning)) / total
        warn = float(np.sum((values >= warning) & (values < defect))) / total
        high = float(np.sum(values >= defect)) / total
        self._draw_bar_chart(
            canvas,
            width,
            height,
            ["정상", "주의", "고위험"],
            [normal, warn, high],
            [self.theme.green, self.theme.amber, self.theme.red],
            percent=True,
        )

    def _draw_defect_item_distribution(self, canvas: tk.Canvas, width: int, height: int) -> None:
        if self.ball_df.empty or "defect_prob" not in self.ball_df:
            self._draw_empty(canvas, width, height, "불량 Ball 항목 데이터가 없습니다.")
            return
        if self.config is None:
            self._draw_empty(canvas, width, height, "판정 기준 정보가 없습니다.")
            return

        threshold = self.config.high_risk_threshold
        defect_balls = self.ball_df[self.ball_df["defect_prob"] >= threshold].copy()
        if defect_balls.empty:
            self._draw_empty(canvas, width, height, "고위험 Ball이 없어 항목별 비율을 계산할 수 없습니다.")
            return

        judgment = self.config.ball_judgment
        median_diameter = float(self.ball_df["diameter"].median()) if "diameter" in self.ball_df.columns else 0.0
        median_area = float(self.ball_df["area"].median()) if "area" in self.ball_df.columns else 0.0

        labels: list[str] = []
        values: list[float] = []
        colors: list[str] = []
        total = max(len(defect_balls), 1)

        if "defect_prob" in defect_balls.columns:
            labels.append("확률")
            values.append(float((defect_balls["defect_prob"] >= judgment.defect_prob_defect_threshold).sum()) / total)
            colors.append(self.theme.red)
        if "circularity" in defect_balls.columns:
            labels.append("원형도")
            values.append(float((defect_balls["circularity"] < judgment.circularity_defect_threshold).sum()) / total)
            colors.append(self.theme.amber)
        if "diameter" in defect_balls.columns and median_diameter > 0.0:
            diameter_threshold = max(
                judgment.diameter_deviation_min_abs,
                median_diameter * judgment.diameter_deviation_ratio,
            )
            labels.append("직경")
            values.append(
                float((defect_balls["diameter"].sub(median_diameter).abs() > diameter_threshold).sum()) / total
            )
            colors.append(self.theme.blue)
        if "area" in defect_balls.columns and median_area > 0.0:
            area_threshold = max(
                judgment.area_deviation_min_abs,
                median_area * judgment.area_deviation_ratio,
            )
            labels.append("면적")
            values.append(float((defect_balls["area"].sub(median_area).abs() > area_threshold).sum()) / total)
            colors.append(self.theme.green)
        if "solidity" in defect_balls.columns:
            labels.append("Solidity")
            values.append(float((defect_balls["solidity"] < judgment.solidity_defect_threshold).sum()) / total)
            colors.append(self.theme.slate)
        if "fill_ratio" in defect_balls.columns:
            labels.append("Fill\nRatio")
            values.append(float((defect_balls["fill_ratio"] < judgment.fill_ratio_defect_threshold).sum()) / total)
            colors.append(self.theme.blue_soft)

        if not labels:
            self._draw_empty(canvas, width, height, "표시할 불량 항목 데이터가 없습니다.")
            return

        self._draw_bar_chart(canvas, width, height, labels, values, colors, percent=True)

    def _draw_chip_heatmap(self, canvas: tk.Canvas, width: int, height: int) -> None:
        if self.chip_df.empty:
            self._draw_empty(canvas, width, height, "Chip heatmap 데이터가 없습니다.")
            return
        if "chip_row" not in self.chip_df or "chip_col" not in self.chip_df or "risk_score" not in self.chip_df:
            self._draw_empty(canvas, width, height, "Chip heatmap 데이터가 없습니다.")
            return

        row_count = int(self.chip_df["chip_row"].max()) + 1
        col_count = int(self.chip_df["chip_col"].max()) + 1
        grid = np.full((row_count, col_count), np.nan, dtype=float)
        for _, row in self.chip_df.iterrows():
            grid[int(row["chip_row"]), int(row["chip_col"])] = float(row["risk_score"])
        self._draw_heatmap(
            canvas,
            width,
            height,
            grid,
            [str(index + 1) for index in range(row_count)],
            [str(index + 1) for index in range(col_count)],
            value_format=".2f",
        )

    def _draw_ball_grid_heatmap(self, canvas: tk.Canvas, width: int, height: int) -> None:
        if self.ball_df.empty:
            self._draw_empty(canvas, width, height, "Ball grid heatmap 데이터가 없습니다.")
            return
        needed = {"ball_row", "ball_col", "defect_prob"}
        if not needed.issubset(self.ball_df.columns):
            self._draw_empty(canvas, width, height, "Ball 위치 데이터가 없습니다.")
            return

        grouped = self.ball_df.groupby(["ball_row", "ball_col"], dropna=False)["defect_prob"].mean().reset_index()
        row_count = int(grouped["ball_row"].max()) + 1
        col_count = int(grouped["ball_col"].max()) + 1
        grid = np.zeros((row_count, col_count), dtype=float)
        for _, row in grouped.iterrows():
            grid[int(row["ball_row"]), int(row["ball_col"])] = float(row["defect_prob"])
        self._draw_heatmap(
            canvas,
            width,
            height,
            grid,
            [str(index + 1) for index in range(row_count)],
            [str(index + 1) for index in range(col_count)],
            value_format=".2f",
        )

    def _draw_feature_scatter(self, canvas: tk.Canvas, width: int, height: int) -> None:
        if self.ball_df.empty:
            self._draw_empty(canvas, width, height, "특징 산점도 데이터가 없습니다.")
            return
        needed = {"diameter", "circularity", "defect_prob"}
        if not needed.issubset(self.ball_df.columns):
            self._draw_empty(canvas, width, height, "특징 산점도 데이터가 없습니다.")
            return

        sample = self.ball_df[["diameter", "circularity", "defect_prob"]].dropna()
        if len(sample) > 4000:
            sample = sample.sample(4000, random_state=42)
        self._draw_scatter(
            canvas,
            width,
            height,
            sample["diameter"].to_numpy(dtype=float),
            sample["circularity"].to_numpy(dtype=float),
            sample["defect_prob"].clip(0.0, 1.0).to_numpy(dtype=float),
            x_label="Diameter",
            y_label="Circularity",
        )

    def _draw_feature_comparison(self, canvas: tk.Canvas, width: int, height: int) -> None:
        if self.ball_df.empty or "defect_prob" not in self.ball_df:
            self._draw_empty(canvas, width, height, "특징 비교 데이터가 없습니다.")
            return

        feature_columns = [
            "area",
            "diameter",
            "circularity",
            "fill_ratio",
            "solidity",
            "diameter_deviation",
        ]
        available = [column for column in feature_columns if column in self.ball_df.columns]
        if not available:
            self._draw_empty(canvas, width, height, "비교 가능한 특징이 없습니다.")
            return

        threshold = self.config.high_risk_threshold if self.config else 0.7
        high = self.ball_df[self.ball_df["defect_prob"] >= threshold]
        low = self.ball_df[self.ball_df["defect_prob"] < threshold]
        if high.empty or low.empty:
            self._draw_empty(canvas, width, height, "고위험/정상 비교 데이터가 부족합니다.")
            return

        diffs = []
        labels = []
        for column in available:
            high_mean = float(high[column].mean())
            low_mean = float(low[column].mean())
            base = max(abs(low_mean), 1e-6)
            diffs.append(abs(high_mean - low_mean) / base)
            labels.append(column.replace("_", "\n"))

        color_cycle = [self.theme.red, self.theme.amber, self.theme.blue, self.theme.green, self.theme.slate, self.theme.blue_soft]
        colors = [color_cycle[idx % len(color_cycle)] for idx in range(len(labels))]
        self._draw_bar_chart(canvas, width, height, labels, diffs, colors)
