from __future__ import annotations

import re
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Callable

import cv2
import numpy as np
import pandas as pd

from chip_splitter import SplitChipView
from gui_utils import bgr_to_photo, fit_image
from ball_analysis import PseudoScoreConfig
from tray_ball_analysis_pipeline import BallJudgmentConfig


class ToolTip:
    def __init__(self, widget: tk.Widget, text: str) -> None:
        self.widget = widget
        self.text = text
        self.tipwindow: tk.Toplevel | None = None
        self.widget.bind("<Enter>", self.show)
        self.widget.bind("<Leave>", self.hide)

    def show(self, _event: tk.Event | None = None) -> None:
        if self.tipwindow is not None or not self.text:
            return
        x = self.widget.winfo_rootx() + 18
        tip = tk.Toplevel(self.widget)
        tip.wm_overrideredirect(True)
        label = tk.Label(
            tip,
            text=self.text,
            justify=tk.LEFT,
            background="#111827",
            foreground="#f9fafb",
            relief=tk.SOLID,
            borderwidth=1,
            padx=8,
            pady=6,
            font=("Malgun Gothic", 9),
            wraplength=280,
        )
        label.pack()
        tip.update_idletasks()
        y = self.widget.winfo_rooty() - tip.winfo_height() - 6
        tip.wm_geometry(f"+{x}+{max(0, y)}")
        self.tipwindow = tip

    def hide(self, _event: tk.Event | None = None) -> None:
        if self.tipwindow is not None:
            self.tipwindow.destroy()
            self.tipwindow = None


class SplitChipTab(ttk.Frame):
    BALL_COORD_PATTERN = re.compile(r"@ \((\d+), (\d+)\)")
    DEFAULT_BALL_DETAIL = "Ball을 선택하면 하단에 상세 정보와 미리보기를 표시합니다."
    JUDGMENT_TOOLTIPS = {
        "확률 주의": "defect_prob가 이 값 이상이면 주의로 표시합니다. 확률 불량 기준보다 낮을 때만 적용됩니다.",
        "확률 불량": "defect_prob가 이 값 이상이면 불량으로 표시합니다.",
        "원형도": "원형도 = 4*pi*area / perimeter^2. 이 값보다 작으면 불량으로 표시합니다.",
        "직경 편차 절대값": "현재 Ball 직경과 칩 내 중앙값 직경의 차이를 절대값으로 비교할 때 사용하는 최소 허용값입니다.",
        "직경 편차 비율": "직경 중앙값에 대한 상대 허용 비율입니다. 실제 기준은 max(절대값, 중앙값*비율)입니다.",
        "면적 편차 절대값": "현재 Ball 면적과 칩 내 중앙값 면적의 차이를 절대값으로 비교할 때 사용하는 최소 허용값입니다.",
        "면적 편차 비율": "면적 중앙값에 대한 상대 허용 비율입니다. 실제 기준은 max(절대값, 중앙값*비율)입니다.",
        "Solidity": "Solidity = area / convex_hull_area. 이 값보다 작으면 외곽이 찌그러진 것으로 보고 불량으로 표시합니다.",
        "Fill Ratio": "Fill Ratio = area / bounding_box_area. 이 값보다 작으면 bounding box를 충분히 채우지 못한 것으로 보고 불량으로 표시합니다.",
    }

    def _configure_vertical_tab_style(self) -> None:
        style = ttk.Style(self)
        try:
            style.configure("LeftTabs.TNotebook", tabposition="wn")
        except tk.TclError:
            pass

    def __init__(
        self,
        parent: tk.Widget,
        on_apply_judgment_config: Callable[[BallJudgmentConfig], None] | None = None,
        on_apply_pseudo_score_config: Callable[[PseudoScoreConfig], None] | None = None,
    ) -> None:
        super().__init__(parent)
        self.chips: list[SplitChipView] = []
        self.ball_df = pd.DataFrame()
        self.photo_refs: list[tk.PhotoImage] = []
        self.ball_items: list[tuple[str, str]] = []
        self.ball_preview_photo: tk.PhotoImage | None = None
        self.ball_contour_photo: tk.PhotoImage | None = None
        self.preview_render_sizes: list[tuple[int, int] | None] = []
        self.preview_source_sizes: list[tuple[int, int] | None] = []
        self.on_apply_judgment_config = on_apply_judgment_config
        self.on_apply_pseudo_score_config = on_apply_pseudo_score_config
        self.show_ball_guide_var = tk.BooleanVar(value=True)

        self.prob_warning_var = tk.DoubleVar(value=0.2)
        self.prob_defect_var = tk.DoubleVar(value=0.5)
        self.circularity_var = tk.DoubleVar(value=0.85)
        self.diameter_min_abs_var = tk.DoubleVar(value=1.5)
        self.diameter_ratio_var = tk.DoubleVar(value=0.08)
        self.area_min_abs_var = tk.DoubleVar(value=10.0)
        self.area_ratio_var = tk.DoubleVar(value=0.12)
        self.solidity_var = tk.DoubleVar(value=0.95)
        self.fill_ratio_var = tk.DoubleVar(value=0.60)
        self.pseudo_area_weight_var = tk.DoubleVar(value=0.24)
        self.pseudo_diameter_weight_var = tk.DoubleVar(value=0.22)
        self.pseudo_circularity_weight_var = tk.DoubleVar(value=0.20)
        self.pseudo_aspect_weight_var = tk.DoubleVar(value=0.14)
        self.pseudo_fill_weight_var = tk.DoubleVar(value=0.10)
        self.pseudo_solidity_weight_var = tk.DoubleVar(value=0.10)
        self.pseudo_score_formula_var = tk.StringVar()
        self._configure_vertical_tab_style()
        self.reference_vars: dict[str, tk.StringVar] = {
            "확률 주의": tk.StringVar(value="-"),
            "확률 불량": tk.StringVar(value="-"),
            "원형도": tk.StringVar(value="-"),
            "직경 편차 절대값": tk.StringVar(value="-"),
            "직경 편차 비율": tk.StringVar(value="-"),
            "면적 편차 절대값": tk.StringVar(value="-"),
            "면적 편차 비율": tk.StringVar(value="-"),
            "Solidity": tk.StringVar(value="-"),
            "Fill Ratio": tk.StringVar(value="-"),
        }

        main_layout = ttk.Frame(self, style="Panel.TFrame")
        main_layout.pack(fill=tk.BOTH, expand=True)

        vertical_split = ttk.PanedWindow(main_layout, orient=tk.VERTICAL)
        vertical_split.pack(fill=tk.BOTH, expand=True)

        top_area = ttk.Frame(vertical_split, style="Panel.TFrame")

        split = ttk.PanedWindow(top_area, orient=tk.HORIZONTAL)
        split.pack(fill=tk.BOTH, expand=True)

        left = ttk.Frame(split, style="Panel.TFrame", width=280)
        right = ttk.Frame(split, style="Panel.TFrame")
        split.add(left, weight=1)
        split.add(right, weight=4)

        ttk.Label(left, text="분리된 칩", style="Header.TLabel").pack(anchor=tk.W, padx=8, pady=(8, 4))
        list_frame = ttk.Frame(left, style="Panel.TFrame")
        list_frame.pack(fill=tk.BOTH, expand=True, padx=8, pady=(0, 8))
        self.listbox = tk.Listbox(
            list_frame,
            font=("Malgun Gothic", 10),
            activestyle="dotbox",
            height=10,
            exportselection=False,
        )
        ybar = ttk.Scrollbar(list_frame, orient=tk.VERTICAL, command=self.listbox.yview)
        self.listbox.configure(yscrollcommand=ybar.set)
        self.listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        ybar.pack(side=tk.RIGHT, fill=tk.Y)
        self.listbox.bind("<<ListboxSelect>>", self.on_select)

        self.summary_var = tk.StringVar(value="칩을 선택하면 분석 결과를 표시합니다.")
        ttk.Label(left, textvariable=self.summary_var, justify=tk.LEFT, wraplength=250).pack(
            anchor=tk.W,
            padx=8,
            pady=(0, 8),
        )

        ttk.Label(left, text="Ball 목록", style="Header.TLabel").pack(anchor=tk.W, padx=8, pady=(4, 4))
        ball_frame = ttk.Frame(left, style="Panel.TFrame")
        ball_frame.pack(fill=tk.BOTH, expand=True, padx=8, pady=(0, 8))
        self.ball_listbox = tk.Listbox(
            ball_frame,
            font=("Malgun Gothic", 9),
            activestyle="dotbox",
            height=12,
            exportselection=False,
        )
        ball_ybar = ttk.Scrollbar(ball_frame, orient=tk.VERTICAL, command=self.ball_listbox.yview)
        self.ball_listbox.configure(yscrollcommand=ball_ybar.set)
        self.ball_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        ball_ybar.pack(side=tk.RIGHT, fill=tk.Y)
        self.ball_listbox.bind("<<ListboxSelect>>", self.on_ball_select)

        self.preview_frame = ttk.Frame(right, style="Panel.TFrame")
        self.preview_frame.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)
        self.preview_frame.bind("<Configure>", lambda _event: self.render_selected())

        self.bottom_frame = ttk.Frame(vertical_split, style="Panel.TFrame", height=230)
        self.bottom_frame.pack_propagate(False)
        vertical_split.add(top_area, weight=3)
        vertical_split.add(self.bottom_frame, weight=2)

        self.ball_detail_var = tk.StringVar(value=self.DEFAULT_BALL_DETAIL)
        bottom_tabs = ttk.Notebook(self.bottom_frame, style="LeftTabs.TNotebook")
        bottom_tabs.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        detail_panel = ttk.Frame(bottom_tabs, style="Panel.TFrame")
        controls_panel = ttk.Frame(bottom_tabs, style="Panel.TFrame")
        pseudo_score_panel = ttk.Frame(bottom_tabs, style="Panel.TFrame")
        bottom_tabs.add(detail_panel, text="Ball 상세 정보")
        bottom_tabs.add(controls_panel, text="Ball 판정 설정")
        bottom_tabs.add(pseudo_score_panel, text="Pseudo Score")

        detail_container = ttk.Frame(detail_panel, style="Panel.TFrame")
        detail_container.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)
        detail_body = ttk.Frame(detail_container, style="Panel.TFrame")
        detail_body.pack(fill=tk.BOTH, expand=True)

        preview_stack = ttk.Frame(detail_body, style="Panel.TFrame")
        preview_stack.pack(side=tk.LEFT, fill=tk.Y)

        preview_row = ttk.Frame(preview_stack, style="Panel.TFrame")
        preview_row.pack(fill=tk.X)

        preview_card = ttk.Frame(preview_row, style="Panel.TFrame", width=170, height=170)
        preview_card.pack(side=tk.LEFT)
        preview_card.pack_propagate(False)
        preview_header = ttk.Frame(preview_card, style="Panel.TFrame")
        preview_header.pack(fill=tk.X, padx=8, pady=(8, 4))
        ttk.Label(preview_header, text="Ball View").pack(side=tk.LEFT)
        ttk.Checkbutton(
            preview_header,
            text="가이드 표시",
            variable=self.show_ball_guide_var,
            command=self.refresh_ball_preview,
        ).pack(side=tk.RIGHT)
        self.ball_preview_label = ttk.Label(preview_card, anchor=tk.CENTER)
        self.ball_preview_label.pack(fill=tk.BOTH, expand=True, padx=8, pady=(0, 8))

        contour_card = ttk.Frame(preview_row, style="Panel.TFrame", width=170, height=170)
        contour_card.pack(side=tk.LEFT, padx=(8, 0))
        contour_card.pack_propagate(False)
        ttk.Label(contour_card, text="Contour View").pack(anchor=tk.W, padx=8, pady=(8, 4))
        self.ball_contour_label = ttk.Label(contour_card, anchor=tk.CENTER)
        self.ball_contour_label.pack(fill=tk.BOTH, expand=True, padx=8, pady=(0, 8))

        detail_text_frame = ttk.Frame(detail_body, style="Panel.TFrame")
        detail_text_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(12, 0))
        ttk.Label(detail_text_frame, text="Ball 정보", style="Header.TLabel").pack(anchor=tk.W)
        ttk.Label(
            detail_text_frame,
            textvariable=self.ball_detail_var,
            justify=tk.LEFT,
            wraplength=400,
        ).pack(anchor=tk.NW, fill=tk.BOTH, expand=True, pady=(6, 0))

        controls_panel.pack_propagate(False)
        controls_container = ttk.Frame(controls_panel, style="Panel.TFrame")
        controls_container.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        controls_header = ttk.Frame(controls_container, style="Panel.TFrame")
        controls_header.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(controls_header, text="Ball 판정 기준 (Threshold)", style="Header.TLabel").pack(side=tk.LEFT)
        ttk.Button(controls_header, text="기준 적용", command=self.apply_judgment_config).pack(side=tk.RIGHT)
        controls_grid = ttk.Frame(controls_container, style="Panel.TFrame")
        controls_grid.pack(fill=tk.BOTH, expand=True)

        pseudo_score_panel.pack_propagate(False)
        pseudo_container = ttk.Frame(pseudo_score_panel, style="Panel.TFrame")
        pseudo_container.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)
        pseudo_header = ttk.Frame(pseudo_container, style="Panel.TFrame")
        pseudo_header.pack(fill=tk.X, pady=(0, 6))
        ttk.Button(pseudo_header, text="Pseudo Score 적용", command=self.apply_pseudo_score_config).pack(side=tk.RIGHT)

        pseudo_split = ttk.PanedWindow(pseudo_container, orient=tk.HORIZONTAL)
        pseudo_split.pack(fill=tk.BOTH, expand=True)
        pseudo_settings_frame = ttk.Frame(pseudo_split, style="Panel.TFrame")
        pseudo_formula_frame = ttk.Frame(pseudo_split, style="Panel.TFrame")
        pseudo_split.add(pseudo_settings_frame, weight=2)
        pseudo_split.add(pseudo_formula_frame, weight=3)

        ttk.Label(pseudo_settings_frame, text="Weight", style="Header.TLabel").pack(anchor=tk.W, pady=(0, 6))
        pseudo_grid = ttk.Frame(pseudo_settings_frame, style="Panel.TFrame")
        pseudo_grid.pack(anchor=tk.NW, fill=tk.X)
        pseudo_rows = [
            ("area_z", self.pseudo_area_weight_var),
            ("diameter_dev_z", self.pseudo_diameter_weight_var),
            ("circularity_bad", self.pseudo_circularity_weight_var),
            ("aspect_bad", self.pseudo_aspect_weight_var),
            ("fill_bad", self.pseudo_fill_weight_var),
            ("solidity_bad", self.pseudo_solidity_weight_var),
        ]
        for row_idx, (label_text, variable) in enumerate(pseudo_rows):
            ttk.Label(pseudo_grid, text=label_text).grid(row=row_idx, column=0, sticky="w", pady=2)
            ttk.Spinbox(
                pseudo_grid,
                from_=0.0,
                to=5.0,
                increment=0.01,
                textvariable=variable,
                width=8,
                format="%.2f",
            ).grid(row=row_idx, column=1, sticky="w", padx=(10, 0), pady=2)
            variable.trace_add("write", lambda *_args: self.update_pseudo_score_formula())

        ttk.Label(pseudo_formula_frame, text="현재 식", style="Header.TLabel").pack(anchor=tk.W, pady=(10, 4))
        ttk.Label(
            pseudo_formula_frame,
            textvariable=self.pseudo_score_formula_var,
            justify=tk.LEFT,
            font=("Malgun Gothic", 10),
        ).pack(anchor=tk.W)

        ttk.Label(
            pseudo_formula_frame,
            text=(
                "area_z: Ball 면적의 중앙값 대비 편차\n"
                "diameter_dev_z: Ball 직경 편차\n"
                "circularity_bad: 원형도 저하 정도\n"
                "aspect_bad: 종횡비 이상 정도\n"
                "fill_bad: Fill Ratio 이상 정도\n"
                "solidity_bad: Solidity 저하 정도"
            ),
            justify=tk.LEFT,
            wraplength=420,
        ).pack(anchor=tk.W, pady=(6, 10))

        self.update_pseudo_score_formula()

        control_rows = [
            ("확률 주의", self.prob_warning_var, 0.0, 1.0, 0.01, "%.2f"),
            ("확률 불량", self.prob_defect_var, 0.0, 1.0, 0.01, "%.2f"),
            ("원형도", self.circularity_var, 0.0, 1.0, 0.01, "%.2f"),
            ("직경 편차 절대값", self.diameter_min_abs_var, 0.0, 100.0, 0.1, "%.1f"),
            ("직경 편차 비율", self.diameter_ratio_var, 0.0, 1.0, 0.01, "%.2f"),
            ("면적 편차 절대값", self.area_min_abs_var, 0.0, 1000.0, 1.0, "%.1f"),
            ("면적 편차 비율", self.area_ratio_var, 0.0, 1.0, 0.01, "%.2f"),
            ("Solidity", self.solidity_var, 0.0, 1.0, 0.01, "%.2f"),
            ("Fill Ratio", self.fill_ratio_var, 0.0, 1.0, 0.01, "%.2f"),
        ]
        for row_idx, (label_text, variable, from_value, to_value, increment, number_format) in enumerate(control_rows):
            label_widget = ttk.Label(controls_grid, text=label_text)
            label_widget.grid(row=row_idx, column=0, sticky="w", pady=2)
            ToolTip(label_widget, self.JUDGMENT_TOOLTIPS.get(label_text, ""))
            ttk.Spinbox(
                controls_grid,
                from_=from_value,
                to=to_value,
                increment=increment,
                textvariable=variable,
                width=8,
                format=number_format,
            ).grid(row=row_idx, column=1, sticky="e", padx=(10, 0), pady=2)
            ttk.Label(
                controls_grid,
                textvariable=self.reference_vars[label_text],
                justify=tk.LEFT,
                width=26,
            ).grid(row=row_idx, column=2, sticky="w", padx=(10, 0), pady=2)
            variable.trace_add("write", lambda *_args: self.update_judgment_reference_labels())

        self.preview_labels: list[ttk.Label] = []
        preview_titles = [
            ("Tray Crop", 0, 0),
            ("Corner Detect", 0, 1),
            ("Final Chip", 0, 2),
            ("Ball Centers", 1, 0),
            ("Ball Segment", 1, 1),
            ("Defect Prob", 1, 2),
        ]
        for title, row, col in preview_titles:
            card = ttk.Frame(self.preview_frame, style="Panel.TFrame")
            card.grid(row=row, column=col, sticky="nsew", padx=6, pady=6)
            ttk.Label(card, text=title).pack(anchor=tk.W)
            label = ttk.Label(card, anchor=tk.CENTER)
            label.pack(fill=tk.BOTH, expand=True)
            self.preview_labels.append(label)
        if len(self.preview_labels) >= 6:
            self.preview_labels[5].bind("<Double-Button-1>", self.on_probability_double_click)
        for idx in range(3):
            self.preview_frame.columnconfigure(idx, weight=1)
        for idx in range(2):
            self.preview_frame.rowconfigure(idx, weight=1)

    def set_judgment_config(self, config: BallJudgmentConfig) -> None:
        self.prob_warning_var.set(config.defect_prob_warning_threshold)
        self.prob_defect_var.set(config.defect_prob_defect_threshold)
        self.circularity_var.set(config.circularity_defect_threshold)
        self.diameter_min_abs_var.set(config.diameter_deviation_min_abs)
        self.diameter_ratio_var.set(config.diameter_deviation_ratio)
        self.area_min_abs_var.set(config.area_deviation_min_abs)
        self.area_ratio_var.set(config.area_deviation_ratio)
        self.solidity_var.set(config.solidity_defect_threshold)
        self.fill_ratio_var.set(config.fill_ratio_defect_threshold)
        self.update_judgment_reference_labels()

    def set_pseudo_score_config(self, config: PseudoScoreConfig) -> None:
        self.pseudo_area_weight_var.set(config.area_weight)
        self.pseudo_diameter_weight_var.set(config.diameter_dev_weight)
        self.pseudo_circularity_weight_var.set(config.circularity_weight)
        self.pseudo_aspect_weight_var.set(config.aspect_weight)
        self.pseudo_fill_weight_var.set(config.fill_weight)
        self.pseudo_solidity_weight_var.set(config.solidity_weight)
        self.update_pseudo_score_formula()

    def set_ball_dataframe(self, ball_df: pd.DataFrame) -> None:
        self.ball_df = ball_df.copy()
        self.update_judgment_reference_labels()

    def get_judgment_config(self) -> BallJudgmentConfig:
        try:
            config = BallJudgmentConfig(
                defect_prob_warning_threshold=float(self.prob_warning_var.get()),
                defect_prob_defect_threshold=float(self.prob_defect_var.get()),
                circularity_defect_threshold=float(self.circularity_var.get()),
                diameter_deviation_min_abs=float(self.diameter_min_abs_var.get()),
                diameter_deviation_ratio=float(self.diameter_ratio_var.get()),
                area_deviation_min_abs=float(self.area_min_abs_var.get()),
                area_deviation_ratio=float(self.area_ratio_var.get()),
                solidity_defect_threshold=float(self.solidity_var.get()),
                fill_ratio_defect_threshold=float(self.fill_ratio_var.get()),
            )
        except (tk.TclError, ValueError) as exc:
            raise ValueError("Ball 불량 기준 값은 숫자여야 합니다.") from exc

        unit_values = [
            config.defect_prob_warning_threshold,
            config.defect_prob_defect_threshold,
            config.circularity_defect_threshold,
            config.diameter_deviation_ratio,
            config.area_deviation_ratio,
            config.solidity_defect_threshold,
            config.fill_ratio_defect_threshold,
        ]
        if any(value < 0.0 or value > 1.0 for value in unit_values):
            raise ValueError("확률/비율/원형도/Solidity/Fill Ratio 값은 0.00 ~ 1.00 사이여야 합니다.")
        if config.defect_prob_warning_threshold > config.defect_prob_defect_threshold:
            raise ValueError("확률 주의 값은 확률 불량 값보다 클 수 없습니다.")
        if config.diameter_deviation_min_abs < 0.0 or config.area_deviation_min_abs < 0.0:
            raise ValueError("직경/면적 편차 절대값은 0 이상이어야 합니다.")
        return config

    def apply_judgment_config(self) -> None:
        try:
            config = self.get_judgment_config()
        except ValueError as exc:
            messagebox.showerror("Ball 기준 오류", str(exc))
            return
        if self.on_apply_judgment_config is not None:
            self.on_apply_judgment_config(config)

    def get_pseudo_score_config(self) -> PseudoScoreConfig:
        try:
            config = PseudoScoreConfig(
                area_weight=float(self.pseudo_area_weight_var.get()),
                diameter_dev_weight=float(self.pseudo_diameter_weight_var.get()),
                circularity_weight=float(self.pseudo_circularity_weight_var.get()),
                aspect_weight=float(self.pseudo_aspect_weight_var.get()),
                fill_weight=float(self.pseudo_fill_weight_var.get()),
                solidity_weight=float(self.pseudo_solidity_weight_var.get()),
            )
        except (tk.TclError, ValueError) as exc:
            raise ValueError("Pseudo Score 가중치는 숫자여야 합니다.") from exc
        values = [
            config.area_weight,
            config.diameter_dev_weight,
            config.circularity_weight,
            config.aspect_weight,
            config.fill_weight,
            config.solidity_weight,
        ]
        if any(value < 0.0 for value in values):
            raise ValueError("Pseudo Score 가중치는 0 이상이어야 합니다.")
        return config

    def apply_pseudo_score_config(self) -> None:
        try:
            config = self.get_pseudo_score_config()
        except ValueError as exc:
            messagebox.showerror("Pseudo Score 오류", str(exc))
            return
        if self.on_apply_pseudo_score_config is not None:
            self.on_apply_pseudo_score_config(config)

    def update_pseudo_score_formula(self) -> None:
        self.pseudo_score_formula_var.set(
            "pseudo_score =\n"
            f"{float(self.pseudo_area_weight_var.get()):.2f}*area_z"
            f" + {float(self.pseudo_diameter_weight_var.get()):.2f}*diameter_dev_z"
            f" + {float(self.pseudo_circularity_weight_var.get()):.2f}*circularity_bad\n"
            f"+ {float(self.pseudo_aspect_weight_var.get()):.2f}*aspect_bad"
            f" + {float(self.pseudo_fill_weight_var.get()):.2f}*fill_bad"
            f" + {float(self.pseudo_solidity_weight_var.get()):.2f}*solidity_bad"
        )

    def set_chips(self, chips: list[SplitChipView]) -> None:
        self.chips = chips
        current_selection = self.listbox.curselection()
        selected_index = current_selection[0] if current_selection else 0
        self.listbox.delete(0, tk.END)
        for chip in chips:
            self.listbox.insert(tk.END, chip.title)
        if chips:
            selected_index = min(selected_index, len(chips) - 1)
            self.listbox.selection_clear(0, tk.END)
            self.listbox.selection_set(selected_index)
            self.listbox.activate(selected_index)
            self.render_selected()
        else:
            self.clear_previews()
            self.summary_var.set("칩을 선택하면 분석 결과를 표시합니다.")
            self.clear_ball_items()
            self.update_judgment_reference_labels()

    def select_chip_by_position(self, row: int, col: int) -> None:
        for index, chip in enumerate(self.chips):
            if chip.row == row and chip.col == col:
                self.listbox.selection_clear(0, tk.END)
                self.listbox.selection_set(index)
                self.listbox.activate(index)
                self.listbox.see(index)
                self.render_selected()
                return

    def on_select(self, _event: tk.Event) -> None:
        self.render_selected()

    def on_ball_select(self, _event: tk.Event) -> None:
        selected = self.ball_listbox.curselection()
        if not selected or selected[0] >= len(self.ball_items):
            self.ball_detail_var.set(self.DEFAULT_BALL_DETAIL)
            self.ball_preview_photo = None
            self.ball_preview_label.configure(image="")
            self.ball_contour_photo = None
            self.ball_contour_label.configure(image="")
            return
        label_text, detail = self.ball_items[selected[0]]
        self.ball_detail_var.set(detail)
        self.render_ball_preview(label_text)

    def refresh_ball_preview(self) -> None:
        selected = self.ball_listbox.curselection()
        if not selected or selected[0] >= len(self.ball_items):
            self.ball_preview_photo = None
            self.ball_preview_label.configure(image="")
            self.ball_contour_photo = None
            self.ball_contour_label.configure(image="")
            return
        self.render_ball_preview(self.ball_items[selected[0]][0])

    def clear_previews(self) -> None:
        self.photo_refs.clear()
        self.preview_render_sizes = [None] * len(self.preview_labels)
        self.preview_source_sizes = [None] * len(self.preview_labels)
        for label in self.preview_labels:
            label.configure(image="")

    def clear_ball_items(self) -> None:
        self.ball_items = []
        self.ball_listbox.delete(0, tk.END)
        self.ball_detail_var.set(self.DEFAULT_BALL_DETAIL)
        self.ball_preview_photo = None
        self.ball_preview_label.configure(image="")
        self.ball_contour_photo = None
        self.ball_contour_label.configure(image="")

    def render_selected(self) -> None:
        selected = self.listbox.curselection()
        if not selected or selected[0] >= len(self.chips):
            self.clear_previews()
            self.summary_var.set("칩을 선택하면 분석 결과를 표시합니다.")
            self.clear_ball_items()
            self.update_judgment_reference_labels()
            return

        self.update_idletasks()
        sample_label = self.preview_labels[0]
        card = sample_label.master
        if card is None:
            return
        available_width = max(1, card.winfo_width() - 12)
        available_height = max(1, card.winfo_height() - 36)
        if available_width <= 1 or available_height <= 1:
            return

        chip = self.chips[selected[0]]
        self.summary_var.set(chip.analysis_summary or "분석 결과 없음")
        self.ball_items = chip.ball_items or []
        self.ball_listbox.delete(0, tk.END)
        for label, _detail in self.ball_items:
            self.ball_listbox.insert(tk.END, label)
        if self.ball_items:
            self.ball_listbox.selection_clear(0, tk.END)
            self.ball_listbox.selection_set(0)
            self.ball_listbox.activate(0)
            self.ball_detail_var.set(self.ball_items[0][1])
            self.render_ball_preview(self.ball_items[0][0])
        else:
            self.ball_detail_var.set(self.DEFAULT_BALL_DETAIL)
            self.ball_preview_photo = None
            self.ball_preview_label.configure(image="")
            self.ball_contour_photo = None
            self.ball_contour_label.configure(image="")
        self.update_judgment_reference_labels()

        images = [
            chip.tray_crop,
            chip.corner_overlay,
            chip.final_chip,
            chip.ball_centers_overlay,
            chip.ball_segmentation_overlay,
            chip.ball_probability_overlay,
        ]
        self.photo_refs.clear()
        self.preview_render_sizes = [None] * len(self.preview_labels)
        self.preview_source_sizes = [None] * len(self.preview_labels)
        for idx, label in enumerate(self.preview_labels):
            if idx < len(images) and images[idx] is not None:
                thumb = fit_image(
                    image_bgr=images[idx],
                    max_width=available_width,
                    max_height=available_height,
                    allow_upscale=True,
                )
                photo = bgr_to_photo(thumb)
                self.photo_refs.append(photo)
                label.configure(image=photo)
                self.preview_render_sizes[idx] = (thumb.shape[1], thumb.shape[0])
                self.preview_source_sizes[idx] = (images[idx].shape[1], images[idx].shape[0])
            else:
                label.configure(image="")

    def render_ball_preview(self, ball_label: str) -> None:
        selected = self.listbox.curselection()
        if not selected or selected[0] >= len(self.chips):
            self.ball_preview_photo = None
            self.ball_preview_label.configure(image="")
            self.ball_contour_photo = None
            self.ball_contour_label.configure(image="")
            return
        raw_preview, guided_preview = self.build_ball_preview_pair(self.chips[selected[0]], ball_label)
        if raw_preview is None or guided_preview is None:
            self.ball_preview_photo = None
            self.ball_preview_label.configure(image="")
            self.ball_contour_photo = None
            self.ball_contour_label.configure(image="")
            return
        thumb = fit_image(guided_preview, max_width=150, max_height=110, allow_upscale=True)
        self.ball_preview_photo = bgr_to_photo(thumb)
        self.ball_preview_label.configure(image=self.ball_preview_photo)
        contour_view = self.build_ball_contour_view(raw_preview)
        contour_thumb = fit_image(contour_view, max_width=150, max_height=110, allow_upscale=True)
        self.ball_contour_photo = bgr_to_photo(contour_thumb)
        self.ball_contour_label.configure(image=self.ball_contour_photo)

    def build_ball_preview_pair(self, chip: SplitChipView, ball_label: str) -> tuple[object | None, object | None]:
        match = self.BALL_COORD_PATTERN.search(ball_label)
        if match is None:
            return None, None
        image = chip.final_chip
        if image is None:
            return None, None
        cx = int(match.group(1))
        cy = int(match.group(2))
        h, w = image.shape[:2]
        radius = max(24, min(h, w) // 8)
        left = max(0, cx - radius)
        top = max(0, cy - radius)
        right = min(w, cx + radius)
        bottom = min(h, cy + radius)
        if left >= right or top >= bottom:
            return None, None
        raw_preview = image[top:bottom, left:right].copy()
        guided_preview = raw_preview.copy()
        if self.show_ball_guide_var.get():
            self.draw_ball_guide(guided_preview, chip, cx - left, cy - top)
        return raw_preview, guided_preview

    def build_ball_contour_view(self, preview) -> object:
        gray = cv2.cvtColor(preview, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        center_patch = blur[
            max(0, blur.shape[0] // 2 - 2) : min(blur.shape[0], blur.shape[0] // 2 + 3),
            max(0, blur.shape[1] // 2 - 2) : min(blur.shape[1], blur.shape[1] // 2 + 3),
        ]
        center_mean = float(center_patch.mean()) if center_patch.size else float(blur.mean())
        roi_mean = float(blur.mean())
        threshold_mode = cv2.THRESH_BINARY if center_mean >= roi_mean else cv2.THRESH_BINARY_INV
        _, binary = cv2.threshold(blur, 0, 255, threshold_mode + cv2.THRESH_OTSU)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contour_view = np.zeros_like(preview)
        if not contours:
            return contour_view
        roi_cx = gray.shape[1] * 0.5
        roi_cy = gray.shape[0] * 0.5
        contour = min(contours, key=lambda ct: self._contour_cost(ct, roi_cx, roi_cy))
        cv2.drawContours(contour_view, [contour], -1, (255, 255, 255), 1, cv2.LINE_AA)
        return contour_view

    def draw_ball_guide(self, preview, chip: SplitChipView, center_x: int, center_y: int) -> None:
        guide_radius = self.estimate_ball_guide_radius(chip, preview.shape[:2])
        if guide_radius <= 1:
            return
        cv2.circle(
            preview,
            (int(center_x), int(center_y)),
            int(guide_radius),
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )

    def estimate_ball_guide_radius(self, chip: SplitChipView, fallback_shape: tuple[int, int]) -> int:
        if chip.ball_centers:
            row_positions = sorted({int(cy) for _row, _col, _cx, cy in chip.ball_centers})
            col_positions = sorted({int(cx) for _row, _col, cx, _cy in chip.ball_centers})
            pitches: list[int] = []
            if len(row_positions) >= 2:
                pitches.extend(max(1, row_positions[idx + 1] - row_positions[idx]) for idx in range(len(row_positions) - 1))
            if len(col_positions) >= 2:
                pitches.extend(max(1, col_positions[idx + 1] - col_positions[idx]) for idx in range(len(col_positions) - 1))
            if pitches:
                return max(4, int(round(min(pitches) * 0.17)))
        return max(4, int(round(min(fallback_shape) * 0.22)))

    def _contour_cost(self, contour, center_x: float, center_y: float) -> float:
        moments = cv2.moments(contour)
        if abs(moments["m00"]) <= 1e-6:
            return float("inf")
        cx = moments["m10"] / moments["m00"]
        cy = moments["m01"] / moments["m00"]
        area = cv2.contourArea(contour)
        distance = np.hypot(cx - center_x, cy - center_y)
        return distance * 4.0 - area * 0.05

    def on_probability_double_click(self, event: tk.Event) -> None:
        selected = self.listbox.curselection()
        if not selected or selected[0] >= len(self.chips) or not self.ball_items:
            return

        label_widget = self.preview_labels[5]
        render_size = self.preview_render_sizes[5] if len(self.preview_render_sizes) > 5 else None
        source_size = self.preview_source_sizes[5] if len(self.preview_source_sizes) > 5 else None
        if render_size is None or source_size is None:
            return

        render_w, render_h = render_size
        source_w, source_h = source_size
        offset_x = max(0, (label_widget.winfo_width() - render_w) // 2)
        offset_y = max(0, (label_widget.winfo_height() - render_h) // 2)
        click_x = int(event.x) - offset_x
        click_y = int(event.y) - offset_y
        if click_x < 0 or click_y < 0 or click_x >= render_w or click_y >= render_h:
            return

        source_x = int(round(click_x * source_w / max(render_w, 1)))
        source_y = int(round(click_y * source_h / max(render_h, 1)))

        best_index = -1
        best_distance = float("inf")
        for idx, (ball_label, _detail) in enumerate(self.ball_items):
            match = self.BALL_COORD_PATTERN.search(ball_label)
            if match is None:
                continue
            ball_x = int(match.group(1))
            ball_y = int(match.group(2))
            distance = float((ball_x - source_x) ** 2 + (ball_y - source_y) ** 2)
            if distance < best_distance:
                best_distance = distance
                best_index = idx

        if best_index < 0:
            return

        self.ball_listbox.selection_clear(0, tk.END)
        self.ball_listbox.selection_set(best_index)
        self.ball_listbox.activate(best_index)
        self.ball_listbox.see(best_index)
        self.on_ball_select(event)

    def update_judgment_reference_labels(self) -> None:
        default_map = {key: "-" for key in self.reference_vars}
        selected = self.listbox.curselection()
        if not selected or selected[0] >= len(self.chips) or self.ball_df.empty:
            for key, value in default_map.items():
                self.reference_vars[key].set(value)
            return

        chip = self.chips[selected[0]]
        local_balls = self.ball_df[
            (self.ball_df["chip_row"] == chip.row) & (self.ball_df["chip_col"] == chip.col)
        ].copy()
        if local_balls.empty:
            for key, value in default_map.items():
                self.reference_vars[key].set(value)
            return

        avg_prob = float(local_balls["defect_prob"].mean()) if "defect_prob" in local_balls else 0.0
        avg_circularity = float(local_balls["circularity"].mean()) if "circularity" in local_balls else 0.0
        avg_solidity = float(local_balls["solidity"].mean()) if "solidity" in local_balls else 0.0
        avg_fill_ratio = float(local_balls["fill_ratio"].mean()) if "fill_ratio" in local_balls else 0.0
        median_diameter = float(local_balls["diameter"].median()) if "diameter" in local_balls else 0.0
        median_area = float(local_balls["area"].median()) if "area" in local_balls else 0.0
        diameter_effective = max(float(self.diameter_min_abs_var.get()), median_diameter * float(self.diameter_ratio_var.get()))
        area_effective = max(float(self.area_min_abs_var.get()), median_area * float(self.area_ratio_var.get()))

        self.reference_vars["확률 주의"].set(f"평균 {avg_prob:.1%}")
        self.reference_vars["확률 불량"].set(f"평균 {avg_prob:.1%}")
        self.reference_vars["원형도"].set(f"평균 {avg_circularity:.3f}")
        self.reference_vars["직경 편차 절대값"].set(f"중앙값 {median_diameter:.2f}")
        self.reference_vars["직경 편차 비율"].set(f"기준값 {diameter_effective:.2f}")
        self.reference_vars["면적 편차 절대값"].set(f"중앙값 {median_area:.2f}")
        self.reference_vars["면적 편차 비율"].set(f"기준값 {area_effective:.2f}")
        self.reference_vars["Solidity"].set(f"평균 {avg_solidity:.3f}")
        self.reference_vars["Fill Ratio"].set(f"평균 {avg_fill_ratio:.3f}")
