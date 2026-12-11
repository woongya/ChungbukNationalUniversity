from __future__ import annotations

import json
import threading
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path
from tkinter import filedialog, messagebox, ttk, StringVar
from typing import cast

import cv2
import numpy as np
import pandas as pd
from cv2.typing import MatLike

from importlib import import_module

_ball_analysis = import_module("04_ball_analysis")
BallAnalysisPipeline = _ball_analysis.BallAnalysisPipeline
BallDefectPredictor = _ball_analysis.BallDefectPredictor
PseudoScoreConfig = _ball_analysis.PseudoScoreConfig

_chip_splitter = import_module("03_chip_splitter")
SplitChipView = _chip_splitter.SplitChipView
extract_split_chips = _chip_splitter.extract_split_chips
save_split_chip_debug_images = _chip_splitter.save_split_chip_debug_images

_gui_utils = import_module("08_gui_utils")
build_selected_image_overlay = _gui_utils.build_selected_image_overlay
detect_tray_corners = _gui_utils.detect_tray_corners
format_stats = _gui_utils.format_stats
interpolate_chip_center = _gui_utils.interpolate_chip_center

_reinspection_optimizer = import_module("06_reinspection_optimizer")
build_reinspection_candidates = _reinspection_optimizer.build_reinspection_candidates
optimize_reinspection_plan = _reinspection_optimizer.optimize_reinspection_plan

_training_data_service = import_module("07_training_data_service")
TrainingCandidate = _training_data_service.TrainingCandidate
TrainingDataService = _training_data_service.TrainingDataService

_pipeline = import_module("05_tray_ball_analysis_pipeline")
Config = _pipeline.Config
analyze_split_chip_views = _pipeline.analyze_split_chip_views
build_ball_items = _pipeline.build_ball_items
detect_tray_roi = _pipeline.detect_tray_roi
grade_from_thresholds = _pipeline.grade_from_thresholds
load_images = _pipeline.load_images
optimize_thresholds = _pipeline.optimize_thresholds
pseudo_true_grade = _pipeline.pseudo_true_grade
tray_risk_score = _pipeline.tray_risk_score
from widgets.image_canvas import ImageCanvas
from widgets.process_tab import ProcessTab
from widgets.split_chip_tab import SplitChipTab
from widgets.statistics_tab import StatisticsTab # Added import
from widgets.training_data_tab import TrainingDataTab
from widgets.tray_canvas import TrayCanvas


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
DIRECTORY_HISTORY_PATH = Path("directory_history.json")
ImageArray = MatLike
Point = tuple[float, float]
TrayCorners = tuple[Point, Point, Point, Point]


@dataclass
class AnalysisResult:
    image_path: Path
    image_bgr: ImageArray
    tray_bbox: tuple[int, int, int, int]
    tray_corners: TrayCorners
    split_chips: list[SplitChipView]
    ball_df: pd.DataFrame
    chip_df: pd.DataFrame
    diagnostics: dict[str, object]

class TrayInspectionApp(tk.Tk):
    reinspection_plan_var: StringVar

    def __init__(self) -> None:
        super().__init__()
        self.title("Tray Ball AI Inspection UI")
        self.geometry("1600x950")
        self.minsize(1100, 720)

        self.config_data = Config()
        self.training_data_service = TrainingDataService()
        self.current_dir: Path | None = None
        self.current_result: AnalysisResult | None = None
        self.image_paths: list[Path] = []
        self.directory_history = self.load_directory_history()
        self.show_corner_overlay_var = tk.BooleanVar(value=True)
        self.show_center_grid_var = tk.BooleanVar(value=True)
        self.show_defect_ball_overlay_var = tk.BooleanVar(value=False)
        self.save_debug_images_var = tk.BooleanVar(value=False)
        self.log_entries: list[tuple[str | None, str]] = []

        self.dir_var = tk.StringVar()
        self.status_var = tk.StringVar(value="대기 중")
        self.stats_var = tk.StringVar(value="분석 결과가 없습니다.")
        self.selected_chip_var = tk.StringVar(value="선택된 Chip 없음")
        self.selected_chip_grade_process_var = tk.StringVar(value="Tray에서 Chip을 클릭하면 등급 계산 과정이 표시됩니다.")
        self.model_status_var = tk.StringVar(value="")
        self.use_t1_search_range_var = tk.BooleanVar(value=True)
        self.use_t2_search_range_var = tk.BooleanVar(value=True)
        self.grade_criteria_var = tk.StringVar(value=self.build_grade_criteria_text())
        self.weight_process_var = tk.StringVar(value="분석 후 Weight 적용 결과가 여기에 표시됩니다.")
        self.reinspection_plan_var = tk.StringVar(value="분석 후 재검사 최적화 결과가 여기에 표시됩니다.")
        self.reinspection_help_var = tk.StringVar(value="재검사 최적화 도움말이 여기에 표시됩니다.")
        self.analysis_mode_var = tk.StringVar(value="saved")
        self.fallback_ratio_var = tk.DoubleVar(value=1.0)
        self.weight_w1_var = tk.DoubleVar(value=self.config_data.w1)
        self.weight_w2_var = tk.DoubleVar(value=self.config_data.w2)
        self.weight_w3_var = tk.DoubleVar(value=self.config_data.w3)
        self.fn_cost_var = tk.DoubleVar(value=self.config_data.fn_cost)
        self.fp_cost_var = tk.DoubleVar(value=self.config_data.fp_cost)
        self.t1_search_min_var = tk.DoubleVar(value=self.config_data.t1_search_min)
        self.t1_search_max_var = tk.DoubleVar(value=self.config_data.t1_search_max)
        self.t2_search_min_var = tk.DoubleVar(value=self.config_data.t2_search_min)
        self.t2_search_max_var = tk.DoubleVar(value=self.config_data.t2_search_max)
        self.reinspect_budget_var = tk.IntVar(value=60)
        self.reinspect_base_cost_var = tk.DoubleVar(value=1.0)
        self.reinspect_high_risk_cost_var = tk.DoubleVar(value=0.15)

        self.dir_combo = cast(ttk.Combobox, cast(object, None))
        self.file_list = cast(tk.Listbox, cast(object, None))
        self.log_text = cast(tk.Text, cast(object, None))
        self.progress_bar = cast(ttk.Progressbar, cast(object, None))
        self.center_tabs = cast(ttk.Notebook, cast(object, None))
        self.main_paned = cast(ttk.PanedWindow, cast(object, None))
        self.tray_canvas = cast(TrayCanvas, cast(object, None))
        self.image_canvas = cast(ImageCanvas, cast(object, None))
        self.selected_chip_tabs = cast(ttk.Notebook, cast(object, None))
        self.selected_chip_grade_label = cast(ttk.Label, cast(object, None))
        self.process_tab = cast(ProcessTab, cast(object, None))
        self.split_chip_tab = cast(SplitChipTab, cast(object, None))
        self.statistics_tab = cast(StatisticsTab, cast(object, None)) # Added
        self.training_tab = cast(TrainingDataTab, cast(object, None))
        self.t1_search_min_spinbox = cast(ttk.Spinbox, cast(object, None))
        self.t1_search_max_spinbox = cast(ttk.Spinbox, cast(object, None))
        self.t2_search_min_spinbox = cast(ttk.Spinbox, cast(object, None))
        self.t2_search_max_spinbox = cast(ttk.Spinbox, cast(object, None))
        self._main_paned_initialized = False
        self.training_candidates: list[TrainingCandidate] = []

        self.create_styles()
        self.create_layout()
        self.refresh_model_status()

    def create_styles(self) -> None:
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("TFrame", background="#e5e7eb")
        style.configure("Panel.TFrame", background="#f8fafc")
        style.configure("TLabel", background="#e5e7eb", font=("Malgun Gothic", 10))
        style.configure("Header.TLabel", font=("Malgun Gothic", 11, "bold"), foreground="#0f172a")
        style.configure("TButton", font=("Malgun Gothic", 10))

    def create_layout(self) -> None:
        paned = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        paned.pack(fill=tk.BOTH, expand=True)
        self.main_paned = paned

        left = ttk.Frame(paned, style="Panel.TFrame", width=300)
        center = ttk.Frame(paned, style="Panel.TFrame")
        right = ttk.Frame(paned, style="Panel.TFrame", width=300)
        paned.add(left, weight=1)
        paned.add(center, weight=3)
        paned.add(right, weight=1)

        self.create_left_panel(left)
        self.create_center_panel(center)
        self.create_right_panel(right)
        self.after(0, self.initialize_main_paned_ratio)

    def initialize_main_paned_ratio(self) -> None:
        if self._main_paned_initialized:
            return
        total_width = self.main_paned.winfo_width()
        if total_width <= 1:
            self.after(50, self.initialize_main_paned_ratio)
            return
        first_sash = total_width // 5
        second_sash = (total_width * 4) // 5
        self.main_paned.sashpos(0, first_sash)
        self.main_paned.sashpos(1, second_sash)
        self._main_paned_initialized = True

    def create_left_panel(self, parent: ttk.Frame) -> None:
        ttk.Label(parent, text="분석 대상", style="Header.TLabel").pack(anchor=tk.W, padx=10, pady=(10, 4))
        selector = ttk.Frame(parent, style="Panel.TFrame")
        selector.pack(fill=tk.X, padx=10, pady=4)
        self.dir_combo = ttk.Combobox(selector, textvariable=self.dir_var, state="readonly")
        self.dir_combo.configure(values=self.directory_history)
        self.dir_combo.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.dir_combo.bind("<<ComboboxSelected>>", lambda _event: self.on_directory_selected())
        ttk.Button(selector, text="폴더 선택", command=self.choose_directory).pack(side=tk.LEFT, padx=(6, 0))

        ttk.Label(parent, text="사진 파일", style="Header.TLabel").pack(anchor=tk.W, padx=10, pady=(12, 4))
        list_frame = ttk.Frame(parent, style="Panel.TFrame")
        list_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=4)
        self.file_list = tk.Listbox(list_frame, font=("Malgun Gothic", 10), activestyle="dotbox")
        ybar = ttk.Scrollbar(list_frame, orient=tk.VERTICAL, command=self.file_list.yview)
        self.file_list.configure(yscrollcommand=ybar.set)
        self.file_list.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        ybar.pack(side=tk.RIGHT, fill=tk.Y)
        self.file_list.bind("<<ListboxSelect>>", self.on_file_selected)

        mode_frame = ttk.Frame(parent, style="Panel.TFrame")
        mode_frame.pack(fill=tk.X, padx=10, pady=(6, 0))
        ttk.Label(mode_frame, text="실행 모드", style="Header.TLabel").pack(anchor=tk.W)
        mode_buttons = ttk.Frame(mode_frame, style="Panel.TFrame")
        mode_buttons.pack(fill=tk.X, pady=(4, 0))
        ttk.Radiobutton(
            mode_buttons,
            text="학습결과 사용",
            value="saved",
            variable=self.analysis_mode_var,
            command=self.refresh_model_status,
        ).pack(side=tk.LEFT)
        ttk.Radiobutton(
            mode_buttons,
            text="Fallback 사용",
            value="fallback",
            variable=self.analysis_mode_var,
            command=self.refresh_model_status,
        ).pack(side=tk.LEFT, padx=(8, 0))

        fallback_frame = ttk.Frame(mode_frame, style="Panel.TFrame")
        fallback_frame.pack(fill=tk.X, pady=(6, 0))
        ttk.Label(fallback_frame, text="Fallback 불량 비율(%)").pack(side=tk.LEFT)
        spinbox = ttk.Spinbox(
            fallback_frame,
            from_=1.0,
            to=50.0,
            increment=1.0,
            textvariable=self.fallback_ratio_var,
            width=6,
            format="%.0f",
        )
        spinbox.pack(side=tk.LEFT, padx=(8, 0))
        spinbox.bind("<KeyRelease>", lambda _event: self.refresh_model_status())
        spinbox.bind("<<Increment>>", lambda _event: self.refresh_model_status())
        spinbox.bind("<<Decrement>>", lambda _event: self.refresh_model_status())
        spinbox.bind("<FocusOut>", lambda _event: self.refresh_model_status())
        progress = ttk.Frame(parent, style="Panel.TFrame")
        progress.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        ttk.Label(progress, text="진행 상황", style="Header.TLabel").pack(anchor=tk.W)
        ttk.Label(progress, textvariable=self.status_var, wraplength=260).pack(anchor=tk.W, pady=(4, 0))
        self.progress_bar = ttk.Progressbar(progress, mode="indeterminate")
        self.progress_bar.pack(fill=tk.X, pady=(8, 0))
        log_frame = ttk.Frame(progress, style="Panel.TFrame")
        log_frame.pack(fill=tk.BOTH, expand=True, pady=(10, 0))
        self.log_text = tk.Text(log_frame, height=10, font=("Consolas", 9), wrap=tk.WORD, state=tk.DISABLED)
        log_ybar = ttk.Scrollbar(log_frame, orient=tk.VERTICAL, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=log_ybar.set)
        self.log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        log_ybar.pack(side=tk.RIGHT, fill=tk.Y)
        ttk.Checkbutton(
            progress,
            text="디버그 이미지 저장",
            variable=self.save_debug_images_var,
        ).pack(anchor=tk.W, pady=(8, 0))

    def create_center_panel(self, parent: ttk.Frame) -> None:
        self.center_tabs = ttk.Notebook(parent)
        self.center_tabs.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        tab_result = ttk.Frame(self.center_tabs)
        tab_process = ttk.Frame(self.center_tabs)
        tab_split = ttk.Frame(self.center_tabs)
        tab_grade = ttk.Frame(self.center_tabs)
        tab_statistics = ttk.Frame(self.center_tabs) # Added
        tab_training = ttk.Frame(self.center_tabs)
        self.center_tabs.add(tab_result, text="Tray 분석 결과")
        self.center_tabs.add(tab_process, text="코너 탐색 과정")
        self.center_tabs.add(tab_split, text="분리된 칩")
        self.center_tabs.add(tab_grade, text="등급")
        self.center_tabs.add(tab_statistics, text="시험 통계") # Added
        self.center_tabs.add(tab_training, text="학습 데이터")
        split = ttk.PanedWindow(tab_result, orient=tk.HORIZONTAL)
        split.pack(fill=tk.BOTH, expand=True)
        tray_frame = ttk.Frame(split)
        image_frame = ttk.Frame(split)
        split.add(tray_frame, weight=2)
        split.add(image_frame, weight=3)

        ttk.Label(tray_frame, text="Tray Chip 상태 (가로 8 x 세로 15)", style="Header.TLabel").pack(anchor=tk.W, padx=6, pady=(6, 0))
        self.tray_canvas = TrayCanvas(
            tray_frame,
            self.config_data,
            self.on_chip_clicked,
            self.on_chip_double_clicked,
        )
        self.tray_canvas.pack(fill=tk.BOTH, expand=True)
        ttk.Label(tray_frame, textvariable=self.selected_chip_var, wraplength=420).pack(anchor=tk.W, padx=8, pady=6)

        ttk.Label(image_frame, text="선택 정보", style="Header.TLabel").pack(anchor=tk.W, padx=6, pady=(6, 0))
        self.selected_chip_tabs = ttk.Notebook(image_frame)
        self.selected_chip_tabs.pack(fill=tk.BOTH, expand=True, padx=6, pady=(4, 6))
        tab_selected_chip = ttk.Frame(self.selected_chip_tabs)
        tab_grade_process = ttk.Frame(self.selected_chip_tabs)
        self.selected_chip_tabs.add(tab_selected_chip, text="선택된 칩")
        self.selected_chip_tabs.add(tab_grade_process, text="등급 계산")

        overlay_options = ttk.Frame(tab_selected_chip, style="Panel.TFrame")
        overlay_options.pack(fill=tk.X, padx=6, pady=(6, 0))
        ttk.Checkbutton(overlay_options, text="코너 표시", variable=self.show_corner_overlay_var, command=self.refresh_selected_image).pack(side=tk.LEFT)
        ttk.Checkbutton(overlay_options, text="중심 Grid", variable=self.show_center_grid_var, command=self.refresh_selected_image).pack(side=tk.LEFT, padx=(8, 0))
        ttk.Checkbutton(overlay_options, text="불량 Ball", variable=self.show_defect_ball_overlay_var, command=self.refresh_selected_image).pack(side=tk.LEFT, padx=(8, 0))

        self.image_canvas = ImageCanvas(tab_selected_chip)
        self.image_canvas.pack(fill=tk.BOTH, expand=True)

        grade_process_frame = ttk.Frame(tab_grade_process, style="Panel.TFrame")
        grade_process_frame.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)
        self.selected_chip_grade_label = ttk.Label(
            grade_process_frame,
            textvariable=self.selected_chip_grade_process_var,
            justify=tk.LEFT,
            anchor=tk.NW,
            font=("Consolas", 10),
            wraplength=520,
        )
        self.selected_chip_grade_label.pack(fill=tk.BOTH, expand=True)

        self.process_tab = ProcessTab(tab_process)
        self.process_tab.pack(fill=tk.BOTH, expand=True)
        self.split_chip_tab = SplitChipTab(
            tab_split,
            on_apply_judgment_config=self.apply_ball_judgment_config,
            on_apply_pseudo_score_config=self.apply_pseudo_score_config,
        )
        self.split_chip_tab.pack(fill=tk.BOTH, expand=True)
        self.split_chip_tab.set_judgment_config(self.config_data.ball_judgment)
        self.split_chip_tab.set_pseudo_score_config(self.config_data.pseudo_score)
        self.create_grade_tab(tab_grade)
        self.statistics_tab = StatisticsTab(tab_statistics) # Added
        self.statistics_tab.pack(fill=tk.BOTH, expand=True) # Added
        self.training_tab = TrainingDataTab(
            tab_training,
            on_load_candidates=self.load_training_candidates,
            on_select_candidate=self.on_training_candidate_index_selected,
            on_label_candidate=self.label_training_candidate,
            on_train_model=self.train_supervised_model,
        )
        self.training_tab.pack(fill=tk.BOTH, expand=True)

    def create_right_panel(self, parent: ttk.Frame) -> None:
        ttk.Label(parent, text="통계 / 모델 상태", style="Header.TLabel").pack(anchor=tk.W, padx=10, pady=(10, 4))
        ttk.Label(parent, textvariable=self.stats_var, justify=tk.LEFT, wraplength=260).pack(anchor=tk.NW, fill=tk.X, padx=10, pady=8)

        model_frame = ttk.Frame(parent, style="Panel.TFrame")
        model_frame.pack(fill=tk.X, padx=10, pady=(4, 8))
        ttk.Label(model_frame, text="모델 상태", style="Header.TLabel").pack(anchor=tk.W)
        ttk.Label(model_frame, textvariable=self.model_status_var, justify=tk.LEFT, wraplength=260).pack(anchor=tk.W, pady=(4, 0))

        reinspection_frame = ttk.Frame(parent, style="Panel.TFrame")
        reinspection_frame.pack(fill=tk.X, padx=10, pady=(4, 8))
        ttk.Label(reinspection_frame, text="재검사 최적화 결과", style="Header.TLabel").pack(anchor=tk.W)
        ttk.Label(
            reinspection_frame,
            textvariable=self.reinspection_plan_var,
            justify=tk.LEFT,
            wraplength=260,
        ).pack(anchor=tk.W, pady=(4, 0))

    def create_grade_tab(self, parent: ttk.Frame) -> None:
        container = ttk.Frame(parent, style="Panel.TFrame")
        container.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        grade_tabs = ttk.Notebook(container)
        grade_tabs.pack(fill=tk.BOTH, expand=True)

        grade_calc_tab = ttk.Frame(grade_tabs, style="Panel.TFrame")
        reinspect_tab = ttk.Frame(grade_tabs, style="Panel.TFrame")
        grade_tabs.add(grade_calc_tab, text="등급계산")
        grade_tabs.add(reinspect_tab, text="재검 계산")

        weight_frame = ttk.Frame(grade_calc_tab, style="Panel.TFrame")
        weight_frame.pack(fill=tk.X, pady=(4, 8), padx=4)
        ttk.Label(weight_frame, text="Risk Score Weight", style="Header.TLabel").pack(anchor=tk.W)
        row = ttk.Frame(weight_frame, style="Panel.TFrame")
        row.pack(fill=tk.X, pady=(4, 0))
        ttk.Label(row, text="W1 : 전반적 품질").pack(side=tk.LEFT)
        ttk.Spinbox(row, from_=0.0, to=5.0, increment=0.1, textvariable=self.weight_w1_var, width=6, format="%.2f").pack(side=tk.RIGHT)

        row = ttk.Frame(weight_frame, style="Panel.TFrame")
        row.pack(fill=tk.X, pady=(4, 0))
        ttk.Label(row, text="W2 : 고위험 비중").pack(side=tk.LEFT)
        ttk.Spinbox(row, from_=0.0, to=5.0, increment=0.1, textvariable=self.weight_w2_var, width=6, format="%.2f").pack(side=tk.RIGHT)

        row = ttk.Frame(weight_frame, style="Panel.TFrame")
        row.pack(fill=tk.X, pady=(4, 0))
        ttk.Label(row, text="W3 : 불량 집중도").pack(side=tk.LEFT)
        ttk.Spinbox(row, from_=0.0, to=5.0, increment=0.1, textvariable=self.weight_w3_var, width=6, format="%.2f").pack(side=tk.RIGHT)

        row = ttk.Frame(weight_frame, style="Panel.TFrame")
        row.pack(fill=tk.X, pady=(6, 0))
        ttk.Label(row, text="FN Cost : C 놓침 비용").pack(side=tk.LEFT)
        ttk.Spinbox(row, from_=0.0, to=100.0, increment=1.0, textvariable=self.fn_cost_var, width=6, format="%.0f").pack(side=tk.RIGHT)

        row = ttk.Frame(weight_frame, style="Panel.TFrame")
        row.pack(fill=tk.X, pady=(4, 0))
        ttk.Label(row, text="FP Cost : 과검 비용").pack(side=tk.LEFT)
        ttk.Spinbox(row, from_=0.0, to=100.0, increment=1.0, textvariable=self.fp_cost_var, width=6, format="%.0f").pack(side=tk.RIGHT)

        row = ttk.Frame(weight_frame, style="Panel.TFrame")
        row.pack(fill=tk.X, pady=(6, 0))
        ttk.Checkbutton(
            row,
            text="T1 탐색 범위",
            variable=self.use_t1_search_range_var,
            command=self.update_threshold_search_range_state,
        ).pack(side=tk.LEFT)
        range_box = ttk.Frame(row, style="Panel.TFrame")
        range_box.pack(side=tk.RIGHT)
        self.t1_search_min_spinbox = ttk.Spinbox(
            range_box,
            from_=0.0,
            to=1.0,
            increment=0.01,
            textvariable=self.t1_search_min_var,
            width=6,
            format="%.2f",
        )
        self.t1_search_min_spinbox.pack(side=tk.LEFT)
        ttk.Label(range_box, text="~").pack(side=tk.LEFT, padx=2)
        self.t1_search_max_spinbox = ttk.Spinbox(
            range_box,
            from_=0.0,
            to=1.0,
            increment=0.01,
            textvariable=self.t1_search_max_var,
            width=6,
            format="%.2f",
        )
        self.t1_search_max_spinbox.pack(side=tk.LEFT)

        row = ttk.Frame(weight_frame, style="Panel.TFrame")
        row.pack(fill=tk.X, pady=(4, 0))
        ttk.Checkbutton(
            row,
            text="T2 탐색 범위",
            variable=self.use_t2_search_range_var,
            command=self.update_threshold_search_range_state,
        ).pack(side=tk.LEFT)
        range_box = ttk.Frame(row, style="Panel.TFrame")
        range_box.pack(side=tk.RIGHT)
        self.t2_search_min_spinbox = ttk.Spinbox(
            range_box,
            from_=0.0,
            to=1.0,
            increment=0.01,
            textvariable=self.t2_search_min_var,
            width=6,
            format="%.2f",
        )
        self.t2_search_min_spinbox.pack(side=tk.LEFT)
        ttk.Label(range_box, text="~").pack(side=tk.LEFT, padx=2)
        self.t2_search_max_spinbox = ttk.Spinbox(
            range_box,
            from_=0.0,
            to=1.0,
            increment=0.01,
            textvariable=self.t2_search_max_var,
            width=6,
            format="%.2f",
        )
        self.t2_search_max_spinbox.pack(side=tk.LEFT)
        ttk.Button(weight_frame, text="Weight 적용", command=self.apply_risk_weights).pack(fill=tk.X, pady=(6, 0))
        ttk.Label(weight_frame, textvariable=self.weight_process_var, justify=tk.LEFT, wraplength=900).pack(anchor=tk.W, pady=(6, 0))
        self.update_threshold_search_range_state()

        grade_frame = ttk.Frame(grade_calc_tab, style="Panel.TFrame")
        grade_frame.pack(fill=tk.X, pady=(4, 10), padx=4)
        ttk.Label(grade_frame, text="Chip 등급 기준", style="Header.TLabel").pack(anchor=tk.W)
        ttk.Label(
            grade_frame,
            textvariable=self.grade_criteria_var,
            justify=tk.LEFT,
            wraplength=900,
        ).pack(anchor=tk.W, pady=(4, 0))

        optimization_frame = ttk.Frame(reinspect_tab, style="Panel.TFrame")
        optimization_frame.pack(fill=tk.BOTH, expand=True, pady=(4, 0), padx=4)
        ttk.Label(optimization_frame, text="재검사 최적화 (DP)", style="Header.TLabel").pack(anchor=tk.W)

        row = ttk.Frame(optimization_frame, style="Panel.TFrame")
        row.pack(fill=tk.X, pady=(4, 0))
        ttk.Label(row, text="검사 예산").pack(side=tk.LEFT)
        ttk.Spinbox(
            row,
            from_=1,
            to=999,
            increment=1,
            textvariable=self.reinspect_budget_var,
            width=8,
            format="%.0f",
        ).pack(side=tk.RIGHT)

        row = ttk.Frame(optimization_frame, style="Panel.TFrame")
        row.pack(fill=tk.X, pady=(4, 0))
        ttk.Label(row, text="칩 기본 재검사 비용").pack(side=tk.LEFT)
        ttk.Spinbox(
            row,
            from_=0.0,
            to=50.0,
            increment=0.1,
            textvariable=self.reinspect_base_cost_var,
            width=8,
            format="%.1f",
        ).pack(side=tk.RIGHT)

        row = ttk.Frame(optimization_frame, style="Panel.TFrame")
        row.pack(fill=tk.X, pady=(4, 0))
        ttk.Label(row, text="고위험 재검사 추가 비용").pack(side=tk.LEFT)
        ttk.Spinbox(
            row,
            from_=0.0,
            to=10.0,
            increment=0.05,
            textvariable=self.reinspect_high_risk_cost_var,
            width=8,
            format="%.2f",
        ).pack(side=tk.RIGHT)

        ttk.Button(
            optimization_frame,
            text="재검사 계획 계산",
            command=self.apply_reinspection_optimization,
        ).pack(fill=tk.X, pady=(6, 0))
        help_frame = ttk.LabelFrame(optimization_frame, text="수식 / 설명", style="Panel.TFrame")
        help_frame.pack(fill=tk.X, pady=(8, 0))
        ttk.Label(
            help_frame,
            textvariable=self.reinspection_help_var,
            justify=tk.LEFT,
            wraplength=900,
            font=("Consolas", 9),
        ).pack(anchor=tk.W, fill=tk.X, padx=8, pady=8)

    def choose_directory(self) -> None:
        selected = filedialog.askdirectory(title="분석 이미지 폴더 선택")
        if not selected:
            return
        values = list(self.dir_combo.cget("values"))
        if selected not in values:
            values.append(selected)
            self.directory_history = values
            self.dir_combo.configure(values=values)
            self.save_directory_history()
        self.dir_var.set(selected)
        self.on_directory_selected()

    def on_directory_selected(self) -> None:
        if not self.dir_var.get():
            return
        self.current_dir = Path(self.dir_var.get())
        self.image_paths = [p for p in load_images(self.current_dir) if p.suffix.lower() in IMAGE_EXTENSIONS]
        self.file_list.delete(0, tk.END)
        for path in self.image_paths:
            self.file_list.insert(tk.END, path.name)
        self.status_var.set(f"이미지 {len(self.image_paths)}개 발견")

        self.clear_logs()
        self.append_log(f"[폴더] {self.current_dir}")
        self.append_log(f"[대기] 이미지 {len(self.image_paths)}개 발견")

    def load_directory_history(self) -> list[str]:
        if not DIRECTORY_HISTORY_PATH.exists():
            return []
        try:
            data = json.loads(DIRECTORY_HISTORY_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        if not isinstance(data, list):
            return []
        return [item for item in data if isinstance(item, str) and Path(item).exists()]

    def save_directory_history(self) -> None:
        DIRECTORY_HISTORY_PATH.write_text(json.dumps(self.directory_history, ensure_ascii=False, indent=2), encoding="utf-8")

    def clear_logs(self) -> None:
        self.log_entries.clear()
        self._render_logs()

    def append_log(self, message: str) -> None:
        self.log_entries.append((None, message))
        self._render_logs()

    def update_stage_log(self, stage_key: str, message: str) -> None:
        for idx, (key, _old_message) in enumerate(self.log_entries):
            if key == stage_key:
                self.log_entries[idx] = (stage_key, message)
                self._render_logs()
                return
        self.log_entries.append((stage_key, message))
        self._render_logs()

    def _render_logs(self) -> None:
        self.log_text.configure(state=tk.NORMAL)
        self.log_text.delete("1.0", tk.END)
        for _key, line in self.log_entries:
            self.log_text.insert(tk.END, f"{line}\n")
        self.log_text.see(tk.END)
        self.log_text.configure(state=tk.DISABLED)

    def log_from_worker(self, message: str) -> None:
        self.after(0, lambda msg=message: self.append_log(msg))

    def update_stage_log_from_worker(self, stage_key: str, message: str) -> None:
        self.after(0, lambda key=stage_key, msg=message: self.update_stage_log(key, msg))

    def on_file_selected(self, _event: tk.Event) -> None:
        selected = self.file_list.curselection()
        if not selected:
            return
        image_path = self.image_paths[selected[0]]
        self.clear_logs()
        self.append_log(f"[선택] {image_path.name}")
        self.start_analysis(image_path)

    def start_analysis(self, image_path: Path) -> None:
        if self.analysis_mode_var.get() == "saved" and not BallDefectPredictor.MODEL_PATH.exists():
            messagebox.showinfo("모델 선택", "저장된 학습 결과가 없습니다. Fallback 모드로 실행하거나 학습 결과를 저장하세요.")
            return
        self.status_var.set(f"분석 중: {image_path.name}")
        self.append_log(f"[시작] 분석 시작: {image_path.name}")
        self.refresh_model_status()
        self.progress_bar.start(10)
        thread = threading.Thread(target=self.run_analysis_worker, args=(image_path,), daemon=True)
        thread.start()

    def run_analysis_worker(self, image_path: Path) -> None:
        try:
            self.log_from_worker("[1/5] 이미지 로드")
            image = cv2.imread(str(image_path))
            if image is None:
                raise ValueError("이미지를 읽을 수 없습니다.")
            self.log_from_worker("[2/5] Tray ROI 검출")
            _tray_roi, bbox = detect_tray_roi(image)
            self.log_from_worker("[3/5] 코너 검출")
            tray_corners = detect_tray_corners(image, bbox)
            self.log_from_worker("[4/5] 칩 분리")
            self.update_stage_log_from_worker("split", "[4/5] 칩 분리 ... 0/120")
            total_chip_count = self.config_data.chip_rows * self.config_data.chip_cols
            # self.update_stage_log_from_worker("split_total", f"[4/5] 移⑸텇由?珥앸웾 ... 0/{total_chip_count}")
            debug_output_dir = (
                Path("outputs") / "split_chip_debug" / image_path.stem
                if self.save_debug_images_var.get()
                else None
            )
            split_chips = extract_split_chips(
                image,
                tray_corners,
                self.config_data.chip_rows,
                self.config_data.chip_cols,
                debug_output_dir=debug_output_dir,
                progress_callback=lambda current, total: self.update_stage_log_from_worker(
                    "split",
                    f"[4/5] 칩 분리 ... {current}/{total}",
                ),
            )
            if debug_output_dir is not None:
                self.log_from_worker(f"[4/5] 디버그 이미지 저장: {debug_output_dir}")
            self.log_from_worker("[5/5] Ball/Chip 분석")
            self.update_stage_log_from_worker("analyze", "[5/5] Ball/Chip 분석 ... 0/120")
            # self.update_stage_log_from_worker("analyze_total", f"[5/5] Ball/Chip 遺꾩꽍 珥앸웾 ... 0/{total_chip_count}")
            ball_df, chip_df, split_chips, diagnostics = analyze_split_chip_views(
                split_chips,
                self.config_data,
                tray_id=0,
                tray_path=str(image_path),
                model_name="rf",
                use_saved_model=self.analysis_mode_var.get() == "saved",
                pseudo_defect_ratio=self.get_fallback_ratio_percent() / 100.0,
                progress_callback=lambda current, total: self.update_stage_log_from_worker(
                    "analyze",
                    f"[5/5] Ball/Chip 분석 ... {current}/{total}",
                ),
            )
            for line in self.build_model_diagnostic_logs(diagnostics):
                self.log_from_worker(line)
            if debug_output_dir is not None:
                save_split_chip_debug_images(split_chips, debug_output_dir)
            result = AnalysisResult(
                image_path=image_path,
                image_bgr=image,
                tray_bbox=bbox,
                tray_corners=tray_corners,
                split_chips=split_chips,
                ball_df=ball_df,
                chip_df=chip_df,
                diagnostics=diagnostics,
            )
            self.log_from_worker(f"[완료 준비] 분리된 칩 {len(split_chips)}개, 분석된 칩 {len(chip_df)}개")
            self.after(0, lambda: self.apply_analysis_result(result))
        except Exception as exc:
            self.log_from_worker(f"[오류] {exc}")
            self.after(0, lambda: self.show_analysis_error(str(exc)))

    def apply_analysis_result(self, result: AnalysisResult) -> None:
        self.current_result = result
        self.progress_bar.stop()
        self.status_var.set(f"분석 완료: {result.image_path.name}")
        self.refresh_model_status()
        try:
            self.recompute_reinspection_plan()
        except ValueError as exc:
            self.reinspection_plan_var.set(f"재검사 최적화 설정 오류: {exc}")
        self.reinspection_help_var.set(self.build_reinspection_help_text(self.current_result.chip_df))
        self.grade_criteria_var.set(self.build_grade_criteria_text(result.chip_df, result.diagnostics))
        self.weight_process_var.set(self.build_weight_process_text(result.ball_df, result.chip_df, result.split_chips, result.diagnostics))
        self.refresh_selected_image(reset_zoom=True)
        self.tray_canvas.set_chip_data(self.current_result.chip_df)
        self.process_tab.show_process(result.image_bgr)
        self.split_chip_tab.set_chips(result.split_chips)
        self.split_chip_tab.set_ball_dataframe(result.ball_df)
        self.statistics_tab.update_statistics(result.ball_df, self.current_result.chip_df, self.current_result.diagnostics, self.config_data) # Added
        self.stats_var.set(format_stats(result.ball_df, self.current_result.chip_df))
        self.selected_chip_var.set("Tray chip을 클릭하면 해당 위치와 예측 결과를 표시합니다.")
        self.selected_chip_grade_process_var.set("Tray에서 Chip을 클릭하면 등급 계산 과정이 표시됩니다.")
        self.clear_training_candidates()

        self.append_log(f"[완료] {result.image_path.name}")

    def show_analysis_error(self, message: str) -> None:
        self.progress_bar.stop()
        self.status_var.set("분석 실패")
        messagebox.showerror("분석 오류", message)

        self.append_log(f"[실패] {message}")

    def refresh_selected_image(self, reset_zoom: bool = False) -> None:
        if self.current_result is None:
            return
        defect_points = self.build_tray_defect_overlay_points() if self.show_defect_ball_overlay_var.get() else None
        display_image = build_selected_image_overlay(
            self.current_result.image_bgr,
            self.current_result.tray_corners,
            self.config_data.chip_rows,
            self.config_data.chip_cols,
            show_corners=self.show_corner_overlay_var.get(),
            show_center_grid=self.show_center_grid_var.get(),
            defect_points=defect_points,
            high_risk_threshold=self.config_data.high_risk_threshold,
        )
        self.image_canvas.set_image(display_image, reset_zoom=reset_zoom)

    def build_model_diagnostic_logs(self, diagnostics: dict[str, object]) -> list[str]:
        if not diagnostics:
            return []

        logs: list[str] = []
        mode = str(diagnostics.get("mode", "unknown"))
        model_name = str(diagnostics.get("model_name", "unknown"))
        model_source = str(diagnostics.get("model_source", model_name))
        ball_count = int(diagnostics.get("ball_count", 0) or 0)
        logs.append(f"[모델] source={model_source} mode={mode} model={model_name} balls={ball_count}")

        if mode == "fallback":
            pseudo_ratio_target = float(diagnostics.get("pseudo_ratio_target", 0.0) or 0.0)
            pseudo_threshold = float(diagnostics.get("pseudo_threshold", 0.0) or 0.0)
            pseudo_positive_count = int(diagnostics.get("pseudo_positive_count", 0) or 0)
            pseudo_positive_ratio = float(diagnostics.get("pseudo_positive_ratio", 0.0) or 0.0)
            train_rows = int(diagnostics.get("train_rows", 0) or 0)
            holdout_rows = int(diagnostics.get("holdout_rows", 0) or 0)
            logs.append(
                "[모델] pseudo-label "
                f"target={pseudo_ratio_target:.1%} threshold={pseudo_threshold:.4f} "
                f"positive={pseudo_positive_count}({pseudo_positive_ratio:.1%})"
            )
            if train_rows > 0 or holdout_rows > 0:
                logs.append(f"[모델] train_rows={train_rows} holdout_rows={holdout_rows}")

        avg_defect_prob = float(diagnostics.get("avg_defect_prob", 0.0) or 0.0)
        high_risk_count = int(diagnostics.get("high_risk_count", 0) or 0)
        logs.append(
            f"[판정] avg_defect_prob={avg_defect_prob:.2%} high_risk_balls={high_risk_count}"
        )

        if "t1" in diagnostics and "t2" in diagnostics:
            logs.append(
                f"[판정] chip_thresholds T1={float(diagnostics['t1']):.3f} T2={float(diagnostics['t2']):.3f}"
            )
        grade_counts = diagnostics.get("grade_counts")
        if isinstance(grade_counts, dict):
            logs.append(
                f"[판정] chip_grades A={int(grade_counts.get('A', 0))} "
                f"B={int(grade_counts.get('B', 0))} C={int(grade_counts.get('C', 0))}"
            )
        return logs

    def get_weight_values(self) -> tuple[float, float, float]:
        try:
            w1 = float(self.weight_w1_var.get())
            w2 = float(self.weight_w2_var.get())
            w3 = float(self.weight_w3_var.get())
        except (tk.TclError, ValueError):
            raise ValueError("Weight 값은 숫자여야 합니다.")
        if w1 < 0.0 or w2 < 0.0 or w3 < 0.0:
            raise ValueError("Weight 값은 0 이상이어야 합니다.")
        if (w1 + w2 + w3) <= 0.0:
            raise ValueError("Weight 합은 0보다 커야 합니다.")
        return w1, w2, w3

    def get_cost_values(self) -> tuple[float, float]:
        try:
            fn_cost = float(self.fn_cost_var.get())
            fp_cost = float(self.fp_cost_var.get())
        except (tk.TclError, ValueError):
            raise ValueError("FN/FP Cost 값은 숫자여야 합니다.")
        if fn_cost < 0.0 or fp_cost < 0.0:
            raise ValueError("FN/FP Cost 값은 0 이상이어야 합니다.")
        if fn_cost == 0.0 and fp_cost == 0.0:
            raise ValueError("FN/FP Cost 중 하나는 0보다 커야 합니다.")
        return fn_cost, fp_cost

    def get_threshold_search_ranges(self) -> tuple[tuple[float, float], tuple[float, float]]:
        try:
            t1_min = float(self.t1_search_min_var.get())
            t1_max = float(self.t1_search_max_var.get())
            t2_min = float(self.t2_search_min_var.get())
            t2_max = float(self.t2_search_max_var.get())
        except (tk.TclError, ValueError):
            raise ValueError("T1/T2 탐색 범위 값은 숫자여야 합니다.")
        for value in (t1_min, t1_max, t2_min, t2_max):
            if value < 0.0 or value > 1.0:
                raise ValueError("T1/T2 탐색 범위는 0.00 ~ 1.00 사이여야 합니다.")
        if t1_min > t1_max:
            raise ValueError("T1 탐색 범위는 최소값이 최대값보다 클 수 없습니다.")
        if t2_min > t2_max:
            raise ValueError("T2 탐색 범위는 최소값이 최대값보다 클 수 없습니다.")
        if self.use_t1_search_range_var.get() and self.use_t2_search_range_var.get() and t1_max > t2_max:
            raise ValueError("탐색 범위상 T1 최대값은 T2 최대값보다 클 수 없습니다.")
        if not self.use_t1_search_range_var.get():
            t1_min, t1_max = 0.0, 1.0
        if not self.use_t2_search_range_var.get():
            t2_min, t2_max = 0.0, 1.0
        return (t1_min, t1_max), (t2_min, t2_max)

    def update_threshold_search_range_state(self) -> None:
        t1_state = "normal" if self.use_t1_search_range_var.get() else "disabled"
        t2_state = "normal" if self.use_t2_search_range_var.get() else "disabled"
        self.t1_search_min_spinbox.configure(state=t1_state)
        self.t1_search_max_spinbox.configure(state=t1_state)
        self.t2_search_min_spinbox.configure(state=t2_state)
        self.t2_search_max_spinbox.configure(state=t2_state)

    def normalize_weight_values(self, w1: float, w2: float, w3: float) -> tuple[float, float, float]:
        total = w1 + w2 + w3
        if total <= 0.0:
            raise ValueError("Weight 합은 0보다 커야 합니다.")
        return w1 / total, w2 / total, w3 / total

    def get_reinspection_values(self) -> tuple[int, float, float]:
        try:
            capacity_budget = int(self.reinspect_budget_var.get())
            base_cost = float(self.reinspect_base_cost_var.get())
            high_risk_cost = float(self.reinspect_high_risk_cost_var.get())
        except (tk.TclError, ValueError):
            raise ValueError("재검사 최적화 값은 숫자여야 합니다.")
        if capacity_budget <= 0:
            raise ValueError("검사 예산은 1 이상이어야 합니다.")
        if base_cost < 0.0 or high_risk_cost < 0.0:
            raise ValueError("재검사 비용은 0 이상이어야 합니다.")
        return capacity_budget, base_cost, high_risk_cost

    def build_reinspection_plan_text(self, chip_df: pd.DataFrame, summary: dict[str, object]) -> str:
        if chip_df.empty or "reinspect_selected" not in chip_df:
            return "분석 후 재검사 최적화 결과가 여기에 표시됩니다."

        selected = chip_df[chip_df["reinspect_selected"] == 1].copy()
        lines = [
            "재검사 최적화 결과",
            (
                f"- 선택 {int(summary.get('selected_count', 0))}개 / "
                f"예산 {int(summary.get('capacity_budget', 0))} / "
                f"사용 {int(summary.get('used_budget', 0))}"
            ),
            (
                f"- 기준 비용: skip={float(summary.get('baseline_total_cost', 0.0)):.2f}, "
            ),
            (
                f"            opt={float(summary.get('optimized_total_cost', 0.0)):.2f}, "
            ),
            (
                f"            절감={float(summary.get('saved_cost', 0.0)):.2f}"
            ),
            (
                f"- 재검사 비용={float(summary.get('selected_reinspect_cost', 0.0)):.2f}, "
            ),
            (
                f"- 방지 예상 손실={float(summary.get('selected_escape_cost', 0.0)):.2f}"
            ),
        ]
        if selected.empty:
            lines.append("- 현재 예산/비용 설정에서는 재검사 권장 Chip이 없습니다.")
            return "\n".join(lines)

        top_rows = selected.sort_values(
            ["selection_rank", "priority_gain", "risk_score"],
            ascending=[True, False, False],
        ).head(8)
        for _, row in top_rows.iterrows():
            lines.append(
                "  "
                f"{int(row['selection_rank'])}. Chip({int(row['chip_row']) + 1}, {int(row['chip_col']) + 1}) "
                f"grade={row.get('pred_grade', '-')} risk={float(row.get('risk_score', 0.0)):.3f} "
            )
            lines.append(
                "                  "
                f"p={float(row.get('chip_defect_probability', 0.0)):.2%} "
                f"gain={float(row.get('priority_gain', 0.0)):.2f}"
            )
        return "\n".join(lines)

    def build_reinspection_help_text(self, chip_df: pd.DataFrame | None = None) -> str:
        try:
            capacity_budget, base_cost, high_risk_cost = self.get_reinspection_values()
        except ValueError:
            capacity_budget, base_cost, high_risk_cost = 0, 0.0, 0.0

        fn_cost = float(self.config_data.fn_cost)
        high_risk_threshold = float(self.config_data.high_risk_threshold)
        lines = [
            "모델",
            "1) 예상 결함 수: expected_defect_count = Σ defect_prob_j",
            "2) 칩 결함 발생률: chip_defect_probability = 1 - Π(1 - defect_prob_j)",
            "3) 재검사 비용: reinspect_cost = base_reinspect_cost + high_risk_reinspect_cost * high_risk_ball_count",
            "4) 예상 탈출 비용: expected_escape_cost = FN_cost * expected_defect_count",
            "5) 우선순위 확보: priority_gain = expected_escape_cost - reinspect_cost",
            "6) 예산 제한: Σ budget_weight_i <= capacity_budget",
            "7) 현재 구현: gain이 큰 Chip 조합을 예산 안에서 선택",
            "",
            "현재 설정",
            f"- 고위험 임계값: high_risk_threshold = {high_risk_threshold:.2f}",
            f"- False Negative 비용: FN_cost = {fn_cost:.2f}",
            f"- 기본 재검사 비용: base_reinspect_cost = {base_cost:.2f}",
            f"- 고위험 재검사 추가 비용: high_risk_reinspect_cost = {high_risk_cost:.2f}",
            f"- 예산 용량: capacity_budget = {capacity_budget}",
        ]

        if chip_df is None or chip_df.empty:
            lines.extend(
                [
                    "",
                    "예시",
                    "- expected_defect_count = 0.42",
                    "- high_risk_ball_count = 3",
                    f"- reinspect_cost = {base_cost:.2f} + {high_risk_cost:.2f}*3 = {base_cost + high_risk_cost * 3:.2f}",
                    f"- expected_escape_cost = {fn_cost:.2f}*0.42 = {fn_cost * 0.42:.2f}",
                    (
                        f"- priority_gain = {fn_cost * 0.42:.2f} - "
                        f"{base_cost + high_risk_cost * 3:.2f} = "
                        f"{fn_cost * 0.42 - (base_cost + high_risk_cost * 3):.2f}"
                    ),
                ]
            )
            return "\n".join(lines)

        example_df = chip_df.copy()
        if "selection_rank" in example_df.columns and (example_df["selection_rank"] > 0).any():
            example_df = example_df[example_df["selection_rank"] > 0].sort_values("selection_rank")
        elif "priority_gain" in example_df.columns:
            example_df = example_df.sort_values("priority_gain", ascending=False)
        example_row = example_df.iloc[0]
        chip_row = int(example_row.get("chip_row", 0)) + 1
        chip_col = int(example_row.get("chip_col", 0)) + 1
        expected_defect_count = float(example_row.get("expected_defect_count", 0.0) or 0.0)
        chip_defect_probability = float(example_row.get("chip_defect_probability", 0.0) or 0.0)
        high_risk_ball_count = int(example_row.get("high_risk_ball_count", 0) or 0)
        reinspect_cost = float(example_row.get("reinspect_cost", 0.0) or 0.0)
        expected_escape_cost = float(example_row.get("expected_escape_cost", 0.0) or 0.0)
        priority_gain = float(example_row.get("priority_gain", 0.0) or 0.0)
        reinspect_selected = int(example_row.get("reinspect_selected", 0) or 0)
        selection_rank = int(example_row.get("selection_rank", 0) or 0)
        lines.extend(
            [
                "",
                f"실제 예시 Chip({chip_row}, {chip_col})",
                f"- expected_defect_count = {expected_defect_count:.4f}",
                f"- chip_defect_probability = {chip_defect_probability:.2%}",
                f"- high_risk_ball_count = {high_risk_ball_count}",
                (
                    f"- reinspect_cost = {base_cost:.2f} + {high_risk_cost:.2f}*{high_risk_ball_count}"
                    f" = {reinspect_cost:.4f}"
                ),
                f"- expected_escape_cost = {fn_cost:.2f}*{expected_defect_count:.4f} = {expected_escape_cost:.4f}",
                f"- priority_gain = {expected_escape_cost:.4f} - {reinspect_cost:.4f} = {priority_gain:.4f}",
                (
                    f"- 의사결정 = {'재검사 권장' if reinspect_selected == 1 else '통과 권장'}"
                    f"{f', 선택순위 {selection_rank}' if selection_rank > 0 else ''}"
                ),
            ]
        )
        return "\n".join(lines)

    def recompute_reinspection_plan(self, log_result: bool = False) -> None:
        if self.current_result is None or self.current_result.ball_df.empty or self.current_result.chip_df.empty:
            self.reinspection_plan_var.set("분석 후 재검사 최적화 결과가 여기에 표시됩니다.")
            return

        capacity_budget, base_cost, high_risk_cost = self.get_reinspection_values()
        candidates_df = build_reinspection_candidates(
            self.current_result.ball_df,
            self.current_result.chip_df,
            high_risk_threshold=self.config_data.high_risk_threshold,
            fn_cost=self.config_data.fn_cost,
            base_reinspect_cost=base_cost,
            high_risk_reinspect_cost=high_risk_cost,
        )
        plan = optimize_reinspection_plan(candidates_df, capacity_budget=capacity_budget)
        plan_df = plan.candidates_df.copy()
        current_chip_df = self.current_result.chip_df.copy()
        plan_columns = [
            "chip_row",
            "chip_col",
            "chip_defect_probability",
            "expected_defect_count",
            "high_risk_ball_count",
            "reinspect_cost",
            "expected_escape_cost",
            "priority_gain",
            "budget_weight",
            "reinspect_selected",
            "reinspect_action",
            "selection_rank",
        ]
        existing_columns = [column for column in plan_columns[2:] if column in current_chip_df.columns]
        if existing_columns:
            current_chip_df = current_chip_df.drop(columns=existing_columns)
        if not plan_df.empty:
            current_chip_df = current_chip_df.merge(plan_df[plan_columns], on=["chip_row", "chip_col"], how="left")
            current_chip_df["reinspect_selected"] = current_chip_df["reinspect_selected"].fillna(0).astype(int)
            current_chip_df["selection_rank"] = current_chip_df["selection_rank"].fillna(0).astype(int)
            current_chip_df["reinspect_action"] = current_chip_df["reinspect_action"].fillna("pass")
        self.current_result.chip_df = current_chip_df
        self.current_result.diagnostics["reinspection_summary"] = plan.summary
        self.current_result.diagnostics["reinspection_budget"] = int(capacity_budget)
        self.current_result.diagnostics["reinspection_base_cost"] = float(base_cost)
        self.current_result.diagnostics["reinspection_high_risk_cost"] = float(high_risk_cost)
        self.reinspection_plan_var.set(self.build_reinspection_plan_text(current_chip_df, plan.summary))
        self.reinspection_help_var.set(self.build_reinspection_help_text(current_chip_df))
        self.tray_canvas.set_chip_data(current_chip_df)
        if log_result:
            self.append_log(
                "[재검사 최적화] "
                f"budget={capacity_budget} base_cost={base_cost:.2f} high_risk_cost={high_risk_cost:.2f} "
                f"selected={int(plan.summary.get('selected_count', 0))} "
                f"saved={float(plan.summary.get('saved_cost', 0.0)):.2f}"
            )

    def apply_reinspection_optimization(self) -> None:
        if self.current_result is None or self.current_result.ball_df.empty:
            messagebox.showinfo("재검사 최적화", "먼저 이미지를 분석해야 합니다.")
            return
        try:
            self.get_reinspection_values()
        except ValueError as exc:
            messagebox.showerror("재검사 최적화 오류", str(exc))
            return
        self.recompute_reinspection_plan(log_result=True)

    def apply_risk_weights(self) -> None:
        if self.current_result is None or self.current_result.ball_df.empty:
            messagebox.showinfo("Weight 적용", "먼저 이미지를 분석해야 합니다.")
            return
        try:
            raw_w1, raw_w2, raw_w3 = self.get_weight_values()
            w1, w2, w3 = self.normalize_weight_values(raw_w1, raw_w2, raw_w3)
            fn_cost, fp_cost = self.get_cost_values()
            (t1_min, t1_max), (t2_min, t2_max) = self.get_threshold_search_ranges()
        except ValueError as exc:
            messagebox.showerror("Weight 오류", str(exc))
            return

        self.config_data.w1 = w1
        self.config_data.w2 = w2
        self.config_data.w3 = w3
        self.config_data.fn_cost = fn_cost
        self.config_data.fp_cost = fp_cost
        self.config_data.t1_search_min = t1_min
        self.config_data.t1_search_max = t1_max
        self.config_data.t2_search_min = t2_min
        self.config_data.t2_search_max = t2_max
        self.weight_w1_var.set(round(w1, 4))
        self.weight_w2_var.set(round(w2, 4))
        self.weight_w3_var.set(round(w3, 4))
        self.recompute_chip_grades()
        self.append_log(
            f"[Weight] 정규화 적용 raw=({raw_w1:.4f}, {raw_w2:.4f}, {raw_w3:.4f}) "
            f"-> normalized=({w1:.4f}, {w2:.4f}, {w3:.4f}), "
            f"FN Cost={fn_cost:.1f}, FP Cost={fp_cost:.1f}, "
            f"T1 Range={'미사용' if not self.use_t1_search_range_var.get() else f'({t1_min:.2f}, {t1_max:.2f})'}, "
            f"T2 Range={'미사용' if not self.use_t2_search_range_var.get() else f'({t2_min:.2f}, {t2_max:.2f})'}"
        )

    def recompute_chip_grades(self) -> None:
        if self.current_result is None:
            return

        chip_rows: list[dict[str, object]] = []
        chip_lookup = {(chip.row, chip.col): chip for chip in self.current_result.split_chips}
        for chip in self.current_result.split_chips:
            local_balls = self.current_result.ball_df[
                (self.current_result.ball_df["chip_row"] == chip.row)
                & (self.current_result.ball_df["chip_col"] == chip.col)
            ].copy()
            if local_balls.empty:
                chip.analysis_summary = "분석 결과 없음"
                chip.ball_items = []
                continue
            risk = tray_risk_score(local_balls, self.config_data, chip.final_chip.shape[:2])
            chip_rows.append(
                {
                    "tray_id": int(local_balls["tray_id"].iloc[0]) if "tray_id" in local_balls else 0,
                    "tray_path": str(local_balls["tray_path"].iloc[0]) if "tray_path" in local_balls else "",
                    "chip_row": chip.row,
                    "chip_col": chip.col,
                    "risk_score": risk,
                    "true_grade": pseudo_true_grade(risk),
                }
            )

        chip_df = pd.DataFrame(chip_rows)
        if chip_df.empty:
            self.current_result.chip_df = chip_df
            self.tray_canvas.set_chip_data(chip_df)
            self.stats_var.set(format_stats(self.current_result.ball_df, chip_df))
            self.grade_criteria_var.set(self.build_grade_criteria_text(chip_df, {}))
            self.weight_process_var.set(self.build_weight_process_text(self.current_result.ball_df, chip_df, self.current_result.split_chips, {}))
            self.statistics_tab.update_statistics(self.current_result.ball_df, chip_df, {}, self.config_data) # Added
            return

        t1, t2, threshold_diag = optimize_thresholds(
            chip_df,
            fn_cost=self.config_data.fn_cost,
            fp_cost=self.config_data.fp_cost,
            t1_range=(self.config_data.t1_search_min, self.config_data.t1_search_max),
            t2_range=(self.config_data.t2_search_min, self.config_data.t2_search_max),
        )
        chip_df["pred_grade"] = chip_df["risk_score"].apply(lambda r: grade_from_thresholds(float(r), t1, t2))
        chip_df["T1"] = t1
        chip_df["T2"] = t2
        self.current_result.chip_df = chip_df
        self.current_result.diagnostics.update(threshold_diag)
        self.current_result.diagnostics["t1"] = float(t1)
        self.current_result.diagnostics["t2"] = float(t2)
        self.current_result.diagnostics["grade_counts"] = chip_df["pred_grade"].value_counts().to_dict()

        for chip in self.current_result.split_chips:
            record = chip_df[
                (chip_df["chip_row"] == chip.row)
                & (chip_df["chip_col"] == chip.col)
            ]
            local_balls = self.current_result.ball_df[
                (self.current_result.ball_df["chip_row"] == chip.row)
                & (self.current_result.ball_df["chip_col"] == chip.col)
            ].copy()
            if record.empty:
                chip.analysis_summary = "분석 결과 없음"
                chip.ball_items = []
                continue
            avg_prob = float(local_balls["defect_prob"].mean()) if not local_balls.empty else 0.0
            high_count = int((local_balls["defect_prob"] >= self.config_data.high_risk_threshold).sum()) if not local_balls.empty else 0
            row = record.iloc[0]
            chip.analysis_summary = (
                f"Chip ({chip.row + 1}, {chip.col + 1})\n"
                f"등급: {row['pred_grade']}\n"
                f"위험도: {float(row['risk_score']):.3f}\n"
                f"평균 불량확률: {avg_prob:.1%}\n"
                f"고위험 Ball: {high_count}개"
            )
            chip.ball_items = build_ball_items(local_balls, judgment_config=self.config_data.ball_judgment)

        self.tray_canvas.set_chip_data(chip_df)
        self.split_chip_tab.set_chips(self.current_result.split_chips)
        self.split_chip_tab.set_ball_dataframe(self.current_result.ball_df)
        try:
            self.recompute_reinspection_plan()
        except ValueError as exc:
            self.reinspection_plan_var.set(f"재검사 최적화 설정 오류: {exc}")
            self.reinspection_help_var.set(self.build_reinspection_help_text(self.current_result.chip_df))
        self.statistics_tab.update_statistics(self.current_result.ball_df, self.current_result.chip_df, self.current_result.diagnostics, self.config_data) # Added
        self.stats_var.set(format_stats(self.current_result.ball_df, self.current_result.chip_df))
        self.grade_criteria_var.set(self.build_grade_criteria_text(chip_df, self.current_result.diagnostics))
        self.weight_process_var.set(
            self.build_weight_process_text(
                self.current_result.ball_df,
                self.current_result.chip_df,
                self.current_result.split_chips,
                self.current_result.diagnostics,
            )
        )

    def apply_ball_judgment_config(self, judgment_config) -> None:
        self.config_data.ball_judgment = judgment_config
        self.config_data.high_risk_threshold = judgment_config.defect_prob_defect_threshold
        self.split_chip_tab.set_judgment_config(judgment_config)
        self.append_log(
            "[Ball 기준] "
            f"warn={judgment_config.defect_prob_warning_threshold:.2f}, "
            f"defect={judgment_config.defect_prob_defect_threshold:.2f}, "
            f"high_risk={self.config_data.high_risk_threshold:.2f}, "
            f"circularity={judgment_config.circularity_defect_threshold:.2f}, "
            f"diam_abs={judgment_config.diameter_deviation_min_abs:.1f}, "
            f"diam_ratio={judgment_config.diameter_deviation_ratio:.2f}, "
            f"area_abs={judgment_config.area_deviation_min_abs:.1f}, "
            f"area_ratio={judgment_config.area_deviation_ratio:.2f}, "
            f"solidity={judgment_config.solidity_defect_threshold:.2f}, "
            f"fill={judgment_config.fill_ratio_defect_threshold:.2f}"
        )
        if self.current_result is not None:
            self.refresh_split_chip_probability_overlays()
            self.recompute_chip_grades()

    def apply_pseudo_score_config(self, pseudo_score_config: PseudoScoreConfig) -> None:
        self.config_data.pseudo_score = pseudo_score_config
        self.split_chip_tab.set_pseudo_score_config(pseudo_score_config)
        self.append_log(
            "[Pseudo Score] "
            f"area={pseudo_score_config.area_weight:.2f}, "
            f"diameter={pseudo_score_config.diameter_dev_weight:.2f}, "
            f"circularity={pseudo_score_config.circularity_weight:.2f}, "
            f"aspect={pseudo_score_config.aspect_weight:.2f}, "
            f"fill={pseudo_score_config.fill_weight:.2f}, "
            f"solidity={pseudo_score_config.solidity_weight:.2f}"
        )
        if self.current_result is None:
            return
        if self.analysis_mode_var.get() == "saved":
            self.append_log("[Pseudo Score] saved 모델 모드에서는 현재 결과에 즉시 영향이 없습니다.")
            return

        ball_df, chip_df, split_chips, diagnostics = analyze_split_chip_views(
            self.current_result.split_chips,
            self.config_data,
            tray_id=0,
            tray_path=str(self.current_result.image_path),
            model_name="rf",
            use_saved_model=False,
            pseudo_defect_ratio=self.get_fallback_ratio_percent() / 100.0,
        )
        updated_result = AnalysisResult(
            image_path=self.current_result.image_path,
            image_bgr=self.current_result.image_bgr,
            tray_bbox=self.current_result.tray_bbox,
            tray_corners=self.current_result.tray_corners,
            split_chips=split_chips,
            ball_df=ball_df,
            chip_df=chip_df,
            diagnostics=diagnostics,
        )
        self.apply_analysis_result(updated_result)

    def refresh_split_chip_ball_items(self) -> None:
        if self.current_result is None:
            return

        for chip in self.current_result.split_chips:
            local_balls = self.current_result.ball_df[
                (self.current_result.ball_df["chip_row"] == chip.row)
                & (self.current_result.ball_df["chip_col"] == chip.col)
            ].copy()
            chip.ball_items = build_ball_items(local_balls, judgment_config=self.config_data.ball_judgment)

        self.split_chip_tab.set_chips(self.current_result.split_chips)

    def refresh_split_chip_probability_overlays(self) -> None:
        if self.current_result is None:
            return
        pipeline = BallAnalysisPipeline(
            self.config_data.ball_rows,
            self.config_data.ball_cols,
            use_saved_model=self.analysis_mode_var.get() == "saved",
            pseudo_defect_ratio=self.get_fallback_ratio_percent() / 100.0,
            pseudo_score_config=self.config_data.pseudo_score,
            high_risk_threshold=self.config_data.high_risk_threshold,
            warning_threshold=self.config_data.ball_judgment.defect_prob_warning_threshold,
            defect_threshold=self.config_data.ball_judgment.defect_prob_defect_threshold,
        )
        for chip in self.current_result.split_chips:
            local_balls = self.current_result.ball_df[
                (self.current_result.ball_df["chip_row"] == chip.row)
                & (self.current_result.ball_df["chip_col"] == chip.col)
            ].copy()
            if chip.final_chip is None or local_balls.empty:
                continue
            chip.ball_probability_overlay = pipeline._draw_probability_overlay(chip.final_chip.copy(), local_balls)

    def build_tray_defect_overlay_points(self) -> list[tuple[int, int, float]]:
        if self.current_result is None or self.current_result.ball_df.empty:
            return []

        chip_map = {(chip.row, chip.col): chip for chip in self.current_result.split_chips}
        points: list[tuple[int, int, float]] = []
        warning_threshold = self.config_data.ball_judgment.defect_prob_warning_threshold
        risky = self.current_result.ball_df[
            self.current_result.ball_df["defect_prob"] >= warning_threshold
        ]
        for _, row in risky.iterrows():
            chip_key = (int(row["chip_row"]), int(row["chip_col"]))
            chip = chip_map.get(chip_key)
            if chip is None or chip.final_chip is None:
                continue
            h, w = chip.final_chip.shape[:2]
            src = np.array(
                [[[float(row["cx"]), float(row["cy"])]]],
                dtype=np.float32,
            )
            dst = np.array(
                [
                    [0.0, 0.0],
                    [float(w - 1), 0.0],
                    [0.0, float(h - 1)],
                    [float(w - 1), float(h - 1)],
                ],
                dtype=np.float32,
            )
            chip_corners = np.array(chip.corners, dtype=np.float32)
            matrix = cv2.getPerspectiveTransform(dst, chip_corners)
            mapped = cv2.perspectiveTransform(src, matrix)[0, 0]
            points.append((int(round(float(mapped[0]))), int(round(float(mapped[1]))), float(row["defect_prob"])))
        return points

    def on_chip_clicked(self, row: int, col: int) -> None:
        if self.current_result is None:
            return
        center_x, center_y = interpolate_chip_center(
            self.current_result.tray_corners,
            row,
            col,
            self.config_data.chip_rows,
            self.config_data.chip_cols,
        )
        self.image_canvas.center_on(center_x, center_y)

        chip = self.current_result.chip_df[
            (self.current_result.chip_df["chip_row"] == row) & (self.current_result.chip_df["chip_col"] == col)
        ]
        balls = self.current_result.ball_df[
            (self.current_result.ball_df["chip_row"] == row) & (self.current_result.ball_df["chip_col"] == col)
        ]
        if chip.empty:
            self.selected_chip_var.set(f"Chip ({row + 1}, {col + 1}): 분석 데이터 없음")
            self.selected_chip_grade_process_var.set(f"Chip ({row + 1}, {col + 1})의 계산 가능한 분석 데이터가 없습니다.")
            return
        chip_record = chip.iloc[0].to_dict()
        risk = float(chip_record["risk_score"])
        grade = str(chip_record["pred_grade"])
        high = int((balls["defect_prob"] >= self.config_data.high_risk_threshold).sum()) if not balls.empty else 0
        avg_prob = float(balls["defect_prob"].mean()) if not balls.empty else 0.0
        reinspect_flag = int(chip_record.get("reinspect_selected", 0) or 0)
        reinspect_text = "재검사 권장" if reinspect_flag == 1 else "통과 권장"
        self.selected_chip_var.set(
            f"Chip ({row + 1}, {col + 1}) | 등급 {grade} | 위험도 {risk:.3f} | 평균 불량확률 {avg_prob:.1%} | 고위험 Ball {high}개 | {reinspect_text}"
        )
        self.selected_chip_grade_process_var.set(self.build_selected_chip_grade_process_text(row, col))

    def on_chip_double_clicked(self, row: int, col: int) -> None:
        if self.current_result is None:
            return
        self.center_tabs.select(2)
        self.split_chip_tab.select_chip_by_position(row, col)

    def refresh_model_status(self) -> None:
        model_path = BallDefectPredictor.MODEL_PATH
        fallback_ratio = self.get_fallback_ratio_percent()
        if model_path.exists():
            self.model_status_var.set(
                "저장 학습 결과 있음\n"
                f"- 경로: {model_path}\n"
                f"- 현재 선택 모드: {'학습결과 사용' if self.analysis_mode_var.get() == 'saved' else 'Fallback 사용'}"
            )
            return
        self.model_status_var.set(
            "저장 학습 결과 없음\n"
            f"- 현재 선택 모드: {'학습결과 사용' if self.analysis_mode_var.get() == 'saved' else 'Fallback 사용'}\n"
            f"- Fallback 불량 비율: {fallback_ratio:.0f}%"
        )

    def build_grade_criteria_text(
        self,
        chip_df: pd.DataFrame | None = None,
        diagnostics: dict[str, object] | None = None,
    ) -> str:
        use_t1_search = getattr(self, "use_t1_search_range_var", None)
        use_t2_search = getattr(self, "use_t2_search_range_var", None)
        use_t1_search_enabled = bool(use_t1_search.get()) if use_t1_search is not None else True
        use_t2_search_enabled = bool(use_t2_search.get()) if use_t2_search is not None else True
        # t1 = 0.33
        # t2 = 0.66
        # tp = 0
        # tn = 0
        # fp = 0
        # fn = 0
        # cost = 0.0
        # if chip_df is not None and not chip_df.empty:
        #     if "T1" in chip_df.columns:
        #         t1 = float(chip_df["T1"].iloc[0])
        #     if "T2" in chip_df.columns:
        #         t2 = float(chip_df["T2"].iloc[0])
        # if diagnostics is not None:
        #     tp = int(diagnostics.get("tp", 0) or 0)
        #     tn = int(diagnostics.get("tn", 0) or 0)
        #     fp = int(diagnostics.get("fp", 0) or 0)
        #     fn = int(diagnostics.get("fn", 0) or 0)
        #     cost = float(diagnostics.get("cost", 0.0) or 0.0)
        # fn_cost = float(diagnostics.get("fn_cost", self.config_data.fn_cost) if diagnostics is not None else self.config_data.fn_cost)
        # fp_cost = float(diagnostics.get("fp_cost", self.config_data.fp_cost) if diagnostics is not None else self.config_data.fp_cost)
        return (
            "계산 기준\n"
            f"- Risk Score = W1*Pt + W2*Nh + W3*Cc\n"
            "- Pt: Ball 평균 불량확률\n"
            "- Nh: 고위험 Ball 비중\n"
            "- Cc: 불량 Ball 집중도\n"
            f"- T1 탐색 범위: {'미사용(0.000 ~ 1.000 전체 탐색)' if not use_t1_search_enabled else f'{self.config_data.t1_search_min:.3f} ~ {self.config_data.t1_search_max:.3f}'}\n"
            f"- T2 탐색 범위: {'미사용(0.000 ~ 1.000 전체 탐색)' if not use_t2_search_enabled else f'{self.config_data.t2_search_min:.3f} ~ {self.config_data.t2_search_max:.3f}'}\n"
            f"- A: Risk < T1\n"
            f"- B: T1 <= Risk < T2\n"
            f"- C: T2 <= Risk\n"
            f"- Cost = (FN Cost)*FN + (FP Cost)*FP"
        )

    def build_weight_process_text(
        self,
        ball_df: pd.DataFrame,
        chip_df: pd.DataFrame,
        split_chips: list[SplitChipView],
        diagnostics: dict[str, object] | None = None,
    ) -> str:
        if ball_df.empty or chip_df.empty:
            return "분석 후 Weight 적용 결과가 여기에 표시됩니다."

        chip_map = {(chip.row, chip.col): chip for chip in split_chips}
        pt_values: list[float] = []
        nh_values: list[float] = []
        cc_values: list[float] = []
        risk_values: list[float] = []

        for _, chip_row in chip_df.iterrows():
            row = int(chip_row["chip_row"])
            col = int(chip_row["chip_col"])
            chip_key = (row, col) # Defined chip_key here
            chip = chip_map.get(chip_key)
            if chip is None or chip.final_chip is None:
                continue
            local_balls = ball_df[
                (ball_df["chip_row"] == row)
                & (ball_df["chip_col"] == col)
            ]
            if local_balls.empty:
                continue
            pt = float(local_balls["defect_prob"].mean())
            nh = float((local_balls["defect_prob"] >= self.config_data.high_risk_threshold).sum()) / max(len(local_balls), 1)
            risk = float(chip_row["risk_score"])
            if self.config_data.w3 > 0:
                cc = (risk - self.config_data.w1 * pt - self.config_data.w2 * nh) / self.config_data.w3
            else:
                cc = 0.0
            pt_values.append(pt)
            nh_values.append(nh)
            cc_values.append(cc)
            risk_values.append(risk)

        tp = int(diagnostics.get("tp", 0) or 0) if diagnostics else 0
        tn = int(diagnostics.get("tn", 0) or 0) if diagnostics else 0
        fp = int(diagnostics.get("fp", 0) or 0) if diagnostics else 0
        fn = int(diagnostics.get("fn", 0) or 0) if diagnostics else 0
        cost = float(diagnostics.get("cost", 0.0) or 0.0) if diagnostics else 0.0
        t1 = float(diagnostics.get("t1", chip_df["T1"].iloc[0]) if diagnostics else chip_df["T1"].iloc[0])
        t2 = float(diagnostics.get("t2", chip_df["T2"].iloc[0]) if diagnostics else chip_df["T2"].iloc[0])
        fn_cost = float(diagnostics.get("fn_cost", self.config_data.fn_cost) if diagnostics else self.config_data.fn_cost)
        fp_cost = float(diagnostics.get("fp_cost", self.config_data.fp_cost) if diagnostics else self.config_data.fp_cost)

        return (
            "계산 과정\n"
            f"1) avg defect_prob={float(ball_df['defect_prob'].mean()):.2%}, balls={len(ball_df)}\n"
            f"2) Pt={np.mean(pt_values) if pt_values else 0.0:.3f}, "
            f"Nh={np.mean(nh_values) if nh_values else 0.0:.3f}, "
            f"Cc={np.mean(cc_values) if cc_values else 0.0:.3f}\n"
            f"3) avg Risk={np.mean(risk_values) if risk_values else 0.0:.3f}\n"
            f"4) TP={tp}, TN={tn}, FP={fp}, FN={fn}\n"
            f"5) Cost = {fn_cost:.1f}*FN + {fp_cost:.1f}*FP = {cost:.1f}\n"
            f"6) 최적 T1={t1:.3f}, 최적 T2={t2:.3f}\n"
            f"7) Chip 등급 A={int((chip_df['pred_grade'] == 'A').sum())}, "
            f"B={int((chip_df['pred_grade'] == 'B').sum())}, "
            f"C={int((chip_df['pred_grade'] == 'C').sum())}"
        )

    def build_selected_chip_grade_process_text(self, row: int, col: int) -> str:
        if self.current_result is None or self.current_result.ball_df.empty or self.current_result.chip_df.empty:
            return "분석 후 Chip을 클릭하면 등급 계산 과정이 표시됩니다."

        chip_df = self.current_result.chip_df
        ball_df = self.current_result.ball_df
        chip = chip_df[
            (chip_df["chip_row"] == row) & (chip_df["chip_col"] == col)
        ]
        local_balls = ball_df[
            (ball_df["chip_row"] == row) & (ball_df["chip_col"] == col)
        ].copy()
        if chip.empty or local_balls.empty:
            return f"Chip ({row + 1}, {col + 1})의 계산 가능한 데이터가 없습니다."

        chip_row = chip.iloc[0]
        risk = float(chip_row["risk_score"])
        grade = str(chip_row["pred_grade"])
        t1 = float(chip_row["T1"]) if "T1" in chip_row else float(self.current_result.diagnostics.get("t1", 0.0))
        t2 = float(chip_row["T2"]) if "T2" in chip_row else float(self.current_result.diagnostics.get("t2", 0.0))
        diagnostics = self.current_result.diagnostics
        pt = float(local_balls["defect_prob"].mean())
        nh = float((local_balls["defect_prob"] >= self.config_data.high_risk_threshold).sum()) / max(len(local_balls), 1)
        if self.config_data.w3 > 0.0:
            cc = (risk - self.config_data.w1 * pt - self.config_data.w2 * nh) / self.config_data.w3
        else:
            cc = 0.0
        high_count = int((local_balls["defect_prob"] >= self.config_data.high_risk_threshold).sum())
        avg_prob = float(local_balls["defect_prob"].mean())
        min_prob = float(local_balls["defect_prob"].min())
        max_prob = float(local_balls["defect_prob"].max())
        feature_means = {
            "area": float(local_balls["area"].mean()) if "area" in local_balls else 0.0,
            "diameter": float(local_balls["diameter"].mean()) if "diameter" in local_balls else 0.0,
            "circularity": float(local_balls["circularity"].mean()) if "circularity" in local_balls else 0.0,
            "mean_intensity": float(local_balls["mean_intensity"].mean()) if "mean_intensity" in local_balls else 0.0,
            "std_intensity": float(local_balls["std_intensity"].mean()) if "std_intensity" in local_balls else 0.0,
            "aspect_ratio": float(local_balls["aspect_ratio"].mean()) if "aspect_ratio" in local_balls else 0.0,
            "fill_ratio": float(local_balls["fill_ratio"].mean()) if "fill_ratio" in local_balls else 0.0,
            "solidity": float(local_balls["solidity"].mean()) if "solidity" in local_balls else 0.0,
            "diameter_deviation": float(local_balls["diameter_deviation"].mean()) if "diameter_deviation" in local_balls else 0.0,
        }
        mode = str(self.current_result.diagnostics.get("mode", "unknown"))
        model_name = str(self.current_result.diagnostics.get("model_name", "unknown"))
        defect_prob_lines = [
            "defect_prob 계산",
            f"- 모드: {mode}",
            f"- 모델: {model_name}",
        ]
        if mode == "saved":
            defect_prob_lines.extend(
                [
                    "- 저장된 학습 모델의 predict_proba 결과를 사용",
                    "- 입력 feature: area, diameter, circularity, mean/std intensity,",
                    "  aspect_ratio, fill_ratio, solidity, diameter_deviation",
                ]
            )
        else:
            pseudo_cfg = self.config_data.pseudo_score
            pseudo_ratio = self.get_fallback_ratio_percent() / 100.0
            defect_prob_lines.extend(
                [
                    "- Pseudo Score로 pseudo label 생성 후 확률 모델 학습",
                    (
                        f"- pseudo_score = {pseudo_cfg.area_weight:.2f}*area_z"
                    ),
                    (
                        f"               + {pseudo_cfg.diameter_dev_weight:.2f}*diameter_dev_z"
                    ),
                    (
                        f"               + {pseudo_cfg.circularity_weight:.2f}*circularity_bad"
                    ),
                    (
                        f"               + {pseudo_cfg.aspect_weight:.2f}*aspect_bad"
                    ),
                    (
                        f"               + {pseudo_cfg.fill_weight:.2f}*fill_bad"
                    ),
                    (
                        f"               + {pseudo_cfg.solidity_weight:.2f}*solidity_bad"
                    ),
                    f"- 상위 {pseudo_ratio:.1%} Ball을 pseudo defect로 간주",
                    "- 그 pseudo label을 이용해 RF/LR이 defect_prob를 예측",
                ]
            )
        defect_prob_lines.extend(
            [
                f"- 선택 Chip 내 평균 defect_prob = {avg_prob:.4f}",
                f"- 선택 Chip 내 최소/최대 defect_prob = {min_prob:.4f} / {max_prob:.4f}",
            ]
        )
        t1_search_min = float(diagnostics.get("t1_search_min", self.config_data.t1_search_min) or self.config_data.t1_search_min)
        t1_search_max = float(diagnostics.get("t1_search_max", self.config_data.t1_search_max) or self.config_data.t1_search_max)
        t2_search_min = float(diagnostics.get("t2_search_min", self.config_data.t2_search_min) or self.config_data.t2_search_min)
        t2_search_max = float(diagnostics.get("t2_search_max", self.config_data.t2_search_max) or self.config_data.t2_search_max)
        fn_cost = float(diagnostics.get("fn_cost", self.config_data.fn_cost) or self.config_data.fn_cost)
        fp_cost = float(diagnostics.get("fp_cost", self.config_data.fp_cost) or self.config_data.fp_cost)
        tp = int(diagnostics.get("tp", 0) or 0)
        tn = int(diagnostics.get("tn", 0) or 0)
        fp = int(diagnostics.get("fp", 0) or 0)
        fn = int(diagnostics.get("fn", 0) or 0)
        cost = float(diagnostics.get("cost", 0.0) or 0.0)
        reinspect_selected = int(chip_row.get("reinspect_selected", 0) or 0)
        selection_rank = int(chip_row.get("selection_rank", 0) or 0)
        chip_defect_probability = float(chip_row.get("chip_defect_probability", 0.0) or 0.0)
        expected_defect_count = float(chip_row.get("expected_defect_count", 0.0) or 0.0)
        reinspect_cost = float(chip_row.get("reinspect_cost", 0.0) or 0.0)
        expected_escape_cost = float(chip_row.get("expected_escape_cost", 0.0) or 0.0)
        priority_gain = float(chip_row.get("priority_gain", 0.0) or 0.0)
        grade_rule = (
            f"Risk < T1 이므로 A"
            if risk < t1
            else f"T1 <= Risk < T2 이므로 B"
            if risk < t2
            else f"Risk >= T2 이므로 C"
        )
        return (
            f"Chip ({row + 1}, {col + 1}) 등급 계산\n"
            f"1) Ball 수 = {len(local_balls)}\n"
            "2) Ball feature 평균값\n"
            f"   - 면적(area) = {feature_means['area']:.4f}\n"
            f"   - 지름(diameter) = {feature_means['diameter']:.4f}\n"
            f"   - 원형도(circularity) = {feature_means['circularity']:.4f}\n"
            f"   - 평균 강도(mean_intensity) = {feature_means['mean_intensity']:.4f}\n"
            f"   - 표준 강도(std_intensity) = {feature_means['std_intensity']:.4f}\n"
            f"   - 종횡비(aspect_ratio) = {feature_means['aspect_ratio']:.4f}\n"
            f"   - 채움 비율(fill_ratio) = {feature_means['fill_ratio']:.4f}\n"
            f"   - 고체성(solidity) = {feature_means['solidity']:.4f}\n"
            f"   - 지름 편차(diameter_deviation) = {feature_means['diameter_deviation']:.4f}\n"
            f"3) " + "\n   ".join(defect_prob_lines) + "\n"
            f"4) Pt = 평균 defect_prob = {pt:.4f}\n"
            f"5) Nh = 고위험 Ball 비율 = {high_count}/{len(local_balls)} = {nh:.4f}\n"
            f"6) Cc = 불량 Ball 집중도 = {cc:.4f}\n"
            f"7) Risk = W1*Pt + W2*Nh + W3*Cc\n"
            f"   = {self.config_data.w1:.4f}*{pt:.4f} + {self.config_data.w2:.4f}*{nh:.4f} + {self.config_data.w3:.4f}*{cc:.4f}\n"
            f"   = {risk:.4f}\n"
            "8) T1/T2 계산 과정\n"
            f"   - 탐색 범위: T1={t1_search_min:.4f} ~ {t1_search_max:.4f}, T2={t2_search_min:.4f} ~ {t2_search_max:.4f}\n"
            f"   - 비용 함수: Cost = {fn_cost:.1f}*FN + {fp_cost:.1f}*FP\n"
            f"   - 선택된 최적값: T1={t1:.4f}, T2={t2:.4f}\n"
            f"   - 최적화 결과: TP={tp}, TN={tn}, FP={fp}, FN={fn}, Cost={cost:.4f}\n"
            "   - 현재 Chip은 계산된 Risk를 이 T1/T2에 대입해 등급 결정\n"
            f"9) 등급 기준: T1={t1:.4f}, T2={t2:.4f}\n"
            f"10) 최종 등급 = {grade} ({grade_rule})\n"
            "11) 재검사 최적화\n"
            f"   - 칩 결함 발생률(chip_defect_probability) = {chip_defect_probability:.2%}\n"
            f"   - 기대 불량 Ball 수(expected_defect_count) = {expected_defect_count:.3f}\n"
            f"   - 재검사 비용(reinspect_cost) = {reinspect_cost:.3f}\n"
            f"   - 미검시 예상 손실(expected_escape_cost) = {expected_escape_cost:.3f}\n"
            f"   - 순이익(priority_gain) = {priority_gain:.3f}\n"
            f"   - 재검사 의사결정 = {'재검사 권장' if reinspect_selected == 1 else '통과 권장'}"
            f"{f' (선택 순위 {selection_rank})' if selection_rank > 0 else ''}"
        )

    def get_fallback_ratio_percent(self) -> float:
        try:
            value = float(self.fallback_ratio_var.get())
        except (tk.TclError, ValueError):
            value = 1.0
        value = min(max(value, 1.0), 50.0)
        if self.fallback_ratio_var.get() != value:
            self.fallback_ratio_var.set(value)
        return value

    def clear_training_candidates(self) -> None:
        self.training_candidates = self.training_data_service.clear_candidates()
        self.training_tab.clear()

    def load_training_candidates(self) -> None:
        if self.current_result is None or self.current_result.ball_df.empty:
            messagebox.showinfo("후보 생성", "먼저 이미지를 분석해야 합니다.")
            return

        self.training_candidates, strategy_text = self.training_data_service.build_candidates(
            self.current_result.image_path,
            self.current_result.split_chips,
            self.current_result.ball_df,
        )
        for candidate in self.training_candidates:
            if not candidate.has_saved_label:
                self.training_data_service.save_training_label(
                    candidate,
                    candidate.existing_label,
                    self.current_result.image_path,
                )
                candidate.has_saved_label = True
        self.training_tab.set_candidates(
            [
                self.training_data_service.format_candidate(candidate, index)
                for index, candidate in enumerate(self.training_candidates)
            ]
        )

        labeled_count = sum(1 for candidate in self.training_candidates if candidate.existing_label)
        self.training_tab.set_status(
            f"후보 {len(self.training_candidates)}개 로드됨\n"
            f"- 기준: {strategy_text}\n"
            f"- 학습데이터 반영: {labeled_count}개"
        )
        if self.training_candidates:
            self.training_tab.select_index(0)
            self.on_training_candidate_index_selected(0)

    def on_training_candidate_index_selected(self, index: int) -> None:
        if index < 0 or index >= len(self.training_candidates):
            self.training_tab.set_detail("분석 후 후보를 불러오면 Ball 상세가 표시됩니다.", None)
            return
        candidate = self.training_candidates[index]
        preview, guide_center, guide_radius = self.training_data_service.build_candidate_preview_context(candidate)
        self.training_tab.set_selected_label(candidate.existing_label or "hold")
        self.training_tab.set_detail(
            self.training_data_service.build_candidate_detail(candidate, self.config_data.ball_judgment),
            preview,
            guide_center,
            guide_radius,
        )

    def label_training_candidate(self, label: str) -> None:
        selected = self.training_tab.listbox.curselection()
        if not selected or selected[0] >= len(self.training_candidates):
            messagebox.showinfo("라벨 저장", "라벨링할 Ball 후보를 선택하세요.")
            return
        candidate = self.training_candidates[selected[0]]
        if self.current_result is None:
            messagebox.showinfo("라벨 저장", "먼저 이미지를 분석해야 합니다.")
            return
        self.training_data_service.save_training_label(candidate, label, self.current_result.image_path)
        candidate.existing_label = label
        self.training_tab.set_candidates(
            [
                self.training_data_service.format_candidate(item, index)
                for index, item in enumerate(self.training_candidates)
            ]
        )
        self.training_tab.select_index(selected[0])
        self.training_tab.set_selected_label(label)
        self.on_training_candidate_index_selected(selected[0])
        labeled_count = sum(1 for item in self.training_candidates if item.existing_label)
        self.training_tab.set_status(
            f"후보 {len(self.training_candidates)}개 로드됨\n"
            "- 기준: 대표성 기반 후보 선택\n"
            f"- 학습데이터 반영: {labeled_count}개"
        )
        self.append_log(f"[학습데이터] {candidate.candidate_id} -> {label}")

    def train_supervised_model(self, model_name: str) -> None:
        labels_df = self.training_data_service.load_training_labels()
        if labels_df.empty:
            messagebox.showinfo("학습 실행", "저장된 학습 라벨이 없습니다.")
            return

        predictor = BallDefectPredictor(use_saved_model=False)
        try:
            diagnostics = predictor.train_supervised_model(labels_df, model_name=model_name)
        except ValueError as exc:
            messagebox.showerror("학습 오류", str(exc))
            return
        except Exception as exc:
            messagebox.showerror("학습 오류", f"모델 학습 중 오류가 발생했습니다.\n{exc}")
            return

        good_rows = int((labels_df["user_label"] == "good").sum()) if "user_label" in labels_df else 0
        defect_rows = int((labels_df["user_label"] == "defect").sum()) if "user_label" in labels_df else 0
        hold_rows = int((labels_df["user_label"] == "hold").sum()) if "user_label" in labels_df else 0
        self.training_tab.set_status(
            "학습 완료\n"
            f"- 모델: {model_name}\n"
            f"- 양품: {good_rows}개\n"
            f"- 불량: {defect_rows}개\n"
            f"- 보류: {hold_rows}개\n"
            f"- 저장 경로: {diagnostics['model_path']}"
        )
        self.refresh_model_status()
        self.append_log(
            f"[학습] model={model_name} rows={diagnostics['label_rows']} "
            f"good={diagnostics['good_rows']} defect={diagnostics['defect_rows']} "
            f"path={diagnostics['model_path']}"
        )
        messagebox.showinfo(
            "학습 완료",
            f"{model_name} 모델 학습을 완료했습니다.\n저장 경로: {diagnostics['model_path']}",
        )

def main() -> None:
    app = TrayInspectionApp()
    app.mainloop()


if __name__ == "__main__":
    main()
