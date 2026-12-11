from __future__ import annotations

import shutil
import threading
import tkinter as tk
from datetime import datetime
from importlib import import_module
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Callable

import cv2
import numpy as np
import pandas as pd

_corner_detector = import_module("02_chip_corner_detector")
CornerDetectorConfig = _corner_detector.CornerDetectorConfig

_chip_splitter = import_module("03_chip_splitter")
chip_rectify_transform = _chip_splitter.chip_rectify_transform
clamp_bounds = _chip_splitter.clamp_bounds
detect_chip_corners = _chip_splitter.detect_chip_corners
get_chip_center_ratios = _chip_splitter.get_chip_center_ratios
interpolate_chip_center = _chip_splitter.interpolate_chip_center

_ball_analysis = import_module("04_ball_analysis")
BallFeatureExtractor = _ball_analysis.BallFeatureExtractor

_pipeline = import_module("05_tray_ball_analysis_pipeline")
Config = _pipeline.Config
detect_tray_corners = _pipeline.detect_tray_corners
detect_tray_roi = _pipeline.detect_tray_roi
load_images = _pipeline.load_images

_gui_utils = import_module("08_gui_utils")
bgr_to_photo = _gui_utils.bgr_to_photo

ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_DATAS_DIR = ROOT_DIR / "datas"
DEFAULT_OUTPUTS_DIR = ROOT_DIR / "outputs"
DISPLAY_SIZE = 300
DEFECT_TYPE_OPTIONS = (
    "미납/얇음",
    "부풀음",
    "눌림",
    "일그러짐",
    "축소",
    "오염/이물",
    "기타",
)


def discover_metadata_dirs(base_dir: Path) -> list[Path]:
    if not base_dir.is_dir():
        return []
    found: list[Path] = []
    for path in sorted(base_dir.iterdir()):
        if path.is_dir() and (path / "balls_metadata.csv").exists():
            found.append(path)
    return found


def resolve_ball_image_path(selected_dir: Path, row: pd.Series) -> Path | None:
    raw_str = str(row.get("file_path", "") or "").strip()
    status = str(row.get("status", "defect") or "defect").strip()
    filename = Path(raw_str).name if raw_str else ""

    candidates: list[Path] = []
    if filename:
        candidates.append(selected_dir / status / filename)
        candidates.append(selected_dir / filename)
    if raw_str:
        raw_path = Path(raw_str)
        if raw_path.is_absolute():
            candidates.append(raw_path)
        else:
            candidates.append(ROOT_DIR / raw_path)
            candidates.append(selected_dir / raw_path)

    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def build_ball_keys_series(df: pd.DataFrame) -> pd.Series:
    stems = df["tray_image"].astype(str).map(lambda s: Path(s).stem)
    cr = df["chip_row"].astype(int).map(lambda v: f"{v:02d}")
    cc = df["chip_col"].astype(int).map(lambda v: f"{v:02d}")
    br = df["ball_row"].astype(int).map(lambda v: f"{v:02d}")
    bc = df["ball_col"].astype(int).map(lambda v: f"{v:02d}")
    return stems + "_c" + cr + "_" + cc + "_b" + br + "_" + bc


def compute_shadow_metrics(image_bgr: np.ndarray) -> dict[str, float]:
    """
    Measure lower shadow strength below the ball.
    Normal 3D solder balls cast a dark shadow underneath (high positive shadow_contrast).
    Flat/missing-solder balls have no shadow underneath (near 0 or negative shadow_contrast).
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr
    h, w = gray.shape[:2]
    top_band = gray[: max(1, int(round(h * 0.18))), :]
    left_band = gray[:, : max(1, int(round(w * 0.15)))]
    right_band = gray[:, min(w - 1, int(round(w * 0.85))) :]
    top_bg = float(np.median(top_band)) if top_band.size else 100.0
    side_concat = np.concatenate([left_band.ravel(), right_band.ravel()])
    side_bg = float(np.median(side_concat)) if side_concat.size else top_bg
    bg = (top_bg + side_bg) * 0.5

    y_start = min(h - 1, int(round(h * 0.65)))
    x_start = int(round(w * 0.20))
    x_end = max(x_start + 1, int(round(w * 0.80)))
    lower_band = gray[y_start:, x_start:x_end]
    if lower_band.size == 0:
        return {"bg_intensity": bg, "lower_p15": bg, "shadow_contrast": 0.0}

    lower_p15 = float(np.percentile(lower_band, 15))
    shadow_contrast = bg - lower_p15
    return {
        "bg_intensity": bg,
        "lower_p15": lower_p15,
        "shadow_contrast": shadow_contrast,
    }


def render_ball_views(
    image_bgr: np.ndarray,
    row: pd.Series,
    ref_diameter: float,
    display_size: int = DISPLAY_SIZE,
    show_ref_circle: bool = True,
    show_eq_circle: bool = True,
    show_contour: bool = True,
    show_crosshair: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    h, w = image_bgr.shape[:2]
    scale = display_size / max(h, w, 1)
    out_w = max(1, int(round(w * scale)))
    out_h = max(1, int(round(h * scale)))

    raw_up = cv2.resize(image_bgr, (out_w, out_h), interpolation=cv2.INTER_CUBIC)
    overlay_up = raw_up.copy()

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    extractor = BallFeatureExtractor()
    _mask, contour = extractor._segment_ball(gray)

    center_x = w * 0.5
    center_y = h * 0.5
    if "cx" in row and "x1" in row and "cy" in row and "y1" in row:
        try:
            center_x = float(row["cx"]) - float(row["x1"]) + 0.5
            center_y = float(row["cy"]) - float(row["y1"]) + 0.5
        except (TypeError, ValueError):
            pass

    if contour is not None:
        moments = cv2.moments(contour)
        if abs(moments["m00"]) > 1e-6:
            center_x = moments["m10"] / moments["m00"] + 0.5
            center_y = moments["m01"] / moments["m00"] + 0.5

    eq_diameter = float(row.get("diameter", 0.0) or 0.0)
    if eq_diameter <= 0.0 and contour is not None:
        area = float(cv2.contourArea(contour))
        eq_diameter = float(np.sqrt((4.0 * area) / np.pi)) if area > 0.0 else 0.0

    cx_up = int(round(center_x * scale))
    cy_up = int(round(center_y * scale))

    if show_contour and contour is not None:
        scaled_pts = np.round((contour.astype(np.float32) + 0.5) * scale).astype(np.int32)
        cv2.drawContours(overlay_up, [scaled_pts], -1, (0, 220, 0), 1, cv2.LINE_AA)

    if show_eq_circle and eq_diameter > 0.0:
        eq_radius_up = max(1, int(round((eq_diameter * 0.5) * scale)))
        cv2.circle(overlay_up, (cx_up, cy_up), eq_radius_up, (0, 230, 255), 1, cv2.LINE_AA)

    if show_ref_circle and ref_diameter > 0.0:
        ref_radius_up = max(1, int(round((ref_diameter * 0.5) * scale)))
        cv2.circle(overlay_up, (cx_up, cy_up), ref_radius_up, (40, 60, 255), 1, cv2.LINE_AA)

    if show_crosshair:
        arm = 6
        cv2.line(overlay_up, (cx_up - arm, cy_up), (cx_up + arm, cy_up), (255, 220, 0), 1, cv2.LINE_AA)
        cv2.line(overlay_up, (cx_up, cy_up - arm), (cx_up, cy_up + arm), (255, 220, 0), 1, cv2.LINE_AA)

    swell_px = eq_diameter - ref_diameter if ref_diameter > 0.0 else 0.0
    swell_pct = (swell_px / ref_diameter * 100.0) if ref_diameter > 0.0 else 0.0
    circularity = float(row.get("circularity", 0.0) or 0.0)
    distortion_pct = max(0.0, (1.0 - circularity) * 100.0)
    shadow = compute_shadow_metrics(image_bgr)

    metrics = {
        "eq_diameter": eq_diameter,
        "ref_diameter": ref_diameter,
        "swell_px": swell_px,
        "swell_pct": swell_pct,
        "distortion_pct": distortion_pct,
        "shadow_contrast": shadow["shadow_contrast"],
        "lower_p15": shadow["lower_p15"],
        "bg_intensity": shadow["bg_intensity"],
    }
    return raw_up, overlay_up, metrics


class TrayGeometryMapper:
    """Maps original tray pixel coordinates <-> (chip_row, chip_col, ball_row, ball_col)."""

    def __init__(self, image_bgr: np.ndarray, chip_rows: int = 15, chip_cols: int = 8) -> None:
        self.image_bgr = image_bgr
        self.chip_rows = chip_rows
        self.chip_cols = chip_cols
        self.cfg = CornerDetectorConfig()

        _roi, tray_bbox = detect_tray_roi(image_bgr)
        self.tray_corners = detect_tray_corners(image_bgr, tray_bbox)

        h, w = image_bgr.shape[:2]
        row_ratios, col_ratios = get_chip_center_ratios(self.tray_corners, chip_rows, chip_cols)
        row_step = abs(row_ratios[1] - row_ratios[0]) if len(row_ratios) >= 2 else self.cfg.chip_h / max(h, 1)
        col_step = abs(col_ratios[1] - col_ratios[0]) if len(col_ratios) >= 2 else self.cfg.chip_w / max(w, 1)
        tl, tr, bl, br = [np.array(pt, dtype=np.float32) for pt in self.tray_corners]
        avg_w = float((np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) * 0.5)
        avg_h = float((np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) * 0.5)
        self.pad_x = max(10, int(round(max(0.0, col_step * avg_w - self.cfg.chip_w) * 0.6)))
        self.pad_y = max(10, int(round(max(0.0, row_step * avg_h - self.cfg.chip_h) * 0.6)))

        self.chip_centers: dict[tuple[int, int], tuple[float, float]] = {}
        for r in range(chip_rows):
            for c in range(chip_cols):
                self.chip_centers[(r, c)] = interpolate_chip_center(self.tray_corners, r, c, chip_rows, chip_cols)

        self._chip_transform_cache: dict[tuple[int, int], tuple[int, int, np.ndarray]] = {}

    def _get_chip_transform(self, chip_r0: int, chip_c0: int) -> tuple[int, int, np.ndarray]:
        cached = self._chip_transform_cache.get((chip_r0, chip_c0))
        if cached is not None:
            return cached

        h, w = self.image_bgr.shape[:2]
        cx, cy = self.chip_centers[(chip_r0, chip_c0)]
        x1 = int(round(cx - self.cfg.chip_w / 2 - self.pad_x))
        y1 = int(round(cy - self.cfg.chip_h / 2 - self.pad_y))
        x2 = int(round(cx + self.cfg.chip_w / 2 + self.pad_x))
        y2 = int(round(cy + self.cfg.chip_h / 2 + self.pad_y))
        left, top, right, bottom = clamp_bounds(x1, y1, x2, y2, w, h)
        tray_crop = self.image_bgr[top:bottom, left:right].copy()
        local_corners, _overlay, _results = detect_chip_corners(tray_crop)
        matrix, _size = chip_rectify_transform(local_corners)
        result = (left, top, matrix)
        self._chip_transform_cache[(chip_r0, chip_c0)] = result
        return result

    def locate_point(self, orig_x: float, orig_y: float) -> tuple[int, int, float, float]:
        best_chip = min(
            self.chip_centers.items(),
            key=lambda kv: (kv[1][0] - orig_x) ** 2 + (kv[1][1] - orig_y) ** 2,
        )[0]
        chip_r0, chip_c0 = best_chip

        try:
            left, top, matrix = self._get_chip_transform(chip_r0, chip_c0)
            src_pt = np.array([[[orig_x - left, orig_y - top]]], dtype=np.float32)
            dst_pt = cv2.perspectiveTransform(src_pt, matrix)[0, 0]
            rect_x, rect_y = float(dst_pt[0]), float(dst_pt[1])
        except Exception:
            cx, cy = self.chip_centers[(chip_r0, chip_c0)]
            rect_x = orig_x - (cx - self.cfg.chip_w * 0.5)
            rect_y = orig_y - (cy - self.cfg.chip_h * 0.5)

        return chip_r0 + 1, chip_c0 + 1, rect_x, rect_y

    def ball_to_tray_point(self, chip_r1: int, chip_c1: int, rect_cx: float, rect_cy: float) -> tuple[float, float] | None:
        chip_r0, chip_c0 = chip_r1 - 1, chip_c1 - 1
        if (chip_r0, chip_c0) not in self.chip_centers:
            return None
        try:
            left, top, matrix = self._get_chip_transform(chip_r0, chip_c0)
            inv_matrix = np.linalg.inv(matrix)
            src_pt = np.array([[[rect_cx, rect_cy]]], dtype=np.float32)
            dst_pt = cv2.perspectiveTransform(src_pt, inv_matrix)[0, 0]
            return float(dst_pt[0] + left), float(dst_pt[1] + top)
        except Exception:
            cx, cy = self.chip_centers[(chip_r0, chip_c0)]
            return float(cx - self.cfg.chip_w * 0.5 + rect_cx), float(cy - self.cfg.chip_h * 0.5 + rect_cy)


class OriginalTrayViewer(ttk.Frame):
    """High-resolution original tray viewer with smooth viewport zoom/pan & double-click selection."""

    def __init__(
        self,
        parent: tk.Widget,
        on_ball_double_click: Callable[[Path, float, float], None],
        on_tray_changed: Callable[[Path], None] | None = None,
    ) -> None:
        super().__init__(parent)
        self.on_ball_double_click = on_ball_double_click
        self.on_tray_changed = on_tray_changed

        self.current_path: Path | None = None
        self.image_bgr: np.ndarray | None = None
        self.image_quarter: np.ndarray | None = None
        self.zoom: float = 0.1
        self.min_zoom: float = 0.04
        self.max_zoom: float = 12.0
        self.view_cx: float = 0.0
        self.view_cy: float = 0.0
        self.highlight_point: tuple[float, float] | None = None

        self._photo: tk.PhotoImage | None = None
        self._drag_start: tuple[int, int, float, float] | None = None

        self.file_var = tk.StringVar()
        self.zoom_var = tk.StringVar(value="100%")
        self.info_var = tk.StringVar(value="원본 이미지를 선택하세요. (드래그: 이동, 휠: 확대/축소, 더블클릭: Ball 선택)")

        self._build_ui()

    def _build_ui(self) -> None:
        bar1 = ttk.Frame(self)
        bar1.pack(fill=tk.X, pady=(0, 4))
        ttk.Label(bar1, text="원본:", font=("Malgun Gothic", 9, "bold")).pack(side=tk.LEFT)
        self.file_combo = ttk.Combobox(bar1, textvariable=self.file_var, state="readonly", width=18)
        self.file_combo.pack(side=tk.LEFT, padx=(4, 4), fill=tk.X, expand=True)
        self.file_combo.bind("<<ComboboxSelected>>", self._on_combo_selected)
        ttk.Button(bar1, text="열기...", width=6, command=self._choose_file).pack(side=tk.LEFT)

        bar2 = ttk.Frame(self)
        bar2.pack(fill=tk.X, pady=(0, 4))
        ttk.Button(bar2, text="확대 (+)", width=8, command=lambda: self.zoom_by(1.3)).pack(side=tk.LEFT, padx=(0, 3))
        ttk.Button(bar2, text="축소 (-)", width=8, command=lambda: self.zoom_by(1 / 1.3)).pack(side=tk.LEFT, padx=(0, 3))
        ttk.Button(bar2, text="맞춤", width=6, command=self.fit_to_canvas).pack(side=tk.LEFT, padx=(0, 3))
        ttk.Button(bar2, text="100%", width=6, command=lambda: self.set_zoom(1.0)).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Label(bar2, textvariable=self.zoom_var, font=("Consolas", 9, "bold"), foreground="#0f172a").pack(
            side=tk.RIGHT
        )

        self.canvas = tk.Canvas(self, bg="#1e293b", highlightthickness=1, highlightbackground="#94a3b8", cursor="hand2")
        self.canvas.pack(fill=tk.BOTH, expand=True)

        ttk.Label(self, textvariable=self.info_var, foreground="#475569", font=("Malgun Gothic", 8)).pack(
            anchor=tk.W, pady=(4, 0)
        )

        self.canvas.bind("<Configure>", lambda _e: self._render())
        self.canvas.bind("<MouseWheel>", self._on_mouse_wheel)
        self.canvas.bind("<ButtonPress-1>", self._on_drag_start)
        self.canvas.bind("<B1-Motion>", self._on_drag_move)
        self.canvas.bind("<ButtonRelease-1>", self._on_drag_end)
        self.canvas.bind("<Double-Button-1>", self._on_double_click)

    def populate_from_dir(self, data_dir: Path) -> None:
        images = load_images(data_dir) if data_dir.is_dir() else []
        self._available_paths = {p.name: p for p in images}
        self.file_combo["values"] = list(self._available_paths.keys())
        if images:
            self.file_var.set(images[0].name)
            self.load_image(images[0])

    def load_image_by_name(self, tray_name: str) -> bool:
        if tray_name in getattr(self, "_available_paths", {}):
            target = self._available_paths[tray_name]
            if self.current_path != target:
                self.file_var.set(target.name)
                self.load_image(target)
            return True
        candidate = DEFAULT_DATAS_DIR / tray_name
        if candidate.is_file():
            self.file_var.set(candidate.name)
            self.load_image(candidate)
            return True
        return False

    def _on_combo_selected(self, _event: object) -> None:
        name = self.file_var.get().strip()
        path = getattr(self, "_available_paths", {}).get(name)
        if path is not None:
            self.load_image(path)

    def _choose_file(self) -> None:
        initial = str(DEFAULT_DATAS_DIR if DEFAULT_DATAS_DIR.is_dir() else ROOT_DIR)
        chosen = filedialog.askopenfilename(
            title="원본 Tray 이미지 선택",
            initialdir=initial,
            filetypes=[("Image Files", "*.tif *.tiff *.png *.jpg *.jpeg *.bmp"), ("All Files", "*.*")],
        )
        if not chosen:
            return
        path = Path(chosen)
        if not hasattr(self, "_available_paths"):
            self._available_paths = {}
        self._available_paths[path.name] = path
        self.file_combo["values"] = list(self._available_paths.keys())
        self.file_var.set(path.name)
        self.load_image(path)

    def load_image(self, path: Path) -> None:
        img = cv2.imread(str(path))
        if img is None:
            messagebox.showerror("이미지 로드 오류", f"원본 이미지를 열 수 없습니다:\n{path}")
            return
        self.current_path = path
        self.image_bgr = img
        h, w = img.shape[:2]
        self.image_quarter = cv2.resize(img, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)
        self.highlight_point = None
        self.info_var.set(f"{path.name} ({w}×{h}) | 드래그: 이동 | 휠: 확대/축소 | Ball 더블클릭: 리스트 선택")
        if self.on_tray_changed is not None:
            self.on_tray_changed(path)
        self.after(10, self.fit_to_canvas)

    def fit_to_canvas(self) -> None:
        if self.image_bgr is None:
            return
        h, w = self.image_bgr.shape[:2]
        cw = max(self.canvas.winfo_width(), 200)
        ch = max(self.canvas.winfo_height(), 200)
        fit_zoom = min(cw / max(w, 1), ch / max(h, 1))
        self.min_zoom = min(0.04, fit_zoom * 0.5)
        self.zoom = fit_zoom
        self.view_cx = w * 0.5
        self.view_cy = h * 0.5
        self._render()

    def set_zoom(self, new_zoom: float, focus_canvas: tuple[int, int] | None = None) -> None:
        if self.image_bgr is None:
            return
        clamped = max(self.min_zoom, min(self.max_zoom, new_zoom))
        if focus_canvas is not None:
            cw = max(self.canvas.winfo_width(), 1)
            ch = max(self.canvas.winfo_height(), 1)
            fx, fy = focus_canvas
            orig_x = self.view_cx + (fx - cw * 0.5) / self.zoom
            orig_y = self.view_cy + (fy - ch * 0.5) / self.zoom
            self.zoom = clamped
            self.view_cx = orig_x - (fx - cw * 0.5) / self.zoom
            self.view_cy = orig_y - (fy - ch * 0.5) / self.zoom
        else:
            self.zoom = clamped
        self._clamp_view_center()
        self._render()

    def zoom_by(self, factor: float, focus_canvas: tuple[int, int] | None = None) -> None:
        self.set_zoom(self.zoom * factor, focus_canvas=focus_canvas)

    def focus_on_point(self, orig_x: float, orig_y: float, target_zoom: float | None = None) -> None:
        if self.image_bgr is None:
            return
        self.highlight_point = (orig_x, orig_y)
        self.view_cx = orig_x
        self.view_cy = orig_y
        if target_zoom is not None:
            self.zoom = max(self.min_zoom, min(self.max_zoom, target_zoom))
        self._clamp_view_center()
        self._render()

    def set_highlight(self, point: tuple[float, float] | None) -> None:
        self.highlight_point = point
        self._render()

    def _clamp_view_center(self) -> None:
        if self.image_bgr is None:
            return
        h, w = self.image_bgr.shape[:2]
        self.view_cx = max(0.0, min(float(w), self.view_cx))
        self.view_cy = max(0.0, min(float(h), self.view_cy))

    def _canvas_to_orig(self, cx: int, cy: int) -> tuple[float, float]:
        cw = max(self.canvas.winfo_width(), 1)
        ch = max(self.canvas.winfo_height(), 1)
        orig_x = self.view_cx + (cx - cw * 0.5) / self.zoom
        orig_y = self.view_cy + (cy - ch * 0.5) / self.zoom
        return orig_x, orig_y

    def _orig_to_canvas(self, orig_x: float, orig_y: float) -> tuple[float, float]:
        cw = max(self.canvas.winfo_width(), 1)
        ch = max(self.canvas.winfo_height(), 1)
        cx = cw * 0.5 + (orig_x - self.view_cx) * self.zoom
        cy = ch * 0.5 + (orig_y - self.view_cy) * self.zoom
        return cx, cy

    def _on_mouse_wheel(self, event: tk.Event) -> None:
        if self.image_bgr is None:
            return
        factor = 1.25 if event.delta > 0 else 1.0 / 1.25
        self.zoom_by(factor, focus_canvas=(event.x, event.y))

    def _on_drag_start(self, event: tk.Event) -> None:
        if self.image_bgr is None:
            return
        self._drag_start = (event.x, event.y, self.view_cx, self.view_cy)

    def _on_drag_move(self, event: tk.Event) -> None:
        if self._drag_start is None or self.image_bgr is None:
            return
        sx, sy, scx, scy = self._drag_start
        dx = (event.x - sx) / self.zoom
        dy = (event.y - sy) / self.zoom
        self.view_cx = scx - dx
        self.view_cy = scy - dy
        self._clamp_view_center()
        self._render()

    def _on_drag_end(self, _event: tk.Event) -> None:
        self._drag_start = None

    def _on_double_click(self, event: tk.Event) -> None:
        if self.image_bgr is None or self.current_path is None:
            return
        orig_x, orig_y = self._canvas_to_orig(event.x, event.y)
        h, w = self.image_bgr.shape[:2]
        if 0.0 <= orig_x < w and 0.0 <= orig_y < h:
            self.highlight_point = (orig_x, orig_y)
            self._render()
            self.on_ball_double_click(self.current_path, orig_x, orig_y)

    def _render(self) -> None:
        self.canvas.delete("all")
        if self.image_bgr is None:
            return
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        if cw < 4 or ch < 4:
            return

        h, w = self.image_bgr.shape[:2]
        half_w = (cw * 0.5) / self.zoom
        half_h = (ch * 0.5) / self.zoom

        vx1 = self.view_cx - half_w
        vy1 = self.view_cy - half_h
        vx2 = self.view_cx + half_w
        vy2 = self.view_cy + half_h

        ix1 = max(0, int(np.floor(vx1)))
        iy1 = max(0, int(np.floor(vy1)))
        ix2 = min(w, int(np.ceil(vx2)))
        iy2 = min(h, int(np.ceil(vy2)))
        if ix1 >= ix2 or iy1 >= iy2:
            return

        if self.zoom <= 0.25 and self.image_quarter is not None:
            qh, qw = self.image_quarter.shape[:2]
            qx1 = max(0, min(qw - 1, ix1 // 4))
            qy1 = max(0, min(qh - 1, iy1 // 4))
            qx2 = max(qx1 + 1, min(qw, (ix2 + 3) // 4))
            qy2 = max(qy1 + 1, min(qh, (iy2 + 3) // 4))
            crop = self.image_quarter[qy1:qy2, qx1:qx2]
        else:
            crop = self.image_bgr[iy1:iy2, ix1:ix2]

        dst_w = max(1, int(round((ix2 - ix1) * self.zoom)))
        dst_h = max(1, int(round((iy2 - iy1) * self.zoom)))
        interp = cv2.INTER_NEAREST if self.zoom >= 3.0 else cv2.INTER_LINEAR
        resized = cv2.resize(crop, (dst_w, dst_h), interpolation=interp)

        self._photo = bgr_to_photo(resized)
        draw_x = int(round((ix1 - vx1) * self.zoom))
        draw_y = int(round((iy1 - vy1) * self.zoom))
        self.canvas.create_image(draw_x, draw_y, anchor=tk.NW, image=self._photo)

        if self.highlight_point is not None:
            hx, hy = self._orig_to_canvas(self.highlight_point[0], self.highlight_point[1])
            r = max(8.0, 11.0 * self.zoom)
            self.canvas.create_oval(hx - r, hy - r, hx + r, hy + r, outline="#facc15", width=2)
            self.canvas.create_line(hx - r - 6, hy, hx + r + 6, hy, fill="#ef4444", width=1)
            self.canvas.create_line(hx, hy - r - 6, hx, hy + r + 6, fill="#ef4444", width=1)

        self.zoom_var.set(f"{self.zoom * 100:.0f}%")


class DefectBallLabelerApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Ball 육안 검수 & 라벨링 도구 (14_defect_ball_labeler_ui)")
        self.geometry("1680x920")
        self.minsize(1280, 740)

        self.config_data = Config()
        self.selected_dir: Path | None = None
        self.save_root_dir: Path | None = None
        self.full_df: pd.DataFrame = pd.DataFrame()
        self.view_indices: list[int] = []
        self.confirmed_row_indices: list[int] = []
        self.current_row_idx: int | None = None
        self.manual_labels: dict[str, dict[str, object]] = {}
        self.chip_ref_diameter: dict[tuple[str, int, int], float] = {}
        self.global_ref_diameter: float = 0.0
        self.tray_mappers: dict[str, TrayGeometryMapper] = {}
        self._shadow_scan_running = False

        self._raw_photo: tk.PhotoImage | None = None
        self._overlay_photo: tk.PhotoImage | None = None

        self.dir_var = tk.StringVar(value="디렉토리를 선택해 주세요.")
        self.save_dir_var = tk.StringVar(value="-")
        self.summary_var = tk.StringVar(value="로드된 데이터 없음")
        self.sort_var = tk.StringVar(value="불량확률 높은 순")
        self.filter_var = tk.StringVar(value="defect만")
        self.defect_type_vars: dict[str, tk.BooleanVar] = {
            name: tk.BooleanVar(value=False) for name in DEFECT_TYPE_OPTIONS
        }
        self.auto_next_var = tk.BooleanVar(value=True)
        self.shadow_scan_var = tk.StringVar(value="")

        self.show_ref_circle_var = tk.BooleanVar(value=True)
        self.show_eq_circle_var = tk.BooleanVar(value=True)
        self.show_contour_var = tk.BooleanVar(value=True)
        self.show_crosshair_var = tk.BooleanVar(value=True)

        self.quick_dir_var = tk.StringVar()
        self.ball_title_var = tk.StringVar(value="중간 리스트에서 Ball을 선택하거나 원본 이미지의 Ball을 더블클릭하세요.")
        self.visual_summary_var = tk.StringVar(value="")
        self.shadow_summary_var = tk.StringVar(value="")

        self.jump_tray_var = tk.StringVar()
        self.jump_chip_r_var = tk.StringVar(value="01")
        self.jump_chip_c_var = tk.StringVar(value="01")
        self.jump_ball_r_var = tk.StringVar(value="01")
        self.jump_ball_c_var = tk.StringVar(value="01")
        self.jump_status_var = tk.StringVar(value="예: TB_001, C(01, 01), B(10, 12) 입력 후 Enter (good/warning 포함)")

        self._build_ui()
        self._bind_shortcuts()
        self._populate_quick_dirs()
        self.tray_viewer.populate_from_dir(DEFAULT_DATAS_DIR)

    def _build_ui(self) -> None:
        top_frame = ttk.Frame(self, padding=(10, 8))
        top_frame.pack(fill=tk.X)

        ttk.Label(top_frame, text="데이터 디렉토리:", font=("Malgun Gothic", 10, "bold")).pack(side=tk.LEFT)
        self.quick_combo = ttk.Combobox(top_frame, textvariable=self.quick_dir_var, state="readonly", width=34)
        self.quick_combo.pack(side=tk.LEFT, padx=(6, 4))
        self.quick_combo.bind("<<ComboboxSelected>>", self._on_quick_dir_selected)

        ttk.Button(top_frame, text="폴더 찾기...", command=self._choose_directory).pack(side=tk.LEFT, padx=4)
        ttk.Button(top_frame, text="새로고침", command=self._reload_current_dir).pack(side=tk.LEFT, padx=4)

        ttk.Separator(top_frame, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=10)
        self.shadow_scan_btn = ttk.Button(
            top_frame,
            text="하단 그림자 스캔 (미납/납작 찾기)",
            command=self._start_shadow_scan,
        )
        self.shadow_scan_btn.pack(side=tk.LEFT, padx=4)
        ttk.Label(top_frame, textvariable=self.shadow_scan_var, foreground="#0369a1", font=("Malgun Gothic", 9)).pack(
            side=tk.LEFT, padx=(6, 0)
        )

        dir_bar = ttk.Frame(self, padding=(10, 0, 10, 6))
        dir_bar.pack(fill=tk.X)
        ttk.Label(dir_bar, text="선택 경로:", foreground="#475569").pack(side=tk.LEFT)
        ttk.Label(dir_bar, textvariable=self.dir_var, font=("Consolas", 9, "bold"), foreground="#0f172a").pack(
            side=tk.LEFT, padx=(6, 16)
        )
        ttk.Label(dir_bar, text="불량 저장 폴더:", foreground="#475569").pack(side=tk.LEFT)
        ttk.Label(dir_bar, textvariable=self.save_dir_var, font=("Consolas", 9), foreground="#b91c1c").pack(
            side=tk.LEFT, padx=(6, 0)
        )

        ttk.Separator(self, orient=tk.HORIZONTAL).pack(fill=tk.X)

        # 3-Pane Horizontal PanedWindow: [Original Tray Viewer] | [Ball List] | [Ball Details & Labeling]
        paned = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        paned.pack(fill=tk.BOTH, expand=True, padx=10, pady=8)

        # 1) Leftmost Panel: Original Tray Image Viewer
        orig_frame = ttk.LabelFrame(paned, text="원본 트레이 이미지 (datas/)", padding=6)
        paned.add(orig_frame, weight=2)
        self.tray_viewer = OriginalTrayViewer(
            orig_frame,
            on_ball_double_click=self._on_original_tray_double_click,
            on_tray_changed=self._on_original_tray_changed,
        )
        self.tray_viewer.pack(fill=tk.BOTH, expand=True)

        # 2) Middle Panel: Ball List + Quick Jump
        middle_frame = ttk.Frame(paned, width=410)
        paned.add(middle_frame, weight=1)

        ctrl_row1 = ttk.Frame(middle_frame)
        ctrl_row1.pack(fill=tk.X, pady=(0, 4))
        ttk.Label(ctrl_row1, text="필터:").pack(side=tk.LEFT)
        filter_combo = ttk.Combobox(
            ctrl_row1,
            textvariable=self.filter_var,
            state="readonly",
            width=18,
            values=[
                "defect만",
                "전체 Ball (good+warning+defect)",
                "good만 (미탐 찾기)",
                "warning만",
                "미검수만 (defect)",
                "불량 확정만",
                "정상 처리만",
            ],
        )
        filter_combo.pack(side=tk.LEFT, padx=(3, 8))
        filter_combo.bind("<<ComboboxSelected>>", lambda _e: self._refresh_list())

        ttk.Label(ctrl_row1, text="정렬:").pack(side=tk.LEFT)
        sort_combo = ttk.Combobox(
            ctrl_row1,
            textvariable=self.sort_var,
            state="readonly",
            width=21,
            values=[
                "불량확률 높은 순",
                "하단 그림자 약한 순(미납/납작)",
                "원형도 낮은 순(일그러짐)",
                "직경 이탈 큰 순(부풀음)",
                "기본 순서",
            ],
        )
        sort_combo.pack(side=tk.LEFT, padx=3)
        sort_combo.bind("<<ComboboxSelected>>", self._on_sort_changed)

        ttk.Label(middle_frame, textvariable=self.summary_var, foreground="#334155").pack(anchor=tk.W, pady=(0, 4))

        # Vertical PanedWindow: Top 3/4 = Main Ball List, Bottom 1/4 = User Confirmed Defect List
        list_paned = ttk.PanedWindow(middle_frame, orient=tk.VERTICAL)
        list_paned.pack(fill=tk.BOTH, expand=True)

        list_container = ttk.Frame(list_paned)
        list_paned.add(list_container, weight=3)

        self.ball_listbox = tk.Listbox(
            list_container,
            font=("Consolas", 9),
            selectmode=tk.SINGLE,
            exportselection=False,
        )
        list_scroll = ttk.Scrollbar(list_container, orient=tk.VERTICAL, command=self.ball_listbox.yview)
        self.ball_listbox.configure(yscrollcommand=list_scroll.set)
        self.ball_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        list_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.ball_listbox.bind("<<ListboxSelect>>", self._on_list_select)
        self.ball_listbox.bind("<Double-Button-1>", lambda _e: self._locate_current_ball_on_original())

        self.confirmed_frame = ttk.LabelFrame(list_paned, text="사용자 불량 확정 리스트 (0개)", padding=(4, 4))
        list_paned.add(self.confirmed_frame, weight=1)

        self.confirmed_listbox = tk.Listbox(
            self.confirmed_frame,
            font=("Consolas", 9),
            selectmode=tk.SINGLE,
            exportselection=False,
            bg="#fff7f7",
            fg="#7f1d1d",
        )
        confirmed_scroll = ttk.Scrollbar(
            self.confirmed_frame, orient=tk.VERTICAL, command=self.confirmed_listbox.yview
        )
        self.confirmed_listbox.configure(yscrollcommand=confirmed_scroll.set)
        self.confirmed_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        confirmed_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.confirmed_listbox.bind("<<ListboxSelect>>", self._on_confirmed_list_select)
        self.confirmed_listbox.bind("<Double-Button-1>", lambda _e: self._locate_current_ball_on_original())

        # Quick Jump Box below the middle list
        jump_frame = ttk.LabelFrame(middle_frame, text="Ball 바로 찾기 (good / warning / defect 모두 가능)", padding=(8, 6))
        jump_frame.pack(fill=tk.X, pady=(6, 0))

        jump_row1 = ttk.Frame(jump_frame)
        jump_row1.pack(fill=tk.X)

        ttk.Label(jump_row1, text="Tray:").pack(side=tk.LEFT)
        self.jump_tray_combo = ttk.Combobox(jump_row1, textvariable=self.jump_tray_var, width=8)
        self.jump_tray_combo.pack(side=tk.LEFT, padx=(3, 6))

        ttk.Label(jump_row1, text="C(").pack(side=tk.LEFT)
        self.jump_chip_r_entry = ttk.Entry(jump_row1, textvariable=self.jump_chip_r_var, width=3, justify=tk.CENTER)
        self.jump_chip_r_entry.pack(side=tk.LEFT)
        ttk.Label(jump_row1, text=",").pack(side=tk.LEFT)
        self.jump_chip_c_entry = ttk.Entry(jump_row1, textvariable=self.jump_chip_c_var, width=3, justify=tk.CENTER)
        self.jump_chip_c_entry.pack(side=tk.LEFT)
        ttk.Label(jump_row1, text=")").pack(side=tk.LEFT, padx=(0, 6))

        ttk.Label(jump_row1, text="B(").pack(side=tk.LEFT)
        self.jump_ball_r_entry = ttk.Entry(jump_row1, textvariable=self.jump_ball_r_var, width=3, justify=tk.CENTER)
        self.jump_ball_r_entry.pack(side=tk.LEFT)
        ttk.Label(jump_row1, text=",").pack(side=tk.LEFT)
        self.jump_ball_c_entry = ttk.Entry(jump_row1, textvariable=self.jump_ball_c_var, width=3, justify=tk.CENTER)
        self.jump_ball_c_entry.pack(side=tk.LEFT)
        ttk.Label(jump_row1, text=")").pack(side=tk.LEFT, padx=(0, 6))

        ttk.Button(jump_row1, text="이동", width=5, command=self._jump_to_ball).pack(side=tk.LEFT)

        for widget in (
            self.jump_tray_combo,
            self.jump_chip_r_entry,
            self.jump_chip_c_entry,
            self.jump_ball_r_entry,
            self.jump_ball_c_entry,
        ):
            widget.bind("<Return>", lambda _e: self._jump_to_ball())

        ttk.Label(
            jump_frame,
            textvariable=self.jump_status_var,
            foreground="#475569",
            font=("Malgun Gothic", 8),
        ).pack(anchor=tk.W, pady=(4, 0))

        # 3) Right Panel: Ball Images, Overlay Controls, Metadata, Action Buttons
        right_frame = ttk.Frame(paned)
        paned.add(right_frame, weight=3)

        title_row = ttk.Frame(right_frame)
        title_row.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(title_row, textvariable=self.ball_title_var, font=("Malgun Gothic", 10, "bold")).pack(side=tk.LEFT)
        ttk.Button(title_row, text="원본에서 위치 보기", command=self._locate_current_ball_on_original).pack(
            side=tk.RIGHT
        )

        img_row = ttk.Frame(right_frame)
        img_row.pack(fill=tk.X, pady=(0, 6))

        raw_box = ttk.LabelFrame(img_row, text="원본 Ball 확대", padding=6)
        raw_box.pack(side=tk.LEFT, padx=(0, 10))
        self.raw_img_label = ttk.Label(raw_box, text="이미지 없음", anchor=tk.CENTER)
        self.raw_img_label.pack()

        ov_box = ttk.LabelFrame(img_row, text="정원 / 윤곽선 오버레이 (1px 가는 선)", padding=6)
        ov_box.pack(side=tk.LEFT)
        self.overlay_img_label = ttk.Label(ov_box, text="이미지 없음", anchor=tk.CENTER)
        self.overlay_img_label.pack()

        toggle_frame = ttk.LabelFrame(right_frame, text="오버레이 표시 및 범례", padding=(8, 4))
        toggle_frame.pack(fill=tk.X, pady=(0, 4))

        ttk.Checkbutton(
            toggle_frame,
            text="빨간 원: 정상 기준 직경(부풀음)",
            variable=self.show_ref_circle_var,
            command=self._render_current_ball,
        ).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Checkbutton(
            toggle_frame,
            text="노란 원: 등가 정원(일그러짐)",
            variable=self.show_eq_circle_var,
            command=self._render_current_ball,
        ).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Checkbutton(
            toggle_frame,
            text="초록 선: 실제 윤곽선",
            variable=self.show_contour_var,
            command=self._render_current_ball,
        ).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Checkbutton(
            toggle_frame,
            text="중심 십자선",
            variable=self.show_crosshair_var,
            command=self._render_current_ball,
        ).pack(side=tk.LEFT)

        ttk.Label(
            right_frame,
            textvariable=self.visual_summary_var,
            font=("Malgun Gothic", 9, "bold"),
            foreground="#1e3a8a",
        ).pack(anchor=tk.W, pady=(2, 0))
        self.shadow_summary_label = ttk.Label(
            right_frame,
            textvariable=self.shadow_summary_var,
            font=("Malgun Gothic", 9, "bold"),
            foreground="#0f766e",
        )
        self.shadow_summary_label.pack(anchor=tk.W, pady=(0, 6))

        # Action buttons bar
        btn_frame = ttk.LabelFrame(
            right_frame,
            text="라벨링 작업 (단축키: 1~7=불량유형 복수선택, D=불량 확정, G=정상 처리, U=취소, ↑/↓=이동)",
            padding=8,
        )
        btn_frame.pack(fill=tk.X, pady=(0, 6))

        type_row = ttk.Frame(btn_frame)
        type_row.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(type_row, text="불량 유형(복수):", font=("Malgun Gothic", 9, "bold")).pack(side=tk.LEFT, padx=(0, 6))
        for idx, name in enumerate(DEFECT_TYPE_OPTIONS, start=1):
            ttk.Checkbutton(
                type_row,
                text=f"{idx}:{name}",
                variable=self.defect_type_vars[name],
            ).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(type_row, text="체크 초기화", width=9, command=self._clear_defect_type_checks).pack(side=tk.RIGHT)

        btn_row1 = ttk.Frame(btn_frame)
        btn_row1.pack(fill=tk.X)

        self.defect_btn = tk.Button(
            btn_row1,
            text="불량 확정 저장 (D)",
            bg="#dc2626",
            fg="white",
            activebackground="#b91c1c",
            activeforeground="white",
            font=("Malgun Gothic", 10, "bold"),
            padx=12,
            pady=4,
            command=self._mark_defect,
        )
        self.defect_btn.pack(side=tk.LEFT, padx=(0, 6))

        self.good_btn = tk.Button(
            btn_row1,
            text="정상 처리 (G)",
            bg="#16a34a",
            fg="white",
            activebackground="#15803d",
            activeforeground="white",
            font=("Malgun Gothic", 10, "bold"),
            padx=10,
            pady=4,
            command=self._mark_good,
        )
        self.good_btn.pack(side=tk.LEFT, padx=(0, 6))

        ttk.Button(btn_row1, text="라벨 취소 (U)", command=self._clear_label).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(btn_row1, text="◀ 이전", command=lambda: self._move_selection(-1)).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_row1, text="다음 ▶", command=lambda: self._move_selection(1)).pack(side=tk.LEFT, padx=(2, 8))
        ttk.Checkbutton(btn_row1, text="자동 다음", variable=self.auto_next_var).pack(side=tk.LEFT)

        meta_frame = ttk.LabelFrame(right_frame, text="balls_metadata.csv 상세 데이터", padding=6)
        meta_frame.pack(fill=tk.BOTH, expand=True)

        self.meta_tree = ttk.Treeview(meta_frame, columns=("field", "value"), show="headings", height=10)
        self.meta_tree.heading("field", text="항목 (CSV Column)")
        self.meta_tree.heading("value", text="값")
        self.meta_tree.column("field", width=190, anchor=tk.W)
        self.meta_tree.column("value", width=420, anchor=tk.W)
        meta_scroll = ttk.Scrollbar(meta_frame, orient=tk.VERTICAL, command=self.meta_tree.yview)
        self.meta_tree.configure(yscrollcommand=meta_scroll.set)
        self.meta_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        meta_scroll.pack(side=tk.RIGHT, fill=tk.Y)

    def _is_typing_in_input(self) -> bool:
        focused = self.focus_get()
        return isinstance(focused, (tk.Entry, ttk.Entry, ttk.Combobox))

    def _bind_shortcuts(self) -> None:
        self.bind("<d>", lambda _e: None if self._is_typing_in_input() else self._mark_defect())
        self.bind("<D>", lambda _e: None if self._is_typing_in_input() else self._mark_defect())
        self.bind("<g>", lambda _e: None if self._is_typing_in_input() else self._mark_good())
        self.bind("<G>", lambda _e: None if self._is_typing_in_input() else self._mark_good())
        self.bind("<u>", lambda _e: None if self._is_typing_in_input() else self._clear_label())
        self.bind("<U>", lambda _e: None if self._is_typing_in_input() else self._clear_label())
        self.bind("<Up>", lambda _e: None if self._is_typing_in_input() else self._move_selection(-1))
        self.bind("<Down>", lambda _e: None if self._is_typing_in_input() else self._move_selection(1))
        for idx, name in enumerate(DEFECT_TYPE_OPTIONS, start=1):
            self.bind(
                f"<Key-{idx}>",
                lambda _e, n=name: None if self._is_typing_in_input() else self._toggle_defect_type(n),
            )

    def _toggle_defect_type(self, name: str) -> None:
        var = self.defect_type_vars.get(name)
        if var is not None:
            var.set(not var.get())

    def _clear_defect_type_checks(self) -> None:
        for var in self.defect_type_vars.values():
            var.set(False)

    def _get_selected_defect_types_str(self) -> str:
        selected = [name for name, var in self.defect_type_vars.items() if var.get()]
        return ";".join(selected) if selected else "일반 불량"

    def _set_defect_type_checks_from_str(self, raw_str: str) -> None:
        tokens = {part.strip() for part in str(raw_str or "").split(";") if part.strip()}
        for name, var in self.defect_type_vars.items():
            var.set(name in tokens)

    def _get_or_create_mapper(self, tray_path: Path, image_bgr: np.ndarray) -> TrayGeometryMapper:
        key = str(tray_path.resolve())
        mapper = self.tray_mappers.get(key)
        if mapper is None:
            mapper = TrayGeometryMapper(
                image_bgr=image_bgr,
                chip_rows=self.config_data.chip_rows,
                chip_cols=self.config_data.chip_cols,
            )
            self.tray_mappers[key] = mapper
        return mapper

    def _on_original_tray_changed(self, tray_path: Path) -> None:
        self.jump_tray_var.set(tray_path.stem)

    def _on_original_tray_double_click(self, tray_path: Path, orig_x: float, orig_y: float) -> None:
        if self.tray_viewer.image_bgr is None:
            return
        if self.full_df.empty:
            self.jump_status_var.set("먼저 balls_metadata.csv가 있는 데이터 디렉토리를 열어주세요.")
            return

        mapper = self._get_or_create_mapper(tray_path, self.tray_viewer.image_bgr)
        chip_r, chip_c, rect_x, rect_y = mapper.locate_point(orig_x, orig_y)

        tray_stem = tray_path.stem
        chip_balls = self.full_df[
            (self.full_df["_tray_stem_lower"] == tray_stem.lower())
            & (self.full_df["chip_row"] == chip_r)
            & (self.full_df["chip_col"] == chip_c)
        ]

        if chip_balls.empty:
            self.jump_status_var.set(f"클릭 위치 {tray_stem} C({chip_r:02d},{chip_c:02d})에 해당하는 CSV 데이터가 없습니다.")
            return

        dx = chip_balls["cx"].astype(float) - rect_x
        dy = chip_balls["cy"].astype(float) - rect_y
        dist_sq = dx * dx + dy * dy
        nearest_idx = int(dist_sq.idxmin())
        nearest_row = chip_balls.loc[nearest_idx]
        ball_r = int(nearest_row["ball_row"])
        ball_c = int(nearest_row["ball_col"])

        self.jump_tray_var.set(tray_stem)
        self.jump_chip_r_var.set(f"{chip_r:02d}")
        self.jump_chip_c_var.set(f"{chip_c:02d}")
        self.jump_ball_r_var.set(f"{ball_r:02d}")
        self.jump_ball_c_var.set(f"{ball_c:02d}")

        exact_pt = mapper.ball_to_tray_point(chip_r, chip_c, float(nearest_row["cx"]), float(nearest_row["cy"]))
        if exact_pt is not None:
            self.tray_viewer.set_highlight(exact_pt)

        self._jump_to_ball()

    def _locate_current_ball_on_original(self) -> None:
        if self.current_row_idx is None or self.full_df.empty:
            return
        row = self.full_df.loc[self.current_row_idx]
        tray_name = str(row.get("tray_image", "") or "")
        if not tray_name:
            return
        if not self.tray_viewer.load_image_by_name(tray_name):
            self.jump_status_var.set(f"원본 이미지를 datas/에서 찾을 수 없습니다: {tray_name}")
            return
        if self.tray_viewer.image_bgr is None or self.tray_viewer.current_path is None:
            return

        mapper = self._get_or_create_mapper(self.tray_viewer.current_path, self.tray_viewer.image_bgr)
        pt = mapper.ball_to_tray_point(
            int(row["chip_row"]),
            int(row["chip_col"]),
            float(row["cx"]),
            float(row["cy"]),
        )
        if pt is not None:
            self.tray_viewer.focus_on_point(pt[0], pt[1], target_zoom=max(self.tray_viewer.zoom, 1.5))

    def _populate_quick_dirs(self) -> None:
        dirs = discover_metadata_dirs(DEFAULT_OUTPUTS_DIR)
        values = [str(p) for p in dirs]
        self.quick_combo["values"] = values
        if dirs:
            self.quick_dir_var.set(str(dirs[0]))
            self._load_directory(dirs[0])

    def _on_quick_dir_selected(self, _event: object) -> None:
        raw = self.quick_dir_var.get().strip()
        if raw:
            self._load_directory(Path(raw))

    def _choose_directory(self) -> None:
        initial = str(self.selected_dir or DEFAULT_OUTPUTS_DIR if DEFAULT_OUTPUTS_DIR.exists() else ROOT_DIR)
        chosen = filedialog.askdirectory(title="balls_metadata.csv가 있는 폴더 선택", initialdir=initial)
        if not chosen:
            return
        self._load_directory(Path(chosen))

    def _reload_current_dir(self) -> None:
        if self.selected_dir is not None:
            self._load_directory(self.selected_dir)

    def _shadow_cache_path(self) -> Path:
        assert self.selected_dir is not None
        return self.selected_dir / "shadow_metrics_cache.csv"

    def _load_shadow_cache(self) -> None:
        if self.selected_dir is None or self.full_df.empty:
            return
        cache_path = self._shadow_cache_path()
        if not cache_path.is_file():
            self.shadow_scan_var.set("그림자 미스캔 (스캔 시 미납/납작 자동 정렬 가능)")
            return
        try:
            cache_df = pd.read_csv(cache_path)
            if {"ball_key", "shadow_contrast"}.issubset(cache_df.columns):
                lookup = dict(zip(cache_df["ball_key"].astype(str), cache_df["shadow_contrast"].astype(float)))
                self.full_df["shadow_contrast"] = self.full_df["_ball_key"].map(lookup)
                valid_cnt = int(self.full_df["shadow_contrast"].notna().sum())
                self.shadow_scan_var.set(f"그림자 캐시 로드됨 ({valid_cnt:,}개)")
        except Exception:
            self.shadow_scan_var.set("")

    def _on_sort_changed(self, _event: object) -> None:
        if self.sort_var.get() == "하단 그림자 약한 순(미납/납작)":
            has_shadow = "shadow_contrast" in self.full_df.columns and self.full_df["shadow_contrast"].notna().any()
            if not has_shadow:
                if messagebox.askyesno(
                    "하단 그림자 스캔 필요",
                    "하단 그림자 대비(shadow_contrast) 데이터가 아직 계산되지 않았습니다.\n"
                    "지금 전체 Ball 이미지를 스캔하여 캐시할까요? (약 15~30초 소요, 이후 즉시 정렬)",
                ):
                    self._start_shadow_scan()
                return
        self._refresh_list()

    def _start_shadow_scan(self) -> None:
        if self._shadow_scan_running or self.selected_dir is None or self.full_df.empty:
            return
        self._shadow_scan_running = True
        self.shadow_scan_btn.configure(state=tk.DISABLED)
        selected_dir = self.selected_dir
        keys_list = self.full_df["_ball_key"].astype(str).tolist()
        statuses_list = self.full_df["status"].astype(str).tolist()
        paths_list = self.full_df["file_path"].astype(str).tolist()

        def worker() -> None:
            total = len(keys_list)
            results: list[tuple[str, float]] = []
            for idx, (key, status, raw_path) in enumerate(zip(keys_list, statuses_list, paths_list), start=1):
                filename = Path(raw_path).name
                img_path = selected_dir / status / filename
                if not img_path.is_file():
                    img_path = selected_dir / filename
                val = float("nan")
                if img_path.is_file():
                    gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
                    if gray is not None and gray.size > 0:
                        val = compute_shadow_metrics(gray)["shadow_contrast"]
                results.append((key, val))
                if idx % 2000 == 0 or idx == total:
                    self.after(0, lambda i=idx, t=total: self.shadow_scan_var.set(f"그림자 스캔 중... {i:,}/{t:,}"))

            cache_df = pd.DataFrame(results, columns=["ball_key", "shadow_contrast"])
            cache_df.to_csv(selected_dir / "shadow_metrics_cache.csv", index=False, encoding="utf-8-sig")
            lookup = dict(results)

            def on_done() -> None:
                self._shadow_scan_running = False
                self.shadow_scan_btn.configure(state=tk.NORMAL)
                if self.selected_dir == selected_dir and not self.full_df.empty:
                    self.full_df["shadow_contrast"] = self.full_df["_ball_key"].map(lookup)
                    self.shadow_scan_var.set(f"그림자 스캔 완료 ({total:,}개 캐시 저장)")
                    self.sort_var.set("하단 그림자 약한 순(미납/납작)")
                    self._refresh_list()

            self.after(0, on_done)

        threading.Thread(target=worker, daemon=True).start()

    def _load_directory(self, directory: Path) -> None:
        csv_path = directory / "balls_metadata.csv"
        if not csv_path.is_file():
            messagebox.showerror(
                "파일 없음",
                f"선택한 폴더에 balls_metadata.csv 파일이 없습니다.\n\n경로: {directory}",
            )
            return

        try:
            df = pd.read_csv(csv_path)
        except Exception as exc:
            messagebox.showerror("CSV 로드 오류", f"balls_metadata.csv를 읽는 중 오류가 발생했습니다:\n{exc}")
            return

        if "status" not in df.columns:
            messagebox.showerror("컬럼 오류", "balls_metadata.csv에 'status' 컬럼이 없습니다.")
            return

        self.selected_dir = directory
        self.save_root_dir = directory / "confirmed_defects"
        self.dir_var.set(str(directory))
        self.save_dir_var.set(str(self.save_root_dir))
        self.quick_dir_var.set(str(directory))

        df = df.reset_index(drop=True)
        df["_ball_key"] = build_ball_keys_series(df)
        df["_ball_key_lower"] = df["_ball_key"].str.lower()
        df["_tray_stem_lower"] = df["tray_image"].astype(str).map(lambda s: Path(s).stem.lower())
        self.full_df = df

        self._compute_reference_diameters()
        self._load_shadow_cache()

        tray_stems = (
            sorted({Path(str(v)).stem for v in self.full_df["tray_image"].dropna().unique()})
            if "tray_image" in self.full_df.columns
            else []
        )
        self.jump_tray_combo["values"] = tray_stems
        if tray_stems and self.jump_tray_var.get().strip() not in tray_stems:
            self.jump_tray_var.set(tray_stems[0])

        self._load_existing_manual_labels()
        self._refresh_list()

    def _normalize_tray_stem(self, raw_tray: str) -> str:
        text = raw_tray.strip()
        if not text:
            return ""
        stem = Path(text).stem
        if stem.isdigit():
            return f"TB_{int(stem):03d}"
        upper = stem.upper()
        if upper.startswith("TB_"):
            suffix = upper[3:]
            if suffix.isdigit():
                return f"TB_{int(suffix):03d}"
        return stem

    def _jump_to_ball(self) -> None:
        if self.full_df.empty:
            self.jump_status_var.set("로드된 데이터가 없습니다.")
            return

        tray_stem = self._normalize_tray_stem(self.jump_tray_var.get())
        try:
            chip_r = int(self.jump_chip_r_var.get().strip())
            chip_c = int(self.jump_chip_c_var.get().strip())
            ball_r = int(self.jump_ball_r_var.get().strip())
            ball_c = int(self.jump_ball_c_var.get().strip())
        except ValueError:
            self.jump_status_var.set("C(행,열), B(행,열)에 숫자를 입력해 주세요.")
            return

        if not tray_stem:
            self.jump_status_var.set("Tray 이름(예: TB_001)을 입력해 주세요.")
            return

        target_key_lower = f"{tray_stem}_c{chip_r:02d}_{chip_c:02d}_b{ball_r:02d}_{ball_c:02d}".lower()
        display_label = f"{tray_stem} C({chip_r:02d},{chip_c:02d}) B({ball_r:02d},{ball_c:02d})"

        # 1) Search inside current displayed list
        key_series = self.full_df["_ball_key_lower"]
        for pos, row_idx in enumerate(self.view_indices):
            if key_series.iat[row_idx] == target_key_lower:
                self.ball_listbox.selection_clear(0, tk.END)
                self.ball_listbox.selection_set(pos)
                self.ball_listbox.activate(pos)
                self.ball_listbox.see(pos)
                self.current_row_idx = row_idx
                self._render_current_ball()
                self.ball_listbox.focus_set()
                status_val = str(self.full_df.at[row_idx, "status"])
                self.jump_status_var.set(f"이동 완료: {display_label} (기존 status={status_val})")
                return

        # 2) Not in current filter -> find in full_df (including good / warning!) and switch filter to show it
        matched = self.full_df[self.full_df["_ball_key_lower"] == target_key_lower]
        if not matched.empty:
            exact_key = str(matched.iloc[0]["_ball_key"])
            status_val = str(matched.iloc[0]["status"])
            self.filter_var.set("전체 Ball (good+warning+defect)")
            self._refresh_list(keep_key=exact_key)
            self.ball_listbox.focus_set()
            self.jump_status_var.set(f"전체 Ball 전환 후 선택: {display_label} (기존 status={status_val})")
            return

        self.jump_status_var.set(f"해당 좌표를 찾을 수 없음: {display_label}")

    def _compute_reference_diameters(self) -> None:
        self.chip_ref_diameter.clear()
        self.global_ref_diameter = 0.0
        if self.full_df.empty or "diameter" not in self.full_df.columns:
            return

        good_df = self.full_df[self.full_df["status"] == "good"]
        ref_source = good_df if not good_df.empty else self.full_df
        self.global_ref_diameter = float(ref_source["diameter"].median())

        if {"tray_image", "chip_row", "chip_col"}.issubset(ref_source.columns):
            grouped = ref_source.groupby(["tray_image", "chip_row", "chip_col"])["diameter"].median()
            for (tray, crow, ccol), med_val in grouped.items():
                self.chip_ref_diameter[(str(tray), int(crow), int(ccol))] = float(med_val)

    def _labels_csv_path(self) -> Path:
        assert self.save_root_dir is not None
        return self.save_root_dir / "manual_labels.csv"

    def _defect_images_dir(self) -> Path:
        assert self.save_root_dir is not None
        return self.save_root_dir / "defect"

    def _load_existing_manual_labels(self) -> None:
        self.manual_labels.clear()
        if self.save_root_dir is None:
            return
        labels_csv = self._labels_csv_path()
        if not labels_csv.is_file():
            return
        try:
            saved_df = pd.read_csv(labels_csv)
            for _, row in saved_df.iterrows():
                key = str(row.get("ball_key", "") or "")
                if key:
                    self.manual_labels[key] = row.to_dict()
        except Exception:
            pass

    def _save_manual_labels_csv(self) -> None:
        if self.save_root_dir is None:
            return
        self.save_root_dir.mkdir(parents=True, exist_ok=True)
        labels_csv = self._labels_csv_path()
        if not self.manual_labels:
            if labels_csv.exists():
                labels_csv.unlink()
            return
        out_df = pd.DataFrame(list(self.manual_labels.values()))
        out_df.to_csv(labels_csv, index=False, encoding="utf-8-sig")

    def _format_list_line(self, row: pd.Series) -> tuple[str, str]:
        key = str(row["_ball_key"])
        lbl = str(self.manual_labels.get(key, {}).get("manual_label", ""))
        badge = "[불량]" if lbl == "defect" else "[정상]" if lbl == "good" else "[미정]"
        orig_st = str(row.get("status", ""))[:1].upper()  # D / G / W
        prob = float(row.get("defect_prob", 0.0) or 0.0)
        tray_stem = Path(str(row.get("tray_image", ""))).stem
        if "shadow_contrast" in row and not pd.isna(row["shadow_contrast"]):
            metric_str = f"sh={float(row['shadow_contrast']):+5.1f}"
        else:
            circ = float(row.get("circularity", 0.0) or 0.0)
            metric_str = f"c={circ:.2f}"
        line = (
            f"{badge}({orig_st}) p={prob:.2f} {metric_str} | "
            f"{tray_stem} C({int(row['chip_row']):02d},{int(row['chip_col']):02d}) "
            f"B({int(row['ball_row']):02d},{int(row['ball_col']):02d})"
        )
        return line, lbl

    def _refresh_list(self, keep_key: str | None = None) -> None:
        self.ball_listbox.delete(0, tk.END)
        self.view_indices.clear()

        if self.full_df.empty:
            self.summary_var.set("로드된 데이터가 없습니다.")
            self._clear_right_panel()
            return

        df = self.full_df
        filter_mode = self.filter_var.get()
        if filter_mode == "defect만":
            filtered = df[df["status"] == "defect"]
        elif filter_mode == "good만 (미탐 찾기)":
            filtered = df[df["status"] == "good"]
        elif filter_mode == "warning만":
            filtered = df[df["status"] == "warning"]
        elif filter_mode == "미검수만 (defect)":
            labeled_keys = set(self.manual_labels.keys())
            filtered = df[(df["status"] == "defect") & (~df["_ball_key"].isin(labeled_keys))]
        elif filter_mode == "불량 확정만":
            defect_keys = {k for k, v in self.manual_labels.items() if v.get("manual_label") == "defect"}
            filtered = df[df["_ball_key"].isin(defect_keys)]
        elif filter_mode == "정상 처리만":
            good_keys = {k for k, v in self.manual_labels.items() if v.get("manual_label") == "good"}
            filtered = df[df["_ball_key"].isin(good_keys)]
        else:
            filtered = df

        sort_mode = self.sort_var.get()
        if sort_mode == "불량확률 높은 순" and "defect_prob" in filtered.columns:
            filtered = filtered.sort_values("defect_prob", ascending=False)
        elif sort_mode == "하단 그림자 약한 순(미납/납작)" and "shadow_contrast" in filtered.columns:
            filtered = filtered.sort_values("shadow_contrast", ascending=True, na_position="last")
        elif sort_mode == "원형도 낮은 순(일그러짐)" and "circularity" in filtered.columns:
            filtered = filtered.sort_values("circularity", ascending=True)
        elif sort_mode == "직경 이탈 큰 순(부풀음)" and "diameter_deviation" in filtered.columns:
            filtered = filtered.sort_values("diameter_deviation", ascending=False)

        self.view_indices = filtered.index.tolist()
        select_pos = 0
        has_shadow = "shadow_contrast" in filtered.columns and filtered["shadow_contrast"].notna().any()

        lines: list[str] = []
        colored_positions: list[tuple[int, str]] = []

        keys_col = filtered["_ball_key"].astype(str).tolist()
        status_col = filtered["status"].astype(str).tolist()
        prob_col = filtered["defect_prob"].tolist() if "defect_prob" in filtered.columns else [0.0] * len(filtered)
        circ_col = filtered["circularity"].tolist() if "circularity" in filtered.columns else [0.0] * len(filtered)
        shadow_col = filtered["shadow_contrast"].tolist() if has_shadow else [float("nan")] * len(filtered)
        tray_col = filtered["tray_image"].astype(str).tolist()
        cr_col = filtered["chip_row"].astype(int).tolist()
        cc_col = filtered["chip_col"].astype(int).tolist()
        br_col = filtered["ball_row"].astype(int).tolist()
        bc_col = filtered["ball_col"].astype(int).tolist()

        for pos, (key, status_val, prob_v, circ_v, sh_v, tray_v, cr_v, cc_v, br_v, bc_v) in enumerate(
            zip(keys_col, status_col, prob_col, circ_col, shadow_col, tray_col, cr_col, cc_col, br_col, bc_col)
        ):
            lbl = str(self.manual_labels.get(key, {}).get("manual_label", ""))
            badge = "[불량]" if lbl == "defect" else "[정상]" if lbl == "good" else "[미정]"
            orig_st = status_val[:1].upper()
            prob = float(prob_v) if not pd.isna(prob_v) else 0.0
            tray_stem = Path(tray_v).stem
            if has_shadow and not pd.isna(sh_v):
                metric_str = f"sh={float(sh_v):+5.1f}"
            else:
                circ = float(circ_v) if not pd.isna(circ_v) else 0.0
                metric_str = f"c={circ:.2f}"
            lines.append(
                f"{badge}({orig_st}) p={prob:.2f} {metric_str} | "
                f"{tray_stem} C({cr_v:02d},{cc_v:02d}) B({br_v:02d},{bc_v:02d})"
            )
            if lbl in ("defect", "good"):
                colored_positions.append((pos, lbl))
            if keep_key and key == keep_key:
                select_pos = pos

        if lines:
            self.ball_listbox.insert(tk.END, *lines)
            for pos, lbl in colored_positions:
                if lbl == "defect":
                    self.ball_listbox.itemconfig(pos, bg="#fee2e2", fg="#991b1b")
                elif lbl == "good":
                    self.ball_listbox.itemconfig(pos, bg="#dcfce7", fg="#166534")

        self._update_summary()
        self._refresh_confirmed_list()

        if self.view_indices:
            self.ball_listbox.selection_clear(0, tk.END)
            self.ball_listbox.selection_set(select_pos)
            self.ball_listbox.activate(select_pos)
            self.ball_listbox.see(select_pos)
            self.current_row_idx = self.view_indices[select_pos]
            self._render_current_ball()
        else:
            self.current_row_idx = None
            self._clear_right_panel()

    def _update_summary(self) -> None:
        total_all = len(self.full_df)
        confirmed_defects = sum(1 for v in self.manual_labels.values() if v.get("manual_label") == "defect")
        marked_goods = sum(1 for v in self.manual_labels.values() if v.get("manual_label") == "good")
        showing = len(self.view_indices)
        self.summary_var.set(
            f"표시: {showing:,} / 전체: {total_all:,} | 불량확정: {confirmed_defects:,} | 정상: {marked_goods:,}"
        )

    def _clear_right_panel(self) -> None:
        self.ball_title_var.set("표시할 항목이 없습니다.")
        self.visual_summary_var.set("")
        self.shadow_summary_var.set("")
        self.raw_img_label.configure(image="", text="이미지 없음")
        self.overlay_img_label.configure(image="", text="이미지 없음")
        self._raw_photo = None
        self._overlay_photo = None
        for item in self.meta_tree.get_children():
            self.meta_tree.delete(item)

    def _refresh_confirmed_list(self) -> None:
        self.confirmed_listbox.delete(0, tk.END)
        self.confirmed_row_indices.clear()

        if self.full_df.empty or not self.manual_labels:
            self.confirmed_frame.configure(text="사용자 불량 확정 리스트 (0개)")
            return

        key_to_idx = dict(zip(self.full_df["_ball_key"].astype(str), self.full_df.index))
        lines: list[str] = []
        tray_counts: dict[str, int] = {}
        for key, rec in self.manual_labels.items():
            if rec.get("manual_label") != "defect":
                continue
            row_idx = key_to_idx.get(key)
            if row_idx is None:
                continue
            self.confirmed_row_indices.append(int(row_idx))
            tray_stem = Path(str(rec.get("tray_image", ""))).stem
            tray_counts[tray_stem] = tray_counts.get(tray_stem, 0) + 1
            cr = int(rec.get("chip_row", 0) or 0)
            cc = int(rec.get("chip_col", 0) or 0)
            br = int(rec.get("ball_row", 0) or 0)
            bc = int(rec.get("ball_col", 0) or 0)
            dtype = str(rec.get("defect_type", "") or "일반 불량")
            lines.append(f"{tray_stem} C({cr:02d},{cc:02d}) B({br:02d},{bc:02d}) | {dtype}")

        if lines:
            self.confirmed_listbox.insert(tk.END, *lines)
        if tray_counts:
            breakdown = ", ".join(f"{tray}:{cnt}" for tray, cnt in sorted(tray_counts.items()))
            title = f"사용자 불량 확정 리스트 ({len(self.confirmed_row_indices)}개 | {breakdown})"
        else:
            title = f"사용자 불량 확정 리스트 ({len(self.confirmed_row_indices)}개)"
        self.confirmed_frame.configure(text=title)

    def _on_confirmed_list_select(self, _event: object) -> None:
        sel = self.confirmed_listbox.curselection()
        if not sel:
            return
        pos = int(sel[0])
        if not (0 <= pos < len(self.confirmed_row_indices)):
            return
        row_idx = self.confirmed_row_indices[pos]
        self.current_row_idx = row_idx
        self._render_current_ball()

        # Sync highlight in top list if visible
        if row_idx in self.view_indices:
            top_pos = self.view_indices.index(row_idx)
            self.ball_listbox.selection_clear(0, tk.END)
            self.ball_listbox.selection_set(top_pos)
            self.ball_listbox.activate(top_pos)
            self.ball_listbox.see(top_pos)

    def _on_list_select(self, _event: object) -> None:
        sel = self.ball_listbox.curselection()
        if not sel:
            return
        pos = int(sel[0])
        if 0 <= pos < len(self.view_indices):
            self.current_row_idx = self.view_indices[pos]
            self._render_current_ball()

    def _move_selection(self, delta: int) -> None:
        if not self.view_indices:
            return
        sel = self.ball_listbox.curselection()
        cur_pos = int(sel[0]) if sel else 0
        next_pos = max(0, min(len(self.view_indices) - 1, cur_pos + delta))
        self.ball_listbox.selection_clear(0, tk.END)
        self.ball_listbox.selection_set(next_pos)
        self.ball_listbox.activate(next_pos)
        self.ball_listbox.see(next_pos)
        self.current_row_idx = self.view_indices[next_pos]
        self._render_current_ball()

    def _get_ref_diameter_for_row(self, row: pd.Series) -> float:
        key = (str(row.get("tray_image", "")), int(row.get("chip_row", 0)), int(row.get("chip_col", 0)))
        return self.chip_ref_diameter.get(key, self.global_ref_diameter)

    def _render_current_ball(self) -> None:
        if self.selected_dir is None or self.current_row_idx is None:
            return
        row = self.full_df.loc[self.current_row_idx]
        key = str(row["_ball_key"])
        manual_rec = self.manual_labels.get(key, {})
        lbl = str(manual_rec.get("manual_label", ""))
        dtype = str(manual_rec.get("defect_type", ""))
        self._set_defect_type_checks_from_str(dtype if lbl == "defect" else "")
        lbl_text = f"불량 확정 ({dtype})" if lbl == "defect" and dtype else "불량 확정" if lbl == "defect" else "정상 처리" if lbl == "good" else "미검수"
        orig_status = str(row.get("status", ""))

        img_path = resolve_ball_image_path(self.selected_dir, row)
        self.ball_title_var.set(
            f"[{lbl_text} | 기존:{orig_status}] {row['tray_image']} | "
            f"Chip({int(row['chip_row'])}, {int(row['chip_col'])}) "
            f"Ball({int(row['ball_row'])}, {int(row['ball_col'])})"
        )

        for item in self.meta_tree.get_children():
            self.meta_tree.delete(item)
        self.meta_tree.insert("", tk.END, values=("manual_label (수동 검수)", lbl_text))
        self.meta_tree.insert("", tk.END, values=("resolved_image_path", str(img_path) if img_path else "파일 없음"))
        for col in self.full_df.columns:
            if col.startswith("_"):
                continue
            val = row[col]
            if isinstance(val, float):
                val_str = f"{val:.4f}" if not pd.isna(val) else ""
            else:
                val_str = "" if pd.isna(val) else str(val)
            self.meta_tree.insert("", tk.END, values=(col, val_str))

        if img_path is None:
            self.raw_img_label.configure(image="", text="이미지 파일을 찾을 수 없음")
            self.overlay_img_label.configure(image="", text="이미지 파일을 찾을 수 없음")
            self.visual_summary_var.set("이미지 파일 경로를 찾지 못했습니다.")
            self.shadow_summary_var.set("")
            return

        image_bgr = cv2.imread(str(img_path))
        if image_bgr is None:
            self.raw_img_label.configure(image="", text="이미지 로드 실패")
            self.overlay_img_label.configure(image="", text="이미지 로드 실패")
            return

        ref_diam = self._get_ref_diameter_for_row(row)
        raw_up, overlay_up, metrics = render_ball_views(
            image_bgr=image_bgr,
            row=row,
            ref_diameter=ref_diam,
            display_size=DISPLAY_SIZE,
            show_ref_circle=self.show_ref_circle_var.get(),
            show_eq_circle=self.show_eq_circle_var.get(),
            show_contour=self.show_contour_var.get(),
            show_crosshair=self.show_crosshair_var.get(),
        )

        self._raw_photo = bgr_to_photo(raw_up)
        self._overlay_photo = bgr_to_photo(overlay_up)
        self.raw_img_label.configure(image=self._raw_photo, text="")
        self.overlay_img_label.configure(image=self._overlay_photo, text="")

        swell_sign = "+" if metrics["swell_px"] >= 0 else ""
        size_state = "부풀음" if metrics["swell_pct"] > 5.0 else "축소" if metrics["swell_pct"] < -5.0 else "정상 크기"
        self.visual_summary_var.set(
            f"직경: {metrics['eq_diameter']:.2f}px (기준: {metrics['ref_diameter']:.2f}px, "
            f"{swell_sign}{metrics['swell_px']:.2f}px / {swell_sign}{metrics['swell_pct']:.1f}% → {size_state}) | "
            f"원형도: {float(row.get('circularity', 0.0) or 0.0):.4f} (일그러짐: {metrics['distortion_pct']:.1f}%)"
        )

        sc = metrics["shadow_contrast"]
        if sc < 15.0:
            shadow_state = "⚠ 하단 그림자 거의 없음 → 미납/납작 불량 의심!"
            self.shadow_summary_label.configure(foreground="#dc2626")
        elif sc < 30.0:
            shadow_state = "하단 그림자 약함 (주의)"
            self.shadow_summary_label.configure(foreground="#d97706")
        else:
            shadow_state = "하단 그림자 뚜렷함 (정상 3D 입체)"
            self.shadow_summary_label.configure(foreground="#0f766e")

        self.shadow_summary_var.set(
            f"하단 그림자 대비: {sc:+.1f} (배경 {metrics['bg_intensity']:.1f} - 하단어두움 {metrics['lower_p15']:.1f}) → {shadow_state}"
        )

    def _apply_label(self, manual_label: str) -> None:
        if self.selected_dir is None or self.save_root_dir is None or self.current_row_idx is None:
            return
        row = self.full_df.loc[self.current_row_idx]
        key = str(row["_ball_key"])
        src_path = resolve_ball_image_path(self.selected_dir, row)
        if src_path is None:
            messagebox.showwarning("경고", "원본 이미지 파일을 찾을 수 없어 저장할 수 없습니다.")
            return

        defect_img_dir = self._defect_images_dir()
        dst_path = defect_img_dir / src_path.name

        if manual_label == "defect":
            defect_img_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_path, dst_path)
            saved_path_str = str(dst_path)
            defect_type = self._get_selected_defect_types_str()
        else:
            if dst_path.exists():
                dst_path.unlink()
            saved_path_str = ""
            defect_type = ""

        record: dict[str, object] = {
            "ball_key": key,
            "manual_label": manual_label,
            "defect_type": defect_type,
            "labeled_at": datetime.now().isoformat(timespec="seconds"),
            "source_image_path": str(src_path),
            "saved_defect_image_path": saved_path_str,
        }
        for col in self.full_df.columns:
            if not col.startswith("_"):
                record[col] = row[col]

        self.manual_labels[key] = record
        self._save_manual_labels_csv()
        self._update_current_list_item_style(manual_label)
        self._refresh_confirmed_list()
        self._update_summary()

        if self.auto_next_var.get():
            if self.filter_var.get() == "미검수만 (defect)":
                self._refresh_list()
            else:
                self._move_selection(1)
        else:
            self._render_current_ball()

    def _update_current_list_item_style(self, manual_label: str) -> None:
        sel = self.ball_listbox.curselection()
        if not sel or self.current_row_idx is None:
            return
        pos = int(sel[0])
        row = self.full_df.loc[self.current_row_idx]
        line, _lbl = self._format_list_line(row)
        self.ball_listbox.delete(pos)
        self.ball_listbox.insert(pos, line)
        if manual_label == "defect":
            self.ball_listbox.itemconfig(pos, bg="#fee2e2", fg="#991b1b")
        elif manual_label == "good":
            self.ball_listbox.itemconfig(pos, bg="#dcfce7", fg="#166534")
        else:
            self.ball_listbox.itemconfig(pos, bg="white", fg="black")
        self.ball_listbox.selection_set(pos)
        self.ball_listbox.activate(pos)

    def _mark_defect(self) -> None:
        self._apply_label("defect")

    def _mark_good(self) -> None:
        self._apply_label("good")

    def _clear_label(self) -> None:
        if self.selected_dir is None or self.save_root_dir is None or self.current_row_idx is None:
            return
        row = self.full_df.loc[self.current_row_idx]
        key = str(row["_ball_key"])
        existing = self.manual_labels.pop(key, None)
        if existing:
            saved_img = str(existing.get("saved_defect_image_path", "") or "")
            if saved_img and Path(saved_img).is_file():
                Path(saved_img).unlink()
            self._save_manual_labels_csv()
        self._update_current_list_item_style("")
        self._refresh_confirmed_list()
        self._update_summary()
        self._render_current_ball()


def main() -> None:
    app = DefectBallLabelerApp()
    app.mainloop()


if __name__ == "__main__":
    main()
