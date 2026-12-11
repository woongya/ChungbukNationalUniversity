from __future__ import annotations

from importlib import import_module
from typing import cast

import cv2
import numpy as np
import pandas as pd
import tkinter as tk
from cv2.typing import MatLike


ImageArray = MatLike
Point = tuple[float, float]
TrayCorners = tuple[Point, Point, Point, Point]


def bgr_to_photo(image_bgr: ImageArray) -> tk.PhotoImage:
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    header = f"P6 {w} {h} 255 ".encode("ascii")
    return tk.PhotoImage(data=header + rgb.tobytes(), format="PPM")


def fit_image(image_bgr: ImageArray, max_width: int, max_height: int, allow_upscale: bool = False) -> ImageArray:
    h, w = image_bgr.shape[:2]
    scale = min(max_width / max(w, 1), max_height / max(h, 1))
    if not allow_upscale:
        scale = min(scale, 1.0)
    return cv2.resize(image_bgr, (max(1, int(w * scale)), max(1, int(h * scale))))


def grade_color(grade: str) -> str:
    if grade == "A":
        return "#86efac"
    if grade == "B":
        return "#fde68a"
    if grade == "C":
        return "#fca5a5"
    return "#e2e8f0"


def format_stats(ball_df: pd.DataFrame, chip_df: pd.DataFrame) -> str:
    if ball_df.empty or chip_df.empty:
        return "분석된 Ball/Chip 데이터가 없습니다."
    counts = chip_df["pred_grade"].value_counts().to_dict()
    t1 = float(chip_df["T1"].iloc[0])
    t2 = float(chip_df["T2"].iloc[0])
    high = int((ball_df["defect_prob"] >= 0.7).sum())
    return (
        f"총 Ball: {len(ball_df)}개\n"
        f"분석 Chip: {len(chip_df)}개\n\n"
        f"평균 불량 확률: {float(ball_df['defect_prob'].mean()):.2%}\n"
        f"고위험 Ball(>=70%): {high}개\n\n"
        f"A 등급: {counts.get('A', 0)}개\n"
        f"B 등급: {counts.get('B', 0)}개\n"
        f"C 등급: {counts.get('C', 0)}개"
        #f"\n\n최적 T1: {t1:.3f}\n"
        #f"최적 T2: {t2:.3f}"
    )


def corner_crops(image_bgr: ImageArray) -> dict[str, ImageArray]:
    h, w = image_bgr.shape[:2]
    crop_h = min(900, h)
    crop_w = min(600, w)
    return {
        "좌상": image_bgr[0:crop_h, 0:crop_w],
        "우상": image_bgr[0:crop_h, max(0, w - crop_w) : w],
        "좌하": image_bgr[max(0, h - crop_h) : h, 0:crop_w],
        "우하": image_bgr[max(0, h - crop_h) : h, max(0, w - crop_w) : w],
    }


def make_corner_steps(org_image: ImageArray, crop_bgr: ImageArray, mode: int, crop_origin: tuple[int, int]) -> list[tuple[str, ImageArray]]:
    detector = import_module("02_chip_corner_detector")
    return detector.build_corner_steps(org_image, crop_bgr, mode, crop_origin)


def detect_tray_corners(image_bgr: ImageArray, tray_bbox: tuple[int, int, int, int]) -> TrayCorners:
    x, y, w, h = tray_bbox
    if w <= 0 or h <= 0:
        return (
            (0.0, 0.0),
            (0.0, 0.0),
            (0.0, 0.0),
            (0.0, 0.0),
        )

    tray_roi = image_bgr[y : y + h, x : x + w]
    fallback: TrayCorners = (
        (float(x), float(y)),
        (float(x + w - 1), float(y)),
        (float(x), float(y + h - 1)),
        (float(x + w - 1), float(y + h - 1)),
    )

    try:
        detector = import_module("02_chip_corner_detector")
        corners: list[Point | None] = [None, None, None, None]
        for _name, mode, origin, crop in detector.corner_crop_infos(tray_roi):
            result = detector.detect_corner(tray_roi, crop, mode, origin)
            cx, cy = result.image_corner
            corners[mode] = (float(x + cx), float(y + cy))
        if all(corner is not None for corner in corners):
            return cast(TrayCorners, tuple(corners))
    except Exception:
        pass

    return fallback


def interpolate_chip_center(tray_corners: TrayCorners, row: int, col: int, rows: int, cols: int) -> Point:
    row_ratios, col_ratios = get_chip_center_ratios(tray_corners, rows, cols)
    tl, tr, bl, br = [np.array(point, dtype=np.float32) for point in tray_corners]
    u = col_ratios[col] if 0 <= col < len(col_ratios) else (col + 0.5) / max(cols, 1)
    v = row_ratios[row] if 0 <= row < len(row_ratios) else (row + 0.5) / max(rows, 1)
    top = tl + (tr - tl) * u
    bottom = bl + (br - bl) * u
    center = top + (bottom - top) * v
    return float(center[0]), float(center[1])


def interpolate_between(p0: Point, p1: Point, ratio: float) -> Point:
    x0, y0 = p0
    x1, y1 = p1
    return (x0 + (x1 - x0) * ratio, y0 + (y1 - y0) * ratio)


def round_point(point: Point) -> tuple[int, int]:
    return int(round(point[0])), int(round(point[1]))


def axis_center_ratios(count: int, chip_size: float, total_span: float) -> list[float]:
    if count <= 0:
        return []
    if count == 1:
        return [0.5]
    if total_span <= chip_size * count:
        return [(idx + 0.5) / count for idx in range(count)]

    gap_size = (total_span - chip_size * count) / (count - 1)
    pitch = chip_size + gap_size
    return [((chip_size * 0.5) + idx * pitch) / total_span for idx in range(count)]


def get_chip_center_ratios(tray_corners: TrayCorners, rows: int, cols: int) -> tuple[list[float], list[float]]:
    detector = import_module("02_chip_corner_detector")
    cfg = detector.CornerDetectorConfig()
    tl, tr, bl, br = [np.array(point, dtype=np.float32) for point in tray_corners]
    avg_w = float((np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) * 0.5)
    avg_h = float((np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) * 0.5)
    row_ratios = axis_center_ratios(rows, float(cfg.chip_h), avg_h)
    col_ratios = axis_center_ratios(cols, float(cfg.chip_w), avg_w)
    return row_ratios, col_ratios


def build_selected_image_overlay(
    image_bgr: ImageArray,
    tray_corners: TrayCorners,
    rows: int,
    cols: int,
    show_corners: bool,
    show_center_grid: bool,
    defect_points: list[tuple[int, int, float]] | None = None,
    high_risk_threshold: float = 0.7,
) -> ImageArray:
    overlay = image_bgr.copy()
    tl, tr, bl, br = tray_corners
    row_ratios, col_ratios = get_chip_center_ratios(tray_corners, rows, cols)

    if show_center_grid:
        for v_idx, v in enumerate(row_ratios):
            left = interpolate_between(tl, bl, v)
            right = interpolate_between(tr, br, v)
            cv2.line(overlay, round_point(left), round_point(right), (0, 255, 255), 1, cv2.LINE_AA)
            # Draw row number
            text_pos_y = int(left[1])
            text_pos_x = int(left[0]) - 20 # Offset to the left of the line
            cv2.putText(overlay, str(v_idx + 1), (text_pos_x, text_pos_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)

        for u_idx, u in enumerate(col_ratios):
            top = interpolate_between(tl, tr, u)
            bottom = interpolate_between(bl, br, u)
            cv2.line(overlay, round_point(top), round_point(bottom), (255, 255, 0), 1, cv2.LINE_AA)
            # Draw column number
            text_pos_x = int(top[0])
            text_pos_y = int(top[1]) - 10 # Offset above the line
            cv2.putText(overlay, str(u_idx + 1), (text_pos_x, text_pos_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1, cv2.LINE_AA)


    if show_corners:
        polygon = np.array([round_point(tl), round_point(tr), round_point(br), round_point(bl)], dtype=np.int32)
        cv2.polylines(overlay, [polygon], True, (0, 165, 255), 2, cv2.LINE_AA)
        for point in tray_corners:
            cv2.circle(overlay, round_point(point), 7, (0, 0, 255), -1, cv2.LINE_AA)

    if defect_points:
        for x, y, prob in defect_points:
            color = (0, 0, 255) if prob >= high_risk_threshold else (0, 200, 255)
            cv2.circle(overlay, (int(x), int(y)), 9, color, 1, cv2.LINE_AA)

    return overlay
