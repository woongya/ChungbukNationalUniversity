from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from cv2.typing import MatLike

from importlib import import_module

_chip_corner_detector = import_module("02_chip_corner_detector")
CornerDetectionResult = _chip_corner_detector.CornerDetectionResult
CornerDetectorConfig = _chip_corner_detector.CornerDetectorConfig
corner_crop_infos = _chip_corner_detector.corner_crop_infos
detect_corner = _chip_corner_detector.detect_corner


ImageArray = MatLike
Point = tuple[float, float]
TrayCorners = tuple[Point, Point, Point, Point]


@dataclass
class SplitChipView:
    row: int
    col: int
    title: str
    tray_crop: ImageArray
    corner_overlay: ImageArray
    final_chip: ImageArray
    center: Point
    corners: TrayCorners
    ball_centers: list[tuple[int, int, int, int]] | None = None
    analysis_summary: str = ""
    ball_items: list[tuple[str, str]] | None = None
    ball_centers_overlay: ImageArray | None = None
    ball_segmentation_overlay: ImageArray | None = None
    ball_probability_overlay: ImageArray | None = None


def interpolate_between(p0: Point, p1: Point, ratio: float) -> Point:
    x0, y0 = p0
    x1, y1 = p1
    return (x0 + (x1 - x0) * ratio, y0 + (y1 - y0) * ratio)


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
    cfg = CornerDetectorConfig()
    tl, tr, bl, br = [np.array(point, dtype=np.float32) for point in tray_corners]
    avg_w = float((np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) * 0.5)
    avg_h = float((np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) * 0.5)
    row_ratios = axis_center_ratios(rows, float(cfg.chip_h), avg_h)
    col_ratios = axis_center_ratios(cols, float(cfg.chip_w), avg_w)
    return row_ratios, col_ratios


def interpolate_chip_center(tray_corners: TrayCorners, row: int, col: int, rows: int, cols: int) -> Point:
    row_ratios, col_ratios = get_chip_center_ratios(tray_corners, rows, cols)
    tl, tr, bl, br = [np.array(point, dtype=np.float32) for point in tray_corners]
    u = col_ratios[col] if 0 <= col < len(col_ratios) else (col + 0.5) / max(cols, 1)
    v = row_ratios[row] if 0 <= row < len(row_ratios) else (row + 0.5) / max(rows, 1)
    top = tl + (tr - tl) * u
    bottom = bl + (br - bl) * u
    center = top + (bottom - top) * v
    return float(center[0]), float(center[1])


def clamp_bounds(x1: int, y1: int, x2: int, y2: int, width: int, height: int) -> tuple[int, int, int, int]:
    left = max(0, min(width - 1, x1))
    top = max(0, min(height - 1, y1))
    right = max(left + 1, min(width, x2))
    bottom = max(top + 1, min(height, y2))
    return left, top, right, bottom


def order_corners(corners: list[Point]) -> TrayCorners:
    pts = np.array(corners, dtype=np.float32)
    sums = pts.sum(axis=1)
    diffs = pts[:, 0] - pts[:, 1]
    tl = tuple(pts[np.argmin(sums)])
    br = tuple(pts[np.argmax(sums)])
    tr = tuple(pts[np.argmax(diffs)])
    bl = tuple(pts[np.argmin(diffs)])
    return tl, tr, bl, br


def round_point(point: Point) -> tuple[int, int]:
    return int(round(point[0])), int(round(point[1]))


def save_split_chip_debug_images(chips: list[SplitChipView], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for chip in chips:
        prefix = f"r{chip.row + 1:02d}_c{chip.col + 1:02d}"
        cv2.imwrite(str(output_dir / f"{prefix}_tray_crop.png"), chip.tray_crop)
        cv2.imwrite(str(output_dir / f"{prefix}_corner_detect.png"), chip.corner_overlay)
        cv2.imwrite(str(output_dir / f"{prefix}_result_chip.png"), chip.final_chip)
        if chip.ball_centers_overlay is not None:
            cv2.imwrite(str(output_dir / f"{prefix}_ball_centers.png"), chip.ball_centers_overlay)
        if chip.ball_segmentation_overlay is not None:
            cv2.imwrite(str(output_dir / f"{prefix}_ball_segmentation.png"), chip.ball_segmentation_overlay)
        if chip.ball_probability_overlay is not None:
            cv2.imwrite(str(output_dir / f"{prefix}_ball_probability.png"), chip.ball_probability_overlay)


def detect_chip_corners(chip_crop: ImageArray) -> tuple[TrayCorners, ImageArray, list[CornerDetectionResult]]:
    cfg = CornerDetectorConfig()
    cfg.use_start_point_peak_grouping = True
    cfg.row_peak_start_ratio = 0.5
    cfg.col_peak_start_ratio = 0.5
    cfg.row_peak_pre_count = 10
    cfg.row_peak_post_count = 10
    cfg.col_peak_pre_count = 5
    cfg.col_peak_post_count = 5
    fallback: TrayCorners = (
        (0.0, 0.0),
        (float(chip_crop.shape[1] - 1), 0.0),
        (0.0, float(chip_crop.shape[0] - 1)),
        (float(chip_crop.shape[1] - 1), float(chip_crop.shape[0] - 1)),
    )
    points: list[Point] = []
    results: list[CornerDetectionResult] = []
    overlay = chip_crop.copy()
    try:
        for _name, mode, origin, crop in corner_crop_infos(chip_crop, cfg):
            result = detect_corner(chip_crop, crop, mode, origin, cfg)
            results.append(result)
            x, y = result.image_corner
            points.append((float(x), float(y)))
            if result.overlay is not None:
                overlay = cv2.addWeighted(overlay, 0.6, result.overlay, 0.4, 0.0)
    except Exception:
        return fallback, draw_detected_chip_corners(chip_crop, fallback), []
    if len(points) != 4:
        return fallback, draw_detected_chip_corners(chip_crop, fallback), results
    corners = order_corners(points)
    return corners, draw_detected_chip_corners(overlay, corners), results


def draw_detected_chip_corners(chip_crop: ImageArray, corners: TrayCorners) -> ImageArray:
    overlay = chip_crop.copy()
    polygon = np.array([round_point(corners[0]), round_point(corners[1]), round_point(corners[3]), round_point(corners[2])], dtype=np.int32)
    cv2.polylines(overlay, [polygon], True, (0, 255, 255), 2, cv2.LINE_AA)
    colors = ((0, 0, 255), (255, 0, 255), (255, 255, 0), (0, 255, 0))
    for point, color in zip(corners, colors):
        cv2.circle(overlay, round_point(point), 6, color, -1, cv2.LINE_AA)
    return overlay


def rectify_chip(chip_crop: ImageArray, corners: TrayCorners) -> ImageArray:
    matrix, size = chip_rectify_transform(corners)
    return cv2.warpPerspective(chip_crop, matrix, size)


def chip_rectify_transform(corners: TrayCorners) -> tuple[np.ndarray, tuple[int, int]]:
    cfg = CornerDetectorConfig()
    src = np.array([corners[0], corners[1], corners[2], corners[3]], dtype=np.float32)
    dst = np.array(
        [
            [0.0, 0.0],
            [float(cfg.chip_w - 1), 0.0],
            [0.0, float(cfg.chip_h - 1)],
            [float(cfg.chip_w - 1), float(cfg.chip_h - 1)],
        ],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(src, dst)
    return matrix, (int(cfg.chip_w), int(cfg.chip_h))


def project_ball_centers(
    chip_crop: ImageArray,
    corners: TrayCorners,
    corner_results: list[CornerDetectionResult],
) -> list[tuple[int, int, int, int]]:
    if not corner_results:
        return []

    best_result = max(
        corner_results,
        key=lambda result: len(result.row_peaks) * len(result.col_peaks),
        default=None,
    )
    if best_result is None or not best_result.row_peaks or not best_result.col_peaks:
        return []

    matrix, size = chip_rectify_transform(corners)
    origin_x = best_result.ball_image_corner[0] - best_result.ball_corner[0]
    origin_y = best_result.ball_image_corner[1] - best_result.ball_corner[1]
    centers: list[tuple[int, int, int, int]] = []
    for row_idx, row_peak in enumerate(best_result.row_peaks):
        for col_idx, col_peak in enumerate(best_result.col_peaks):
            src_point = np.array(
                [[[float(origin_x + col_peak.peak_index), float(origin_y + row_peak.peak_index)]]],
                dtype=np.float32,
            )
            dst_point = cv2.perspectiveTransform(src_point, matrix)[0, 0]
            x_value = int(round(float(dst_point[0])))
            y_value = int(round(float(dst_point[1])))
            x_value = max(0, min(size[0] - 1, x_value))
            y_value = max(0, min(size[1] - 1, y_value))
            centers.append((row_idx, col_idx, x_value, y_value))
    return centers


def extract_single_split_chip(
    image_bgr: ImageArray,
    tray_corners: TrayCorners,
    rows: int,
    cols: int,
    row: int,
    col: int,
    pad_x: int,
    pad_y: int,
) -> SplitChipView:
    cfg = CornerDetectorConfig()
    h, w = image_bgr.shape[:2]
    center_x, center_y = interpolate_chip_center(tray_corners, row, col, rows, cols)
    x1 = int(round(center_x - cfg.chip_w / 2 - pad_x))
    y1 = int(round(center_y - cfg.chip_h / 2 - pad_y))
    x2 = int(round(center_x + cfg.chip_w / 2 + pad_x))
    y2 = int(round(center_y + cfg.chip_h / 2 + pad_y))
    left, top, right, bottom = clamp_bounds(x1, y1, x2, y2, w, h)
    tray_crop = image_bgr[top:bottom, left:right].copy()
    local_corners, corner_overlay, corner_results = detect_chip_corners(tray_crop)
    final_chip = rectify_chip(tray_crop, local_corners)
    ball_centers = project_ball_centers(tray_crop, local_corners, corner_results)
    global_corners = order_corners([(cx + left, cy + top) for cx, cy in local_corners])
    return SplitChipView(
        row=row,
        col=col,
        title=f"Chip (Y={row + 1}, X={col + 1})",
        tray_crop=tray_crop,
        corner_overlay=corner_overlay,
        final_chip=final_chip,
        center=(center_x, center_y),
        corners=global_corners,
        ball_centers=ball_centers,
    )


def extract_split_chips(
    image_bgr: ImageArray,
    tray_corners: TrayCorners,
    rows: int,
    cols: int,
    debug_output_dir: Path | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> list[SplitChipView]:
    cfg = CornerDetectorConfig()
    h, w = image_bgr.shape[:2]
    row_ratios, col_ratios = get_chip_center_ratios(tray_corners, rows, cols)
    if len(row_ratios) >= 2:
        row_step = abs(row_ratios[1] - row_ratios[0])
    else:
        row_step = cfg.chip_h / max(h, 1)
    if len(col_ratios) >= 2:
        col_step = abs(col_ratios[1] - col_ratios[0])
    else:
        col_step = cfg.chip_w / max(w, 1)

    tl, tr, bl, br = [np.array(point, dtype=np.float32) for point in tray_corners]
    avg_w = float((np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) * 0.5)
    avg_h = float((np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) * 0.5)
    pitch_w_px = col_step * avg_w
    pitch_h_px = row_step * avg_h
    pad_x = max(10, int(round(max(0.0, pitch_w_px - cfg.chip_w) * 0.6)))
    pad_y = max(10, int(round(max(0.0, pitch_h_px - cfg.chip_h) * 0.6)))

    chips: list[SplitChipView] = []
    total = rows * cols
    current = 0
    for row in range(rows):
        for col in range(cols):
            current += 1
            if progress_callback is not None:
                progress_callback(current, total)
            chips.append(
                extract_single_split_chip(
                    image_bgr=image_bgr,
                    tray_corners=tray_corners,
                    rows=rows,
                    cols=cols,
                    row=row,
                    col=col,
                    pad_x=pad_x,
                    pad_y=pad_y,
                )
            )
    if debug_output_dir is not None:
        save_split_chip_debug_images(chips, debug_output_dir)
    return chips


def main() -> None:
    # Edit these values directly when testing this module by itself.
    sample_image = Path("datas/TB_000.tiff")
    sample_output_dir = Path("outputs/chip_splitter_single_test")
    sample_chip_rows = 15
    sample_chip_cols = 8
    sample_row = 10   # zero-based
    sample_col = 4    # zero-based

    _pipeline = import_module("05_tray_ball_analysis_pipeline")
    detect_tray_corners = _pipeline.detect_tray_corners
    detect_tray_roi = _pipeline.detect_tray_roi

    image = cv2.imread(str(sample_image))
    if image is None:
        raise FileNotFoundError(f"Cannot read image: {sample_image}")

    _tray_roi, bbox = detect_tray_roi(image)
    tray_corners = detect_tray_corners(image, bbox)

    cfg = CornerDetectorConfig()
    h, w = image.shape[:2]
    row_ratios, col_ratios = get_chip_center_ratios(tray_corners, sample_chip_rows, sample_chip_cols)
    row_step = abs(row_ratios[1] - row_ratios[0]) if len(row_ratios) >= 2 else cfg.chip_h / max(h, 1)
    col_step = abs(col_ratios[1] - col_ratios[0]) if len(col_ratios) >= 2 else cfg.chip_w / max(w, 1)

    tl, tr, bl, br = [np.array(point, dtype=np.float32) for point in tray_corners]
    avg_w = float((np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) * 0.5)
    avg_h = float((np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) * 0.5)
    pitch_w_px = col_step * avg_w
    pitch_h_px = row_step * avg_h
    pad_x = max(10, int(round(max(0.0, pitch_w_px - cfg.chip_w) * 0.6)))
    pad_y = max(10, int(round(max(0.0, pitch_h_px - cfg.chip_h) * 0.6)))

    chip = extract_single_split_chip(
        image_bgr=image,
        tray_corners=tray_corners,
        rows=sample_chip_rows,
        cols=sample_chip_cols,
        row=sample_row,
        col=sample_col,
        pad_x=pad_x,
        pad_y=pad_y,
    )

    sample_output_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"r{sample_row + 1:02d}_c{sample_col + 1:02d}"
    cv2.imwrite(str(sample_output_dir / f"{prefix}_tray_crop.png"), chip.tray_crop)
    cv2.imwrite(str(sample_output_dir / f"{prefix}_corner_detect.png"), chip.corner_overlay)
    cv2.imwrite(str(sample_output_dir / f"{prefix}_final_chip.png"), chip.final_chip)

    if chip.ball_centers:
        centers_overlay = chip.final_chip.copy()
        for _ball_row, _ball_col, cx, cy in chip.ball_centers:
            cv2.circle(centers_overlay, (cx, cy), 3, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.imwrite(str(sample_output_dir / f"{prefix}_ball_centers.png"), centers_overlay)

    print(f"[DONE] saved test outputs to: {sample_output_dir}")
    print(f"[CHIP] row={sample_row + 1} col={sample_col + 1}")
    print(f"[BALL CENTERS] {len(chip.ball_centers or [])}")


if __name__ == "__main__":
    main()
