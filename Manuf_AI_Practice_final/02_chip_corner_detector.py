from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from cv2.typing import MatLike

from importlib import import_module

_bright_ratio_analyzer = import_module("01_bright_ratio_analyzer")
BrightRatioAnalyzer = _bright_ratio_analyzer.BrightRatioAnalyzer
PeakInfo = _bright_ratio_analyzer.PeakInfo
SlopeInfo = _bright_ratio_analyzer.SlopeInfo


ImageArray = MatLike


@dataclass
class CornerDetectorConfig:
    detect_width: int = 600
    detect_height: int = 900
    bilateral_d: int = -1
    bilateral_sigma_color: float = 10.0
    bilateral_sigma_space: float = 20.0
    slope_window: int = 4
    slope_threshold: float = 0.05
    max_peak_center_width: int = 14
    chip_body_bright_ratio: float = 0.55
    chart_width: int = 200
    chart_height: int = 200
    margin_ratio: float = 0.08

    chip_w = 318            # 실제 chip 폭
    chip_h = 475            # 실제 chip 높이

    ball_gab_x = 25         # 실제 ball 크기
    ball_gab_y = 22         #
    balls_cell_gab_w = 64   # 실제 ball간의 간격
    balls_cell_gab_h = 50   #

    ball_l_dist_center_x = 20
    ball_t_dist_center_y = 18
    ball_r_dist_center_x = 20
    ball_b_dist_center_y = 24
    use_start_point_peak_grouping: bool = False
    row_peak_start_ratio: float = 0.5
    col_peak_start_ratio: float = 0.5
    row_peak_pre_count: int = 10
    row_peak_post_count: int = 10
    col_peak_pre_count: int = 5
    col_peak_post_count: int = 5


@dataclass
class CornerDetectionResult:
    mode: int
    name: str
    ball_corner: tuple[int, int]
    local_corner: tuple[int, int]
    ball_image_corner: tuple[int, int]
    image_corner: tuple[int, int]
    is_top: bool
    row_ratio: list[float]
    col_ratio: list[float]
    row_rises: list[SlopeInfo] = field(default_factory=list)
    row_falls: list[SlopeInfo] = field(default_factory=list)
    col_rises: list[SlopeInfo] = field(default_factory=list)
    col_falls: list[SlopeInfo] = field(default_factory=list)
    row_peaks: list[PeakInfo] = field(default_factory=list)
    col_peaks: list[PeakInfo] = field(default_factory=list)
    bilateral: ImageArray | None = None
    overlay: ImageArray | None = None
    ratio_overlay: ImageArray | None = None


def corner_crop_infos(image_bgr: ImageArray, config: CornerDetectorConfig | None = None) -> list[tuple[str, int, tuple[int, int], ImageArray]]:
    cfg = config or CornerDetectorConfig()
    h, w = image_bgr.shape[:2]
    crop_w = min(cfg.detect_width, w)
    crop_h = min(cfg.detect_height, h)
    return [
        ("좌상", 0, (0, 0), image_bgr[0:crop_h, 0:crop_w]),
        ("우상", 1, (w - crop_w, 0), image_bgr[0:crop_h, w - crop_w : w]),
        ("좌하", 2, (0, h - crop_h), image_bgr[h - crop_h : h, 0:crop_w]),
        ("우하", 3, (w - crop_w, h - crop_h), image_bgr[h - crop_h : h, w - crop_w : w]),
    ]


def detect_corner(
    org_image: ImageArray,
    sub_img: ImageArray,
    mode: int,
    crop_origin: tuple[int, int] = (0, 0),
    config: CornerDetectorConfig | None = None,
) -> CornerDetectionResult:
    cfg = config or CornerDetectorConfig()
    d = cfg.bilateral_d if cfg.bilateral_d > 0 else 7
    bilateral = cv2.bilateralFilter(sub_img, d, cfg.bilateral_sigma_color, cfg.bilateral_sigma_space)

    row_ratio = calc_bright_ratio(bilateral, axis=1)
    col_ratio = calc_bright_ratio(bilateral, axis=0)
    row_scan = BrightRatioAnalyzer.find_rises_and_falls(row_ratio, cfg.slope_window, cfg.slope_threshold)
    col_scan = BrightRatioAnalyzer.find_rises_and_falls(col_ratio, cfg.slope_window, cfg.slope_threshold)

    h, w = bilateral.shape[:2]
    row_min_gap = CornerDetectorConfig.ball_gab_x * 0.7
    row_max_gap = CornerDetectorConfig.balls_cell_gab_w * 0.7
    col_min_gap = CornerDetectorConfig.ball_gab_y * 0.7
    col_max_gap = CornerDetectorConfig.balls_cell_gab_h * 0.7
    if cfg.use_start_point_peak_grouping:
        row_start_point = clamp_int(int(h * cfg.row_peak_start_ratio), 0, h - 1)
        col_start_point = clamp_int(int(w * cfg.col_peak_start_ratio), 0, w - 1)
        row_peaks = BrightRatioAnalyzer.get_peak_by_start_point_group(
            row_ratio,
            row_scan.rises,
            row_scan.falls,
            row_start_point,
            cfg.row_peak_pre_count,
            cfg.row_peak_post_count,
            cfg.max_peak_center_width,
            cfg.ball_gab_y,
        )
        col_peaks = BrightRatioAnalyzer.get_peak_by_start_point_group(
            col_ratio,
            col_scan.rises,
            col_scan.falls,
            col_start_point,
            cfg.col_peak_pre_count,
            cfg.col_peak_post_count,
            cfg.max_peak_center_width,
            cfg.ball_gab_x,
        )
    else:
        row_peaks = BrightRatioAnalyzer.get_peak_by_group(
            row_ratio,
            row_scan.rises,
            row_scan.falls,
            cfg.max_peak_center_width,
            row_min_gap,
            row_max_gap,
            10,
            2,
        )
        col_peaks = BrightRatioAnalyzer.get_peak_by_group(
            col_ratio,
            col_scan.rises,
            col_scan.falls,
            cfg.max_peak_center_width,
            col_min_gap,
            col_max_gap,
            5,
            2,
        )
    is_top = len(row_peaks) < 18 and len(col_peaks) < 9

    min_x = int(w * cfg.margin_ratio)
    max_x = int(w * (1.0 - cfg.margin_ratio))
    min_y = int(h * cfg.margin_ratio)
    max_y = int(h * (1.0 - cfg.margin_ratio))

    x, y, selected = choose_corner(mode, w, h, is_top, row_scan.rises, row_scan.falls, col_scan.rises, col_scan.falls, row_peaks, col_peaks, min_x, max_x, min_y, max_y)
    ball_x = clamp_int(x, 0, w - 1)
    ball_y = clamp_int(y, 0, h - 1)
    x, y = offset_corner_from_ball(mode, ball_x, ball_y, w, h, cfg)
    image_corner = (crop_origin[0] + x, crop_origin[1] + y)
    ball_image_corner = (crop_origin[0] + ball_x, crop_origin[1] + ball_y)

    ratio_overlay = draw_ratio_overlay(
        sub_img,
        row_ratio,
        col_ratio,
        selected,
        (ball_x, ball_y),
        cfg,
        row_scan.rises,
        row_scan.falls,
        col_scan.rises,
        col_scan.falls,
        row_peaks,
        col_peaks,
    )
    overlay = draw_corner_overlay(
        sub_img,
        selected,
        (ball_x, ball_y),
        (x, y),
        row_scan.rises,
        row_scan.falls,
        col_scan.rises,
        col_scan.falls,
        row_peaks,
        col_peaks,
        row_ratio,
        col_ratio,
    )
    return CornerDetectionResult(
        mode=mode,
        name=corner_name(mode),
        ball_corner=(ball_x, ball_y),
        local_corner=(x, y),
        ball_image_corner=ball_image_corner,
        image_corner=image_corner,
        is_top=is_top,
        row_ratio=row_ratio,
        col_ratio=col_ratio,
        row_rises=row_scan.rises,
        row_falls=row_scan.falls,
        col_rises=col_scan.rises,
        col_falls=col_scan.falls,
        row_peaks=row_peaks,
        col_peaks=col_peaks,
        bilateral=bilateral,
        overlay=overlay,
        ratio_overlay=ratio_overlay,
    )


def build_corner_steps(org_image: ImageArray, sub_img: ImageArray, mode: int, crop_origin: tuple[int, int] = (0, 0)) -> list[tuple[str, ImageArray]]:
    result = detect_corner(org_image, sub_img, mode, crop_origin)
    return [
        ("원본 Crop", sub_img),
        ("Bilateral Filter", result.bilateral if result.bilateral is not None else sub_img),
        (f"Bright Ratio / Corner {result.local_corner}", result.ratio_overlay if result.ratio_overlay is not None else sub_img),
        ("Corner Result", result.overlay if result.overlay is not None else sub_img),
    ]


def calc_bright_ratio(image: ImageArray, axis: int) -> list[float]:
    normalized = image.astype(np.float32) / 255.0
    if len(normalized.shape) == 3:
        normalized = np.mean(normalized, axis=2)
    if axis == 1:
        return np.mean(normalized, axis=1).astype(float).tolist()
    return np.mean(normalized, axis=0).astype(float).tolist()


def choose_corner(
    mode: int,
    width: int,
    height: int,
    is_top: bool,
    row_rises: list[SlopeInfo],
    row_falls: list[SlopeInfo],
    col_rises: list[SlopeInfo],
    col_falls: list[SlopeInfo],
    row_peaks: list[PeakInfo],
    col_peaks: list[PeakInfo],
    min_x: int,
    max_x: int,
    min_y: int,
    max_y: int,
) -> tuple[int, int, dict[str, list[int]]]:
    selected: dict[str, list[int]] = {"rows": [], "cols": []}
    if is_top:
        x_guess = width // 2
        y_guess = height // 2
        if mode == 0:
            x = last_before(BrightRatioAnalyzer.filter_slopes(col_rises, 0.2, 0, min_x), x_guess, width // 4)
            y = last_before(BrightRatioAnalyzer.filter_slopes(row_rises, 0.2, 0, min_y), y_guess, height // 4)
        elif mode == 1:
            x = first_after(BrightRatioAnalyzer.filter_slopes(col_falls, 0.2, max_x), x_guess, width * 3 // 4)
            y = last_before(BrightRatioAnalyzer.filter_slopes(row_rises, 0.2, 0, min_y), y_guess, height // 4)
        elif mode == 2:
            x = last_before(BrightRatioAnalyzer.filter_slopes(col_rises, 0.2, 0, min_x), x_guess, width // 4)
            y = first_after(BrightRatioAnalyzer.filter_slopes(row_falls, 0.2, max_y), y_guess, height * 3 // 4)
        else:
            x = first_after(BrightRatioAnalyzer.filter_slopes(col_falls, 0.2, max_x), x_guess, width * 3 // 4)
            y = first_after(BrightRatioAnalyzer.filter_slopes(row_falls, 0.2, max_y), y_guess, height * 3 // 4)
    else:
        x = peak_edge(col_peaks, mode in (1, 3), width)
        y = peak_edge(row_peaks, mode in (2, 3), height)
    selected["cols"].append(x)
    selected["rows"].append(y)
    return x, y, selected


def offset_corner_from_ball(
    mode: int,
    x: int,
    y: int,
    width: int,
    height: int,
    config: CornerDetectorConfig,
) -> tuple[int, int]:
    if mode == 0:
        corner_x = x - config.ball_l_dist_center_x
        corner_y = y - config.ball_t_dist_center_y
    elif mode == 1:
        corner_x = x + config.ball_r_dist_center_x
        corner_y = y - config.ball_t_dist_center_y
    elif mode == 2:
        corner_x = x - config.ball_l_dist_center_x
        corner_y = y + config.ball_b_dist_center_y
    else:
        corner_x = x + config.ball_r_dist_center_x
        corner_y = y + config.ball_b_dist_center_y
    return clamp_int(corner_x, 0, width - 1), clamp_int(corner_y, 0, height - 1)


def first_after(slopes: list[SlopeInfo], index: int, fallback: int) -> int:
    candidates = [s.center_index for s in slopes if index < s.center_index]
    return candidates[0] if candidates else fallback


def last_before(slopes: list[SlopeInfo], index: int, fallback: int) -> int:
    candidates = [s.center_index for s in slopes if s.center_index < index]
    return candidates[-1] if candidates else fallback


def peak_edge(peaks: list[PeakInfo], use_last: bool, fallback_limit: int) -> int:
    if not peaks:
        return int(fallback_limit * (0.75 if use_last else 0.25))
    ordered = sorted(peaks, key=lambda p: p.peak_index)
    return ordered[-1].peak_index if use_last else ordered[0].peak_index


def draw_corner_overlay(
    image_bgr: ImageArray,
    selected: dict[str, list[int]],
    ball_corner: tuple[int, int],
    chip_corner: tuple[int, int],
    row_rises: list[SlopeInfo],
    row_falls: list[SlopeInfo],
    col_rises: list[SlopeInfo],
    col_falls: list[SlopeInfo],
    row_peaks: list[PeakInfo],
    col_peaks: list[PeakInfo],
    row_ratio: list[float],
    col_ratio: list[float],
) -> ImageArray:
    overlay = image_bgr.copy()
    h, w = overlay.shape[:2]
    row_line_len = 200 # min(w - 1, max(1, int(max(row_ratio, default=0.0) * w * 2)))
    col_line_len = 200 # min(h - 1, max(1, int(max(col_ratio, default=0.0) * h * 2)))
    draw_slope_lines(overlay, row_rises, True, (255, 0, 0), 1, row_line_len)
    draw_slope_lines(overlay, col_rises, False, (255, 0, 0), 1, col_line_len)
    draw_slope_lines(overlay, row_falls, True, (0, 255, 0), 1, row_line_len)
    draw_slope_lines(overlay, col_falls, False, (0, 255, 0), 1, col_line_len)
    draw_peak_lines(overlay, row_peaks, True, (0, 0, 255), 1)
    draw_peak_lines(overlay, col_peaks, False, (0, 0, 255), 1)
    # for y in selected.get("rows", []):
    #     cv2.line(overlay, (0, y), (w - 1, y), (0, 255, 255), 2)
    # for x in selected.get("cols", []):
    #     cv2.line(overlay, (x, 0), (x, h - 1), (0, 255, 255), 2)
    cv2.circle(overlay, ball_corner, 6, (255, 0, 255), 2)
    cv2.line(overlay, ball_corner, chip_corner, (255, 255, 255), 2)
    cv2.circle(overlay, chip_corner, 10, (255, 255, 0), 2)
    return overlay


def draw_ratio_overlay(
    image_bgr: ImageArray,
    row_ratio: list[float],
    col_ratio: list[float],
    selected: dict[str, list[int]],
    ball_corner: tuple[int, int],
    config: CornerDetectorConfig,
    row_rises: list[SlopeInfo],
    row_falls: list[SlopeInfo],
    col_rises: list[SlopeInfo],
    col_falls: list[SlopeInfo],
    row_peaks: list[PeakInfo],
    col_peaks: list[PeakInfo],
) -> ImageArray:
    overlay = image_bgr.copy()
    h, w = overlay.shape[:2]
    col_bar_max = min(config.chart_height, h)
    row_bar_max = min(config.chart_width, w)
    for x, ratio in enumerate(col_ratio[:w]):
        bar_h = int(ratio * col_bar_max)
        if bar_h > 0:
            color = (50, 220, 50) if ratio >= config.chip_body_bright_ratio else (255, 255, 255)
            cv2.rectangle(overlay, (x, 0), (x, min(h - 1, bar_h)), color, -1)
    for y, ratio in enumerate(row_ratio[:h]):
        bar_w = int(ratio * row_bar_max)
        if bar_w > 0:
            color = (50, 220, 50) if ratio >= config.chip_body_bright_ratio else (255, 255, 255)
            cv2.rectangle(overlay, (0, y), (min(w - 1, bar_w), y), color, -1)
    return draw_corner_overlay(overlay, selected, ball_corner, ball_corner, row_rises, row_falls, col_rises, col_falls, row_peaks, col_peaks, row_ratio, col_ratio)


def draw_slope_lines(image_bgr: ImageArray, slopes: list[SlopeInfo], horizontal: bool, color: tuple[int, int, int], thickness: int, line_length: int) -> None:
    h, w = image_bgr.shape[:2]
    for slope in slopes:
        index = clamp_int(slope.center_index, 0, h - 1 if horizontal else w - 1)
        if horizontal:
            cv2.line(image_bgr, (0, index), (min(w - 1, line_length), index), color, thickness)
        else:
            cv2.line(image_bgr, (index, 0), (index, min(h - 1, line_length)), color, thickness)


def draw_peak_lines(image_bgr: ImageArray, peaks: list[PeakInfo], horizontal: bool, color: tuple[int, int, int], thickness: int) -> None:
    h, w = image_bgr.shape[:2]
    for peak in peaks:
        index = clamp_int(peak.peak_index, 0, h - 1 if horizontal else w - 1)
        if horizontal:
            cv2.line(image_bgr, (0, index), (w - 1, index), color, thickness)
        else:
            cv2.line(image_bgr, (index, 0), (index, h - 1), color, thickness)


def corner_name(mode: int) -> str:
    return ["좌상", "우상", "좌하", "우하"][mode] if 0 <= mode <= 3 else "unknown"


def clamp_int(value: int, minimum: int, maximum: int) -> int:
    return max(minimum, min(maximum, int(value)))


def _safe_name(text: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in text).strip("_") or "step"


def _corner_file_name(mode: int) -> str:
    names = ["top_left", "top_right", "bottom_left", "bottom_right"]
    return names[mode] if 0 <= mode < len(names) else f"corner_{mode}"


def main() -> None:
    if True:
        # Sample parameters for direct code-based testing:
        # Uncomment this block when you want to run without typing long CLI options.
        #
        sample_image = Path("outputs/split_chip_debug/TB_000/r11_c05_tray_crop.png")
        sample_output_dir = Path("outputs/corner_detector_test_sample")
        sample_use_start_point_group = True
        sample_row_start_ratio = 0.5
        sample_col_start_ratio = 0.5
        sample_row_pre_peaks = 10
        sample_row_post_peaks = 10
        sample_col_pre_peaks = 5
        sample_col_post_peaks = 5

        image = cv2.imread(str(sample_image))
        if image is None:
            raise FileNotFoundError(f"Cannot read image: {sample_image}")

        cfg = CornerDetectorConfig()
        cfg.use_start_point_peak_grouping = sample_use_start_point_group
        cfg.row_peak_start_ratio = sample_row_start_ratio
        cfg.col_peak_start_ratio = sample_col_start_ratio
        cfg.row_peak_pre_count = sample_row_pre_peaks
        cfg.row_peak_post_count = sample_row_post_peaks
        cfg.col_peak_pre_count = sample_col_pre_peaks
        cfg.col_peak_post_count = sample_col_post_peaks

        sample_output_dir.mkdir(parents=True, exist_ok=True)
        for name, mode, origin, crop in corner_crop_infos(image, cfg):
            result = detect_corner(image, crop, mode, origin, cfg)
            steps = [
                ("crop", crop),
                ("bilateral", result.bilateral if result.bilateral is not None else crop),
                ("ratio_overlay", result.ratio_overlay if result.ratio_overlay is not None else crop),
                ("corner_result", result.overlay if result.overlay is not None else crop),
            ]
            prefix = f"{mode}_{_corner_file_name(mode)}"
            for step_name, step_image in steps:
                out_path = sample_output_dir / f"{prefix}_{step_name}.png"
                cv2.imwrite(str(out_path), step_image)
                print(f"saved: {out_path}")
        return
    else:
        parser = argparse.ArgumentParser(description="Test chip corner detector with optional start-point peak grouping")
        parser.add_argument("--image", type=Path, required=True, help="Input image path")
        parser.add_argument("--output-dir", type=Path, default=Path("outputs/corner_detector_test"), help="Output directory")
        parser.add_argument("--use-start-point-group", action="store_true", help="Use start-point peak grouping")
        parser.add_argument("--row-start-ratio", type=float, default=0.5, help="Row start point ratio")
        parser.add_argument("--col-start-ratio", type=float, default=0.5, help="Column start point ratio")
        parser.add_argument("--row-pre-peaks", type=int, default=10, help="Row peaks before start point")
        parser.add_argument("--row-post-peaks", type=int, default=10, help="Row peaks after start point")
        parser.add_argument("--col-pre-peaks", type=int, default=5, help="Column peaks before start point")
        parser.add_argument("--col-post-peaks", type=int, default=5, help="Column peaks after start point")
        args = parser.parse_args()

        image = cv2.imread(str(args.image))
        if image is None:
            raise FileNotFoundError(f"Cannot read image: {args.image}")

        cfg = CornerDetectorConfig()
        cfg.use_start_point_peak_grouping = args.use_start_point_group
        cfg.row_peak_start_ratio = args.row_start_ratio
        cfg.col_peak_start_ratio = args.col_start_ratio
        cfg.row_peak_pre_count = args.row_pre_peaks
        cfg.row_peak_post_count = args.row_post_peaks
        cfg.col_peak_pre_count = args.col_pre_peaks
        cfg.col_peak_post_count = args.col_post_peaks

        args.output_dir.mkdir(parents=True, exist_ok=True)
        print(f"image={args.image}")
        print(f"use_start_point_group={cfg.use_start_point_peak_grouping}")

        for name, mode, origin, crop in corner_crop_infos(image, cfg):
            result = detect_corner(image, crop, mode, origin, cfg)
            steps = [
                ("crop", crop),
                ("bilateral", result.bilateral if result.bilateral is not None else crop),
                ("ratio_overlay", result.ratio_overlay if result.ratio_overlay is not None else crop),
                ("corner_result", result.overlay if result.overlay is not None else crop),
            ]
            prefix = f"{mode}_{_corner_file_name(mode)}"
            print(f"{name}: local_corner={result.local_corner}, image_corner={result.image_corner}, row_peaks={len(result.row_peaks)}, col_peaks={len(result.col_peaks)}")
            for step_name, step_image in steps:
                out_path = args.output_dir / f"{prefix}_{step_name}.png"
                cv2.imwrite(str(out_path), step_image)
                print(f"  saved: {out_path}")


if __name__ == "__main__":
    main()
