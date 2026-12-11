from __future__ import annotations

import argparse
from importlib import import_module
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

_corner_detector = import_module("02_chip_corner_detector")
CornerDetectorConfig = _corner_detector.CornerDetectorConfig

_chip_splitter = import_module("03_chip_splitter")
extract_single_split_chip = _chip_splitter.extract_single_split_chip
extract_split_chips = _chip_splitter.extract_split_chips
get_chip_center_ratios = _chip_splitter.get_chip_center_ratios

_ball_analysis = import_module("04_ball_analysis")
BallAnalysisPipeline = _ball_analysis.BallAnalysisPipeline
BallCenterDetector = _ball_analysis.BallCenterDetector
BallFeatureExtractor = _ball_analysis.BallFeatureExtractor

_pipeline = import_module("05_tray_ball_analysis_pipeline")
BallJudgmentConfig = _pipeline.BallJudgmentConfig
Config = _pipeline.Config
detect_tray_corners = _pipeline.detect_tray_corners
detect_tray_roi = _pipeline.detect_tray_roi
load_images = _pipeline.load_images


def collect_target_images(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        return load_images(input_path)
    raise FileNotFoundError(f"입력 경로를 찾을 수 없습니다: {input_path}")


def extract_chips_with_limit(
    image_bgr: np.ndarray,
    tray_corners: tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]],
    rows: int,
    cols: int,
    max_chips: int = 0,
):
    if max_chips <= 0 or max_chips >= rows * cols:
        return extract_split_chips(
            image_bgr=image_bgr,
            tray_corners=tray_corners,
            rows=rows,
            cols=cols,
        )

    cfg = CornerDetectorConfig()
    h, w = image_bgr.shape[:2]
    row_ratios, col_ratios = get_chip_center_ratios(tray_corners, rows, cols)
    row_step = abs(row_ratios[1] - row_ratios[0]) if len(row_ratios) >= 2 else cfg.chip_h / max(h, 1)
    col_step = abs(col_ratios[1] - col_ratios[0]) if len(col_ratios) >= 2 else cfg.chip_w / max(w, 1)

    tl, tr, bl, br = [np.array(point, dtype=np.float32) for point in tray_corners]
    avg_w = float((np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) * 0.5)
    avg_h = float((np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) * 0.5)
    pitch_w_px = col_step * avg_w
    pitch_h_px = row_step * avg_h
    pad_x = max(10, int(round(max(0.0, pitch_w_px - cfg.chip_w) * 0.6)))
    pad_y = max(10, int(round(max(0.0, pitch_h_px - cfg.chip_h) * 0.6)))

    chips = []
    for row in range(rows):
        for col in range(cols):
            if len(chips) >= max_chips:
                return chips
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
    return chips


def judge_ball_status(
    row: pd.Series,
    median_area: float,
    median_diameter: float,
    judgment_cfg: BallJudgmentConfig,
    classify_mode: str,
) -> tuple[str, list[str]]:
    prob = float(row.get("defect_prob", 0.0) or 0.0)
    circularity = float(row.get("circularity", 1.0) or 1.0)
    diameter = float(row.get("diameter", 0.0) or 0.0)
    area = float(row.get("area", 0.0) or 0.0)
    solidity = float(row.get("solidity", 1.0) or 1.0)
    fill_ratio = float(row.get("fill_ratio", 1.0) or 1.0)

    geom_reasons: list[str] = []
    if circularity < judgment_cfg.circularity_defect_threshold:
        geom_reasons.append("circularity")

    if median_diameter > 0.0:
        diameter_threshold = max(
            judgment_cfg.diameter_deviation_min_abs,
            median_diameter * judgment_cfg.diameter_deviation_ratio,
        )
        if abs(diameter - median_diameter) > diameter_threshold:
            geom_reasons.append("diameter")

    if median_area > 0.0:
        area_threshold = max(
            judgment_cfg.area_deviation_min_abs,
            median_area * judgment_cfg.area_deviation_ratio,
        )
        if abs(area - median_area) > area_threshold:
            geom_reasons.append("area")

    if solidity < judgment_cfg.solidity_defect_threshold:
        geom_reasons.append("solidity")
    if fill_ratio < judgment_cfg.fill_ratio_defect_threshold:
        geom_reasons.append("fill_ratio")

    prob_is_defect = prob >= judgment_cfg.defect_prob_defect_threshold
    prob_is_warning = prob >= judgment_cfg.defect_prob_warning_threshold

    if classify_mode == "prob":
        if prob_is_defect:
            return "defect", ["prob"]
        if prob_is_warning:
            return "warning", ["prob_warning"]
        return "good", []

    if classify_mode == "rule":
        if geom_reasons:
            return "defect", geom_reasons
        return "good", []

    # combined (default): matches 05_tray_ball_analysis_pipeline.build_ball_items
    reasons = (["prob"] if prob_is_defect else []) + geom_reasons
    if reasons:
        return "defect", reasons
    if prob_is_warning:
        return "warning", ["prob_warning"]
    return "good", []


def resolve_save_dir(
    output_dir: Path,
    tray_stem: str,
    chip_tag: str,
    status: str | None,
    group_by_tray: bool,
    group_by_chip: bool,
) -> Path:
    parts: list[str] = []
    if group_by_tray:
        parts.append(tray_stem)
    if group_by_chip:
        parts.append(chip_tag)
    if status is not None:
        parts.append(status)
    return output_dir.joinpath(*parts) if parts else output_dir


def extract_balls_from_image(
    image_path: Path,
    output_dir: Path,
    config: Config,
    radius: int = 0,
    radius_scale: float = 1.0,
    image_ext: str = "png",
    classify_mode: str = "combined",
    model_name: str = "rf",
    pseudo_defect_ratio: float = 0.25,
    use_saved_model: bool = True,
    group_by_tray: bool = False,
    group_by_chip: bool = False,
    max_chips: int = 0,
    save_chip_overlay: bool = False,
) -> list[dict[str, object]]:
    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        raise FileNotFoundError(f"이미지를 읽을 수 없습니다: {image_path}")

    _tray_roi, tray_bbox = detect_tray_roi(image_bgr)
    tray_corners = detect_tray_corners(image_bgr, tray_bbox)
    split_chips = extract_chips_with_limit(
        image_bgr=image_bgr,
        tray_corners=tray_corners,
        rows=config.chip_rows,
        cols=config.chip_cols,
        max_chips=max_chips,
    )

    center_detector = BallCenterDetector(expected_rows=config.ball_rows, expected_cols=config.ball_cols)
    feature_extractor = BallFeatureExtractor()

    analyzed_map: dict[tuple[int, int], object] = {}
    if classify_mode != "none":
        analysis_pipeline = BallAnalysisPipeline(
            config.ball_rows,
            config.ball_cols,
            use_saved_model=use_saved_model,
            pseudo_defect_ratio=pseudo_defect_ratio,
            pseudo_score_config=config.pseudo_score,
            high_risk_threshold=config.high_risk_threshold,
            warning_threshold=config.ball_judgment.defect_prob_warning_threshold,
            defect_threshold=config.ball_judgment.defect_prob_defect_threshold,
        )
        chip_results = [
            analysis_pipeline.analyze_chip(
                chip.final_chip,
                chip.row,
                chip.col,
                known_centers=chip.ball_centers,
            )
            for chip in split_chips
        ]
        _scored_balls, analyzed_map = analysis_pipeline.score_chip_results(
            chip_results,
            model_name=model_name,
        )

    tray_stem = image_path.stem
    ext = image_ext.lstrip(".").lower()
    records: list[dict[str, object]] = []

    for chip in split_chips:
        chip_img = chip.final_chip
        chip_h, chip_w = chip_img.shape[:2]
        chip_tag = f"chip_r{chip.row + 1:02d}_c{chip.col + 1:02d}"

        if chip.ball_centers:
            centers = center_detector.from_known_centers(chip_img, chip.ball_centers)
        else:
            centers = center_detector.detect(chip_img)

        if radius > 0:
            roi_radius = radius
        else:
            auto_radius = feature_extractor._roi_radius(centers, (chip_h, chip_w))
            roi_radius = max(4, int(round(auto_radius * radius_scale)))

        analyzed = analyzed_map.get((chip.row, chip.col))
        ball_lookup: dict[tuple[int, int], pd.Series] = {}
        median_area = 0.0
        median_diameter = 0.0
        if analyzed is not None and not analyzed.ball_df.empty:
            ball_df = analyzed.ball_df
            median_area = float(ball_df["area"].median()) if "area" in ball_df else 0.0
            median_diameter = float(ball_df["diameter"].median()) if "diameter" in ball_df else 0.0
            for _, row in ball_df.iterrows():
                ball_lookup[(int(row["ball_row"]), int(row["ball_col"]))] = row

        if save_chip_overlay:
            overlay_dir = output_dir / "_overlays" / tray_stem
            overlay_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(overlay_dir / f"{tray_stem}_{chip_tag}_centers.{ext}"), centers.overlay)
            if analyzed is not None:
                cv2.imwrite(
                    str(overlay_dir / f"{tray_stem}_{chip_tag}_probability.{ext}"),
                    analyzed.artifacts.probability_overlay,
                )

        for ball_row, ball_col, cx, cy in centers.centers:
            x1 = max(0, cx - roi_radius)
            y1 = max(0, cy - roi_radius)
            x2 = min(chip_w, cx + roi_radius + 1)
            y2 = min(chip_h, cy + roi_radius + 1)
            ball_crop = chip_img[y1:y2, x1:x2]
            if ball_crop.size == 0:
                continue

            row_stats = ball_lookup.get((ball_row, ball_col))
            status: str | None = None
            reasons: list[str] = []
            if classify_mode != "none" and row_stats is not None:
                status, reasons = judge_ball_status(
                    row=row_stats,
                    median_area=median_area,
                    median_diameter=median_diameter,
                    judgment_cfg=config.ball_judgment,
                    classify_mode=classify_mode,
                )

            save_dir = resolve_save_dir(
                output_dir=output_dir,
                tray_stem=tray_stem,
                chip_tag=chip_tag,
                status=status,
                group_by_tray=group_by_tray or classify_mode == "none",
                group_by_chip=group_by_chip,
            )
            save_dir.mkdir(parents=True, exist_ok=True)

            ball_filename = (
                f"{tray_stem}_{chip_tag}_ball_r{ball_row + 1:02d}_c{ball_col + 1:02d}.{ext}"
            )
            ball_path = save_dir / ball_filename
            cv2.imwrite(str(ball_path), ball_crop)

            record: dict[str, object] = {
                "tray_image": image_path.name,
                "chip_row": chip.row + 1,
                "chip_col": chip.col + 1,
                "ball_row": ball_row + 1,
                "ball_col": ball_col + 1,
                "cx": cx,
                "cy": cy,
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "width": int(ball_crop.shape[1]),
                "height": int(ball_crop.shape[0]),
                "roi_radius": roi_radius,
                "status": status or "unclassified",
                "defect_reasons": ";".join(reasons),
                "file_path": str(ball_path),
            }
            if row_stats is not None:
                for col_name in (
                    "defect_prob",
                    "area",
                    "diameter",
                    "diameter_deviation",
                    "circularity",
                    "aspect_ratio",
                    "fill_ratio",
                    "solidity",
                    "mean_intensity",
                    "std_intensity",
                ):
                    if col_name in row_stats:
                        record[col_name] = float(row_stats[col_name])
            records.append(record)

    return records


def build_arg_parser() -> argparse.ArgumentParser:
    cfg = Config()
    parser = argparse.ArgumentParser(
        description="Tray 이미지에서 개별 Ball 이미지를 추출하고 양품/주의/불량 폴더로 자동 분류합니다."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("datas"),
        help="입력 이미지 폴더 또는 단일 이미지 파일 경로 (기본값: datas)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/extracted_balls"),
        help="추출된 Ball 이미지를 저장할 폴더 경로 (기본값: outputs/extracted_balls)",
    )
    parser.add_argument("--chip-rows", type=int, default=cfg.chip_rows, help="Tray 세로 Chip 수 (기본값: 15)")
    parser.add_argument("--chip-cols", type=int, default=cfg.chip_cols, help="Tray 가로 Chip 수 (기본값: 8)")
    parser.add_argument("--ball-rows", type=int, default=cfg.ball_rows, help="Chip 세로 Ball 수 (기본값: 10)")
    parser.add_argument("--ball-cols", type=int, default=cfg.ball_cols, help="Chip 가로 Ball 수 (기본값: 20)")
    parser.add_argument(
        "--radius",
        type=int,
        default=0,
        help="Ball ROI 반경(px). 0이면 Ball 간격 기반 자동 계산 (기본값: 0)",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=1.0,
        help="자동 계산 반경에 곱할 배율 (예: 1.2면 여백 20%% 확대, 기본값: 1.0)",
    )
    parser.add_argument("--ext", type=str, default="png", help="저장 이미지 확장자 (기본값: png)")
    parser.add_argument(
        "--classify-mode",
        choices=["combined", "prob", "rule", "none"],
        default="combined",
        help="분류 방식: combined(확률+형상규칙), prob(확률만), rule(형상규칙만), none(미분류) (기본값: combined)",
    )
    parser.add_argument(
        "--model",
        choices=["rf", "lr"],
        default="rf",
        help="불량 확률 예측 모델 (기본값: rf)",
    )
    parser.add_argument(
        "--pseudo-defect-ratio",
        type=float,
        default=0.25,
        help="저장 모델 없을 때 의사 라벨 상위 불량 비율 (기본값: 0.25)",
    )
    parser.add_argument(
        "--no-saved-model",
        action="store_true",
        help="저장된 models/ball_defect_model.pkl 대신 의사 라벨 기반 예측 사용",
    )
    parser.add_argument(
        "--group-by-tray",
        action="store_true",
        help="트레이별 하위 폴더 아래에 good/warning/defect 폴더 생성",
    )
    parser.add_argument(
        "--group-by-chip",
        action="store_true",
        help="칩별 하위 폴더(chip_rXX_cXX)로 나누어 저장",
    )
    parser.add_argument("--max-images", type=int, default=0, help="처리할 최대 Tray 이미지 수 (0이면 전체)")
    parser.add_argument("--max-chips", type=int, default=0, help="Tray당 처리할 최대 Chip 수 (0이면 전체)")
    parser.add_argument(
        "--save-chip-overlay",
        action="store_true",
        help="_overlays 폴더에 Chip별 Ball 중심/불량확률 오버레이 이미지도 함께 저장",
    )
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    config = Config(
        chip_rows=args.chip_rows,
        chip_cols=args.chip_cols,
        ball_rows=args.ball_rows,
        ball_cols=args.ball_cols,
    )

    image_paths = collect_target_images(args.input)
    if not image_paths:
        raise FileNotFoundError(f"처리할 이미지가 없습니다: {args.input}")
    if args.max_images > 0:
        image_paths = image_paths[: args.max_images]

    args.output.mkdir(parents=True, exist_ok=True)
    all_records: list[dict[str, object]] = []

    for idx, image_path in enumerate(image_paths, start=1):
        print(f"[{idx}/{len(image_paths)}] Ball 추출 및 분류 중: {image_path.name} (mode={args.classify_mode})")
        records = extract_balls_from_image(
            image_path=image_path,
            output_dir=args.output,
            config=config,
            radius=args.radius,
            radius_scale=args.scale,
            image_ext=args.ext,
            classify_mode=args.classify_mode,
            model_name=args.model,
            pseudo_defect_ratio=args.pseudo_defect_ratio,
            use_saved_model=not args.no_saved_model,
            group_by_tray=args.group_by_tray,
            group_by_chip=args.group_by_chip,
            max_chips=args.max_chips,
            save_chip_overlay=args.save_chip_overlay,
        )
        all_records.extend(records)

        counts = pd.Series([r["status"] for r in records]).value_counts().to_dict() if records else {}
        summary_text = ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
        print(f"  -> {len(records)}개 저장 완료 ({summary_text})")

    metadata_path = args.output / "balls_metadata.csv"
    df = pd.DataFrame(all_records)
    df.to_csv(metadata_path, index=False, encoding="utf-8-sig")

    total_counts = df["status"].value_counts().to_dict() if not df.empty else {}
    print(f"[DONE] 총 {len(all_records)}개 Ball 이미지 추출 완료: {total_counts}")
    print(f"[METADATA] {metadata_path}")


if __name__ == "__main__":
    main()
