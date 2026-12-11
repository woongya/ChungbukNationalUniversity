from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path
from typing import Callable, Iterable, cast

import cv2
import numpy as np
import pandas as pd
from cv2.typing import MatLike

_ball_analysis = import_module("04_ball_analysis")
BallAnalysisPipeline = _ball_analysis.BallAnalysisPipeline
PseudoScoreConfig = _ball_analysis.PseudoScoreConfig

_chip_splitter = import_module("03_chip_splitter")
SplitChipView = _chip_splitter.SplitChipView
extract_split_chips = _chip_splitter.extract_split_chips


ImageArray = MatLike


@dataclass
class Config:
    chip_rows: int = 15
    chip_cols: int = 8
    ball_rows: int = 10
    ball_cols: int = 20
    min_ball_area: float = 8.0
    max_ball_area: float = 20000.0
    high_risk_threshold: float = 0.5
    w1: float = 0.3
    w2: float = 0.6
    w3: float = 0.1
    fn_cost: float = 10.0
    fp_cost: float = 3.0
    t1_search_min: float = 0.01
    t1_search_max: float = 0.10
    t2_search_min: float = 0.10
    t2_search_max: float = 1.00
    ball_judgment: "BallJudgmentConfig" = field(default_factory=lambda: BallJudgmentConfig())
    pseudo_score: PseudoScoreConfig = field(default_factory=lambda: PseudoScoreConfig())


@dataclass
class BallJudgmentConfig:
    defect_prob_warning_threshold: float = 0.2
    defect_prob_defect_threshold: float = 0.5
    circularity_defect_threshold: float = 0.85
    diameter_deviation_min_abs: float = 1.5
    diameter_deviation_ratio: float = 0.08
    area_deviation_min_abs: float = 10.0
    area_deviation_ratio: float = 0.12
    solidity_defect_threshold: float = 0.95
    fill_ratio_defect_threshold: float = 0.60


def load_images(image_dir: Path) -> list[Path]:
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    return sorted([p for p in image_dir.rglob("*") if p.suffix.lower() in exts])


def preprocess_for_tray(image: ImageArray) -> ImageArray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    return blur


def detect_tray_roi(image: ImageArray) -> tuple[ImageArray, tuple[int, int, int, int]]:
    proc = preprocess_for_tray(image)
    _, th = cv2.threshold(proc, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    close = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(close, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        h, w = image.shape[:2]
        return image.copy(), (0, 0, w, h)

    largest = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest)
    roi = image[y : y + h, x : x + w]
    return roi, (x, y, w, h)


def split_grid(image: ImageArray, rows: int, cols: int) -> list[tuple[int, int, ImageArray]]:
    h, w = image.shape[:2]
    cell_h = h / rows
    cell_w = w / cols
    out: list[tuple[int, int, ImageArray]] = []
    for r in range(rows):
        for c in range(cols):
            y1 = int(round(r * cell_h))
            y2 = int(round((r + 1) * cell_h))
            x1 = int(round(c * cell_w))
            x2 = int(round((c + 1) * cell_w))
            out.append((r, c, image[y1:y2, x1:x2]))
    return out


def detect_tray_corners(image_bgr: ImageArray, tray_bbox: tuple[int, int, int, int]):
    x, y, w, h = tray_bbox
    if w <= 0 or h <= 0:
        return (
            (0.0, 0.0),
            (0.0, 0.0),
            (0.0, 0.0),
            (0.0, 0.0),
        )

    tray_roi = image_bgr[y : y + h, x : x + w]
    fallback = (
        (float(x), float(y)),
        (float(x + w - 1), float(y)),
        (float(x), float(y + h - 1)),
        (float(x + w - 1), float(y + h - 1)),
    )

    try:
        detector = import_module("02_chip_corner_detector")
        corners: list[tuple[float, float] | None] = [None, None, None, None]
        for _name, mode, origin, crop in detector.corner_crop_infos(tray_roi):
            result = detector.detect_corner(tray_roi, crop, mode, origin)
            cx, cy = result.image_corner
            corners[mode] = (float(x + cx), float(y + cy))
        if all(corner is not None for corner in corners):
            return cast(tuple[tuple[float, float], ...], tuple(corners))
    except Exception:
        pass

    return fallback


def analyze_split_chip_views(
    split_chips: list[SplitChipView],
    config: Config,
    tray_id: int,
    tray_path: str,
    model_name: str,
    use_saved_model: bool = True,
    pseudo_defect_ratio: float = 0.25,
    progress_callback: Callable[[int, int], None] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, list[SplitChipView], dict[str, object]]:
    pipeline = BallAnalysisPipeline(
        config.ball_rows,
        config.ball_cols,
        use_saved_model=use_saved_model,
        pseudo_defect_ratio=pseudo_defect_ratio,
        pseudo_score_config=config.pseudo_score,
        high_risk_threshold=config.high_risk_threshold,
        warning_threshold=config.ball_judgment.defect_prob_warning_threshold,
        defect_threshold=config.ball_judgment.defect_prob_defect_threshold,
    )
    chip_results = []
    total = len(split_chips)
    for current, chip in enumerate(split_chips, start=1):
        chip_results.append(
            pipeline.analyze_chip(chip.final_chip, chip.row, chip.col, known_centers=chip.ball_centers)
        )
        if progress_callback is not None:
            progress_callback(current, total)
    _scored_balls, result_map = pipeline.score_chip_results(chip_results, model_name=model_name)

    if not result_map:
        return pd.DataFrame(), pd.DataFrame(), split_chips, dict(pipeline.last_diagnostics)

    ball_frames = []
    chip_rows = []
    for chip in split_chips:
        analyzed = result_map.get((chip.row, chip.col))
        if analyzed is None:
            continue
        local_ball_df = analyzed.ball_df.copy()
        local_ball_df["tray_id"] = tray_id
        local_ball_df["tray_path"] = tray_path
        local_ball_df["chip_row"] = chip.row
        local_ball_df["chip_col"] = chip.col
        ball_frames.append(local_ball_df)
        chip.ball_centers_overlay = analyzed.artifacts.centers_overlay
        chip.ball_segmentation_overlay = analyzed.artifacts.segmentation_overlay
        chip.ball_probability_overlay = analyzed.artifacts.probability_overlay
        risk = tray_risk_score(local_ball_df, config, analyzed.chip_shape)
        chip_rows.append(
            {
                "tray_id": tray_id,
                "tray_path": tray_path,
                "chip_row": chip.row,
                "chip_col": chip.col,
                "risk_score": risk,
                "true_grade": pseudo_true_grade(risk),
            }
        )

    chip_df = pd.DataFrame(chip_rows)
    if chip_df.empty:
        return pd.DataFrame(), pd.DataFrame(), split_chips, dict(pipeline.last_diagnostics)

    t1, t2, threshold_diag = optimize_thresholds(
        chip_df,
        fn_cost=config.fn_cost,
        fp_cost=config.fp_cost,
        t1_range=(config.t1_search_min, config.t1_search_max),
        t2_range=(config.t2_search_min, config.t2_search_max),
    )
    chip_df["pred_grade"] = chip_df["risk_score"].apply(lambda r: grade_from_thresholds(r, t1, t2))
    chip_df["T1"] = t1
    chip_df["T2"] = t2
    chip_lookup = {(int(row["chip_row"]), int(row["chip_col"])): row for _, row in chip_df.iterrows()}
    for chip in split_chips:
        record = chip_lookup.get((chip.row, chip.col))
        if record is None:
            chip.analysis_summary = "분석 결과 없음"
            chip.ball_items = []
            continue
        local_balls = next(
            (
                frame
                for frame in ball_frames
                if not frame.empty
                and int(frame["chip_row"].iloc[0]) == chip.row
                and int(frame["chip_col"].iloc[0]) == chip.col
            ),
            pd.DataFrame(),
        )
        avg_prob = float(local_balls["defect_prob"].mean()) if not local_balls.empty else 0.0
        high_count = int((local_balls["defect_prob"] >= config.high_risk_threshold).sum()) if not local_balls.empty else 0
        chip.analysis_summary = (
            f"Chip ({chip.row + 1}, {chip.col + 1})\n"
            f"등급: {record['pred_grade']}\n"
            f"위험도: {float(record['risk_score']):.3f}\n"
            f"평균 불량확률: {avg_prob:.1%}\n"
            f"고위험 Ball: {high_count}개"
        )
        chip.ball_items = build_ball_items(local_balls, judgment_config=config.ball_judgment)
    ball_df = pd.concat(ball_frames, ignore_index=True) if ball_frames else pd.DataFrame()
    diagnostics = dict(pipeline.last_diagnostics)
    diagnostics["model_source"] = pipeline.last_model_source
    diagnostics["t1"] = float(t1)
    diagnostics["t2"] = float(t2)
    diagnostics.update(threshold_diag)
    diagnostics["chip_count"] = int(len(chip_df))
    diagnostics["grade_counts"] = chip_df["pred_grade"].value_counts().to_dict()
    return ball_df, chip_df, split_chips, diagnostics


def build_ball_items(
    ball_df: pd.DataFrame,
    judgment_config: BallJudgmentConfig,
) -> list[tuple[str, str]]:
    if ball_df.empty:
        return []

    median_area = float(ball_df["area"].median()) if "area" in ball_df else 0.0
    median_diameter = float(ball_df["diameter"].median()) if "diameter" in ball_df else 0.0
    items: list[tuple[str, str]] = []
    for _, row in ball_df.sort_values(["ball_row", "ball_col"]).iterrows():
        ball_row = int(row["ball_row"]) + 1
        ball_col = int(row["ball_col"]) + 1
        cx = int(row["cx"])
        cy = int(row["cy"])
        prob = float(row["defect_prob"])
        circularity = float(row.get("circularity", 1.0))
        diameter = float(row.get("diameter", 0.0))
        area = float(row.get("area", 0.0))
        solidity = float(row.get("solidity", 1.0))
        fill_ratio = float(row.get("fill_ratio", 1.0))
        label = f"Ball ({ball_row}, {ball_col}) @ ({cx}, {cy})"

        prob_status = (
            "불량"
            if prob >= judgment_config.defect_prob_defect_threshold
            else "주의"
            if prob >= judgment_config.defect_prob_warning_threshold
            else "정상"
        )
        circularity_status = "불량" if circularity < judgment_config.circularity_defect_threshold else "정상"

        diameter_threshold = (
            max(
                judgment_config.diameter_deviation_min_abs,
                median_diameter * judgment_config.diameter_deviation_ratio,
            )
            if median_diameter > 0.0
            else 0.0
        )
        diameter_delta = abs(diameter - median_diameter) if median_diameter > 0.0 else 0.0
        diameter_status = "불량" if median_diameter > 0.0 and diameter_delta > diameter_threshold else "정상"

        area_threshold = (
            max(
                judgment_config.area_deviation_min_abs,
                median_area * judgment_config.area_deviation_ratio,
            )
            if median_area > 0.0
            else 0.0
        )
        area_delta = abs(area - median_area) if median_area > 0.0 else 0.0
        area_status = "불량" if median_area > 0.0 and area_delta > area_threshold else "정상"

        solidity_status = "불량" if solidity < judgment_config.solidity_defect_threshold else "정상"
        fill_ratio_status = "불량" if fill_ratio < judgment_config.fill_ratio_defect_threshold else "정상"
        threshold_statuses = [
            prob_status,
            circularity_status,
            diameter_status,
            area_status,
            solidity_status,
            fill_ratio_status,
        ]
        if any(status == "불량" for status in threshold_statuses):
            final_status = "불량"
        elif prob_status == "주의":
            final_status = "주의"
        else:
            final_status = "정상"

        if prob_status == "불량":
            prob_reason = (
                f"{prob:.3f} >= {judgment_config.defect_prob_defect_threshold:.3f}(확률 불량)"
            )
        elif prob_status == "주의":
            prob_reason = (
                f"{judgment_config.defect_prob_warning_threshold:.3f}(확률 주의) "
                f"<= {prob:.3f} < {judgment_config.defect_prob_defect_threshold:.3f}(확률 불량)"
            )
        else:
            prob_reason = (
                f"{prob:.3f} < {judgment_config.defect_prob_warning_threshold:.3f}(확률 주의)"
            )

        circularity_reason = (
            f"{circularity:.3f} < {judgment_config.circularity_defect_threshold:.3f}(원형도 기준)"
            if circularity_status == "불량"
            else f"{circularity:.3f} >= {judgment_config.circularity_defect_threshold:.3f}(원형도 기준)"
        )

        if median_diameter > 0.0:
            diameter_reason = (
                f"|{diameter:.2f} - {median_diameter:.2f}| = {diameter_delta:.2f} "
                f"{'>' if diameter_status == '불량' else '<='} {diameter_threshold:.2f}(직경 편차 기준)"
            )
        else:
            diameter_reason = "중앙값 직경 없음"

        if median_area > 0.0:
            area_reason = (
                f"|{area:.2f} - {median_area:.2f}| = {area_delta:.2f} "
                f"{'>' if area_status == '불량' else '<='} {area_threshold:.2f}(면적 편차 기준)"
            )
        else:
            area_reason = "중앙값 면적 없음"

        solidity_reason = (
            f"{solidity:.3f} < {judgment_config.solidity_defect_threshold:.3f}(Solidity 기준)"
            if solidity_status == "불량"
            else f"{solidity:.3f} >= {judgment_config.solidity_defect_threshold:.3f}(Solidity 기준)"
        )

        fill_ratio_reason = (
            f"{fill_ratio:.3f} < {judgment_config.fill_ratio_defect_threshold:.3f}(Fill Ratio 기준)"
            if fill_ratio_status == "불량"
            else f"{fill_ratio:.3f} >= {judgment_config.fill_ratio_defect_threshold:.3f}(Fill Ratio 기준)"
        )

        details = [
            f"위험도: {prob:.1%}",
            f"평가: {final_status}",
            f"불량확률: {prob:.1%} [{prob_status}] - {prob_reason}",
            f"원형도: {circularity:.3f} [{circularity_status}] - {circularity_reason}",
            f"직경: {diameter:.1f} [{diameter_status}] - {diameter_reason}",
            f"면적: {area:.1f} [{area_status}] - {area_reason}",
            f"Solidity: {solidity:.3f} [{solidity_status}] - {solidity_reason}",
            f"Fill Ratio: {fill_ratio:.3f} [{fill_ratio_status}] - {fill_ratio_reason}",
        ]
        items.append((label, "\n".join(details)))
    return items


def concentration_score(coords: np.ndarray[tuple[int, ...], np.dtype[np.float64]], shape: tuple[int, int]) -> float:
    if len(coords) <= 1:
        return 0.0
    h, w = shape[:2]
    x = coords[:, 0] / max(w, 1)
    y = coords[:, 1] / max(h, 1)
    d = np.sqrt(np.square(x[:, None] - x[None, :]) + np.square(y[:, None] - y[None, :]))
    upper = d[np.triu_indices(len(coords), k=1)]
    avg_dist = float(np.mean(upper)) if len(upper) else 1.0
    return float(max(0.0, 1.0 - avg_dist))


def tray_risk_score(ball_df: pd.DataFrame, config: Config, chip_shape: tuple[int, int]) -> float:
    if ball_df.empty:
        return 0.0
    pt = float(ball_df["defect_prob"].mean())
    nh = float((ball_df["defect_prob"] >= config.high_risk_threshold).sum()) / max(len(ball_df), 1)
    risky = ball_df[ball_df["defect_prob"] >= config.high_risk_threshold]
    coords = (
        np.column_stack((np.asarray(risky["cx"], dtype=np.float64), np.asarray(risky["cy"], dtype=np.float64)))
        if not risky.empty
        else np.empty((0, 2), dtype=np.float64)
    )
    cc = concentration_score(coords, chip_shape)
    return config.w1 * pt + config.w2 * nh + config.w3 * cc


def grade_from_thresholds(r: float, t1: float, t2: float) -> str:
    if r < t1:
        return "A"
    if r < t2:
        return "B"
    return "C"


def optimize_thresholds(
    df_tray: pd.DataFrame,
    fn_cost: float = 10.0,
    fp_cost: float = 3.0,
    t1_range: tuple[float, float] = (0.01, 0.10),
    t2_range: tuple[float, float] = (0.10, 1.0),
) -> tuple[float, float, dict[str, float | int]]:
    if df_tray.empty:
        return 0.33, 0.66, {"tp": 0, "tn": 0, "fp": 0, "fn": 0, "cost": 0.0, "fn_cost": fn_cost, "fp_cost": fp_cost}
    best = (0.33, 0.66)
    best_cost = float("inf")
    best_diag: dict[str, float | int] = {"tp": 0, "tn": 0, "fp": 0, "fn": 0, "cost": 0.0}
    t1_min, t1_max = t1_range
    t2_min, t2_max = t2_range
    t1_values = np.linspace(t1_min, t1_max, 10)
    t2_values = np.linspace(t2_min, t2_max, 46)
    for t1 in t1_values:
        for t2 in t2_values:
            if t1 > t2:
                continue
            pred = df_tray["risk_score"].apply(lambda r: grade_from_thresholds(r, t1, t2))
            tp = int(((df_tray["true_grade"] == "C") & (pred == "C")).sum())
            tn = int(((df_tray["true_grade"] != "C") & (pred != "C")).sum())
            fn = ((df_tray["true_grade"] == "C") & (pred != "C")).sum()
            fp = ((df_tray["true_grade"] != "C") & (pred == "C")).sum()
            cost = float(fn_cost) * fn + float(fp_cost) * fp
            if cost < best_cost:
                best_cost = cost
                best = (float(t1), float(t2))
                best_diag = {
                    "tp": tp,
                    "tn": int(tn),
                    "fp": int(fp),
                    "fn": int(fn),
                    "cost": float(cost),
                    "fn_cost": float(fn_cost),
                    "fp_cost": float(fp_cost),
                    "t1_search_min": float(t1_min),
                    "t1_search_max": float(t1_max),
                    "t2_search_min": float(t2_min),
                    "t2_search_max": float(t2_max),
                }
    return best[0], best[1], best_diag


def pseudo_true_grade(risk_score: float) -> str:
    if risk_score < 0.35:
        return "A"
    if risk_score < 0.65:
        return "B"
    return "C"


def analyze_images(
    image_paths: Iterable[Path],
    config: Config,
    model_name: str,
    use_saved_model: bool = True,
    pseudo_defect_ratio: float = 0.25,
    progress_callback: Callable[[int, int], None] | None = None,
):
    all_balls = []
    tray_frames = []
    total_images = list(image_paths)
    total_chips = len(total_images) * config.chip_rows * config.chip_cols
    processed_chips = 0

    for tray_idx, p in enumerate(total_images):
        image = cv2.imread(str(p))
        if image is None:
            continue
        _tray_roi, bbox = detect_tray_roi(image)
        tray_corners = detect_tray_corners(image, bbox)
        split_chips = extract_split_chips(
            image,
            tray_corners,
            config.chip_rows,
            config.chip_cols,
            progress_callback=lambda current, total: progress_callback(processed_chips + current, total_chips)
            if progress_callback is not None
            else None,
        )
        processed_chips += len(split_chips)
        balls, chip_df, _, _diagnostics = analyze_split_chip_views(
            split_chips,
            config,
            tray_idx,
            str(p),
            model_name,
            use_saved_model=use_saved_model,
            pseudo_defect_ratio=pseudo_defect_ratio,
        )
        if not balls.empty:
            all_balls.append(balls)
        if not chip_df.empty:
            tray_frames.append(chip_df)

    if not all_balls:
        return pd.DataFrame(), pd.DataFrame()
    df = pd.concat(all_balls, ignore_index=True)
    tray_df = pd.concat(tray_frames, ignore_index=True) if tray_frames else pd.DataFrame()
    return df, tray_df


def save_outputs(ball_df: pd.DataFrame, tray_df: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    ball_path = out_dir / "ball_features_with_probability.csv"
    tray_path = out_dir / "chip_risk_grading.csv"
    summary_path = out_dir / "summary.json"

    ball_df.to_csv(ball_path, index=False, encoding="utf-8-sig")
    tray_df.to_csv(tray_path, index=False, encoding="utf-8-sig")

    summary = {
        "num_balls": int(len(ball_df)),
        "num_chip_results": int(len(tray_df)),
        "avg_defect_probability": float(ball_df["defect_prob"].mean()) if not ball_df.empty else 0.0,
        "grade_counts": tray_df["pred_grade"].value_counts().to_dict() if not tray_df.empty else {},
        "thresholds": {
            "T1": float(tray_df["T1"].iloc[0]) if not tray_df.empty else 0.33,
            "T2": float(tray_df["T2"].iloc[0]) if not tray_df.empty else 0.66,
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Semiconductor tray ball defect probability pipeline")
    parser.add_argument("--image-dir", type=Path, required=True, help="Input tray image directory")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"), help="Output directory")
    parser.add_argument("--model", choices=["rf", "lr"], default="rf", help="Probability model")
    parser.add_argument("--chip-grid", type=str, default="15x8", help="Chip grid rowsxcols")
    parser.add_argument("--ball-grid", type=str, default="10x20", help="Ball grid rowsxcols")
    parser.add_argument("--weights", type=str, default="0.5,0.3,0.2", help="w1,w2,w3 for risk score")
    parser.add_argument("--high-risk-th", type=float, default=0.7, help="High risk probability threshold")
    return parser


def parse_grid(text: str) -> tuple[int, int]:
    left, right = text.lower().split("x")
    return int(left), int(right)


def parse_weights(text: str) -> tuple[float, float, float]:
    vals = [float(v.strip()) for v in text.split(",")]
    if len(vals) != 3:
        raise ValueError("weights must be three values: w1,w2,w3")
    return vals[0], vals[1], vals[2]


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    chip_rows, chip_cols = parse_grid(args.chip_grid)
    ball_rows, ball_cols = parse_grid(args.ball_grid)
    w1, w2, w3 = parse_weights(args.weights)

    config = Config(
        chip_rows=chip_rows,
        chip_cols=chip_cols,
        ball_rows=ball_rows,
        ball_cols=ball_cols,
        high_risk_threshold=args.high_risk_th,
        w1=w1,
        w2=w2,
        w3=w3,
    )

    images = load_images(args.image_dir)
    if not images:
        raise FileNotFoundError(f"No images found in: {args.image_dir}")

    ball_df, tray_df = analyze_images(images, config, model_name=args.model)
    save_outputs(ball_df, tray_df, args.output_dir)

    print(f"[DONE] images={len(images)} balls={len(ball_df)} chips={len(tray_df)}")
    if not tray_df.empty:
        print(f"[THRESHOLDS] T1={tray_df['T1'].iloc[0]:.3f}, T2={tray_df['T2'].iloc[0]:.3f}")


if __name__ == "__main__":
    main()
