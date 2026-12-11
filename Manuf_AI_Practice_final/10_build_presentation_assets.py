from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from importlib import import_module

_chip_corner_detector = import_module("02_chip_corner_detector")
build_corner_steps = _chip_corner_detector.build_corner_steps
corner_crop_infos = _chip_corner_detector.corner_crop_infos

_pipeline = import_module("05_tray_ball_analysis_pipeline")
Config = _pipeline.Config
analyze_images = _pipeline.analyze_images
detect_tray_roi = _pipeline.detect_tray_roi
load_images = _pipeline.load_images


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "datas"
OUTPUT_DIR = ROOT / "outputs"
ASSET_DIR = ROOT / "presentation_assets"


def ensure_analysis_outputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    images = load_images(DATA_DIR)
    if not images:
        raise FileNotFoundError(f"No images found in {DATA_DIR}")

    ball_csv = OUTPUT_DIR / "ball_features_with_probability.csv"
    chip_csv = OUTPUT_DIR / "chip_risk_grading.csv"

    if ball_csv.exists() and chip_csv.exists():
        return pd.read_csv(ball_csv), pd.read_csv(chip_csv)

    config = Config()
    ball_df, chip_df = analyze_images(images, config, model_name="rf")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ball_df.to_csv(ball_csv, index=False, encoding="utf-8-sig")
    chip_df.to_csv(chip_csv, index=False, encoding="utf-8-sig")
    return ball_df, chip_df


def resize_to_width(image: np.ndarray, width: int) -> np.ndarray:
    h, w = image.shape[:2]
    scale = width / max(w, 1)
    return cv2.resize(image, (width, max(1, int(h * scale))))


def draw_header(canvas: np.ndarray, title: str) -> None:
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 56), (33, 37, 41), -1)
    cv2.putText(canvas, title, (24, 38), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (245, 247, 250), 2, cv2.LINE_AA)


def make_histogram(
    values: np.ndarray,
    out_path: Path,
    title: str,
    x_label: str,
    bins: int,
    color: tuple[int, int, int],
) -> None:
    canvas = np.full((720, 1200, 3), 255, dtype=np.uint8)
    draw_header(canvas, title)

    left, right = 90, 1120
    top, bottom = 120, 620
    cv2.rectangle(canvas, (left, top), (right, bottom), (30, 41, 59), 2)

    hist, edges = np.histogram(values, bins=bins, range=(float(values.min()), float(values.max())))
    max_count = int(hist.max()) if hist.size else 1
    plot_w = right - left - 40
    plot_h = bottom - top - 40
    bar_w = max(8, int(plot_w / max(len(hist), 1)))
    origin_x = left + 20
    origin_y = bottom - 20

    for idx, count in enumerate(hist):
        x1 = origin_x + idx * bar_w
        x2 = x1 + max(4, bar_w - 8)
        height = int((count / max(max_count, 1)) * plot_h)
        y1 = origin_y - height
        cv2.rectangle(canvas, (x1, y1), (x2, origin_y), color, -1)

    for tick in range(6):
        y = origin_y - int((tick / 5) * plot_h)
        label = f"{int((tick / 5) * max_count):,}"
        cv2.line(canvas, (left + 10, y), (right - 10, y), (226, 232, 240), 1)
        cv2.putText(canvas, label, (20, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (71, 85, 105), 1, cv2.LINE_AA)

    x_ticks = np.linspace(float(edges[0]), float(edges[-1]), 6)
    for tick_idx, tick in enumerate(x_ticks):
        x = origin_x + int((tick_idx / 5) * plot_w)
        cv2.putText(canvas, f"{tick:.2f}", (x - 12, bottom + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (71, 85, 105), 1, cv2.LINE_AA)

    cv2.putText(canvas, x_label, (left + 420, 680), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (30, 41, 59), 2, cv2.LINE_AA)
    cv2.imwrite(str(out_path), canvas)


def grade_color(grade: str) -> tuple[int, int, int]:
    if grade == "A":
        return (134, 239, 172)
    if grade == "B":
        return (250, 204, 21)
    if grade == "C":
        return (248, 113, 113)
    return (203, 213, 225)


def make_grade_grid(chip_df: pd.DataFrame, out_path: Path) -> None:
    tray_paths = sorted(chip_df["tray_path"].dropna().unique().tolist())
    canvas = np.full((900, 1400, 3), 248, dtype=np.uint8)
    draw_header(canvas, "Tray Grade Map by Current Code")

    tray_w = 400
    tray_h = 720
    gap = 35
    start_x = 55
    pad = 28

    for tray_index, tray_path in enumerate(tray_paths[:3]):
        tray_x = start_x + tray_index * (tray_w + gap)
        tray_y = 110
        cv2.rectangle(canvas, (tray_x, tray_y), (tray_x + tray_w, tray_y + tray_h), (203, 213, 225), 2)
        label = Path(tray_path).name
        cv2.putText(canvas, label, (tray_x + 12, tray_y + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (15, 23, 42), 2, cv2.LINE_AA)

        subset = chip_df[chip_df["tray_path"] == tray_path]
        cell_w = int((tray_w - pad * 2) / 8)
        cell_h = int((tray_h - 70 - pad) / 15)
        for _, row in subset.iterrows():
            chip_row = int(row["chip_row"])
            chip_col = int(row["chip_col"])
            x1 = tray_x + pad + chip_col * cell_w
            y1 = tray_y + 48 + chip_row * cell_h
            x2 = x1 + cell_w - 2
            y2 = y1 + cell_h - 2
            color = grade_color(str(row["pred_grade"]))
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, -1)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (71, 85, 105), 1)

    legend_y = 860
    for idx, grade in enumerate(["A", "B", "C"]):
        x = 70 + idx * 160
        cv2.rectangle(canvas, (x, legend_y - 20), (x + 30, legend_y + 10), grade_color(grade), -1)
        cv2.rectangle(canvas, (x, legend_y - 20), (x + 30, legend_y + 10), (71, 85, 105), 1)
        cv2.putText(canvas, f"{grade} grade", (x + 42, legend_y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (15, 23, 42), 2, cv2.LINE_AA)

    cv2.imwrite(str(out_path), canvas)


def make_pipeline_diagram(out_path: Path) -> None:
    canvas = np.full((720, 1280, 3), 252, dtype=np.uint8)
    draw_header(canvas, "Current Pipeline and Next Step")

    boxes = [
        ("Tray Image", (60, 180, 190, 110), (191, 219, 254)),
        ("Tray ROI", (300, 180, 190, 110), (186, 230, 253)),
        ("Chip Split", (540, 180, 190, 110), (187, 247, 208)),
        ("Ball Feature", (780, 180, 190, 110), (254, 240, 138)),
        ("Prob. Model", (1020, 180, 190, 110), (253, 224, 71)),
        ("Chip Risk", (300, 420, 190, 110), (254, 215, 170)),
        ("A/B/C Grade", (540, 420, 190, 110), (252, 165, 165)),
        ("Reinspect Priority", (780, 420, 250, 110), (221, 214, 254)),
    ]

    for text, (x, y, w, h), color in boxes:
        cv2.rectangle(canvas, (x, y), (x + w, y + h), color, -1)
        cv2.rectangle(canvas, (x, y), (x + w, y + h), (51, 65, 85), 2)
        cv2.putText(canvas, text, (x + 16, y + 62), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (15, 23, 42), 2, cv2.LINE_AA)

    arrows = [
        ((250, 235), (300, 235)),
        ((490, 235), (540, 235)),
        ((730, 235), (780, 235)),
        ((970, 235), (1020, 235)),
        ((1115, 290), (1115, 365)),
        ((1115, 475), (1030, 475)),
        ((780, 475), (730, 475)),
        ((540, 475), (490, 475)),
    ]
    for start, end in arrows:
        cv2.arrowedLine(canvas, start, end, (71, 85, 105), 3, cv2.LINE_AA, 0, 0.12)

    cv2.putText(canvas, "Planned: GT labels, ball position mapping, cost-based threshold tuning", (120, 620), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (51, 65, 85), 2, cv2.LINE_AA)
    cv2.imwrite(str(out_path), canvas)


def make_corner_process_image(image_path: Path, out_path: Path) -> None:
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Failed to read {image_path}")

    crops = corner_crop_infos(image)
    _, mode, origin, crop = crops[0]
    steps = build_corner_steps(image, crop, mode, origin)

    thumbs = []
    labels = []
    for label, step_image in steps[:4]:
        thumbs.append(resize_to_width(step_image, 520))
        labels.append(label)

    cell_h = max(img.shape[0] for img in thumbs) + 48
    canvas = np.full((cell_h * 2 + 90, 1120, 3), 250, dtype=np.uint8)
    draw_header(canvas, "Corner Detection Process Sample")

    for idx, img in enumerate(thumbs):
        row = idx // 2
        col = idx % 2
        x = 30 + col * 540
        y = 80 + row * cell_h
        canvas[y : y + img.shape[0], x : x + img.shape[1]] = img
        cv2.rectangle(canvas, (x, y), (x + img.shape[1], y + img.shape[0]), (148, 163, 184), 2)
        cv2.putText(canvas, labels[idx], (x, y + img.shape[0] + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (15, 23, 42), 2, cv2.LINE_AA)

    cv2.imwrite(str(out_path), canvas)


def save_sample_images(image_path: Path) -> None:
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Failed to read {image_path}")

    tray_roi, _bbox = detect_tray_roi(image)
    cv2.imwrite(str(ASSET_DIR / "tray_overview_tb000.png"), resize_to_width(image, 1200))
    cv2.imwrite(str(ASSET_DIR / "tray_roi_tb000.png"), resize_to_width(tray_roi, 1200))


def save_metrics(ball_df: pd.DataFrame, chip_df: pd.DataFrame, out_path: Path) -> None:
    top_chips = chip_df.sort_values("risk_score", ascending=False).head(5)
    payload = {
        "num_images": int(chip_df["tray_id"].nunique()) if not chip_df.empty else 0,
        "num_balls": int(len(ball_df)),
        "num_chips": int(len(chip_df)),
        "avg_defect_probability": float(ball_df["defect_prob"].mean()) if not ball_df.empty else 0.0,
        "high_risk_balls": int((ball_df["defect_prob"] >= 0.7).sum()) if not ball_df.empty else 0,
        "grade_counts": chip_df["pred_grade"].value_counts().to_dict() if not chip_df.empty else {},
        "risk_score_mean": float(chip_df["risk_score"].mean()) if not chip_df.empty else 0.0,
        "risk_score_max": float(chip_df["risk_score"].max()) if not chip_df.empty else 0.0,
        "threshold_t1": float(chip_df["T1"].iloc[0]) if not chip_df.empty else 0.0,
        "threshold_t2": float(chip_df["T2"].iloc[0]) if not chip_df.empty else 0.0,
        "top_chips": top_chips.to_dict(orient="records"),
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    ball_df, chip_df = ensure_analysis_outputs()

    sample_image = sorted(DATA_DIR.glob("*.tif*"))[0]
    save_sample_images(sample_image)
    make_corner_process_image(sample_image, ASSET_DIR / "corner_process_tb000.png")
    make_histogram(
        ball_df["defect_prob"].to_numpy(dtype=np.float64),
        ASSET_DIR / "defect_probability_hist.png",
        "Ball Defect Probability Distribution",
        "defect_prob",
        bins=20,
        color=(59, 130, 246),
    )
    make_histogram(
        chip_df["risk_score"].to_numpy(dtype=np.float64),
        ASSET_DIR / "chip_risk_hist.png",
        "Chip Risk Score Distribution",
        "risk_score",
        bins=16,
        color=(234, 88, 12),
    )
    make_grade_grid(chip_df, ASSET_DIR / "tray_grade_map.png")
    make_pipeline_diagram(ASSET_DIR / "pipeline_diagram.png")
    save_metrics(ball_df, chip_df, ASSET_DIR / "presentation_metrics.json")
    print(f"[DONE] assets saved to {ASSET_DIR}")


if __name__ == "__main__":
    main()
