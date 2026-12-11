from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import pandas as pd
from cv2.typing import MatLike

from importlib import import_module

_chip_splitter = import_module("03_chip_splitter")
SplitChipView = _chip_splitter.SplitChipView

_pipeline = import_module("05_tray_ball_analysis_pipeline")
BallJudgmentConfig = _pipeline.BallJudgmentConfig


TRAINING_DATA_DIR = Path("training_data")
TRAINING_LABELS_PATH = TRAINING_DATA_DIR / "ball_labels.csv"
TRAINING_ROI_DIR = TRAINING_DATA_DIR / "roi_images"
ImageArray = MatLike


@dataclass
class TrainingCandidate:
    candidate_id: str
    display_name: str
    chip_title: str
    chip_row: int
    chip_col: int
    ball_row: int
    ball_col: int
    cx: int
    cy: int
    diameter: float
    defect_prob: float
    row_data: dict[str, object]
    chip_view: SplitChipView
    existing_label: str = ""
    has_saved_label: bool = False


class TrainingDataService:
    def clear_candidates(self) -> list[TrainingCandidate]:
        return []

    def build_candidates(
        self,
        image_path: Path,
        split_chips: list[SplitChipView],
        ball_df: pd.DataFrame,
    ) -> tuple[list[TrainingCandidate], str]:
        selected_frame, strategy_text = self.build_representative_candidate_frame(ball_df)
        chip_map = {(chip.row, chip.col): chip for chip in split_chips}
        existing_labels = self.load_training_labels()

        candidates: list[TrainingCandidate] = []
        for _, row in selected_frame.iterrows():
            chip_row = int(row["chip_row"])
            chip_col = int(row["chip_col"])
            chip_view = chip_map.get((chip_row, chip_col))
            if chip_view is None:
                continue
            ball_row = int(row["ball_row"])
            ball_col = int(row["ball_col"])
            candidate_id = (
                f"{image_path.stem}"
                f"_chip_{chip_row + 1:02d}_{chip_col + 1:02d}"
                f"_ball_{ball_row + 1:02d}_{ball_col + 1:02d}"
            )
            saved_label = ""
            has_saved_label = False
            if not existing_labels.empty:
                matched = existing_labels[existing_labels["candidate_id"] == candidate_id]
                if not matched.empty:
                    saved_label = str(matched.iloc[-1]["user_label"])
                    has_saved_label = True
            if not saved_label:
                saved_label = self.predict_candidate_label(row)
            candidates.append(
                TrainingCandidate(
                    candidate_id=candidate_id,
                    display_name=(
                        f"Chip({chip_row + 1},{chip_col + 1}) "
                        f"Ball({ball_row + 1},{ball_col + 1}) "
                        f"{float(row['defect_prob']):.1%}"
                    ),
                    chip_title=chip_view.title,
                    chip_row=chip_row,
                    chip_col=chip_col,
                    ball_row=ball_row,
                    ball_col=ball_col,
                    cx=int(row["cx"]),
                    cy=int(row["cy"]),
                    diameter=float(row["diameter"]) if "diameter" in row else 0.0,
                    defect_prob=float(row["defect_prob"]),
                    row_data=row.to_dict(),
                    chip_view=chip_view,
                    existing_label=saved_label,
                    has_saved_label=has_saved_label,
                )
            )
        return candidates, strategy_text

    def predict_candidate_label(self, row: pd.Series) -> str:
        predicted = row.get("label")
        if predicted is not None and not pd.isna(predicted):
            try:
                return "defect" if int(predicted) == 1 else "good"
            except (TypeError, ValueError):
                pass
        defect_prob = float(row.get("defect_prob", 0.0) or 0.0)
        return "defect" if defect_prob >= 0.5 else "good"

    def build_representative_candidate_frame(self, ball_df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
        if ball_df.empty:
            return ball_df.copy(), "대표성 기반 후보 선택"

        frame = ball_df.copy().reset_index(drop=True)
        frame["uncertainty"] = 1.0 - (frame["defect_prob"] - 0.5).abs() * 2.0
        frame["good_reference_score"] = (1.0 - frame["defect_prob"]).clip(lower=0.0)
        high_pool = frame[frame["defect_prob"] >= 0.7].sort_values("defect_prob", ascending=False)
        uncertain_pool = frame[
            (frame["defect_prob"] >= 0.3) & (frame["defect_prob"] < 0.7)
        ].sort_values("uncertainty", ascending=False)
        good_pool = frame[frame["defect_prob"] < 0.3].sort_values("good_reference_score", ascending=False)

        pool_counts = [len(high_pool), len(uncertain_pool), len(good_pool)]
        positive_counts = sorted(count for count in pool_counts if count > 0)
        if positive_counts:
            median_count = positive_counts[len(positive_counts) // 2]
        else:
            median_count = 0

        high_count = min(len(high_pool), median_count)
        uncertain_count = min(len(uncertain_pool), median_count)
        good_count = min(len(good_pool), median_count)
        target_count = high_count + uncertain_count + good_count

        high = self._sample_diverse_rows(high_pool, high_count)
        uncertain = self._sample_diverse_rows(uncertain_pool, uncertain_count)
        good = self._sample_diverse_rows(good_pool, good_count)

        merged = pd.concat([high, uncertain, good], ignore_index=True)
        merged = merged.drop_duplicates(subset=["chip_row", "chip_col", "ball_row", "ball_col"])
        if len(merged) < target_count:
            fallback = self._sample_diverse_rows(frame.sort_values("uncertainty", ascending=False), target_count)
            merged = pd.concat([merged, fallback], ignore_index=True)
            merged = merged.drop_duplicates(subset=["chip_row", "chip_col", "ball_row", "ball_col"])

        merged = merged.sort_values(["defect_prob", "uncertainty"], ascending=[False, False]).head(target_count).reset_index(drop=True)
        strategy_text = (
            "고위험 + 경계영역 + 대표 양품 혼합\n"
            f"- pool: high={len(high_pool)}, boundary={len(uncertain_pool)}, good={len(good_pool)}\n"
            f"- median pool size={median_count}\n"
            f"- selected: high={high_count}, boundary={uncertain_count}, good={good_count}"
        )
        return merged, strategy_text

    def _sample_diverse_rows(self, frame: pd.DataFrame, limit: int) -> pd.DataFrame:
        if frame.empty or limit <= 0:
            return frame.head(0).copy()

        selected_rows: list[pd.Series] = []
        used_ball_positions: set[tuple[int, int]] = set()
        used_chip_positions: set[tuple[int, int]] = set()

        for _, row in frame.iterrows():
            chip_key = (int(row["chip_row"]), int(row["chip_col"]))
            ball_key = (int(row["ball_row"]), int(row["ball_col"]))
            if ball_key in used_ball_positions and chip_key in used_chip_positions:
                continue
            selected_rows.append(row)
            used_ball_positions.add(ball_key)
            used_chip_positions.add(chip_key)
            if len(selected_rows) >= limit:
                break

        if len(selected_rows) < limit:
            for _, row in frame.iterrows():
                key = (
                    int(row["chip_row"]),
                    int(row["chip_col"]),
                    int(row["ball_row"]),
                    int(row["ball_col"]),
                )
                if any(
                    int(existing["chip_row"]) == key[0]
                    and int(existing["chip_col"]) == key[1]
                    and int(existing["ball_row"]) == key[2]
                    and int(existing["ball_col"]) == key[3]
                    for existing in selected_rows
                ):
                    continue
                selected_rows.append(row)
                if len(selected_rows) >= limit:
                    break

        if not selected_rows:
            return frame.head(0).copy()
        return pd.DataFrame(selected_rows).reset_index(drop=True)

    def format_candidate(self, candidate: TrainingCandidate, index: int | None = None) -> str:
        label_text = candidate.existing_label or "hold"
        prefix = f"{index + 1:04d}. " if index is not None else ""
        return f"{prefix}[{label_text}] {candidate.display_name}"

    def build_candidate_detail(self, candidate: TrainingCandidate, judgment_config: BallJudgmentConfig) -> str:
        row_data = candidate.row_data
        defect_prob = candidate.defect_prob
        circularity = float(row_data.get("circularity", 0.0))
        diameter = float(row_data.get("diameter", 0.0))
        area = float(row_data.get("area", 0.0))
        aspect_ratio = float(row_data.get("aspect_ratio", 0.0))
        fill_ratio = float(row_data.get("fill_ratio", 0.0))
        solidity = float(row_data.get("solidity", 0.0))
        mean_intensity = float(row_data.get("mean_intensity", 0.0))
        std_intensity = float(row_data.get("std_intensity", 0.0))
        diameter_deviation = float(row_data.get("diameter_deviation", 0.0))
        area_deviation = float(row_data.get("area_deviation", 0.0)) if "area_deviation" in row_data else None
        chip_median_area = float(row_data.get("chip_median_area", 0.0)) if "chip_median_area" in row_data else None

        if defect_prob >= judgment_config.defect_prob_defect_threshold:
            prob_suffix = " - 불량"
        elif defect_prob >= judgment_config.defect_prob_warning_threshold:
            prob_suffix = " - 주의"
        else:
            prob_suffix = ""

        circularity_suffix = " - 불량" if circularity < judgment_config.circularity_defect_threshold else ""
        diameter_threshold = max(
            judgment_config.diameter_deviation_min_abs,
            diameter * judgment_config.diameter_deviation_ratio,
        )
        diameter_suffix = " - 불량" if diameter_deviation > diameter_threshold else ""
        area_threshold = max(
            judgment_config.area_deviation_min_abs,
            area * judgment_config.area_deviation_ratio,
        )
        area_suffix = ""
        if area_deviation is not None:
            area_suffix = " - 불량" if area_deviation > area_threshold else ""
        elif chip_median_area is not None and chip_median_area > 0.0:
            area_suffix = " - 불량" if abs(area - chip_median_area) > area_threshold else ""
        fill_ratio_suffix = " - 불량" if fill_ratio < judgment_config.fill_ratio_defect_threshold else ""
        solidity_suffix = " - 불량" if solidity < judgment_config.solidity_defect_threshold else ""
        return (
            f"{candidate.chip_title}\n"
            f"Ball({candidate.ball_row + 1}, {candidate.ball_col + 1}) @ ({candidate.cx}, {candidate.cy})\n"
            f"불량확률: {defect_prob:.2%}{prob_suffix}\n"
            f"현재 라벨: {candidate.existing_label or '미지정'}\n"
            f"원형도: {circularity:.4f}{circularity_suffix}\n"
            f"직경: {diameter:.2f}{diameter_suffix}\n"
            f"면적: {area:.2f}{area_suffix}\n"
            f"종횡비: {aspect_ratio:.4f}\n"
            f"충진율: {fill_ratio:.4f}{fill_ratio_suffix}\n"
            f"Solidity: {solidity:.4f}{solidity_suffix}\n"
            f"평균 밝기: {mean_intensity:.2f}\n"
            f"밝기 편차: {std_intensity:.2f}"
        )

    def build_candidate_preview(self, candidate: TrainingCandidate) -> ImageArray | None:
        preview, _center, _radius = self.build_candidate_preview_context(candidate)
        return preview

    def build_candidate_preview_context(
        self,
        candidate: TrainingCandidate,
    ) -> tuple[ImageArray | None, tuple[int, int] | None, int | None]:
        image = candidate.chip_view.final_chip
        if image is None:
            return None, None, None
        h, w = image.shape[:2]
        radius = max(28, int(round(max(candidate.diameter, 10.0) * 2.2)))
        left = max(0, candidate.cx - radius)
        top = max(0, candidate.cy - radius)
        right = min(w, candidate.cx + radius)
        bottom = min(h, candidate.cy + radius)
        if left >= right or top >= bottom:
            return None, None, None
        preview = image[top:bottom, left:right].copy()
        guide_center = (candidate.cx - left, candidate.cy - top)
        guide_radius = max(4, int(round(max(candidate.diameter, 1.0) * 0.5)))
        return preview, guide_center, guide_radius

    def save_training_label(self, candidate: TrainingCandidate, label: str, source_image: Path) -> None:
        TRAINING_ROI_DIR.mkdir(parents=True, exist_ok=True)
        roi_filename = f"{candidate.candidate_id}.png"
        roi_path = TRAINING_ROI_DIR / roi_filename
        preview = self.build_candidate_preview(candidate)
        if preview is not None:
            cv2.imwrite(str(roi_path), preview)

        new_record = {
            "candidate_id": candidate.candidate_id,
            "source_image": str(source_image),
            "chip_row": candidate.chip_row,
            "chip_col": candidate.chip_col,
            "ball_row": candidate.ball_row,
            "ball_col": candidate.ball_col,
            "cx": candidate.cx,
            "cy": candidate.cy,
            "diameter": candidate.diameter,
            "defect_prob": candidate.defect_prob,
            "user_label": label,
            "roi_path": str(roi_path),
            "labeled_at": datetime.now().isoformat(timespec="seconds"),
        }
        for key, value in candidate.row_data.items():
            if key not in new_record:
                new_record[key] = value

        if TRAINING_LABELS_PATH.exists():
            labels_df = pd.read_csv(TRAINING_LABELS_PATH)
            labels_df = labels_df[labels_df["candidate_id"] != candidate.candidate_id]
            labels_df = pd.concat([labels_df, pd.DataFrame([new_record])], ignore_index=True)
        else:
            TRAINING_DATA_DIR.mkdir(parents=True, exist_ok=True)
            labels_df = pd.DataFrame([new_record])
        labels_df.to_csv(TRAINING_LABELS_PATH, index=False, encoding="utf-8-sig")

    def load_training_labels(self) -> pd.DataFrame:
        if not TRAINING_LABELS_PATH.exists():
            return pd.DataFrame()
        try:
            return pd.read_csv(TRAINING_LABELS_PATH)
        except Exception:
            return pd.DataFrame()
