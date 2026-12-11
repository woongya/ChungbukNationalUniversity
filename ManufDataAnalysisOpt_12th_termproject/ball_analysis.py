from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from cv2.typing import MatLike
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


ImageArray = MatLike


@dataclass
class BallCenterDetection:
    row_peaks: list[int]
    col_peaks: list[int]
    centers: list[tuple[int, int, int, int]]
    overlay: ImageArray
    row_pitch: float
    col_pitch: float


@dataclass
class BallAnalysisArtifacts:
    centers_overlay: ImageArray
    segmentation_overlay: ImageArray
    probability_overlay: ImageArray


@dataclass
class BallChipAnalysis:
    row: int
    col: int
    chip_shape: tuple[int, int]
    ball_df: pd.DataFrame
    artifacts: BallAnalysisArtifacts


@dataclass
class PersistedBallModel:
    model_name: str
    feature_columns: list[str]
    estimator: Any
    scaler: StandardScaler | None = None


@dataclass
class PseudoScoreConfig:
    area_weight: float = 0.24
    diameter_dev_weight: float = 0.22
    circularity_weight: float = 0.20
    aspect_weight: float = 0.14
    fill_weight: float = 0.10
    solidity_weight: float = 0.10


class BallCenterDetector:
    """Detect ball centers from the rectified chip by intersecting row/column peak lines."""

    def __init__(self, expected_rows: int, expected_cols: int) -> None:
        self.expected_rows = expected_rows
        self.expected_cols = expected_cols

    def detect(self, chip_bgr: ImageArray) -> BallCenterDetection:
        gray = cv2.cvtColor(chip_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)

        # The chip image is portrait-oriented. In practice the "10 x 20" proposal text
        # maps better to 20 vertical lines and 10 horizontal lines, so we evaluate both
        # interpretations and keep the one whose peak fitting is more consistent.
        primary = self._detect_orientation(gray, self.expected_rows, self.expected_cols)
        swapped = self._detect_orientation(gray, self.expected_cols, self.expected_rows)
        chosen = primary if primary[0] >= swapped[0] else swapped
        row_peaks, col_peaks = chosen[1], chosen[2]

        centers = [(r_idx, c_idx, int(cx), int(cy)) for r_idx, cy in enumerate(row_peaks) for c_idx, cx in enumerate(col_peaks)]
        overlay = self._draw_peak_overlay(chip_bgr, row_peaks, col_peaks)
        return BallCenterDetection(
            row_peaks=row_peaks,
            col_peaks=col_peaks,
            centers=centers,
            overlay=overlay,
            row_pitch=self._median_pitch(row_peaks),
            col_pitch=self._median_pitch(col_peaks),
        )

    def from_known_centers(self, chip_bgr: ImageArray, centers: list[tuple[int, int, int, int]]) -> BallCenterDetection:
        row_positions = sorted({int(cy) for _row, _col, _cx, cy in centers})
        col_positions = sorted({int(cx) for _row, _col, cx, _cy in centers})
        overlay = self._draw_peak_overlay(chip_bgr, row_positions, col_positions)
        return BallCenterDetection(
            row_peaks=row_positions,
            col_peaks=col_positions,
            centers=centers,
            overlay=overlay,
            row_pitch=self._median_pitch(row_positions),
            col_pitch=self._median_pitch(col_positions),
        )

    def _detect_orientation(self, gray: np.ndarray, row_count: int, col_count: int) -> tuple[float, list[int], list[int]]:
        row_profile = self._profile_signal(gray, axis=1)
        col_profile = self._profile_signal(gray, axis=0)
        row_peaks, row_score = self._fit_peaks(row_profile, row_count)
        col_peaks, col_score = self._fit_peaks(col_profile, col_count)
        pitch_penalty = abs(self._median_pitch(row_peaks) - self._median_pitch(col_peaks) * 1.6)
        return (row_score + col_score - pitch_penalty * 0.02, row_peaks, col_peaks)

    def _profile_signal(self, gray: np.ndarray, axis: int) -> np.ndarray:
        profile = gray.mean(axis=axis).astype(np.float32)
        profile = self._smooth_1d(profile, 9)
        broad = self._smooth_1d(profile, 41)
        return profile - broad

    def _smooth_1d(self, values: np.ndarray, window: int) -> np.ndarray:
        if window <= 1 or values.size == 0:
            return values
        if window % 2 == 0:
            window += 1
        kernel = np.ones(window, dtype=np.float32) / float(window)
        padded = np.pad(values, (window // 2, window // 2), mode="edge")
        return np.convolve(padded, kernel, mode="valid")

    def _fit_peaks(self, profile: np.ndarray, expected_count: int) -> tuple[list[int], float]:
        length = int(profile.shape[0])
        if expected_count <= 0 or length <= 0:
            return [], 0.0

        spacing = max(1.0, length / max(expected_count + 1, 1))
        search_radius = max(3, int(round(spacing * 0.45)))
        candidates = self._local_maxima(profile)
        if not candidates:
            regular = np.linspace(spacing, length - spacing, expected_count)
            return [int(round(value)) for value in regular], 0.0

        chosen: list[int] = []
        total_score = 0.0
        for target in np.linspace(spacing, length - spacing, expected_count):
            nearest = min(candidates, key=lambda idx: abs(idx - target))
            if abs(nearest - target) <= search_radius:
                chosen_idx = int(nearest)
            else:
                chosen_idx = int(round(target))
            chosen.append(chosen_idx)
            total_score += float(profile[min(max(chosen_idx, 0), length - 1)])

        return chosen, total_score / max(expected_count, 1)

    def _local_maxima(self, profile: np.ndarray) -> list[int]:
        maxima: list[int] = []
        for idx in range(1, len(profile) - 1):
            if profile[idx] >= profile[idx - 1] and profile[idx] >= profile[idx + 1]:
                maxima.append(idx)
        if maxima:
            return maxima
        return [int(np.argmax(profile))] if len(profile) else []

    def _draw_peak_overlay(self, chip_bgr: ImageArray, row_peaks: list[int], col_peaks: list[int]) -> ImageArray:
        overlay = chip_bgr.copy()
        for y in row_peaks:
            cv2.line(overlay, (0, y), (overlay.shape[1] - 1, y), (0, 255, 255), 1, cv2.LINE_AA)
        for x in col_peaks:
            cv2.line(overlay, (x, 0), (x, overlay.shape[0] - 1), (255, 255, 0), 1, cv2.LINE_AA)
        for y in row_peaks:
            for x in col_peaks:
                cv2.circle(overlay, (x, y), 3, (0, 0, 255), -1, cv2.LINE_AA)
        return overlay

    def _median_pitch(self, peaks: list[int]) -> float:
        if len(peaks) < 2:
            return 0.0
        return float(np.median(np.diff(np.asarray(peaks, dtype=np.float32))))


class BallFeatureExtractor:
    """Extract shape and intensity features from each ball ROI."""

    def extract(self, chip_bgr: ImageArray, centers: BallCenterDetection) -> tuple[pd.DataFrame, ImageArray]:
        gray = cv2.cvtColor(chip_bgr, cv2.COLOR_BGR2GRAY)
        segmentation_overlay = chip_bgr.copy()
        roi_radius = self._roi_radius(centers, chip_bgr.shape[:2])
        rows: list[dict[str, float | int]] = []

        for ball_row, ball_col, cx, cy in centers.centers:
            x1 = max(0, cx - roi_radius)
            y1 = max(0, cy - roi_radius)
            x2 = min(chip_bgr.shape[1], cx + roi_radius + 1)
            y2 = min(chip_bgr.shape[0], cy + roi_radius + 1)
            roi_gray = gray[y1:y2, x1:x2]
            if roi_gray.size == 0:
                continue

            mask, contour = self._segment_ball(roi_gray)
            local_center = (cx - x1, cy - y1)
            if contour is None:
                contour = self._fallback_contour(local_center, roi_gray.shape, roi_radius)
                mask = np.zeros(roi_gray.shape, dtype=np.uint8)
                cv2.drawContours(mask, [contour], -1, 255, thickness=-1)

            feature_row = self._build_feature_row(roi_gray, mask, contour, ball_row, ball_col, cx, cy)
            rows.append(feature_row)

            shifted = contour + np.array([[[x1, y1]]], dtype=np.int32)
            cv2.drawContours(segmentation_overlay, [shifted], -1, (0, 255, 0), 1, cv2.LINE_AA)
            cv2.circle(segmentation_overlay, (cx, cy), 2, (0, 0, 255), -1, cv2.LINE_AA)

        if not rows:
            return self._empty_frame(), segmentation_overlay

        df = pd.DataFrame(rows)
        median_diameter = float(df["diameter"].median())
        df["diameter_deviation"] = (df["diameter"] - median_diameter).abs()
        return df, segmentation_overlay

    def _roi_radius(self, centers: BallCenterDetection, chip_shape: tuple[int, int]) -> int:
        pitches = [value for value in (centers.row_pitch, centers.col_pitch) if value > 1.0]
        if pitches:
            return max(6, int(round(min(pitches) * 0.34)))
        return max(6, int(round(min(chip_shape) * 0.03)))

    def _segment_ball(self, roi_gray: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        blur = cv2.GaussianBlur(roi_gray, (5, 5), 0)
        center_patch = blur[max(0, blur.shape[0] // 2 - 2) : min(blur.shape[0], blur.shape[0] // 2 + 3), max(0, blur.shape[1] // 2 - 2) : min(blur.shape[1], blur.shape[1] // 2 + 3)]
        center_mean = float(center_patch.mean()) if center_patch.size else float(blur.mean())
        roi_mean = float(blur.mean())
        threshold_mode = cv2.THRESH_BINARY if center_mean >= roi_mean else cv2.THRESH_BINARY_INV
        _, binary = cv2.threshold(blur, 0, 255, threshold_mode + cv2.THRESH_OTSU)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)

        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return binary, None

        roi_cx = roi_gray.shape[1] * 0.5
        roi_cy = roi_gray.shape[0] * 0.5
        contour = min(contours, key=lambda ct: self._contour_cost(ct, roi_cx, roi_cy))
        mask = np.zeros(roi_gray.shape, dtype=np.uint8)
        cv2.drawContours(mask, [contour], -1, 255, thickness=-1)
        return mask, contour

    def _contour_cost(self, contour: np.ndarray, center_x: float, center_y: float) -> float:
        moments = cv2.moments(contour)
        if abs(moments["m00"]) <= 1e-6:
            return float("inf")
        cx = moments["m10"] / moments["m00"]
        cy = moments["m01"] / moments["m00"]
        area = cv2.contourArea(contour)
        distance = np.hypot(cx - center_x, cy - center_y)
        return distance * 4.0 - area * 0.05

    def _fallback_contour(self, center: tuple[int, int], shape: tuple[int, int], radius: int) -> np.ndarray:
        mask = np.zeros(shape, dtype=np.uint8)
        cv2.circle(mask, center, max(3, radius // 2), 255, -1, cv2.LINE_AA)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return contours[0]

    def _build_feature_row(
        self,
        roi_gray: np.ndarray,
        mask: np.ndarray,
        contour: np.ndarray,
        ball_row: int,
        ball_col: int,
        cx: int,
        cy: int,
    ) -> dict[str, float | int]:
        area = float(cv2.contourArea(contour))
        perimeter = float(cv2.arcLength(contour, True))
        circularity = 0.0 if perimeter <= 1e-6 else float((4.0 * np.pi * area) / (perimeter * perimeter))
        equivalent_diameter = float(np.sqrt((4.0 * area) / np.pi)) if area > 0.0 else 0.0
        mean_intensity = float(cv2.mean(roi_gray, mask=mask)[0])
        std_intensity = float(cv2.meanStdDev(roi_gray, mask=mask)[1].flatten()[0]) if np.count_nonzero(mask) else 0.0
        x, y, w, h = cv2.boundingRect(contour)
        aspect_ratio = float(w / max(h, 1))
        fill_ratio = float(area / max(w * h, 1))
        hull = cv2.convexHull(contour)
        hull_area = float(cv2.contourArea(hull))
        solidity = float(area / hull_area) if hull_area > 1e-6 else 0.0

        return {
            "ball_row": ball_row,
            "ball_col": ball_col,
            "cx": cx,
            "cy": cy,
            "area": area,
            "diameter": equivalent_diameter,
            "circularity": circularity,
            "mean_intensity": mean_intensity,
            "std_intensity": std_intensity,
            "aspect_ratio": aspect_ratio,
            "fill_ratio": fill_ratio,
            "solidity": solidity,
        }

    def _empty_frame(self) -> pd.DataFrame:
        columns = [
            "ball_row",
            "ball_col",
            "cx",
            "cy",
            "area",
            "diameter",
            "circularity",
            "mean_intensity",
            "std_intensity",
            "aspect_ratio",
            "fill_ratio",
            "solidity",
            "diameter_deviation",
        ]
        return pd.DataFrame({column: pd.Series(dtype="float64") for column in columns})


class BallDefectPredictor:
    """
    Lightweight probabilistic defect model.

    The project does not currently have human-labeled ball defect data, so we first build
    pseudo labels from physically meaningful feature outliers. Those pseudo labels are then
    used as weak supervision for a probabilistic classifier. The output remains a probability,
    not a hard pass/fail label, which matches the proposal goal.
    """

    FEATURE_COLUMNS = [
        "area",
        "diameter",
        "circularity",
        "mean_intensity",
        "std_intensity",
        "aspect_ratio",
        "fill_ratio",
        "solidity",
        "diameter_deviation",
    ]

    MODEL_PATH = Path("models/ball_defect_model.pkl")

    def __init__(
        self,
        model_path: Path | None = None,
        use_saved_model: bool = True,
        pseudo_defect_ratio: float = 0.25,
        pseudo_score_config: PseudoScoreConfig | None = None,
    ) -> None:
        self.model_path = model_path or self.MODEL_PATH
        self.use_saved_model = use_saved_model
        self.pseudo_defect_ratio = min(max(pseudo_defect_ratio, 0.01), 0.99)
        self.pseudo_score_config = pseudo_score_config or PseudoScoreConfig()
        self.last_model_source = "fallback:pseudo-rf"
        self.last_diagnostics: dict[str, Any] = {}
        self._last_pseudo_threshold = 0.0

    def build_pseudo_labels(self, df: pd.DataFrame) -> pd.Series:
        if df.empty:
            return pd.Series(dtype=int)

        # Standardized scores put all features on a comparable scale.
        # Larger values in these derived terms should indicate "more suspicious".
        area_z = self._zscore((df["area"].median() - df["area"]).abs())
        diameter_dev_z = self._zscore(df["diameter_deviation"])
        circularity_bad = self._zscore((1.0 - df["circularity"]).clip(lower=0.0))
        aspect_bad = self._zscore((1.0 - df["aspect_ratio"]).abs())
        fill_bad = self._zscore((df["fill_ratio"].median() - df["fill_ratio"]).abs())
        solidity_bad = self._zscore((1.0 - df["solidity"]).clip(lower=0.0))

        # This score is intentionally simple and explainable. It is not the final AI model;
        # it only creates a weak teacher signal until real labels are available.
        weights = self.pseudo_score_config
        score = (
            weights.area_weight * area_z
            + weights.diameter_dev_weight * diameter_dev_z
            + weights.circularity_weight * circularity_bad
            + weights.aspect_weight * aspect_bad
            + weights.fill_weight * fill_bad
            + weights.solidity_weight * solidity_bad
        )
        threshold = float(score.quantile(1.0 - self.pseudo_defect_ratio))
        self._last_pseudo_threshold = threshold
        return (score >= threshold).astype(int)

    def fit_predict(self, df: pd.DataFrame, model_name: str = "rf") -> pd.DataFrame:
        if df.empty:
            return df.copy()

        scored = df.copy()
        x = scored[self.FEATURE_COLUMNS].fillna(0.0)

        persisted = self.load_persisted_model() if self.use_saved_model else None
        if persisted is not None:
            try:
                scored["defect_prob"] = self._predict_with_persisted_model(x, persisted)
                scored["label"] = (scored["defect_prob"] >= 0.5).astype(int)
                self.last_model_source = f"saved:{persisted.model_name}"
                self.last_diagnostics = {
                    "mode": "saved",
                    "model_name": persisted.model_name,
                    "ball_count": int(len(scored)),
                    "feature_count": int(len(persisted.feature_columns)),
                    "avg_defect_prob": float(scored["defect_prob"].mean()),
                    "high_risk_count": int((scored["defect_prob"] >= 0.7).sum()),
                }
                return scored
            except Exception:
                self.last_model_source = "fallback:pseudo-rf"

        scored["label"] = self.build_pseudo_labels(scored)
        y = scored["label"].astype(int)
        pseudo_positive_count = int(y.sum())

        if len(scored) < 20 or y.nunique() < 2:
            baseline = float(y.mean()) if len(y) else 0.1
            scored["defect_prob"] = baseline
            self.last_model_source = "fallback:baseline"
            self.last_diagnostics = {
                "mode": "fallback",
                "model_name": "baseline",
                "ball_count": int(len(scored)),
                "pseudo_ratio_target": float(self.pseudo_defect_ratio),
                "pseudo_threshold": float(self._last_pseudo_threshold),
                "pseudo_positive_count": pseudo_positive_count,
                "pseudo_positive_ratio": float(y.mean()) if len(y) else 0.0,
                "avg_defect_prob": float(scored["defect_prob"].mean()),
            }
            return scored

        if model_name == "lr":
            probabilities = self._predict_with_logistic_regression(x, y)
            self.last_model_source = "fallback:pseudo-lr"
        else:
            probabilities = self._predict_with_random_forest(x, y)
            self.last_model_source = "fallback:pseudo-rf"
        scored["defect_prob"] = probabilities
        self.last_diagnostics = {
            "mode": "fallback",
            "model_name": model_name,
            "ball_count": int(len(scored)),
            "pseudo_ratio_target": float(self.pseudo_defect_ratio),
            "pseudo_threshold": float(self._last_pseudo_threshold),
            "pseudo_positive_count": pseudo_positive_count,
            "pseudo_positive_ratio": float(y.mean()) if len(y) else 0.0,
            "train_rows": int(self.last_diagnostics.get("train_rows", 0)),
            "holdout_rows": int(self.last_diagnostics.get("holdout_rows", 0)),
            "avg_defect_prob": float(scored["defect_prob"].mean()),
            "high_risk_count": int((scored["defect_prob"] >= 0.7).sum()),
        }
        return scored

    def load_persisted_model(self) -> PersistedBallModel | None:
        if not self.model_path.exists():
            return None
        try:
            with self.model_path.open("rb") as file:
                payload = pickle.load(file)
        except (OSError, pickle.PickleError, EOFError):
            return None
        if not isinstance(payload, dict):
            return None
        feature_columns = payload.get("feature_columns")
        estimator = payload.get("estimator")
        if not isinstance(feature_columns, list) or estimator is None:
            return None
        return PersistedBallModel(
            model_name=str(payload.get("model_name", "saved-model")),
            feature_columns=[str(column) for column in feature_columns],
            estimator=estimator,
            scaler=payload.get("scaler"),
        )

    def save_supervised_model(
        self,
        estimator: Any,
        model_name: str,
        scaler: StandardScaler | None = None,
    ) -> None:
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_name": model_name,
            "feature_columns": list(self.FEATURE_COLUMNS),
            "estimator": estimator,
            "scaler": scaler,
        }
        with self.model_path.open("wb") as file:
            pickle.dump(payload, file)

    def train_supervised_model(self, labeled_df: pd.DataFrame, model_name: str = "rf") -> dict[str, Any]:
        if labeled_df.empty:
            raise ValueError("학습 데이터가 없습니다.")

        frame = labeled_df.copy()
        if "user_label" not in frame.columns:
            raise ValueError("학습 데이터에 user_label 컬럼이 없습니다.")

        frame = frame[frame["user_label"].isin(["good", "defect"])].copy()
        if frame.empty:
            raise ValueError("양품/불량 라벨이 없습니다. 보류를 제외한 라벨이 필요합니다.")

        missing_columns = [column for column in self.FEATURE_COLUMNS if column not in frame.columns]
        if missing_columns:
            raise ValueError(f"학습 데이터에 필요한 feature가 없습니다: {missing_columns}")

        frame["label"] = frame["user_label"].map({"good": 0, "defect": 1})
        frame = frame.dropna(subset=["label"])
        if frame.empty:
            raise ValueError("유효한 양품/불량 라벨이 없습니다.")

        y = frame["label"].astype(int)
        if y.nunique() < 2:
            raise ValueError("학습에는 양품과 불량이 모두 필요합니다.")

        x = frame[self.FEATURE_COLUMNS].fillna(0.0)
        if len(x) < 4:
            raise ValueError("학습 데이터가 너무 적습니다. 최소 4개 이상 필요합니다.")

        good_rows = int((y == 0).sum())
        defect_rows = int((y == 1).sum())

        if model_name == "lr":
            scaler = StandardScaler()
            x_scaled = scaler.fit_transform(x)
            estimator = LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced")
            estimator.fit(x_scaled, y)
            self.save_supervised_model(estimator, model_name="lr-supervised", scaler=scaler)
        else:
            estimator = RandomForestClassifier(
                n_estimators=300,
                max_depth=10,
                random_state=42,
                class_weight="balanced",
            )
            estimator.fit(x, y)
            self.save_supervised_model(estimator, model_name="rf-supervised", scaler=None)

        diagnostics = {
            "mode": "supervised",
            "model_name": model_name,
            "label_rows": int(len(frame)),
            "train_rows": int(len(frame)),
            "holdout_rows": 0,
            "good_rows": good_rows,
            "defect_rows": defect_rows,
            "model_path": str(self.model_path),
        }
        self.last_diagnostics = diagnostics
        self.last_model_source = f"saved:{model_name}-supervised"
        return diagnostics

    def _predict_with_persisted_model(self, x: pd.DataFrame, persisted: PersistedBallModel) -> np.ndarray:
        missing_columns = [column for column in persisted.feature_columns if column not in x.columns]
        if missing_columns:
            raise ValueError(f"저장 모델에 필요한 feature가 없습니다: {missing_columns}")
        ordered = x[persisted.feature_columns].fillna(0.0)
        if persisted.scaler is not None:
            ordered_values = persisted.scaler.transform(ordered)
        else:
            ordered_values = ordered
        return persisted.estimator.predict_proba(ordered_values)[:, 1]

    def _predict_with_logistic_regression(self, x: pd.DataFrame, y: pd.Series) -> np.ndarray:
        # Logistic Regression is useful for studying feature influence because the learned
        # weights are directly interpretable after standardization.
        stratify = y if int(y.value_counts().min()) >= 2 else None
        x_train, _, y_train, _ = train_test_split(x, y, test_size=0.2, random_state=42, stratify=stratify)
        self.last_diagnostics["train_rows"] = int(len(x_train))
        self.last_diagnostics["holdout_rows"] = int(len(x) - len(x_train))
        scaler = StandardScaler()
        x_train_scaled = scaler.fit_transform(x_train)
        model = LogisticRegression(max_iter=1000, random_state=42)
        model.fit(x_train_scaled, y_train)
        return model.predict_proba(scaler.transform(x))[:, 1]

    def _predict_with_random_forest(self, x: pd.DataFrame, y: pd.Series) -> np.ndarray:
        # Random Forest handles nonlinear feature interactions better than a linear model.
        # It is a good default when contour shape and brightness effects mix together.
        stratify = y if int(y.value_counts().min()) >= 2 else None
        x_train, _, y_train, _ = train_test_split(x, y, test_size=0.2, random_state=42, stratify=stratify)
        self.last_diagnostics["train_rows"] = int(len(x_train))
        self.last_diagnostics["holdout_rows"] = int(len(x) - len(x_train))
        model = RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            random_state=42,
            class_weight="balanced",
        )
        model.fit(x_train, y_train)
        return model.predict_proba(x)[:, 1]

    def _zscore(self, series: pd.Series) -> pd.Series:
        return (series - series.mean()) / (series.std() + 1e-6)


class BallAnalysisPipeline:
    def __init__(
        self,
        expected_rows: int,
        expected_cols: int,
        use_saved_model: bool = True,
        pseudo_defect_ratio: float = 0.25,
        pseudo_score_config: PseudoScoreConfig | None = None,
        high_risk_threshold: float = 0.7,
        warning_threshold: float = 0.2,
        defect_threshold: float = 0.5,
    ) -> None:
        self.center_detector = BallCenterDetector(expected_rows, expected_cols)
        self.feature_extractor = BallFeatureExtractor()
        self.predictor = BallDefectPredictor(
            use_saved_model=use_saved_model,
            pseudo_defect_ratio=pseudo_defect_ratio,
            pseudo_score_config=pseudo_score_config,
        )
        self.high_risk_threshold = high_risk_threshold
        self.warning_threshold = warning_threshold
        self.defect_threshold = defect_threshold
        self.last_model_source = self.predictor.last_model_source
        self.last_diagnostics: dict[str, Any] = {}

    def analyze_chip(
        self,
        chip_bgr: ImageArray,
        row: int,
        col: int,
        known_centers: list[tuple[int, int, int, int]] | None = None,
    ) -> BallChipAnalysis:
        centers = (
            self.center_detector.from_known_centers(chip_bgr, known_centers)
            if known_centers
            else self.center_detector.detect(chip_bgr)
        )
        feature_df, segmentation_overlay = self.feature_extractor.extract(chip_bgr, centers)
        artifacts = BallAnalysisArtifacts(
            centers_overlay=centers.overlay,
            segmentation_overlay=segmentation_overlay,
            probability_overlay=chip_bgr.copy(),
        )
        return BallChipAnalysis(row=row, col=col, chip_shape=chip_bgr.shape[:2], ball_df=feature_df, artifacts=artifacts)

    def score_chip_results(self, chip_results: list[BallChipAnalysis], model_name: str) -> tuple[pd.DataFrame, dict[tuple[int, int], BallChipAnalysis]]:
        populated = [result for result in chip_results if not result.ball_df.empty]
        if not populated:
            return pd.DataFrame(), {}

        merged = pd.concat([result.ball_df for result in populated], ignore_index=True)
        scored = self.predictor.fit_predict(merged, model_name=model_name)
        self.last_model_source = self.predictor.last_model_source
        self.last_diagnostics = dict(self.predictor.last_diagnostics)

        offset = 0
        result_map: dict[tuple[int, int], BallChipAnalysis] = {}
        for result in populated:
            count = len(result.ball_df)
            local_df = scored.iloc[offset : offset + count].reset_index(drop=True)
            offset += count
            result.ball_df = local_df
            result.artifacts.probability_overlay = self._draw_probability_overlay(result.artifacts.probability_overlay, local_df)
            result_map[(result.row, result.col)] = result

        return scored, result_map

    def _draw_probability_overlay(self, chip_bgr: ImageArray, ball_df: pd.DataFrame) -> ImageArray:
        overlay = chip_bgr.copy()
        for _, row in ball_df.iterrows():
            cx = int(row["cx"])
            cy = int(row["cy"])
            prob = float(row["defect_prob"])
            color = self._probability_color(prob)
            cv2.circle(overlay, (cx, cy), 8, color, -1, cv2.LINE_AA)
            cv2.putText(
                overlay,
                f"{int(round(prob * 100)):02d}",
                (cx - 10, cy - 11),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.32,
                color,
                1,
                cv2.LINE_AA,
            )
        return cv2.addWeighted(chip_bgr, 0.65, overlay, 0.35, 0.0)

    def _probability_color(self, prob: float) -> tuple[int, int, int]:
        if prob >= self.defect_threshold:
            return (48, 48, 255)
        if prob >= self.warning_threshold:
            return (0, 191, 255)
        return (0, 200, 0)
