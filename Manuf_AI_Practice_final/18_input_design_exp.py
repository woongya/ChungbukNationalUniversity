from __future__ import annotations

import argparse
from importlib import import_module
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

_ds_builder = import_module("15_dataset_builder")
build_dataset = _ds_builder.build_dataset

_bench = import_module("16_vad_tad_benchmark")
BASE_TABULAR_COLS = _bench.BASE_TABULAR_COLS
EXTENDED_TABULAR_COLS = _bench.EXTENDED_TABULAR_COLS
evaluate_scores = _bench.evaluate_scores
run_tad_model = _bench.run_tad_model
run_vad_convae = _bench.run_vad_convae
set_seed = _bench.set_seed


def load_preprocessed_images(df: pd.DataFrame, img_size: int = 24, mode: str = "raw") -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)) if mode == "clahe" else None
    imgs: list[np.ndarray] = []
    for path_str in df["dataset_image_path"].astype(str):
        gray = cv2.imread(path_str, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            gray = np.zeros((img_size, img_size), dtype=np.uint8)
        if mode == "clahe" and clahe is not None:
            gray = clahe.apply(gray)
        elif mode == "blur":
            gray = cv2.GaussianBlur(gray, (3, 3), 0)
        resized = cv2.resize(gray, (img_size, img_size), interpolation=cv2.INTER_AREA)
        imgs.append(resized.astype(np.float32) / 255.0)
    return np.stack(imgs, axis=0)


def ensure_scale_datasets(scales: list[str], seed: int = 42) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for sc in scales:
        ds_dir = Path(f"outputs/datasets/scale_{sc}")
        src_dir = Path(f"outputs/extracted_balls_{sc}")
        if not (ds_dir / "test.csv").is_file():
            print(f"[BUILD] Building dataset for scale_{sc} from {src_dir}...")
            build_dataset(source_dir=src_dir, output_dir=ds_dir, seed=seed)
        paths[sc] = ds_dir
    return paths


def save_roi_scale_visual(scale_dirs: dict[str, Path], out_path: Path) -> None:
    scales = list(scale_dirs.keys())
    dfs = {sc: pd.read_csv(scale_dirs[sc] / "test.csv") for sc in scales}
    ref_test = dfs[scales[0]]

    common_good_keys = set(ref_test[ref_test["y_true"] == 0]["ball_key"].astype(str))
    for sc in scales[1:]:
        common_good_keys &= set(dfs[sc][dfs[sc]["y_true"] == 0]["ball_key"].astype(str))
    if common_good_keys:
        good_key = sorted(common_good_keys)[0]
    else:
        good_key = str(ref_test[ref_test["y_true"] == 0].iloc[0]["ball_key"])

    flat_def = ref_test[(ref_test["y_true"] == 1) & (ref_test["defect_type"].astype(str).str.contains("미납"))]
    def_key = str(flat_def.iloc[0]["ball_key"]) if not flat_def.empty else str(ref_test[ref_test["y_true"] == 1].iloc[0]["ball_key"])

    fig, axes = plt.subplots(2, len(scales), figsize=(len(scales) * 3.0, 6.2), dpi=140)
    for col, sc in enumerate(scales):
        df = dfs[sc]
        for row_idx, (label_name, bkey, title_color) in enumerate(
            [("Normal (Good)", good_key, "#15803d"), ("Defect (미납/얇음)", def_key, "#b91c1c")]
        ):
            sub = df[df["ball_key"] == bkey]
            ax = axes[row_idx, col]
            if not sub.empty:
                r = sub.iloc[0]
                img = cv2.imread(str(r["dataset_image_path"]), cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
                    ax.set_title(
                        f"scale={sc} ({img.shape[1]}×{img.shape[0]})\n{label_name} | sh={float(r['shadow_contrast']):+.1f}",
                        fontsize=9,
                        color=title_color,
                    )
            ax.axis("off")

    fig.suptitle("Input Design: Same Ball Cropped at ROI Scale 1.3 vs 1.5 vs 1.8", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def save_preprocessing_visual(ds_dir: Path, out_path: Path, img_size: int = 24) -> None:
    _labeler = import_module("14_defect_ball_labeler_ui")
    compute_shadow_metrics = _labeler.compute_shadow_metrics

    df = pd.read_csv(ds_dir / "test.csv")
    good_row = df[df["y_true"] == 0].iloc[0]
    flat_sub = df[(df["y_true"] == 1) & (df["defect_type"].astype(str).str.contains("미납"))]
    flat_row = flat_sub.iloc[0] if not flat_sub.empty else df[df["y_true"] == 1].iloc[0]
    dist_sub = df[(df["y_true"] == 1) & (df["defect_type"].astype(str).str.contains("일그러짐|눌림"))]
    dist_row = dist_sub.iloc[0] if not dist_sub.empty else df[df["y_true"] == 1].iloc[-1]

    samples = [
        ("Normal (Good)", good_row, "#15803d"),
        (f"Defect ({flat_row['defect_type']})", flat_row, "#b91c1c"),
        (f"Defect ({dist_row['defect_type']})", dist_row, "#b91c1c"),
    ]
    modes = [
        ("raw", "Raw Grayscale (정규화)"),
        ("clahe", "CLAHE (clipLimit=2.0)"),
        ("blur", "Gaussian Blur (3×3)"),
    ]
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))

    fig, axes = plt.subplots(len(samples), len(modes), figsize=(9.2, 8.6), dpi=150)
    for r_idx, (row_label, row_data, color) in enumerate(samples):
        raw_gray = cv2.imread(str(row_data["dataset_image_path"]), cv2.IMREAD_GRAYSCALE)
        if raw_gray is None:
            raw_gray = np.zeros((img_size, img_size), dtype=np.uint8)

        for c_idx, (mode, mode_title) in enumerate(modes):
            if mode == "clahe":
                proc = clahe.apply(raw_gray)
            elif mode == "blur":
                proc = cv2.GaussianBlur(raw_gray, (3, 3), 0)
            else:
                proc = raw_gray.copy()

            resized = cv2.resize(proc, (img_size, img_size), interpolation=cv2.INTER_AREA)
            sh = compute_shadow_metrics(resized)["shadow_contrast"]
            ax = axes[r_idx, c_idx]
            ax.imshow(resized, cmap="gray", vmin=0, vmax=255)
            ax.set_title(
                f"{mode_title}\n{row_label} | sh={sh:+.1f}",
                fontsize=8.8,
                color=color,
                fontweight="bold" if mode == "raw" else "normal",
            )
            ax.axis("off")

    fig.suptitle("Input Design: Image Preprocessing Comparison (scale=1.5, 24×24 Input)", fontsize=11.5, y=0.98)
    fig.tight_layout(h_pad=1.2, rect=[0.0, 0.0, 1.0, 0.95])
    fig.savefig(out_path)
    plt.close(fig)


def save_summary_chart(
    roi_df: pd.DataFrame,
    prep_df: pd.DataFrame,
    feat_df: pd.DataFrame,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=140)

    # Panel 1: ROI Scale comparison (VAD_ConvAE & TAD_IForest_12feat)
    ax = axes[0]
    scales = roi_df["scale"].unique().tolist()
    x = np.arange(len(scales))
    w = 0.34
    vad_aucs = [float(roi_df[(roi_df["scale"] == s) & (roi_df["model"] == "VAD_ConvAE")]["test_auroc"].iloc[0]) for s in scales]
    vad_f1s = [float(roi_df[(roi_df["scale"] == s) & (roi_df["model"] == "VAD_ConvAE")]["test_f1"].iloc[0]) for s in scales]
    ax.bar(x - w / 2, vad_aucs, width=w, color="#2563eb", label="VAD_ConvAE AUROC")
    ax.bar(x + w / 2, vad_f1s, width=w, color="#16a34a", label="VAD_ConvAE F1")
    for i, (a, f) in enumerate(zip(vad_aucs, vad_f1s)):
        ax.text(i - w / 2, a + 0.008, f"{a:.4f}", ha="center", va="bottom", fontsize=8)
        ax.text(i + w / 2, f + 0.008, f"{f:.4f}", ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0.75, 1.04)
    ax.set_xticks(x)
    ax.set_xticklabels([f"scale {s}" for s in scales])
    ax.set_title("A) ROI 배율 비교 (VAD_ConvAE)")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="y", alpha=0.3)

    # Panel 2: Image Preprocessing (Raw vs CLAHE vs Blur)
    ax = axes[1]
    modes = prep_df["preprocessing"].tolist()
    x2 = np.arange(len(modes))
    p_aucs = prep_df["test_auroc"].to_numpy(dtype=float)
    p_f1s = prep_df["test_f1"].to_numpy(dtype=float)
    ax.bar(x2 - w / 2, p_aucs, width=w, color="#7c3aed", label="Test AUROC")
    ax.bar(x2 + w / 2, p_f1s, width=w, color="#f59e0b", label="Test F1")
    for i, (a, f) in enumerate(zip(p_aucs, p_f1s)):
        ax.text(i - w / 2, a + 0.008, f"{a:.4f}", ha="center", va="bottom", fontsize=8)
        ax.text(i + w / 2, f + 0.008, f"{f:.4f}", ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0.75, 1.04)
    ax.set_xticks(x2)
    ax.set_xticklabels(modes)
    ax.set_title("B) 영상 전처리 비교 (scale=1.5)")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="y", alpha=0.3)

    # Panel 3: Feature Design (9feat vs 12feat +Shadow across TAD models)
    ax = axes[2]
    tad_models = feat_df["tad_model"].unique().tolist()
    x3 = np.arange(len(tad_models))
    f9 = [float(feat_df[(feat_df["tad_model"] == m) & (feat_df["feature_set"] == "9feat (기존)")]["val_auroc"].iloc[0]) for m in tad_models]
    f12 = [float(feat_df[(feat_df["tad_model"] == m) & (feat_df["feature_set"] == "12feat (+그림자)")]["val_auroc"].iloc[0]) for m in tad_models]
    ax.bar(x3 - w / 2, f9, width=w, color="#94a3b8", label="기존 9특징 (Val AUROC)")
    ax.bar(x3 + w / 2, f12, width=w, color="#dc2626", label="+하단 그림자 12특징 (Val AUROC)")
    for i, (a, b) in enumerate(zip(f9, f12)):
        ax.text(i - w / 2, a + 0.004, f"{a:.4f}", ha="center", va="bottom", fontsize=7.5)
        ax.text(i + w / 2, b + 0.004, f"{b:.4f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_ylim(0.90, 1.02)
    ax.set_xticks(x3)
    ax.set_xticklabels(tad_models, rotation=15, ha="right")
    ax.set_title("C) 특징 설계 비교 (9특징 vs +그림자 12특징)")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="y", alpha=0.3)

    fig.suptitle("IV. Input Design Ablation Summary (ROI Scale / Preprocessing / Feature Engineering)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="IV. 입력 설계 실험 (ROI 배율, 영상 전처리, 특징 공학 비교)")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/experiments/18_input_design"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    scales = ["1.3", "1.5", "1.8"]
    scale_dirs = ensure_scale_datasets(scales, seed=args.seed)

    # Experiment A: ROI Scale Comparison (1.3 vs 1.5 vs 1.8)
    print("\n=== Experiment A: ROI Scale Comparison (1.3 vs 1.5 vs 1.8) ===")
    roi_rows: list[dict[str, object]] = []
    for sc in scales:
        ds_dir = scale_dirs[sc]
        tr_df = pd.read_csv(ds_dir / "train.csv")
        va_df = pd.read_csv(ds_dir / "val.csv")
        te_df = pd.read_csv(ds_dir / "test.csv")
        y_va = va_df["y_true"].to_numpy(dtype=int)
        y_te = te_df["y_true"].to_numpy(dtype=int)

        x_tr = load_preprocessed_images(tr_df, img_size=24, mode="raw")
        x_va = load_preprocessed_images(va_df, img_size=24, mode="raw")
        x_te = load_preprocessed_images(te_df, img_size=24, mode="raw")

        tr_sc, va_sc, te_sc, ms, _ = run_vad_convae(x_tr, x_va, x_te, epochs=args.epochs, seed=args.seed)
        res = evaluate_scores("VAD_ConvAE", "VAD", y_va, va_sc, y_te, te_sc, ms)
        res["scale"] = sc
        roi_rows.append(res)
        print(f"  [scale={sc}] VAD_ConvAE -> Val_AUROC={res['val_auroc']:.4f}, Test_AUROC={res['test_auroc']:.4f}, Test_F1={res['test_f1']:.4f}, Recall={res['test_recall']:.4f}")

        tr_m, va_m, te_m, ms_m = run_tad_model("mahalanobis", tr_df, va_df, te_df, EXTENDED_TABULAR_COLS, args.seed)
        res_m = evaluate_scores("TAD_Mahalanobis_12feat", "TAD", y_va, va_m, y_te, te_m, ms_m)
        res_m["scale"] = sc
        roi_rows.append(res_m)
        print(f"  [scale={sc}] TAD_Maha12 -> Val_AUROC={res_m['val_auroc']:.4f}, Test_AUROC={res_m['test_auroc']:.4f}, Test_F1={res_m['test_f1']:.4f}, Recall={res_m['test_recall']:.4f}")

    roi_df = pd.DataFrame(roi_rows)
    roi_df.to_csv(args.output_dir / "input_roi_scale_comparison.csv", index=False, encoding="utf-8-sig")

    # Experiment B: Image Preprocessing Comparison on scale_1.5
    print("\n=== Experiment B: Image Preprocessing Comparison (scale=1.5, VAD_ConvAE) ===")
    ds15 = scale_dirs["1.5"]
    tr15 = pd.read_csv(ds15 / "train.csv")
    va15 = pd.read_csv(ds15 / "val.csv")
    te15 = pd.read_csv(ds15 / "test.csv")
    y_va15 = va15["y_true"].to_numpy(dtype=int)
    y_te15 = te15["y_true"].to_numpy(dtype=int)

    prep_rows: list[dict[str, object]] = []
    for mode, label in [("raw", "Raw Grayscale"), ("clahe", "CLAHE"), ("blur", "Gaussian Blur")]:
        x_tr = load_preprocessed_images(tr15, img_size=24, mode=mode)
        x_va = load_preprocessed_images(va15, img_size=24, mode=mode)
        x_te = load_preprocessed_images(te15, img_size=24, mode=mode)
        _tr_sc, va_sc, te_sc, ms, _ = run_vad_convae(x_tr, x_va, x_te, epochs=args.epochs, seed=args.seed)
        res = evaluate_scores("VAD_ConvAE", "VAD", y_va15, va_sc, y_te15, te_sc, ms)
        res["preprocessing"] = label
        prep_rows.append(res)
        print(f"  [{label:14s}] Val_AUROC={res['val_auroc']:.4f}, Test_AUROC={res['test_auroc']:.4f}, Test_F1={res['test_f1']:.4f}, Recall={res['test_recall']:.4f}")

    prep_df = pd.DataFrame(prep_rows)
    prep_df.to_csv(args.output_dir / "input_preprocessing_comparison.csv", index=False, encoding="utf-8-sig")

    # Experiment C: Feature Set Ablation (9feat vs 12feat +Shadow on scale_1.5)
    print("\n=== Experiment C: Feature Set Ablation (9feat vs +Shadow 12feat) ===")
    feat_rows: list[dict[str, object]] = []
    for m_key, m_label in [
        ("iforest", "IForest"),
        ("ocsvm", "OC-SVM"),
        ("lof", "LOF"),
        ("mahalanobis", "Mahalanobis"),
    ]:
        for f_label, cols in [("9feat (기존)", BASE_TABULAR_COLS), ("12feat (+그림자)", EXTENDED_TABULAR_COLS)]:
            _tr_sc, va_sc, te_sc, ms = run_tad_model(m_key, tr15, va15, te15, cols, args.seed)
            res = evaluate_scores(f"{m_label}_{f_label}", "TAD", y_va15, va_sc, y_te15, te_sc, ms)
            res["tad_model"] = m_label
            res["feature_set"] = f_label
            feat_rows.append(res)
            print(f"  [{m_label:11s} | {f_label:15s}] Val_AUROC={res['val_auroc']:.4f}, Test_AUROC={res['test_auroc']:.4f}, Test_F1={res['test_f1']:.4f}")

    feat_df = pd.DataFrame(feat_rows)
    feat_df.to_csv(args.output_dir / "input_feature_ablation.csv", index=False, encoding="utf-8-sig")

    save_roi_scale_visual(scale_dirs, args.output_dir / "roi_scale_visual_comparison.png")
    save_preprocessing_visual(ds15, args.output_dir / "preprocessing_visual_comparison.png")
    save_summary_chart(roi_df, prep_df, feat_df, args.output_dir / "input_design_summary_chart.png")

    print("\n[DONE] Input design experiments saved to:", args.output_dir)


if __name__ == "__main__":
    main()
