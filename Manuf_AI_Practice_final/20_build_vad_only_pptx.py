from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parent
TEMPLATE_PATH = ROOT / "제조AI실제_기말프로젝트양식.pptx"
OUTPUT_PATH = ROOT / "제조AI실제_기말프로젝트_최종발표_VAD.pptx"
ASSET_DIR = ROOT / "outputs/experiments/20_vad_only_assets"

# Existing pure-VAD visual assets
IMG_DATASET_SAMPLES = ROOT / "outputs/datasets/scale_1.5/dataset_samples_grid.png"
IMG_ROI_VISUAL = ROOT / "outputs/experiments/18_input_design/roi_scale_visual_comparison.png"
IMG_HEATMAPS = ROOT / "outputs/experiments/scale_1.5/16_benchmark/vad_convae_heatmaps.png"
IMG_COST_COMP = ROOT / "outputs/experiments/scale_1.5/17_operation_rules/cost_comparison_chart.png"

# Existing experiment CSVs
CSV_VAL_PREDS = ROOT / "outputs/experiments/scale_1.5/16_benchmark/val_predictions.csv"
CSV_TEST_PREDS = ROOT / "outputs/experiments/scale_1.5/16_benchmark/test_predictions.csv"
CSV_TEST_META = ROOT / "outputs/datasets/scale_1.5/test.csv"
CSV_OP_RULES = ROOT / "outputs/experiments/scale_1.5/17_operation_rules/operation_rule_comparison.csv"
CSV_ROI_EXP = ROOT / "outputs/experiments/18_input_design/input_roi_scale_comparison.csv"
CSV_PREP_EXP = ROOT / "outputs/experiments/18_input_design/input_preprocessing_comparison.csv"

NAVY = RGBColor(0x0F, 0x2C, 0x59)
BLUE = RGBColor(0x1D, 0x4E, 0xD8)
TEAL = RGBColor(0x0F, 0x76, 0x6E)
RED = RGBColor(0xB9, 0x1C, 0x1C)
AMBER = RGBColor(0xB4, 0x53, 0x09)
DARK = RGBColor(0x1E, 0x29, 0x3B)
MUTED = RGBColor(0x47, 0x55, 0x69)
LIGHT_BG = RGBColor(0xF8, 0xFA, 0xFC)
BORDER = RGBColor(0xCB, 0xD5, 0xE1)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
SOFT_BLUE = RGBColor(0xEF, 0xF6, 0xFF)
SOFT_RED = RGBColor(0xFE, 0xF2, 0xF2)
SOFT_GREEN = RGBColor(0xF0, 0xFD, 0xF4)
SOFT_AMBER = RGBColor(0xFF, 0xFB, 0xEB)

FONT_NAME = "Malgun Gothic"


def generate_vad_only_charts() -> dict[str, Path]:
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    # 1) VAD-only ROC & PR curves side by side
    test_df = pd.read_csv(CSV_TEST_PREDS)
    y_test = test_df["y_true"].to_numpy(dtype=int)
    vad_models = [
        ("VAD_ConvAE", "#1d4ed8", 2.6),
        ("VAD_ImagePCA", "#0f766e", 2.0),
        ("VAD_PatchKNN", "#ea580c", 2.0),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.6), dpi=150)
    for name, color, lw in vad_models:
        sc = test_df[f"score_{name}"].to_numpy(dtype=float)
        fpr, tpr, _ = roc_curve(y_test, sc)
        auc = roc_auc_score(y_test, sc)
        ax1.plot(fpr, tpr, label=f"{name} (AUROC={auc:.4f})", color=color, linewidth=lw)

        prec, rec, _ = precision_recall_curve(y_test, sc)
        ap = average_precision_score(y_test, sc)
        ax2.plot(rec, prec, label=f"{name} (AUPRC={ap:.4f})", color=color, linewidth=lw)

    ax1.plot([0, 1], [0, 1], "k:", alpha=0.4)
    ax1.set_title("VAD 모델별 ROC Curve (Test: TB_000)")
    ax1.set_xlabel("False Positive Rate (오탐률)")
    ax1.set_ylabel("True Positive Rate (재현율)")
    ax1.legend(loc="lower right", fontsize=9)
    ax1.grid(alpha=0.3)

    ax2.set_title("VAD 모델별 Precision-Recall Curve")
    ax2.set_xlabel("Recall (불량 검출률)")
    ax2.set_ylabel("Precision (정밀도)")
    ax2.legend(loc="lower left", fontsize=9)
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    roc_pr_path = ASSET_DIR / "vad_roc_pr_curves.png"
    fig.savefig(roc_pr_path)
    plt.close(fig)
    paths["roc_pr"] = roc_pr_path

    # 2) VAD-only Input Design 2-panel chart (ROI Scale + Image Preprocessing)
    roi_df = pd.read_csv(CSV_ROI_EXP)
    roi_vad = roi_df[roi_df["model"] == "VAD_ConvAE"].copy()
    prep_df = pd.read_csv(CSV_PREP_EXP)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=150)
    w = 0.34

    scales = [str(s) for s in roi_vad["scale"].tolist()]
    x1 = np.arange(len(scales))
    aucs1 = roi_vad["test_auroc"].to_numpy(dtype=float)
    f1s1 = roi_vad["test_f1"].to_numpy(dtype=float)
    ax1.bar(x1 - w / 2, aucs1, width=w, color="#2563eb", label="Test AUROC")
    ax1.bar(x1 + w / 2, f1s1, width=w, color="#16a34a", label="Test F1")
    for i, (a, f) in enumerate(zip(aucs1, f1s1)):
        ax1.text(i - w / 2, a + 0.006, f"{a:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax1.text(i + w / 2, f + 0.006, f"{f:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.set_ylim(0.75, 1.04)
    ax1.set_xticks(x1)
    ax1.set_xticklabels([f"scale {s}" for s in scales])
    ax1.set_title("A) ROI 배율 비교 (VAD_ConvAE)")
    ax1.legend(loc="lower right", fontsize=8.5)
    ax1.grid(axis="y", alpha=0.3)

    modes = prep_df["preprocessing"].tolist()
    x2 = np.arange(len(modes))
    aucs2 = prep_df["test_auroc"].to_numpy(dtype=float)
    f1s2 = prep_df["test_f1"].to_numpy(dtype=float)
    ax2.bar(x2 - w / 2, aucs2, width=w, color="#7c3aed", label="Test AUROC")
    ax2.bar(x2 + w / 2, f1s2, width=w, color="#f59e0b", label="Test F1")
    for i, (a, f) in enumerate(zip(aucs2, f1s2)):
        ax2.text(i - w / 2, a + 0.006, f"{a:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax2.text(i + w / 2, f + 0.006, f"{f:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_ylim(0.70, 1.04)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(modes)
    ax2.set_title("B) 영상 전처리 비교 (scale=1.5, VAD_ConvAE)")
    ax2.legend(loc="lower right", fontsize=8.5)
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    inp_path = ASSET_DIR / "vad_input_design_chart.png"
    fig.savefig(inp_path)
    plt.close(fig)
    paths["input_design"] = inp_path

    # 3) VAD_ConvAE-only Score Distribution + T1 / T2 Zones
    op_df = pd.read_csv(CSV_OP_RULES)
    two_row = op_df[(op_df["model"] == "VAD_ConvAE") & (op_df["rule"] == "TwoStage_CostOpt")].iloc[0]
    t1 = float(two_row["T1"])
    t2 = float(two_row["T2"])

    scores = test_df["score_VAD_ConvAE"].to_numpy(dtype=float)
    good_sc = scores[y_test == 0]
    def_sc = scores[y_test == 1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.0), dpi=150)

    # Full range
    bins_full = np.linspace(float(np.percentile(scores, 0.5)), float(np.percentile(scores, 99.5)), 40)
    ax1.hist(good_sc, bins=bins_full, alpha=0.68, color="#16a34a", label=f"Normal (n={len(good_sc)})", density=True)
    ax1.hist(def_sc, bins=bins_full, alpha=0.68, color="#dc2626", label=f"Defect (n={len(def_sc)})", density=True)
    ax1.axvspan(t1, t2, color="#f59e0b", alpha=0.22, label=f"재검사 구간 ({two_row['reinspect_rate_pct']}%)")
    ax1.axvline(t1, color="#d97706", linestyle="--", linewidth=2.0, label=f"T1={t1:.4f}")
    ax1.axvline(t2, color="#991b1b", linestyle="-", linewidth=2.0, label=f"T2={t2:.4f}")
    ax1.set_title("VAD_ConvAE 전체 이상 점수 분포")
    ax1.set_xlabel("Anomaly Score")
    ax1.set_ylabel("Density")
    ax1.legend(fontsize=8, loc="upper right")
    ax1.grid(alpha=0.25)

    # Zoomed-in boundary around T1/T2 (0.005 ~ 0.08)
    bins_zoom = np.linspace(0.008, 0.075, 36)
    ax2.hist(good_sc, bins=bins_zoom, alpha=0.68, color="#16a34a", label="Normal", density=True)
    ax2.hist(def_sc, bins=bins_zoom, alpha=0.68, color="#dc2626", label="Defect", density=True)
    ax2.axvspan(t1, t2, color="#f59e0b", alpha=0.25, label="재검사 구간 (23개, 3.87%)")
    ax2.axvline(t1, color="#d97706", linestyle="--", linewidth=2.0, label=f"T1={t1:.4f} (Auto-Pass 경계)")
    ax2.axvline(t2, color="#991b1b", linestyle="-", linewidth=2.0, label=f"T2={t2:.4f} (Auto-Reject 경계)")
    ax2.set_title("T1 / T2 경계 구간 확대 (재검사 구간 집중 분석)")
    ax2.set_xlabel("Anomaly Score (Zoomed)")
    ax2.set_ylabel("Density")
    ax2.legend(fontsize=8, loc="upper right")
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    dist_path = ASSET_DIR / "vad_score_dist_t1_t2.png"
    fig.savefig(dist_path)
    plt.close(fig)
    paths["score_dist"] = dist_path

    # 4) Post-hoc Error Diagnosis: Actual FN (4) and FP (4) ball images
    te_meta = pd.read_csv(CSV_TEST_META)
    merged = test_df.merge(
        te_meta[["ball_key", "dataset_image_path", "shadow_contrast", "circularity"]],
        on="ball_key",
        how="left",
    )
    fn_df = merged[(merged["y_true"] == 1) & (merged["score_VAD_ConvAE"] < t1)].sort_values("score_VAD_ConvAE")
    fp_df = merged[(merged["y_true"] == 0) & (merged["score_VAD_ConvAE"] >= t2)].sort_values(
        "score_VAD_ConvAE", ascending=False
    )

    n_cols = max(len(fn_df), len(fp_df), 1)
    fig, axes = plt.subplots(2, n_cols, figsize=(n_cols * 2.4, 5.2), dpi=150)
    if n_cols == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    for col in range(n_cols):
        # Row 0: FN (Missed Defects)
        ax_fn = axes[0, col]
        if col < len(fn_df):
            r = fn_df.iloc[col]
            img = cv2.imread(str(r["dataset_image_path"]), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                ax_fn.imshow(img, cmap="gray", vmin=0, vmax=255)
            ax_fn.set_title(
                f"FN #{col + 1} ({r['defect_type']})\ns={float(r['score_VAD_ConvAE']):.4f} | sh={float(r['shadow_contrast']):+.0f}",
                fontsize=8.5,
                color="#b91c1c",
                fontweight="bold",
            )
        ax_fn.axis("off")

        # Row 1: FP (False Rejects)
        ax_fp = axes[1, col]
        if col < len(fp_df):
            r = fp_df.iloc[col]
            img = cv2.imread(str(r["dataset_image_path"]), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                ax_fp.imshow(img, cmap="gray", vmin=0, vmax=255)
            note = " (약한그림자!)" if float(r["shadow_contrast"]) < 15.0 else ""
            ax_fp.set_title(
                f"FP #{col + 1}{note}\ns={float(r['score_VAD_ConvAE']):.4f} | sh={float(r['shadow_contrast']):+.0f}",
                fontsize=8.5,
                color="#1d4ed8",
                fontweight="bold",
            )
        ax_fp.axis("off")

    fig.suptitle(f"사후 오류 진단: Frozen T1={t1:.4f}, T2={t2:.4f} 기준 FN(상단 4건) vs FP(하단 4건)", fontsize=10.5, y=0.98)
    fig.tight_layout(h_pad=1.8, rect=[0.0, 0.0, 1.0, 0.94])
    diag_path = ASSET_DIR / "vad_posthoc_error_diagnosis.png"
    fig.savefig(diag_path)
    plt.close(fig)
    paths["posthoc_diag"] = diag_path

    # 5) 2D (T1, T2) Grid Search Cost Surface Heatmap on Val (TB_001)
    val_df = pd.read_csv(CSV_VAL_PREDS)
    y_val = val_df["y_true"].to_numpy(dtype=int)
    va_sc = val_df["score_VAD_ConvAE"].to_numpy(dtype=float)

    q_grid = np.linspace(0.70, 0.99, 45)
    vals = np.unique(np.quantile(va_sc, q_grid))
    m = len(vals)
    cost_mat = np.full((m, m), np.nan, dtype=float)
    n_val = max(len(y_val), 1)
    best_cost = float("inf")
    best_i, best_j = 0, 0

    for i, tv1 in enumerate(vals):
        for j in range(i, m):
            tv2 = vals[j]
            re_mask = (va_sc >= tv1) & (va_sc < tv2)
            if re_mask.sum() / n_val > 0.20:
                continue
            fn_c = int(((y_val == 1) & (va_sc < tv1)).sum())
            fp_c = int(((y_val == 0) & (va_sc >= tv2)).sum())
            re_c = int(re_mask.sum())
            c_tot = fn_c * 10.0 + fp_c * 3.0 + re_c * 1.0
            cost_mat[i, j] = c_tot
            if c_tot < best_cost:
                best_cost = c_tot
                best_i, best_j = i, j

    fig, ax = plt.subplots(figsize=(6.4, 4.5), dpi=150)
    cmap = plt.cm.YlOrRd.copy()
    cmap.set_bad(color="#f1f5f9")
    im = ax.imshow(cost_mat, origin="lower", cmap=cmap, aspect="auto")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Val Total Cost (10·FN + 3·FP + 1·재검사)", fontsize=8.5)

    # Mark optimal point
    ax.scatter([best_j], [best_i], marker="*", s=240, color="#1d4ed8", edgecolors="white", linewidths=1.0, zorder=5)
    ax.annotate(
        f"최적 동결점 ★\nT1={t1:.4f}, T2={t2:.4f}\n(Val Cost={best_cost:.0f})",
        xy=(best_j, best_i),
        xytext=(max(2, best_j - 18), min(m - 5, best_i + 8)),
        fontsize=8.5,
        fontweight="bold",
        color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#1d4ed8", lw=1.2),
        arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=1.4),
    )

    tick_idx = np.linspace(0, m - 1, 6, dtype=int)
    ax.set_xticks(tick_idx)
    ax.set_xticklabels([f"{vals[k]:.3f}" for k in tick_idx], fontsize=8)
    ax.set_yticks(tick_idx)
    ax.set_yticklabels([f"{vals[k]:.3f}" for k in tick_idx], fontsize=8)
    ax.set_xlabel("T2 (Auto-Reject 임계값)")
    ax.set_ylabel("T1 (Auto-Pass 임계값)")
    ax.set_title("Val(TB_001) 2D 격자 탐색 비용 분포 (회색: 제약 위반 영역)")
    fig.tight_layout()
    grid_path = ASSET_DIR / "vad_t1_t2_grid_heatmap.png"
    fig.savefig(grid_path)
    plt.close(fig)
    paths["t1_t2_grid"] = grid_path

    return paths


def clear_body_shapes(slide) -> None:
    to_remove = []
    for sh in slide.shapes:
        name = sh.name or ""
        if "제목" in name and sh.top.inches < 0.9:
            continue
        if sh.top.inches < 0.9 and sh.left.inches < 6.0:
            continue
        to_remove.append(sh)
    for sh in to_remove:
        sp = sh._element
        sp.getparent().remove(sp)


def set_slide_title(slide, title_text: str) -> None:
    for sh in slide.shapes:
        if sh.has_text_frame and ("제목" in (sh.name or "") or sh.top.inches < 0.9):
            tf = sh.text_frame
            tf.clear()
            p = tf.paragraphs[0]
            run = p.add_run()
            run.text = title_text
            run.font.name = FONT_NAME
            run.font.size = Pt(24)
            run.font.bold = True
            run.font.color.rgb = NAVY
            return


def add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    title: str,
    bullets: list[str],
    header_color: RGBColor = NAVY,
    bg_color: RGBColor = LIGHT_BG,
    font_size: float = 10.5,
) -> None:
    card = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE,
        Inches(left),
        Inches(top),
        Inches(width),
        Inches(height),
    )
    card.fill.solid()
    card.fill.fore_color.rgb = bg_color
    card.line.color.rgb = BORDER
    card.line.width = Pt(1.0)
    card.adjustments[0] = 0.04

    hdr = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE,
        Inches(left),
        Inches(top),
        Inches(width),
        Inches(0.36),
    )
    hdr.fill.solid()
    hdr.fill.fore_color.rgb = header_color
    hdr.line.fill.background()
    tf_h = hdr.text_frame
    tf_h.margin_left = Inches(0.12)
    tf_h.margin_top = Inches(0.05)
    tf_h.vertical_anchor = MSO_ANCHOR.MIDDLE
    p_h = tf_h.paragraphs[0]
    r_h = p_h.add_run()
    r_h.text = title
    r_h.font.name = FONT_NAME
    r_h.font.size = Pt(11.5)
    r_h.font.bold = True
    r_h.font.color.rgb = WHITE

    tb = slide.shapes.add_textbox(
        Inches(left + 0.12),
        Inches(top + 0.42),
        Inches(width - 0.24),
        Inches(height - 0.48),
    )
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.02)
    for idx, line in enumerate(bullets):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(4)
        p.line_spacing = 1.18
        r = p.add_run()
        r.text = line
        r.font.name = FONT_NAME
        r.font.size = Pt(font_size)
        r.font.color.rgb = DARK


def add_table(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    headers: list[str],
    rows: list[list[str]],
    col_widths: list[float] | None = None,
    font_size: float = 9.0,
    highlight_rows: set[int] | None = None,
) -> None:
    n_rows = len(rows) + 1
    n_cols = len(headers)
    shape = slide.shapes.add_table(n_rows, n_cols, Inches(left), Inches(top), Inches(width), Inches(height))
    table = shape.table

    if col_widths:
        for i, w in enumerate(col_widths):
            table.columns[i].width = Inches(w)

    for c, h_text in enumerate(headers):
        cell = table.cell(0, c)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = h_text
        r.font.name = FONT_NAME
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = WHITE

    hl = highlight_rows or set()
    for r_idx, row_vals in enumerate(rows, start=1):
        is_hl = (r_idx - 1) in hl
        bg = SOFT_BLUE if is_hl else (WHITE if r_idx % 2 == 1 else LIGHT_BG)
        for c_idx, val in enumerate(row_vals):
            cell = table.cell(r_idx, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = val
            r.font.name = FONT_NAME
            r.font.size = Pt(font_size)
            r.font.bold = is_hl
            r.font.color.rgb = NAVY if is_hl else DARK


def add_picture_fit(slide, img_path: Path, left: float, top: float, max_w: float, max_h: float) -> None:
    if not img_path.is_file():
        return
    im = cv2.imread(str(img_path))
    if im is None:
        return
    ih, iw = im.shape[:2]
    scale = min(max_w / iw, max_h / ih)
    w = iw * scale
    h = ih * scale
    x = left + (max_w - w) * 0.5
    y = top + (max_h - h) * 0.5
    slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def duplicate_slide(prs: Presentation, source_slide_idx: int):
    source = prs.slides[source_slide_idx]
    new_slide = prs.slides.add_slide(source.slide_layout)
    for sh in list(new_slide.shapes):
        sp = sh._element
        sp.getparent().remove(sp)
    for sh in source.shapes:
        el = deepcopy(sh._element)
        new_slide.shapes._spTree.insert_element_before(el, "p:extLst")
    return new_slide


def move_slide(prs: Presentation, old_index: int, new_index: int) -> None:
    xml_slides = prs.slides._sldIdLst
    slides = list(xml_slides)
    xml_slides.remove(slides[old_index])
    xml_slides.insert(new_index, slides[old_index])


def build_vad_presentation() -> None:
    charts = generate_vad_only_charts()
    prs = Presentation(str(TEMPLATE_PATH))

    # ------------------------------------------------------------------
    # Slide 1: Cover
    # ------------------------------------------------------------------
    s1 = prs.slides[0]
    for sh in s1.shapes:
        if not sh.has_text_frame:
            continue
        if "[프로젝트 제목]" in sh.text_frame.text:
            tf = sh.text_frame
            tf.clear()
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER
            r = p.add_run()
            r.text = "반도체 BGA 솔더볼 비전 검사 기반\nVAD(시각적 이상 감지) 및 2단계 운영 시스템"
            r.font.name = FONT_NAME
            r.font.size = Pt(26)
            r.font.bold = True
            r.font.color.rgb = NAVY

    # ------------------------------------------------------------------
    # Slide 2: Update TOC V subtitle to VAD focus
    # ------------------------------------------------------------------
    s2 = prs.slides[1]
    for sh in s2.shapes:
        if sh.has_text_frame and "VAD 또는 TAD" in sh.text_frame.text:
            tf = sh.text_frame
            tf.clear()
            p = tf.paragraphs[0]
            r = p.add_run()
            r.text = "VAD(시각적 이상 감지) 모델 후보 도출"
            r.font.name = FONT_NAME
            r.font.size = Pt(12)
            r.font.color.rgb = MUTED

    # ------------------------------------------------------------------
    # Slide 4: I. 기말 프로젝트 개요
    # ------------------------------------------------------------------
    s4 = prs.slides[3]
    clear_body_shapes(s4)
    set_slide_title(s4, "I. 기말 프로젝트 개요")

    add_card(
        s4,
        0.4,
        1.05,
        9.2,
        1.25,
        "프로젝트 최종 목표",
        [
            "• 고해상도 트레이 이미지(10048×4096)에서 개별 BGA 솔더볼(트레이당 24,000개)을 자동 분할하고,",
            "  정상(Good) 볼 이미지로만 학습하는 VAD(Visual Anomaly Detection) 모델과 비용 최적화 2단계 운영 규칙(T1/T2) 기반 비전 검사 시스템 개발",
        ],
        header_color=NAVY,
        bg_color=SOFT_BLUE,
        font_size=11.0,
    )
    add_card(
        s4,
        0.4,
        2.5,
        4.45,
        4.4,
        "프로젝트 배경",
        [
            "• 반도체 패키징 미세화로 트레이 1장당 120개 칩(15×8), 총 24,000개 솔더볼의 고속 전수 비전 검사가 필수적임",
            "• 양산 공정 특성상 정상 볼이 99% 이상이며 불량 유형이 다양(눌림·일그러짐·부풀음·미납/얇음)해 지도학습용 대규모 불량 이미지 확보가 어려움",
            "• 정상 이미지의 시각적 패턴만 학습해 이상 점수와 픽셀 단위 이상 히트맵을 함께 제공하는 VAD 접근이 제조 현장에 가장 적합함",
        ],
        header_color=BLUE,
        bg_color=LIGHT_BG,
        font_size=10.5,
    )
    add_card(
        s4,
        5.15,
        2.5,
        4.45,
        4.4,
        "프로젝트 필요성 (기존 규칙 기반 비전 검사의 한계)",
        [
            "• 육안 검사는 작업자 피로도·주관적 편차·검사 비용 한계가 명확함",
            "• [현장 핵심 발견] 기존 원형도·직경 기반 규칙 검사에서는 납이 없거나 얇은 '미납/납작 불량'이 평면 반사로 오히려 완벽한 원으로 인식되어 정상(Good)으로 오판(FN)됨",
            "• 정상 3D 볼은 하단에 뚜렷한 그림자를 형성하므로, 볼과 하단 그림자 영역을 통째로 학습하는 이미지 기반 VAD와 2단계 재검사 운영 규칙 도입이 필수적임",
        ],
        header_color=RED,
        bg_color=SOFT_RED,
        font_size=10.5,
    )

    # ------------------------------------------------------------------
    # Slide 5: II. 문제·요구사항 정의
    # ------------------------------------------------------------------
    s5 = prs.slides[4]
    clear_body_shapes(s5)
    set_slide_title(s5, "II. 문제·요구사항 정의")

    add_card(
        s5,
        0.4,
        1.05,
        9.2,
        1.85,
        "문제 정의 (Visual Anomaly Detection)",
        [
            "• 입력: 고해상도 트레이 TIFF(10048×4096) → 코너 검출·칩 정합·개별 볼 ROI 이미지 추출",
            "• 핵심 난제: ① 정상 볼 이미지만으로 학습(비지도 VAD) ② 기존 규칙이 놓치는 '하단 그림자 없는 미납/얇은 불량'과 눌림·일그러짐·부풀음 복합 불량 검출",
            "• 출력: 볼 이미지별 Anomaly Score 및 이상 히트맵(XAI) 산출 → 손실 비용(FN=10, FP=3, 재검사=1)을 최소화하는 최적 2단계 임계값(T1, T2) 도출 및 3구간 판정(자동 양품 / 재검사 / 자동 불량)",
        ],
        header_color=NAVY,
        bg_color=LIGHT_BG,
        font_size=10.5,
    )

    add_table(
        s5,
        0.4,
        3.15,
        9.2,
        3.55,
        headers=["구분", "평가 지표", "목표 성능", "설계 근거 (현장 요구사항)"],
        rows=[
            ["시각 이상 감지", "Test AUROC / AUPRC", "AUROC ≥ 0.98", "미학습 트레이 이미지에서도 정상·불량 볼을 명확히 분리"],
            ["불량 검출력", "유효 Recall (검출률)", "Recall ≥ 95%", "고객사 불량 유출(FN) 최소화 — 미납/얇음·부풀음 100% 검출"],
            ["오탐 억제", "Auto-Reject FPR", "FPR ≤ 2.0%", "정상 볼 과검출로 인한 불필요한 양품 폐기(FP) 방지"],
            ["운영 효율 / 임계값", "최적 T1·T2 도출 및 비용", "재검사 ≤ 10%, 비용 40%↓", "Val 기반 비용 최소화 T1/T2 확정·동결 후 미학습 트레이 일반화 검증"],
            ["실시간성 / XAI", "추론 속도 & 이상 위치", "≤ 1.0 ms/ball + 히트맵", "트레이 24,000볼 고속 인라인 검사 및 작업자 육안 설명력 확보"],
        ],
        col_widths=[1.5, 2.0, 1.9, 3.8],
        font_size=10.0,
        highlight_rows={0, 1, 3},
    )

    # ------------------------------------------------------------------
    # Slide 6: III. 데이터 정의
    # ------------------------------------------------------------------
    s6 = prs.slides[5]
    clear_body_shapes(s6)
    set_slide_title(s6, "III. 데이터 정의")

    add_card(
        s6,
        0.4,
        1.0,
        4.35,
        2.75,
        "원본 이미지 & 전용 육안 라벨링 구축",
        [
            "• 원본: BGA 트레이 3장 (TB_000~002.tiff, 각 10048×4096)",
            "• 규모: 트레이당 15×8 칩 × 200볼 = 24,000볼 (총 72,000볼)",
            "• 전용 육안 검수 라벨링 UI(14_) 직접 개발: 원본 줌/더블클릭 + 1px 정원 오버레이 + 하단 그림자 스캔으로 182건 실제 불량 확정",
            "• 불량 유형: 눌림(90), 일그러짐(44), 미납/얇음(22), 부풀음;눌림(9), 눌림;일그러짐(8) 등 10종",
        ],
        header_color=NAVY,
        bg_color=LIGHT_BG,
        font_size=9.5,
    )

    add_table(
        s6,
        4.9,
        1.0,
        4.7,
        2.75,
        headers=["분할", "트레이", "정상(Good)", "불량(Defect)", "용도 (Tray 단위 분리)"],
        rows=[
            ["Train", "TB_002", "3,000 (good)", "0", "깨끗한 정상 볼 이미지만 학습"],
            ["Val", "TB_001", "500 (전체비확정)", "50", "경계 정상 포함·T1/T2 동결"],
            ["Test", "TB_000", "500 (전체비확정)", "94", "실제 현장 분포 최종 평가"],
        ],
        col_widths=[0.7, 0.8, 0.85, 0.9, 1.45],
        font_size=9.2,
        highlight_rows={0, 2},
    )

    add_picture_fit(s6, IMG_DATASET_SAMPLES, 0.4, 3.9, 9.2, 3.1)

    # ------------------------------------------------------------------
    # Slide 7: IV. 입력 설계 (VAD 전용: ROI 배율 + 영상 전처리)
    # ------------------------------------------------------------------
    s7 = prs.slides[6]
    clear_body_shapes(s7)
    set_slide_title(s7, "IV. 입력 설계 (VAD용 ROI 배율 및 영상 전처리 최적화)")

    add_card(
        s7,
        0.4,
        0.98,
        9.2,
        1.5,
        "VAD 성능 극대화를 위한 2가지 영상 입력 설계 실험",
        [
            "• [ROI 배율 설계] scale 1.3(19×19) vs 1.5(21×21) vs 1.8(27×27) 비교 → 정상 3D 볼 하단 그림자를 온전히 포함하되 인접 볼 간섭이 없는 scale 1.5 최적 도출",
            "• [영상 전처리 설계] Raw Grayscale(24×24 정규화) vs CLAHE vs Gaussian Blur 비교 → CLAHE는 국소 대비 평탄화로 하단 그림자 단서를 왜곡해 성능 급락(F1 0.8492→0.7329)",
            "• [최종 입력 채택] scale=1.5 (21×21 → 24×24 리사이즈) + Raw Grayscale [0, 1] 정규화 → 광학 그림자 대비를 손실 없이 VAD 모델에 전달",
        ],
        header_color=BLUE,
        bg_color=SOFT_BLUE,
        font_size=9.5,
    )

    add_picture_fit(s7, IMG_ROI_VISUAL, 0.35, 2.6, 3.7, 4.3)
    add_picture_fit(s7, charts["input_design"], 4.15, 2.6, 5.5, 4.3)

    # ------------------------------------------------------------------
    # Slide 8: V. 방법 설계 (VAD 모델 후보 3종)
    # ------------------------------------------------------------------
    s8 = prs.slides[7]
    clear_body_shapes(s8)
    set_slide_title(s8, "V. 방법 설계 (VAD 시각적 이상 감지 모델 후보 3종)")

    add_card(
        s8,
        0.4,
        1.0,
        3.0,
        2.45,
        "후보 1: VAD_ConvAE (채택)",
        [
            "• Convolutional Autoencoder (Encoder 1→16→32→64, Latent 24D, Decoder 대칭)",
            "• Loss: 0.5·MSE + 0.5·L1 (정상 3,000장 학습)",
            "• Score: 평균 MSE + 픽셀 오차 상위 10% 결합 → 국소 변형 및 하단 그림자 소실 민감 검출 + 이상 히트맵 제공",
        ],
        header_color=BLUE,
        bg_color=SOFT_BLUE,
        font_size=9.0,
    )
    add_card(
        s8,
        3.5,
        1.0,
        3.0,
        2.45,
        "후보 2: VAD_ImagePCA",
        [
            "• 24×24(576차원) 정상 이미지에 PCA(32주성분) 적합",
            "• Score: PCA 복원 오차 + 잠재공간 Mahalanobis 거리 결합",
            "• 장점: 초고속 추론(0.006 ms/ball) 및 결정론적 학습",
            "• 한계: 선형 투영 기반으로 미세 비선형 눌림·일그러짐 표현력 제한",
        ],
        header_color=TEAL,
        bg_color=SOFT_GREEN,
        font_size=9.0,
    )
    add_card(
        s8,
        6.6,
        1.0,
        3.0,
        2.45,
        "후보 3: VAD_PatchKNN",
        [
            "• PatchCore 원리를 경량화한 위치 기반 패치 메모리 뱅크 kNN",
            "• 6×6 패치(stride=3)별 정상 코어셋(600장) 구축 후 k=5 최근접 거리 산출",
            "• Score: 상위 5개 이상 패치 거리 + 평균 거리 결합",
            "• 한계: 위치 민감도 및 추론 시간(1.067 ms/ball) 상대적 열세",
        ],
        header_color=NAVY,
        bg_color=LIGHT_BG,
        font_size=9.0,
    )

    add_picture_fit(s8, IMG_HEATMAPS, 0.35, 3.6, 9.3, 3.45)

    # ------------------------------------------------------------------
    # Slide 9: VI. 운영 규칙 설계 (VAD_ConvAE 기반 T1/T2)
    # ------------------------------------------------------------------
    s9 = prs.slides[8]
    clear_body_shapes(s9)
    set_slide_title(s9, "VI. 운영 규칙 설계 (VAD 이상 점수 기반 2단계 임계값 T1 / T2)")

    add_card(
        s9,
        0.4,
        1.0,
        4.4,
        2.35,
        "비교 운영 규칙 대안 (Val 최적화 → Test 적용)",
        [
            "• 규칙 1 (Single_P99): 정상 점수 99% 분위수 고정 단일 임계값",
            "• 규칙 2 (Single_F1Max): Val F1 최대화 단일 임계값",
            "• 규칙 3 (Single_HighRecall): Recall ≥ 96% 목표 고민감도 단일 임계값",
            "• 규칙 4 (TwoStage_CostOpt, 제안): T1/T2 2단계 재검사 비용 최적화",
        ],
        header_color=NAVY,
        bg_color=LIGHT_BG,
        font_size=9.5,
    )
    add_card(
        s9,
        5.0,
        1.0,
        4.6,
        2.35,
        "제안 2단계 규칙 및 설계 동결 (Val 최적화 → Test 고정)",
        [
            "• Score < T1 (0.0204) : 자동 양품 (Auto-Pass)",
            "• T1 ≤ Score < T2 (0.0351) : 주의 / 재검사 (전체의 8.75%, 52개)",
            "• Score ≥ T2 (0.0351) : 자동 불량 (Auto-Reject)",
            "• [설계 동결] Val(TB_001)에서 T1/T2 확정·동결 후 미학습 Test(TB_000)에 수정 없이 그대로 적용 (비용 = 10·FN + 3·FP + 1·재검사)",
        ],
        header_color=AMBER,
        bg_color=SOFT_AMBER,
        font_size=9.2,
    )

    add_picture_fit(s9, charts["score_dist"], 0.35, 3.5, 9.3, 3.55)

    # ------------------------------------------------------------------
    # Slide 10: VII. 최종 시스템 설계 (VAD 전용 파이프라인)
    # ------------------------------------------------------------------
    s10 = prs.slides[9]
    clear_body_shapes(s10)
    set_slide_title(s10, "VII. 최종 시스템 설계 (VAD End-to-End 비전 검사 구성도)")

    steps = [
        ("1. 트레이 입력\n& 코너 검출", "10048×4096 TIFF\n밝기비율·4코너\n(01_~02_)", NAVY),
        ("2. 칩 분할\n& 원근 정합", "15×8 칩 크롭\n개별 칩 정합\n(03_)", BLUE),
        ("3. 볼 ROI 추출\n& 영상 전처리", "scale=1.5 (21×21)\n24×24 Raw 정규화\n(12_, 18_)", BLUE),
        ("4. VAD_ConvAE\n추론 & 히트맵", "정상 복원 오차\n이상점수+히트맵\n(16_)", TEAL),
        ("5. 2단계 운영\n& 재검사 판정", "T1/T2 비용최적화\nPass/재검사/Reject\n(06_, 17_)", AMBER),
        ("6. 육안 검수\n& 재학습 루프", "3단 검수 라벨링\n정상·불량 DB 축적\n(09_, 14_)", RED),
    ]

    box_w = 1.42
    gap = 0.14
    start_x = 0.38
    y_top = 1.55
    box_h = 2.05

    for idx, (st_title, st_desc, st_color) in enumerate(steps):
        x = start_x + idx * (box_w + gap)
        box = s10.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y_top), Inches(box_w), Inches(box_h))
        box.fill.solid()
        box.fill.fore_color.rgb = LIGHT_BG
        box.line.color.rgb = st_color
        box.line.width = Pt(1.8)
        box.adjustments[0] = 0.08

        hdr = s10.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y_top), Inches(box_w), Inches(0.62))
        hdr.fill.solid()
        hdr.fill.fore_color.rgb = st_color
        hdr.line.fill.background()
        tf_h = hdr.text_frame
        tf_h.word_wrap = True
        tf_h.vertical_anchor = MSO_ANCHOR.MIDDLE
        p_h = tf_h.paragraphs[0]
        p_h.alignment = PP_ALIGN.CENTER
        r_h = p_h.add_run()
        r_h.text = st_title
        r_h.font.name = FONT_NAME
        r_h.font.size = Pt(9.5)
        r_h.font.bold = True
        r_h.font.color.rgb = WHITE

        tb = s10.shapes.add_textbox(Inches(x + 0.06), Inches(y_top + 0.72), Inches(box_w - 0.12), Inches(1.25))
        tf = tb.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        p.line_spacing = 1.25
        r = p.add_run()
        r.text = st_desc
        r.font.name = FONT_NAME
        r.font.size = Pt(9.0)
        r.font.color.rgb = DARK

        if idx < len(steps) - 1:
            arr = s10.shapes.add_shape(
                MSO_SHAPE.RIGHT_ARROW,
                Inches(x + box_w + 0.01),
                Inches(y_top + 0.9),
                Inches(gap - 0.02),
                Inches(0.24),
            )
            arr.fill.solid()
            arr.fill.fore_color.rgb = MUTED
            arr.line.fill.background()

    add_card(
        s10,
        0.4,
        3.95,
        9.2,
        2.95,
        "최종 VAD 비전 검사 시스템 설계 핵심 강점",
        [
            "• [입력 모듈] 별도 수작업 특징 추출 없이 scale=1.5 (21×21 → 24×24) Raw Grayscale 영상만으로 볼 형상과 하단 3D 그림자 정보를 동시 학습",
            "• [추론 모듈] 경량 PyTorch ConvAutoencoder(Latent 24D) 적용 → CPU 기준 0.049 ms/ball (트레이 1장 24,000볼 약 1.18초 고속 처리)",
            "• [설명 가능성(XAI)] 불량·재검사 대상 볼에 대해 픽셀 단위 복원 오차 히트맵을 즉시 제공해 작업자가 미납·일그러짐·눌림 부위를 직관적으로 판독",
            "• [운영·지속 개선] 2단계 임계값(T1/T2)으로 8.75% 경계 볼만 3단 검수 UI(14_)로 전달하고, 확정된 정상·불량 데이터로 주기적 모델 업데이트 수행",
        ],
        header_color=NAVY,
        bg_color=SOFT_BLUE,
        font_size=10.2,
    )

    # ------------------------------------------------------------------
    # Slide 11: VIII. 실험 분석 및 결과 (1) — VAD 모델 성능 비교
    # ------------------------------------------------------------------
    s11 = prs.slides[10]
    clear_body_shapes(s11)
    set_slide_title(s11, "VIII. 실험 분석 및 결과 (1) — VAD 모델 후보 성능 비교")

    add_table(
        s11,
        0.35,
        1.0,
        9.3,
        1.95,
        headers=["VAD 모델", "Val AUROC", "Test AUROC", "Test AUPRC", "Test F1", "Recall", "FPR", "미납/부풀음 검출", "ms/ball"],
        rows=[
            ["VAD_ConvAE (최종 채택)", "0.9736", "0.9823", "0.9364", "0.8511", "0.8511", "0.028", "100% / 100%", "0.049"],
            ["VAD_ImagePCA", "0.9530", "0.9522", "0.7804", "0.6951", "0.6064", "0.026", "100% / 80%", "0.005"],
            ["VAD_PatchKNN", "0.9232", "0.9423", "0.8058", "0.7108", "0.6277", "0.026", "100% / 70%", "1.016"],
        ],
        col_widths=[1.8, 0.85, 0.9, 0.9, 0.78, 0.78, 0.65, 1.34, 1.3],
        font_size=8.8,
        highlight_rows={0},
    )

    add_picture_fit(s11, charts["roc_pr"], 0.35, 3.05, 9.3, 3.95)

    # ------------------------------------------------------------------
    # Slide 12 (New): VIII. 실험 분석 및 결과 (2) — 최적 임계값(T1, T2) 선정 원리
    # ------------------------------------------------------------------
    s12_opt = duplicate_slide(prs, 10)
    move_slide(prs, len(prs.slides) - 1, 11)
    clear_body_shapes(s12_opt)
    set_slide_title(s12_opt, "VIII. 실험 분석 및 결과 (2) — 최적 임계값(T1, T2) 선정 원리")

    add_card(
        s12_opt,
        0.35,
        1.0,
        4.35,
        2.6,
        "1단계: 검증 데이터(Val) 기반 탐색 원칙",
        [
            "• 임의(경험) 설정이 아닌 데이터 기반 정량 최적화로 T1·T2 산출",
            "• 시험 데이터(Test: TB_000)는 완전 차단(Data Leakage 방지)",
            "• 오직 검증 데이터 Val(TB_001) 550개(정상 500 + 불량 50)의 VAD_ConvAE 이상 점수 분포에서만 탐색 후 동결(Freeze)",
        ],
        header_color=NAVY,
        bg_color=SOFT_BLUE,
        font_size=9.5,
    )

    add_card(
        s12_opt,
        0.35,
        3.75,
        4.35,
        3.2,
        "2단계: 비용 목적 함수 및 격자 탐색(Grid Search)",
        [
            "• 목적 함수 (최소화): Total Cost = 10·FN + 3·FP + 1·N_재검사",
            "• 제약 조건: T1 ≤ T2  및  재검사 비율 ≤ 20% (작업 부하 제한)",
            "• 탐색 방식: Val 점수 상위 50%~99.5% 65단계 격자 탐색(2,145쌍)",
            "• 최종 도출: 최소 비용 최적점 T1 = 0.0204, T2 = 0.0351 확정",
            "  → Score < 0.0204: 자동 양품 / 0.0204~0.0351: 재검사 / ≥ 0.0351: 자동 불량",
        ],
        header_color=AMBER,
        bg_color=SOFT_AMBER,
        font_size=9.2,
    )

    add_picture_fit(s12_opt, charts["t1_t2_grid"], 4.82, 1.0, 4.85, 5.95)

    # ------------------------------------------------------------------
    # Slide 13 (New): VIII. 실험 분석 및 결과 (3) — 운영 규칙 비용 분석
    # ------------------------------------------------------------------
    s12 = duplicate_slide(prs, 10)
    move_slide(prs, len(prs.slides) - 1, 12)
    clear_body_shapes(s12)
    set_slide_title(s12, "VIII. 실험 분석 및 결과 (3) — VAD 운영 규칙 비용 분석")

    add_picture_fit(s12, IMG_COST_COMP, 0.35, 0.95, 9.3, 3.05)

    add_table(
        s12,
        0.35,
        4.08,
        9.3,
        1.75,
        headers=["VAD_ConvAE 운영 규칙", "불량 유출(FN)", "양품 오폐기(FP)", "재검사 수(비율)", "유효 검출률", "총 운영 비용", "F1Max 대비 절감"],
        rows=[
            ["Single_P99 (정상 99% 분위수)", "20건", "9건", "0개 (0.0%)", "78.7%", "227.0", "-24.7%"],
            ["Single_F1Max (Val F1 최대, 기준)", "14건", "14건", "0개 (0.0%)", "85.1%", "182.0", "기준 (0%)"],
            ["Single_HighRecall (Recall ≥ 96%)", "2건", "121건", "0개 (0.0%)", "97.9%", "383.0", "-110.4%"],
            ["TwoStage_CostOpt (2단계 T1/T2, 제안)", "4건", "4건", "52개 (8.75%)", "95.7%", "104.0", "+42.9% 절감"],
        ],
        col_widths=[2.45, 1.05, 1.15, 1.35, 1.0, 1.05, 1.25],
        font_size=8.8,
        highlight_rows={3},
    )

    add_card(
        s12,
        0.35,
        5.92,
        9.3,
        1.12,
        "비용 분석 핵심 해석 (FN=10, FP=3, 재검사=1 기준)",
        [
            "• 단일 임계값 한계: 불량 유출을 줄이려 임계값을 낮추면(Single_HighRecall) 양품 오폐기(FP)가 121건으로 폭증해 총 비용이 383.0(2.1배)으로 악화됨",
            "• 2단계 T1/T2 효과: 경계 구간 8.75%(52개)만 선별 재검사해 불량 유출 14→4건, 오폐기 14→4건, 유효 검출률 95.7% 달성 및 총 비용 42.9% 절감",
        ],
        header_color=AMBER,
        bg_color=SOFT_AMBER,
        font_size=9.0,
    )

    # ------------------------------------------------------------------
    # Slide 14 (New): VIII. 최종 결론 (요구사항 달성 현황 및 종합 요약)
    # ------------------------------------------------------------------
    s13_conc = duplicate_slide(prs, 10)
    move_slide(prs, len(prs.slides) - 1, 13)
    clear_body_shapes(s13_conc)
    set_slide_title(s13_conc, "VIII. 최종 결론 (요구사항 달성 현황 및 종합 요약)")

    add_table(
        s13_conc,
        0.4,
        1.05,
        9.2,
        2.55,
        headers=["요구사항 항목", "목표 성능 (II장)", "최종 달성 결과 (VAD_ConvAE + T1/T2)", "달성 여부"],
        rows=[
            ["시각 이상 감지 구분력", "Test AUROC ≥ 0.98", "Test AUROC = 0.9823 (AUPRC 0.9364)", "달성 ✓"],
            ["불량 검출력 (Recall)", "유효 Recall ≥ 95%", "유효 Recall = 95.7% (미납·부풀음 100%)", "달성 ✓"],
            ["오탐 억제 (Auto-FPR)", "FPR ≤ 2.0%", "Auto-FPR = 0.8% (FP 4건 / 500건)", "달성 ✓"],
            ["운영 효율 / 임계값", "최적 T1·T2 도출, 비용 40%↓", "T1=0.0204, T2=0.0351 확정 (재검사 8.75%, 비용 42.9%↓)", "달성 ✓"],
            ["실시간성 및 설명력(XAI)", "≤ 1.0 ms/ball + 히트맵", "0.049 ms/ball (트레이당 1.18초) + 오차 히트맵", "달성 ✓"],
        ],
        col_widths=[2.0, 2.0, 4.1, 1.1],
        font_size=9.5,
        highlight_rows={0, 1, 3},
    )

    add_card(
        s13_conc,
        0.4,
        3.85,
        2.95,
        3.05,
        "1. 입력 설계 결론",
        [
            "• scale=1.5 (21×21 → 24×24) 채택: 정상 3D 볼 하단 그림자를 온전히 포함하고 인접 볼 간섭 차단",
            "• Raw Grayscale 채택: CLAHE는 배경 노이즈 증폭 및 그림자 왜곡으로 성능 저하 확인",
        ],
        header_color=BLUE,
        bg_color=SOFT_BLUE,
        font_size=9.5,
    )
    add_card(
        s13_conc,
        3.52,
        3.85,
        2.95,
        3.05,
        "2. 방법 설계 결론",
        [
            "• 정상 볼 이미지만 학습하는 VAD_ConvAE가 PCA·PatchKNN 대비 전 지표 최우수",
            "• 기존 규칙이 놓친 미납/얇음 불량 100% 검출 + 픽셀 단위 히트맵(XAI) 제공",
        ],
        header_color=TEAL,
        bg_color=SOFT_GREEN,
        font_size=9.5,
    )
    add_card(
        s13_conc,
        6.65,
        3.85,
        2.95,
        3.05,
        "3. 운영 규칙 (T1/T2) 결론",
        [
            "• Val(TB_001) 비용 최적화로 최적 T1=0.0204, T2=0.0351 도출·동결 (사후 최적 대비 비용차 7.0)",
            "• 경계 정상 포함 실제 분포에서 8.75% 재검사로 총 비용 182.0 → 104.0 (42.9% 절감) 입증",
        ],
        header_color=NAVY,
        bg_color=LIGHT_BG,
        font_size=9.5,
    )

    # ------------------------------------------------------------------
    # Slide 15 (New): VIII. 사후 오류 진단(동결 vs 사후) & 한계점·개선 방향
    # ------------------------------------------------------------------
    s13_diag = duplicate_slide(prs, 10)
    move_slide(prs, len(prs.slides) - 1, 14)
    clear_body_shapes(s13_diag)
    set_slide_title(s13_diag, "VIII. 사후 오류 진단 (설계 동결 검증) 및 한계점·개선 방향")

    add_table(
        s13_diag,
        0.35,
        1.0,
        5.25,
        1.45,
        headers=["구분 (VAD_ConvAE)", "T1", "T2", "FN", "FP", "재검사", "총비용"],
        rows=[
            ["동결 설정 (Val 확정)", "0.0204", "0.0351", "4", "4", "52 (8.75%)", "104.0"],
            ["사후 최적 (Test Oracle)", "0.0208", "0.0284", "4", "8", "33 (5.56%)", "97.0"],
        ],
        col_widths=[1.75, 0.62, 0.62, 0.42, 0.42, 0.84, 0.58],
        font_size=8.3,
        highlight_rows={0},
    )

    add_picture_fit(s13_diag, charts["posthoc_diag"], 0.35, 2.55, 5.25, 4.4)

    add_card(
        s13_diag,
        5.75,
        1.0,
        3.9,
        2.75,
        "사후 진단: 모델 구분력 vs 임계값 문제",
        [
            "• [임계값 일반화 입증] Val 동결 T1(0.0204)과 Test 사후 최적 T1(0.0208)이 거의 일치(FN 4건 동일), 총 비용 차이도 104.0 vs 97.0으로 안정적",
            "• [FN 4건 원인] 4건 모두 '눌림(단독)'(sh=+27~41) → 임계값 문제가 아닌 24×24 저해상도 복원 모델의 미세 눌림 표현력 한계",
            "• [FP 4건 발견] 경계 정상 포함 환경에서도 Auto-FPR 0.8%(4/500) 유지, 일부 FP는 하단 그림자가 약한 경계 의심 볼로 확인됨",
        ],
        header_color=TEAL,
        bg_color=SOFT_GREEN,
        font_size=9.0,
    )

    add_card(
        s13_diag,
        5.75,
        3.9,
        3.9,
        3.05,
        "한계점 및 향후 개선 방향",
        [
            "• [데이터 규모] 3개 트레이·182건 수동 라벨 기반 검증 → 다양한 조명·설비 조건의 독립 트레이 추가 확보 필요",
            "• [미세 눌림 보완] 24×24 입력을 48×48로 상향하고 SSIM·구조적 손실 또는 멀티스케일 패치 VAD 결합 검토",
            "• [현장 온라인 보정] 신규 트레이 진입 시 초기 정상 볼 일부로 T1/T2를 자동 보정(Calibration)해 조명 드리프트 대응",
        ],
        header_color=RED,
        bg_color=SOFT_RED,
        font_size=9.0,
    )

    # ------------------------------------------------------------------
    # Slide 16 (Original Slide 12): 참고 문헌 (VAD 중심)
    # ------------------------------------------------------------------
    s13 = prs.slides[15]
    clear_body_shapes(s13)
    set_slide_title(s13, "참고 문헌")

    add_card(
        s13,
        0.4,
        1.1,
        9.2,
        5.6,
        "References (Visual Anomaly Detection)",
        [
            '[1] 이상정, 서성발, 배유석, "이상 감지 모델 기반 PCB 제조 공정 중 비전검사 방법," 전기학회논문지, 제73권 제11호, 2024.',
            '[2] K. Roth, L. Pemula, J. Zepeda, B. Schölkopf, T. Brox, and P. Gehler, "Towards Total Recall in Industrial Anomaly Detection (PatchCore)," Proc. IEEE/CVF CVPR, pp. 14318–14328, 2022.',
            '[3] P. Bergmann, M. Fauser, D. Sattlegger, and C. Steger, "MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection," Proc. IEEE/CVF CVPR, pp. 9592–9600, 2019.',
            '[4] P. Bergmann, S. Löwe, M. Fauser, D. Sattlegger, and C. Steger, "Improving Unsupervised Defect Segmentation by Applying Structural Similarity to Autoencoders," Proc. VISIGRAPP (VISAPP), 2019.',
            '[5] T. Defard, A. Setkov, A. Loesch, and R. Audigier, "PaDiM: A Patch Distribution Modeling Framework for Anomaly Detection and Localization," Proc. ICPR Workshops, pp. 475–489, 2021.',
        ],
        header_color=NAVY,
        bg_color=LIGHT_BG,
        font_size=10.5,
    )

    prs.save(str(OUTPUT_PATH))
    print(f"[DONE] VAD-only PPTX created: {OUTPUT_PATH} (Total slides: {len(prs.slides)})")


if __name__ == "__main__":
    build_vad_presentation()
