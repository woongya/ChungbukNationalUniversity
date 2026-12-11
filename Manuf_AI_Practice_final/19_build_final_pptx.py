from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent
TEMPLATE_PATH = ROOT / "제조AI실제_기말프로젝트양식.pptx"
OUTPUT_PATH = ROOT / "제조AI실제_기말프로젝트_최종발표.pptx"

IMG_DATASET_SAMPLES = ROOT / "outputs/datasets/scale_1.5/dataset_samples_grid.png"
IMG_ROI_VISUAL = ROOT / "outputs/experiments/18_input_design/roi_scale_visual_comparison.png"
IMG_INPUT_SUMMARY = ROOT / "outputs/experiments/18_input_design/input_design_summary_chart.png"
IMG_HEATMAPS = ROOT / "outputs/experiments/scale_1.5/16_benchmark/vad_convae_heatmaps.png"
IMG_ROC = ROOT / "outputs/experiments/scale_1.5/16_benchmark/roc_curves.png"
IMG_SCORE_DIST = ROOT / "outputs/experiments/scale_1.5/17_operation_rules/score_distribution_t1_t2.png"
IMG_COST_COMP = ROOT / "outputs/experiments/scale_1.5/17_operation_rules/cost_comparison_chart.png"
IMG_T1_T2_GRID = ROOT / "outputs/experiments/20_vad_only_assets/vad_t1_t2_grid_heatmap.png"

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


def clear_body_shapes(slide) -> None:
    """Keep the slide title (top < 0.9 in) and remove template guide/placeholder boxes."""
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
    import cv2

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
    blank_layout = source.slide_layout
    new_slide = prs.slides.add_slide(blank_layout)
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


def build_presentation() -> None:
    prs = Presentation(str(TEMPLATE_PATH))

    # ------------------------------------------------------------------
    # Slide 1: Cover
    # ------------------------------------------------------------------
    s1 = prs.slides[0]
    for sh in s1.shapes:
        if not sh.has_text_frame:
            continue
        txt = sh.text_frame.text.strip()
        if "[프로젝트 제목]" in txt:
            tf = sh.text_frame
            tf.clear()
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER
            r = p.add_run()
            r.text = "반도체 BGA 솔더볼 비전 검사 기반\nVAD · 정형 특징 이상 감지 및 2단계 운영 시스템"
            r.font.name = FONT_NAME
            r.font.size = Pt(26)
            r.font.bold = True
            r.font.color.rgb = NAVY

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
            "  정상(Good) 데이터만으로 학습하는 VAD(이미지) · Feature-AD(정형 특징) 이상 감지 모델과 비용 최적화 2단계 운영 규칙(T1/T2)을 결합한 자동 불량 검출 시스템 개발",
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
            "• 반도체 패키징 미세화로 트레이 1장당 120개 칩(15×8), 총 24,000개 솔더볼의 고속·전수 비전 검사가 필수적임",
            "• 실제 양산 환경은 정상 볼이 99% 이상이고 불량 유형이 다양(눌림·일그러짐·부풀음·미납/얇음)하여 지도학습용 대규모 불량 라벨 확보가 어려움",
            "• 정상 데이터만으로 정상 분포를 학습해 미지의 불량까지 검출하는 비지도 이상 감지(VAD · Feature-AD) 접근이 산업적으로 매우 적합함",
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
        "프로젝트 필요성 (기존 검사의 한계 극복)",
        [
            "• 육안 검사는 작업자 피로도·주관적 편차·검사 비용 문제가 큼",
            "• [핵심 발견] 기존 단순 원형도·직경 규칙 기반 검사에서는 납이 없거나 얇은 '미납/납작 불량'이 평면 반사로 오히려 완벽한 원으로 인식되어 정상(Good)으로 오판(FN)되는 치명적 한계 존재",
            "• 정상 3D 볼의 '하단 그림자' 광학 단서 + AI 이상 감지 + 비용 기반 2단계 재검사 규칙을 통합해 불량 유출과 오폐기 비용을 동시에 절감할 필요성 대두",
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
        "문제 정의 (Problem Definition)",
        [
            "• 입력: 고해상도 트레이 TIFF 이미지(10048×4096) → 코너 검출·칩 정합·볼 ROI 추출을 거쳐 개별 볼 이미지 및 형상/그림자 특징 획득",
            "• 핵심 난제: ① 극심한 클래스 불균형(정상 중심 학습 필수) ② 복합 불량(부풀음+눌림 등) 및 기존 규칙이 놓치는 '그림자 없는 미납/얇은 불량' 검출",
            "• 출력: 볼별 Anomaly Score 산출 → 현장 손실 비용(FN=10, FP=3, 재검사=1)을 최소화하는 최적 2단계 임계값(T1, T2) 도출 및 3구간 판정(자동 양품 / 재검사 / 자동 불량)",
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
            ["이상 감지 성능", "Test AUROC / AUPRC", "AUROC ≥ 0.98", "새로운 트레이(미학습)에서도 정상·불량 분포 명확히 분리"],
            ["불량 검출력", "Test Recall (검출률)", "Recall ≥ 95%", "고객사 불량 유출(FN) 최소화 — 미납/얇음 포함 전 유형 검출"],
            ["오탐 억제", "Auto-Reject FPR", "FPR ≤ 2.0%", "정상 볼 과검출로 인한 불필요한 양품 폐기(FP) 방지"],
            ["운영 효율 / 임계값", "최적 T1·T2 도출 및 비용", "재검사 ≤ 10%, 비용 40%↓", "Val 기반 비용 최소화 T1/T2 확정·동결 후 미학습 트레이 일반화 검증"],
            ["실시간성", "추론 속도 (CPU 기준)", "≤ 1.0 ms / ball", "트레이당 24,000개 볼의 고속 인라인 전수 검사 대응"],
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
        "원본 데이터 & 수동 라벨링 구축",
        [
            "• 원본: BGA 트레이 3장 (TB_000~002.tiff, 각 10048×4096)",
            "• 규모: 트레이당 15×8 칩 × 200볼 = 24,000볼 (총 72,000볼)",
            "• 전용 육안 검수 라벨링 도구(14_) 직접 개발: 원본 줌/더블클릭 + 1px 정원 오버레이 + 하단 그림자 스캔으로 182건 실제 불량 확정",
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
        headers=["분할", "트레이", "정상(Good)", "불량(Defect)", "용도"],
        rows=[
            ["Train", "TB_002", "3,000 (good)", "0", "깨끗한 정상 패턴만 학습"],
            ["Val", "TB_001", "500 (전체비확정)", "50", "경계 정상 포함·T1/T2 동결"],
            ["Test", "TB_000", "500 (전체비확정)", "94", "실제 현장 분포 최종 평가"],
        ],
        col_widths=[0.75, 0.85, 0.9, 0.95, 1.25],
        font_size=9.2,
        highlight_rows={0, 2},
    )

    add_picture_fit(s6, IMG_DATASET_SAMPLES, 0.4, 3.9, 9.2, 3.1)

    # ------------------------------------------------------------------
    # Slide 7: IV. 입력 설계
    # ------------------------------------------------------------------
    s7 = prs.slides[6]
    clear_body_shapes(s7)
    set_slide_title(s7, "IV. 입력 설계 (ROI 배율 · 영상 전처리 · 특징 공학)")

    add_card(
        s7,
        0.4,
        0.98,
        9.2,
        1.5,
        "3가지 입력 설계 대안 및 도메인 기반 특징 공학",
        [
            "• [ROI 배율] scale 1.3(19×19) vs 1.5(21×21) vs 1.8(27×27) 비교 → 정상 볼 하단 3D 그림자를 온전히 담되 인접 볼 간섭이 없는 scale 1.5 도출",
            "• [영상 전처리] Raw Grayscale(정규화) vs CLAHE vs Gaussian Blur 비교 → 하단 그림자 절대 밝기 대비를 보존하는 Raw Grayscale 채택",
            "• [정형 특징 공학] 기존 형상·밝기 9특징에 '하단 그림자 3특징(shadow_contrast, lower_p15, bg_intensity)' 추가 → 정상(+40~60) vs 미납(-14~0) 명확 분리",
        ],
        header_color=BLUE,
        bg_color=SOFT_BLUE,
        font_size=9.5,
    )

    add_picture_fit(s7, IMG_ROI_VISUAL, 0.35, 2.6, 3.7, 4.3)
    add_picture_fit(s7, IMG_INPUT_SUMMARY, 4.15, 2.6, 5.5, 4.3)

    # ------------------------------------------------------------------
    # Slide 8: V. 방법 설계
    # ------------------------------------------------------------------
    s8 = prs.slides[7]
    clear_body_shapes(s8)
    set_slide_title(s8, "V. 방법 설계 (VAD · Feature-AD · Hybrid 이상 감지 모델 후보)")

    add_card(
        s8,
        0.4,
        1.0,
        3.0,
        2.45,
        "VAD (이미지 기반 3종)",
        [
            "• VAD_ConvAE: 24×24 정상 볼 복원 학습 → MSE+Top10% 오차 & 이상 히트맵 제공",
            "• VAD_PatchKNN: 위치별 6×6 패치 메모리 뱅크 kNN (경량 PatchCore 원리)",
            "• VAD_ImagePCA: 이미지 PCA 복원 오차 + 잠재공간 Mahalanobis 거리",
        ],
        header_color=BLUE,
        bg_color=SOFT_BLUE,
        font_size=9.2,
    )
    add_card(
        s8,
        3.5,
        1.0,
        3.0,
        2.45,
        "Feature-AD (정형 특징 기반 4종·5구성)",
        [
            "• Isolation Forest (기존 9특징 / +그림자 12특징 2구성)",
            "• One-Class SVM (RBF, 12특징)",
            "• LOF (Local Outlier Factor, 12특징)",
            "• Mahalanobis (LedoitWolf 공분산, 초고속 0.001ms/ball)",
        ],
        header_color=TEAL,
        bg_color=SOFT_GREEN,
        font_size=9.2,
    )
    add_card(
        s8,
        6.6,
        1.0,
        3.0,
        2.45,
        "Hybrid (Score-level Late Fusion)",
        [
            "• 대상: Val 1위 VAD(ConvAE) + Feature-AD(Maha12)",
            "• 스케일 보정: Train 정상 분포(μ, σ) 기준 각 모델 Z-score 표준화 (누수 방지)",
            "• 결합식: S_Hybrid = 0.5·Z_VAD + 0.5·Z_FeatAD",
            "• 효과: 픽셀 히트맵 + 정밀 수치 상호 보완",
        ],
        header_color=NAVY,
        bg_color=LIGHT_BG,
        font_size=8.8,
    )

    add_picture_fit(s8, IMG_HEATMAPS, 0.35, 3.6, 9.3, 3.45)

    # ------------------------------------------------------------------
    # Slide 9: VI. 운영 규칙 설계
    # ------------------------------------------------------------------
    s9 = prs.slides[8]
    clear_body_shapes(s9)
    set_slide_title(s9, "VI. 운영 규칙 설계 (비용 최적화 2단계 임계값 T1 / T2)")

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
        "제안 2단계 판정 규칙 및 비용 함수",
        [
            "• Score < T1 : 자동 양품 (Auto-Pass)",
            "• T1 ≤ Score < T2 : 주의 / 재검사 (Re-inspection, 2차 정밀 검수)",
            "• Score ≥ T2 : 자동 불량 (Auto-Reject)",
            "• 총 운영 비용 = 10 × FN(불량유출) + 3 × FP(오폐기) + 1 × N_재검사",
        ],
        header_color=AMBER,
        bg_color=SOFT_AMBER,
        font_size=9.5,
    )

    add_picture_fit(s9, IMG_SCORE_DIST, 0.35, 3.5, 9.3, 3.55)

    # ------------------------------------------------------------------
    # Slide 10: VII. 최종 시스템 설계
    # ------------------------------------------------------------------
    s10 = prs.slides[9]
    clear_body_shapes(s10)
    set_slide_title(s10, "VII. 최종 시스템 설계 (End-to-End 파이프라인 구성도)")

    steps = [
        ("1. 트레이 입력\n& 코너 검출", "10048×4096 TIFF\n밝기비율·4코너\n(01_~02_)", NAVY),
        ("2. 칩 분할\n& 원근 정합", "15×8 칩 크롭\n개별 칩 정합\n(03_)", BLUE),
        ("3. 볼 추출\n& 특징 공학", "scale=1.5 (21×21)\n형상9 + 그림자3\n(04_, 12_)", BLUE),
        ("4. VAD/Feature-AD\n이상 점수 산출", "LOF/OCSVM(12)\n+ VAD_ConvAE\n(16_)", TEAL),
        ("5. 2단계 운영\n& 재검사 최적화", "T1/T2 비용최적화\nPass/재검사/Reject\n(06_, 17_)", AMBER),
        ("6. 육안 검수\n& 재학습 루프", "3단 라벨링 UI\n복합유형 라벨 축적\n(09_, 14_)", RED),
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
        "최종 채택 시스템 아키텍처 및 현장 운용 전략",
        [
            "• [입력 모듈] scale=1.5 (21×21) Raw Grayscale ROI + 하단 3D 그림자 특징(shadow_contrast, lower_p15, bg_intensity) 실시간 추출",
            "• [추론 모듈] 고속 전수 검사: Feature-AD (LOF / OC-SVM / Mahalanobis 12특징, 0.001~0.067 ms/ball → 트레이 1장 24,000볼 약 1.6초 이내)",
            "• [설명 가능성(XAI)] 불량·재검사 대상 볼에 대해 VAD_ConvAE 복원 오차 히트맵을 함께 제공해 작업자가 미납·일그러짐 부위를 즉시 육안 확인",
            "• [운영·피드백] 2단계 임계값(T1/T2)으로 1~4% 경계 볼만 재검사 UI(14_)로 전달하고, 확정 라벨을 누적해 지속적인 모델 고도화 수행",
        ],
        header_color=NAVY,
        bg_color=SOFT_BLUE,
        font_size=10.2,
    )

    # ------------------------------------------------------------------
    # Slide 11: VIII. 실험 분석 및 결과 (1) 모델 성능 비교
    # ------------------------------------------------------------------
    s11 = prs.slides[10]
    clear_body_shapes(s11)
    set_slide_title(s11, "VIII. 실험 분석 및 결과 (1) — 모델 후보 성능 비교")

    add_table(
        s11,
        0.35,
        1.05,
        5.05,
        4.3,
        headers=["모델", "Test AUROC", "Test F1", "Recall", "FPR", "ms/ball"],
        rows=[
            ["Hybrid (ConvAE+Maha12)", "0.9963", "0.9319", "0.9468", "0.016", "0.050"],
            ["FeatAD_Mahalanobis_12", "0.9957", "0.9198", "0.9149", "0.014", "0.001"],
            ["FeatAD_OCSVM_12feat", "0.9918", "0.8837", "0.8085", "0.004", "0.017"],
            ["FeatAD_LOF_12feat", "0.9892", "0.8667", "0.8298", "0.016", "0.049"],
            ["VAD_ConvAE", "0.9823", "0.8511", "0.8511", "0.028", "0.049"],
            ["FeatAD_IForest_12feat", "0.9751", "0.7816", "0.7234", "0.024", "0.035"],
            ["FeatAD_IForest_9(기존)", "0.9658", "0.7802", "0.7553", "0.034", "0.035"],
            ["VAD_ImagePCA", "0.9522", "0.6951", "0.6064", "0.026", "0.005"],
            ["VAD_PatchKNN", "0.9423", "0.7108", "0.6277", "0.026", "1.016"],
        ],
        col_widths=[1.75, 0.78, 0.68, 0.66, 0.58, 0.60],
        font_size=8.3,
        highlight_rows={0, 1, 3, 6},
    )

    add_picture_fit(s11, IMG_ROC, 5.45, 1.0, 4.25, 4.45)

    add_card(
        s11,
        0.35,
        5.5,
        9.3,
        1.5,
        "모델 비교 핵심 결과 (목표 성능 전 항목 달성)",
        [
            "• 경계 정상 포함 실제 분포에서 Hybrid(ConvAE+Maha12)가 Test AUROC 0.9963·F1 0.9319·Recall 94.68%(0.050ms)로 전체 1위 달성",
            "• 하단 그림자 3특징 추가 시 Feature-AD 4종 모두 대폭 상승(LOF F1 +9.0%p, OC-SVM +5.7%p, Maha +4.1%p), 순수 VAD_ConvAE도 AUROC 0.9823 확보",
        ],
        header_color=TEAL,
        bg_color=SOFT_GREEN,
        font_size=9.5,
    )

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
            "• 오직 검증 데이터 Val(TB_001) 550개(정상 500 + 불량 50)의 이상 점수 분포에서만 탐색 후 동결(Freeze)",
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
            "• 최종 도출 (VAD_ConvAE): T1 = 0.0204, T2 = 0.0351 확정",
            "  → Score < T1: 자동 양품 / T1~T2: 재검사 / ≥ T2: 자동 불량",
        ],
        header_color=AMBER,
        bg_color=SOFT_AMBER,
        font_size=9.2,
    )

    add_picture_fit(s12_opt, IMG_T1_T2_GRID, 4.82, 1.0, 4.85, 5.95)

    # ------------------------------------------------------------------
    # Slide 13 (New): VIII. 실험 분석 및 결과 (3) — 운영 규칙 비용 분석
    # ------------------------------------------------------------------
    s12 = duplicate_slide(prs, 10)
    move_slide(prs, len(prs.slides) - 1, 12)
    clear_body_shapes(s12)
    set_slide_title(s12, "VIII. 실험 분석 및 결과 (3) — 운영 규칙 비용 분석")

    add_picture_fit(s12, IMG_COST_COMP, 0.35, 0.95, 9.3, 2.9)

    add_table(
        s12,
        0.35,
        3.92,
        9.3,
        1.92,
        headers=["모델 / 운영 규칙", "불량 유출(FN)", "양품 오폐기(FP)", "재검사 비율", "유효 검출률", "총 운영 비용", "F1Max 대비 절감"],
        rows=[
            ["VAD_ConvAE / Single_F1Max (기준)", "14건", "14건", "0.0%", "85.1%", "182.0", "기준 (0%)"],
            ["VAD_ConvAE / Single_HighRecall", "2건", "121건", "0.0%", "97.9%", "383.0", "-110.4%"],
            ["VAD_ConvAE / TwoStage_CostOpt (제안)", "4건", "4건", "8.75%", "95.7%", "104.0", "+42.9% 절감"],
            ["FeatAD_Maha12 / TwoStage_CostOpt", "3건", "5건", "3.20%", "96.8%", "64.0", "+36.6% 절감"],
            ["Hybrid(ConvAE+Maha12) / T1·T2 (최적)", "2건", "8건", "2.02%", "97.9%", "56.0", "+24.3% 절감"],
        ],
        col_widths=[2.65, 1.0, 1.15, 1.05, 1.05, 1.1, 1.3],
        font_size=8.6,
        highlight_rows={2, 4},
    )

    add_card(
        s12,
        0.35,
        5.92,
        9.3,
        1.12,
        "비용 분석 핵심 해석 (FN=10, FP=3, 재검사=1 기준)",
        [
            "• 단일 임계값 한계: VAD_ConvAE에서 임계값을 낮추면(Single_HighRecall) 오폐기(FP)가 121건으로 폭증해 총 비용이 383.0(2.1배)으로 악화됨",
            "• 2단계 T1/T2 효과: VAD_ConvAE 비용 42.9% 절감(182→104), Hybrid(ConvAE+Maha12)는 2.02% 재검사로 유효 Recall 97.9%·최저 비용 56.0 달성",
        ],
        header_color=AMBER,
        bg_color=SOFT_AMBER,
        font_size=8.9,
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
        headers=["요구사항 항목", "목표 성능 (II장)", "최종 달성 결과", "달성 여부"],
        rows=[
            ["이상 감지 구분력", "Test AUROC ≥ 0.98", "Hybrid 0.9963 / Maha12 0.9957 / VAD_ConvAE 0.9823", "달성 ✓"],
            ["불량 검출력 (Recall)", "Recall ≥ 95%", "Hybrid+T1T2 97.9% / Maha12+T1T2 96.8% / VAD+T1T2 95.7%", "달성 ✓"],
            ["오탐 억제 (Auto-FPR)", "FPR ≤ 2.0%", "VAD+T1T2 0.8% / Maha12+T1T2 1.0% / Hybrid+T1T2 1.6%", "달성 ✓"],
            ["운영 효율 / 임계값", "최적 T1·T2 도출, 비용 40%↓", "VAD T1=0.0204/T2=0.0351 (42.9%↓) · Hybrid 최저 비용 56.0", "달성 ✓"],
            ["실시간성 및 설명력(XAI)", "≤ 1.0 ms/ball", "0.001~0.050 ms/ball + VAD_ConvAE 복원 오차 히트맵", "달성 ✓"],
        ],
        col_widths=[1.95, 1.9, 4.25, 1.1],
        font_size=9.2,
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
            "• scale=1.5 Raw Grayscale + 하단 3D 그림자 3특징 추가",
            "• 기존 규칙이 놓치던 미납/얇은 불량 미탐 문제를 근본적으로 해결",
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
            "• 전체 1위: Hybrid(ConvAE+Maha12) (AUROC 0.9963, F1 0.9319)",
            "• 이미지 VAD의 히트맵 설명력과 정형 12특징의 정밀도를 결합해 단독 모델 모두 상회",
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
            "• Val 비용 최적화로 최적 T1/T2(VAD: 0.0204/0.0351) 도출·동결",
            "• 경계 정상 포함 실제 분포에서 Hybrid 2.02% 재검사·최저 비용 56.0 달성",
        ],
        header_color=NAVY,
        bg_color=LIGHT_BG,
        font_size=9.5,
    )

    # ------------------------------------------------------------------
    # Slide 15 (Original Slide 12): 참고 문헌
    # ------------------------------------------------------------------
    s13 = prs.slides[14]
    clear_body_shapes(s13)
    set_slide_title(s13, "참고 문헌")

    add_card(
        s13,
        0.4,
        1.1,
        9.2,
        5.6,
        "References",
        [
            '[1] 이상정, 서성발, 배유석, "이상 감지 모델 기반 PCB 제조 공정 중 비전검사 방법," 전기학회논문지, 제73권 제11호, 2024.',
            '[2] K. Roth, L. Pemula, J. Zepeda, B. Schölkopf, T. Brox, and P. Gehler, "Towards Total Recall in Industrial Anomaly Detection (PatchCore)," Proc. IEEE/CVF CVPR, pp. 14318–14328, 2022.',
            '[3] F. T. Liu, K. M. Ting, and Z.-H. Zhou, "Isolation Forest," Proc. IEEE International Conference on Data Mining (ICDM), pp. 413–422, 2008.',
            '[4] M. M. Breunig, H.-P. Kriegel, R. T. Ng, and J. Sander, "LOF: Identifying Density-Based Local Outliers," Proc. ACM SIGMOD, pp. 93–104, 2000.',
            '[5] B. Schölkopf, J. C. Platt, J. Shawe-Taylor, A. J. Smola, and R. C. Williamson, "Estimating the Support of a High-Dimensional Distribution (One-Class SVM)," Neural Computation, vol. 13, no. 7, pp. 1443–1471, 2001.',
            '[6] O. Ledoit and M. Wolf, "A Well-Conditioned Estimator for Large-Dimensional Covariance Matrices," Journal of Multivariate Analysis, vol. 88, no. 2, pp. 365–411, 2004.',
        ],
        header_color=NAVY,
        bg_color=LIGHT_BG,
        font_size=10.5,
    )

    prs.save(str(OUTPUT_PATH))
    print(f"[DONE] Final PPTX created: {OUTPUT_PATH} (Total slides: {len(prs.slides)})")


if __name__ == "__main__":
    build_presentation()
