"""Build a presentation from the generated SKAB analysis outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "SKAB_anomaly_detection_learning_v4.pptx"
FONT = "Malgun Gothic"
NAVY = RGBColor(15, 23, 42)
BLUE = RGBColor(37, 99, 235)
TEAL = RGBColor(15, 118, 110)
ORANGE = RGBColor(234, 88, 12)
LIGHT = RGBColor(241, 245, 249)
GRAY = RGBColor(71, 85, 105)


def add_text(slide, text, x, y, w, h, size=18, color=NAVY, bold=False, align=PP_ALIGN.LEFT):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    paragraph = box.text_frame.paragraphs[0]
    paragraph.text = text
    paragraph.alignment = align
    run = paragraph.runs[0]
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    return box


def add_title(slide, title, subtitle=None):
    add_text(slide, title, 0.65, 0.35, 12.0, 0.45, size=26, bold=True)
    if subtitle:
        add_text(slide, subtitle, 0.68, 0.88, 12.0, 0.3, size=11, color=GRAY)
    line = slide.shapes.add_shape(1, Inches(0.65), Inches(1.2), Inches(12.0), Inches(0.03))
    line.fill.solid()
    line.fill.fore_color.rgb = BLUE
    line.line.fill.background()


def add_bullets(slide, lines, x, y, w, h, size=17):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.clear()
    for index, line in enumerate(lines):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.text = line
        paragraph.level = 0
        paragraph.font.name = FONT
        paragraph.font.size = Pt(size)
        paragraph.font.color.rgb = NAVY
        paragraph.space_after = Pt(11)
    return box


def add_picture(slide, path, x, y, w, h):
    slide.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w), Inches(h))


def add_metric_card(slide, title, value, note, x, y, color):
    shape = slide.shapes.add_shape(5, Inches(x), Inches(y), Inches(2.55), Inches(1.28))
    shape.fill.solid()
    shape.fill.fore_color.rgb = LIGHT
    shape.line.color.rgb = color
    add_text(slide, title, x + 0.18, y + 0.13, 2.1, 0.25, size=12, color=GRAY, bold=True)
    add_text(slide, value, x + 0.18, y + 0.42, 2.1, 0.4, size=25, color=color, bold=True)
    add_text(slide, note, x + 0.18, y + 0.93, 2.1, 0.2, size=9, color=GRAY)


def base_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    background = slide.background.fill
    background.solid()
    background.fore_color.rgb = RGBColor(255, 255, 255)
    return slide


def create_four_model_comparison(raw_dir: Path, unsup_dir: Path) -> Path:
    unsupervised = pd.read_csv(unsup_dir / "model_metrics.csv").set_index("model")
    supervised = pd.read_csv(raw_dir / "model_metrics.csv").set_index("model")
    rows = pd.DataFrame(
        [
            unsupervised.loc["PCA reconstruction error"],
            unsupervised.loc["Isolation Forest"],
            supervised.loc["Logistic Regression"],
            supervised.loc["Random Forest"],
        ],
        index=["PCA", "Isolation Forest", "Logistic Regression", "Random Forest"],
    )
    columns = ["precision", "recall", "f1", "roc_auc", "pr_auc"]
    fig, axis = plt.subplots(figsize=(13, 6))
    positions = np.arange(len(columns))
    width = 0.19
    colors = ["#64748b", "#f97316", "#2563eb", "#0f766e"]
    for index, (name, row) in enumerate(rows.iterrows()):
        axis.bar(positions + (index - 1.5) * width, row[columns], width, label=name, color=colors[index])
    axis.set_xticks(positions, [column.replace("_", " ").upper() for column in columns])
    axis.set_ylim(0, 1.05)
    axis.set_ylabel("Score")
    axis.set_title("Four-Model Comparison on the Same Unseen Test Experiments")
    axis.legend(ncol=2, loc="upper left")
    axis.grid(axis="y", alpha=0.25)
    output_path = ROOT / "outputs" / "four_model_comparison.png"
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def build_presentation():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    raw_dir = ROOT / "outputs" / "supervised_base_raw"
    stat_dir = ROOT / "outputs" / "supervised_base_statistics_window_60"
    unsup_dir = ROOT / "outputs" / "unsupervised_base_raw"
    eda_dir = ROOT / "outputs" / "data_review" / "statistics_by_category"
    comparison_chart = create_four_model_comparison(raw_dir, unsup_dir)

    slide = base_slide(prs)
    banner = slide.shapes.add_shape(1, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    banner.fill.solid()
    banner.fill.fore_color.rgb = NAVY
    banner.line.fill.background()
    add_text(slide, "SKAB 펌프 시스템 이상탐지", 0.8, 1.5, 11.8, 0.7, size=35, color=RGBColor(255, 255, 255), bold=True)
    add_text(slide, "정상·이상 시계열 분석과 지도·비지도 모델 비교", 0.84, 2.35, 10.5, 0.35, size=18, color=RGBColor(203, 213, 225))
    add_text(slide, "Skoltech Anomaly Benchmark (SKAB)", 0.84, 5.75, 8.0, 0.35, size=14, color=RGBColor(148, 163, 184))
    add_text(slide, "파일 단위 분할 기반 공정 평가", 0.84, 6.18, 8.0, 0.3, size=13, color=RGBColor(96, 165, 250))

    slide = base_slide(prs)
    add_title(slide, "1. 문제와 데이터", "산업 펌프 순환 시스템의 다변량 시계열 이상탐지")
    add_bullets(slide, [
        "대상: 탱크-배관-펌프-모터로 구성된 물 순환 시험장치",
        "센서: 진동 2개, 전류, 압력, 모터온도, 유체온도, 전압, 유량",
        "실험: 정상 1개와 고장 실험 34개, 총 46,806개 관측치",
        "라벨: anomaly는 이상 구간 전체, changepoint는 이상 시작 시점",
        "고장 조건: 펌프 입·출구 밸브 조작, 누수, 불균형, 캐비테이션 등",
    ], 0.85, 1.55, 6.1, 4.8)
    add_metric_card(slide, "정상 기준", "9,405", "anomaly-free 행", 7.55, 1.75, TEAL)
    add_metric_card(slide, "고장 실험", "34", "valve1 / valve2 / other", 10.25, 1.75, BLUE)
    add_metric_card(slide, "센서 수", "8", "다변량 시계열 입력", 7.55, 3.35, ORANGE)
    add_metric_card(slide, "행 간격", "약 1초", "중앙값 기준", 10.25, 3.35, TEAL)
    add_text(slide, "핵심 과제: 단일 센서의 큰 변화가 아니라, 센서 조합과 시간적 패턴의 미세한 이탈을 탐지한다.", 7.55, 5.3, 4.7, 0.75, size=16, color=NAVY, bold=True)

    slide = base_slide(prs)
    add_title(slide, "2. 탐색적 분석", "고장 유형별 정상·이상 구간의 평균 차이")
    for x, category, label in [
        (0.45, "valve1", "valve1: 펌프 입구측 밸브 폐쇄"),
        (4.6, "valve2", "valve2: 펌프 출구측 밸브 폐쇄"),
        (8.75, "other", "other: 누수·불균형·캐비테이션 등"),
    ]:
        add_text(slide, label, x, 1.34, 4.0, 0.22, size=12, color=BLUE, bold=True, align=PP_ALIGN.CENTER)
        add_picture(slide, eda_dir / f"{category}_sensor_mean.png", x, 1.58, 4.05, 3.55)
    add_text(slide, "valve1: 유입 유량 제한으로 압력·유량·진동 조건 변화", 0.55, 5.45, 3.8, 0.55, size=13, color=GRAY, align=PP_ALIGN.CENTER)
    add_text(slide, "valve2: 토출 유량 제한에 따른 센서 평균 변화", 4.7, 5.45, 3.8, 0.55, size=13, color=GRAY, align=PP_ALIGN.CENTER)
    add_text(slide, "other: 단일 원인이 아닌 다양한 고장 패턴 혼합", 8.85, 5.45, 3.8, 0.55, size=13, color=GRAY, align=PP_ALIGN.CENTER)
    add_text(slide, "세 유형의 분포와 평균 변화가 서로 다르므로, 모든 고장을 하나의 단순 임계값으로 탐지하기 어렵다.", 0.65, 6.35, 12.0, 0.35, size=16, color=ORANGE, bold=True, align=PP_ALIGN.CENTER)

    slide = base_slide(prs)
    add_title(slide, "3. 공정한 성능 평가 설계", "같은 실험 파일의 인접 행이 train과 test에 동시에 들어가지 않게 분리")
    add_text(slide, "파일 단위 분할", 0.9, 1.55, 3.0, 0.35, size=21, color=BLUE, bold=True)
    add_bullets(slide, [
        "Train: normal 1, valve1 10, valve2 2, other 8 파일",
        "Validation: valve1 3, valve2 1, other 3 파일",
        "Test: valve1 3, valve2 1, other 3 파일",
    ], 0.9, 2.05, 6.0, 2.2, size=17)
    add_text(slide, "왜 행 단위 무작위 분할을 쓰지 않는가?", 0.9, 4.75, 5.8, 0.3, size=20, color=ORANGE, bold=True)
    add_text(slide, "같은 실험의 인접 시점은 매우 유사하다. 행 단위 분할은 모델이 사실상 test 패턴을 미리 보게 되어 성능이 과대평가된다.", 0.9, 5.25, 5.9, 0.9, size=16)
    add_text(slide, "Train", 8.0, 1.75, 1.2, 0.3, size=20, color=TEAL, bold=True, align=PP_ALIGN.CENTER)
    add_text(slide, "Validation", 9.8, 1.75, 1.5, 0.3, size=20, color=ORANGE, bold=True, align=PP_ALIGN.CENTER)
    add_text(slide, "Test", 11.75, 1.75, 1.0, 0.3, size=20, color=BLUE, bold=True, align=PP_ALIGN.CENTER)
    for x, width, color in [(7.85, 1.55, TEAL), (9.65, 1.75, ORANGE), (11.65, 1.0, BLUE)]:
        block = slide.shapes.add_shape(1, Inches(x), Inches(2.35), Inches(width), Inches(2.7))
        block.fill.solid(); block.fill.fore_color.rgb = color; block.line.fill.background()
    add_text(slide, "모델 학습", 7.93, 3.25, 1.35, 0.3, size=16, color=RGBColor(255, 255, 255), bold=True, align=PP_ALIGN.CENTER)
    add_text(slide, "임계값 선택", 9.75, 3.25, 1.55, 0.3, size=16, color=RGBColor(255, 255, 255), bold=True, align=PP_ALIGN.CENTER)
    add_text(slide, "최종 평가", 11.68, 3.25, 0.95, 0.5, size=15, color=RGBColor(255, 255, 255), bold=True, align=PP_ALIGN.CENTER)

    slide = base_slide(prs)
    add_title(slide, "4. Train · Validation · Test의 역할", "세 집합은 목적이 다르며, test는 마지막까지 보존해야 한다")
    add_text(slide, "Train", 0.9, 1.55, 2.0, 0.35, size=23, color=TEAL, bold=True)
    add_bullets(slide, ["모델 파라미터 학습", "지도학습: 입력과 anomaly 정답을 함께 사용", "비지도학습: 정상(anomaly=0) 행으로 정상 패턴 학습"], 0.9, 2.0, 3.75, 2.2, size=16)
    add_text(slide, "Validation", 4.85, 1.55, 2.2, 0.35, size=23, color=ORANGE, bold=True)
    add_bullets(slide, ["모델 구조·hyperparameter·임계값 선택", "지도학습: F1이 최대가 되는 확률 임계값 선택", "비지도학습: 정상 점수의 99.5% 분위수로 경보 기준 설정"], 4.85, 2.0, 3.75, 2.2, size=16)
    add_text(slide, "Test", 8.8, 1.55, 2.0, 0.35, size=23, color=BLUE, bold=True)
    add_bullets(slide, ["최종 성능 보고 전용", "학습·임계값 선택에 사용하지 않음", "Precision, Recall, F1, ROC-AUC, PR-AUC 계산"], 8.8, 2.0, 3.75, 2.2, size=16)
    add_text(slide, "원칙: test 성능을 보고 모델을 다시 고르면 test가 validation 역할을 하게 되어 성능이 과대평가된다.", 0.9, 5.55, 11.4, 0.45, size=18, color=ORANGE, bold=True)

    slide = base_slide(prs)
    add_title(slide, "5. 실제 파일 분할", "각 CSV 파일은 하나의 독립 실험이며, 파일 전체를 하나의 집합에만 배정")
    add_text(slide, "Train: 21개 파일", 0.85, 1.55, 3.2, 0.35, size=22, color=TEAL, bold=True)
    add_text(slide, "normal: anomaly-free\nvalve1: 14, 9, 5, 4, 3, 11, 0, 15, 6, 13\nvalve2: 3, 0\nother: 8, 5, 9, 14, 13, 1, 4, 3", 0.85, 2.0, 3.8, 2.5, size=14)
    add_text(slide, "Validation: 7개 파일", 4.8, 1.55, 3.2, 0.35, size=22, color=ORANGE, bold=True)
    add_text(slide, "valve1: 10, 12, 8\nvalve2: 2\nother: 7, 11, 6", 4.8, 2.0, 3.2, 1.6, size=15)
    add_text(slide, "Test: 7개 파일", 8.5, 1.55, 3.2, 0.35, size=22, color=BLUE, bold=True)
    add_text(slide, "valve1: 1, 7, 2\nvalve2: 1\nother: 12, 2, 10", 8.5, 2.0, 3.2, 1.6, size=15)
    add_text(slide, "각 범주(valve1, valve2, other)가 train·validation·test에 모두 포함되도록 분할해, 한 고장 유형만 test에 몰리는 문제를 줄였다.", 0.85, 5.45, 11.4, 0.55, size=17, color=BLUE, bold=True)

    slide = base_slide(prs)
    add_title(slide, "6. 왜 파일 단위 분할인가?", "시계열 데이터에서 행 단위 무작위 분할은 데이터 누수(data leakage)를 만든다")
    add_text(slide, "잘못된 방법: 행 단위 무작위 분할", 0.85, 1.55, 5.3, 0.35, size=21, color=ORANGE, bold=True)
    add_bullets(slide, ["valve1/0.csv의 500번째 행은 train", "바로 다음 501번째 행은 test", "두 행은 거의 같은 센서 상태이므로 test가 독립적이지 않음", "모델 성능이 실제보다 높게 측정됨"], 0.85, 2.05, 5.3, 2.6, size=17)
    add_text(slide, "올바른 방법: 파일 단위 분할", 7.0, 1.55, 5.3, 0.35, size=21, color=TEAL, bold=True)
    add_bullets(slide, ["valve1/0.csv 전체는 train 또는 test 중 하나에만 배정", "test는 모델이 한 번도 보지 않은 새로운 실험", "새로운 고장 실험에 대한 일반화 성능을 평가", "산업 현장의 신규 운전 상황에 더 가까운 평가"], 7.0, 2.05, 5.3, 2.6, size=17)
    add_text(slide, "이 프로젝트의 F1-score는 파일 단위 분할로 측정했으므로, 행 단위 분할보다 보수적이지만 신뢰할 수 있는 성능이다.", 0.85, 5.55, 11.3, 0.45, size=18, color=BLUE, bold=True)

    slide = base_slide(prs)
    add_title(slide, "7. 행 단위 분할은 왜 성능을 부풀리는가?", "문제는 과적합 자체보다 test 데이터가 train 데이터와 너무 비슷해지는 데이터 누수다")
    add_text(slide, "한 파일 내부의 실제 시간 흐름", 0.9, 1.5, 4.2, 0.35, size=20, color=NAVY, bold=True)
    for x, text, color in [(0.9, "t=500", TEAL), (2.4, "t=501", ORANGE), (3.9, "t=502", TEAL), (5.4, "t=503", ORANGE)]:
        block = slide.shapes.add_shape(1, Inches(x), Inches(2.05), Inches(1.15), Inches(0.75))
        block.fill.solid(); block.fill.fore_color.rgb = color; block.line.fill.background()
        add_text(slide, text, x, 2.28, 1.15, 0.2, size=13, color=RGBColor(255, 255, 255), bold=True, align=PP_ALIGN.CENTER)
    add_text(slide, "행 단위 무작위 분할 예: t=500·502는 train, t=501·503은 test", 0.9, 3.05, 5.9, 0.4, size=16, color=ORANGE, bold=True)
    add_bullets(slide, ["t=500과 t=501은 1초 차이이므로 센서값·상태가 거의 동일", "test 행의 최근 60행 이동통계는 train 행과 대부분 같은 관측치를 공유", "모델은 '새로운 실험'을 푸는 것이 아니라, 이미 본 패턴의 바로 옆 행을 맞히게 됨"], 0.9, 3.65, 5.8, 2.0, size=16)
    add_text(slide, "핵심 구분", 7.15, 1.5, 2.0, 0.35, size=20, color=BLUE, bold=True)
    add_bullets(slide, ["행 단위 분할: 일반화 오차를 지나치게 낙관적으로 측정", "파일 단위 분할: 새로운 실험 파일에 대한 일반화 성능을 측정", "따라서 '행 분할이 과적합을 줄인다'가 아니라, test 독립성을 깨뜨려 평가 신뢰도를 낮춘다"], 7.15, 2.05, 5.1, 2.4, size=17)
    add_text(slide, "참고: 동일 설비의 바로 다음 시점을 맞히는 운영 목적이라면 시간 순서 분할(train 과거 → test 미래)도 가능하다. 이번 과제는 미지의 실험 조건 일반화를 목표로 파일 단위 분할을 사용한다.", 0.9, 6.0, 11.5, 0.55, size=14, color=GRAY)

    slide = base_slide(prs)
    add_title(slide, "8. 라벨 사용 방식: 지도학습과 비지도학습", "동일한 train/validation/test 파일을 쓰더라도 anomaly 라벨의 사용 방식은 다르다")
    add_text(slide, "지도학습", 1.0, 1.55, 3.0, 0.35, size=24, color=BLUE, bold=True)
    add_bullets(slide, ["Train: anomaly=0과 anomaly=1을 정답으로 사용", "모델: 입력 feature → 이상 확률을 직접 학습", "Validation: F1이 최대가 되는 확률 임계값 선택", "Test: 정답을 숨긴 상태로 예측 후 성능 계산"], 1.0, 2.05, 5.0, 3.1, size=17)
    add_text(slide, "비지도학습", 7.0, 1.55, 3.0, 0.35, size=24, color=TEAL, bold=True)
    add_bullets(slide, ["Train: anomaly=0 정상 행만 사용", "모델: 정상 센서 관계·정상 분포만 학습", "Validation: 정상 점수 분포에서 임계값 결정", "Test: anomaly 라벨은 학습이 아니라 평가에만 사용"], 7.0, 2.05, 5.0, 3.1, size=17)
    add_text(slide, "따라서 지도학습은 '이상 패턴'을 직접 배우고, 비지도학습은 '정상 패턴에서 얼마나 벗어났는가'를 판단한다.", 1.0, 5.65, 11.1, 0.4, size=18, color=ORANGE, bold=True)

    slide = base_slide(prs)
    add_title(slide, "9. 비지도학습 기준선", "정상 라벨 행으로 정상 패턴 학습, validation 정상 행의 99.5% 분위수로 임계값 설정")
    add_picture(slide, unsup_dir / "model_metric_comparison.png", 0.65, 1.45, 6.0, 4.9)
    add_bullets(slide, [
        "PCA F1: 0.1539, Isolation Forest F1: 0.1536",
        "Precision은 0.92 이상이나 Recall은 0.0838에 불과",
        "임계값이 보수적이어서 이상 경보가 약 3%만 발생",
        "오탐은 적지만 실제 이상 대부분을 놓치는 한계 확인",
    ], 7.0, 1.65, 5.5, 3.7, size=16)
    add_text(slide, "결론: 정상 패턴만으로는 서로 다른 고장 조건의 이상을 충분히 포괄하기 어렵다.", 7.0, 5.45, 5.3, 0.55, size=17, color=ORANGE, bold=True)

    slide = base_slide(prs)
    add_title(slide, "10. 모델 선정 이유", "서로 다른 학습 방식과 판단 원리를 비교하기 위한 4개 기준 모델")
    add_text(slide, "PCA", 0.9, 1.55, 2.4, 0.32, size=21, color=GRAY, bold=True)
    add_text(slide, "정상 센서 간 선형 관계를 압축하고 복원오차로 이상을 판단하는 대표 산업 기준선", 0.9, 1.95, 5.45, 0.7, size=15)
    add_text(slide, "Isolation Forest", 0.9, 3.0, 2.8, 0.32, size=21, color=ORANGE, bold=True)
    add_text(slide, "정상 분포에서 드물고 고립된 비선형 센서 조합을 탐지하는 비지도 모델", 0.9, 3.4, 5.45, 0.7, size=15)
    add_text(slide, "Logistic Regression", 6.9, 1.55, 3.1, 0.32, size=21, color=BLUE, bold=True)
    add_text(slide, "지도학습의 단순 선형 기준선. 복잡한 모델의 성능 개선 효과를 판단하는 비교 기준", 6.9, 1.95, 5.35, 0.7, size=15)
    add_text(slide, "Random Forest", 6.9, 3.0, 2.8, 0.32, size=21, color=TEAL, bold=True)
    add_text(slide, "센서 간 비선형 상호작용과 조건 조합을 학습하는 표 형식 데이터용 강력한 지도학습 모델", 6.9, 3.4, 5.35, 0.7, size=15)
    add_text(slide, "비교 축: 비지도 vs 지도학습, 선형 vs 비선형, 정상 관계 복원 vs 희귀 패턴 분리", 0.9, 5.6, 11.2, 0.42, size=18, color=BLUE, bold=True)

    slide = base_slide(prs)
    add_title(slide, "11. 4개 모델 성능 비교", "원본 센서 8개와 동일한 파일 단위 test 실험을 사용한 공정 비교")
    add_picture(slide, comparison_chart, 0.65, 1.45, 8.2, 4.9)
    add_bullets(slide, [
        "PCA / Isolation Forest: F1 약 0.15",
        "Logistic Regression: F1 0.5372",
        "Random Forest: F1 0.7027로 최고 성능",
        "비선형 지도학습이 센서 조합의 이상 패턴을 가장 잘 구분",
    ], 9.05, 1.8, 3.6, 3.9, size=16)

    slide = base_slide(prs)
    add_title(slide, "12. 지도학습: 원본 센서값", "8개 원본 센서를 입력으로 Logistic Regression과 Random Forest 비교")
    add_picture(slide, raw_dir / "model_metric_comparison.png", 0.65, 1.45, 6.0, 4.9)
    add_metric_card(slide, "최종 모델", "Random Forest", "원본 센서 8개", 7.2, 1.6, BLUE)
    add_metric_card(slide, "F1-score", "0.7027", "동일 test 파일 기준", 9.95, 1.6, TEAL)
    add_metric_card(slide, "Precision", "0.8015", "경보 신뢰도", 7.2, 3.15, TEAL)
    add_metric_card(slide, "ROC-AUC", "0.8199", "점수 분리 능력", 9.95, 3.15, BLUE)
    add_text(slide, "원본 센서 기반 Random Forest가 전체 균형 성능(F1)에서 가장 우수했다. 단, 각 시점의 센서 조합만 사용하며 시간 순서는 직접 학습하지 않는다.", 7.2, 5.15, 5.1, 0.7, size=15, color=BLUE, bold=True)

    slide = base_slide(prs)
    add_title(slide, "13. 성능 개선 실험: 이동통계 feature", "센서별 이동평균·이동분산 16개 feature를 추가한 지도학습")
    add_picture(slide, stat_dir / "model_metric_comparison.png", 0.65, 1.45, 6.0, 4.9)
    add_bullets(slide, [
        "Random Forest: F1 0.6560, Recall 0.6778",
        "원본 센서 모델보다 F1은 낮음: 0.7027 → 0.6560",
        "그러나 Recall은 높음: 0.6255 → 0.6778",
        "최근 60개 행의 평균·분산만 반영하며, 시퀀스 순서 자체는 학습하지 않음",
        "이상 누락(FN)을 줄이는 목적이라면 이동통계 feature가 유리할 수 있음",
    ], 7.05, 1.7, 5.3, 3.8, size=16)
    add_text(slide, "운영 목적에 따라 모델 선택 기준이 달라진다: 균형 성능은 원본, 이상 누락 최소화는 통계 feature.", 7.05, 5.5, 5.2, 0.55, size=16, color=ORANGE, bold=True)

    slide = base_slide(prs)
    add_title(slide, "14. 최종 결론", "동일한 실험 파일 단위 test 분할에서의 모델 선택")
    add_metric_card(slide, "최종 선정", "원본 + RF", "F1 기준 최상", 0.85, 1.55, BLUE)
    add_metric_card(slide, "최고 F1", "0.7027", "원본 Random Forest", 3.65, 1.55, TEAL)
    add_metric_card(slide, "높은 Recall", "0.6778", "통계 Random Forest", 6.45, 1.55, ORANGE)
    add_metric_card(slide, "비지도 F1", "약 0.15", "보수적 임계값 한계", 9.25, 1.55, GRAY)
    add_bullets(slide, [
        "최종 모델: 원본 8개 센서값 기반 Random Forest",
        "선정 근거: F1 0.7027, Precision 0.8015, ROC-AUC 0.8199",
        "통계 feature는 Recall 향상 가능성을 보여주는 성능개선 실험으로 제시",
        "향후 과제: 임계값 조정, 고장 유형별 모델, 변화점 탐지, 시간 모델(LSTM/Autoencoder) 비교",
    ], 0.95, 3.45, 11.4, 2.4, size=18)
    add_text(slide, "핵심 메시지: 다변량 센서와 파일 단위 공정 평가를 결합한 지도학습이 SKAB 이상탐지에서 가장 효과적이었다.", 0.95, 6.25, 11.0, 0.35, size=17, color=BLUE, bold=True)

    slide = base_slide(prs)
    add_title(slide, "14-1. 모델별 결과가 다른 이유", "TN은 정상 유지, TP는 실제 이상 탐지를 의미한다")
    add_text(slide, "PCA", 0.85, 1.5, 2.0, 0.35, size=22, color=GRAY, bold=True)
    add_bullets(slide, ["TN이 매우 높음: 정상의 선형 센서 관계를 잘 유지", "TP가 낮음: 선형 복원오차가 크지 않은 완만한 이상을 놓침", "99.5% 임계값이 보수적으로 작동"], 0.85, 1.95, 5.25, 1.65, size=15)
    add_text(slide, "Isolation Forest", 7.0, 1.5, 3.0, 0.35, size=22, color=ORANGE, bold=True)
    add_bullets(slide, ["TN이 매우 높음: 극단적으로 드문 관측치만 경보", "TP가 낮음: 지속적·완만한 집단 이상은 고립된 점이 아님", "시간 순서를 사용하지 않아 변화 과정 자체를 인식하지 못함"], 7.0, 1.95, 5.25, 1.65, size=15)
    add_text(slide, "Logistic Regression", 0.85, 4.0, 3.0, 0.35, size=22, color=BLUE, bold=True)
    add_bullets(slide, ["라벨을 학습하므로 TP가 비지도 모델보다 증가", "그러나 선형 경계만 사용해 복잡한 센서 조합을 세밀하게 구분하기 어려움", "그 결과 TN과 TP 모두 Random Forest보다 낮음"], 0.85, 4.45, 5.25, 1.65, size=15)
    add_text(slide, "Random Forest", 7.0, 4.0, 3.0, 0.35, size=22, color=TEAL, bold=True)
    add_bullets(slide, ["라벨과 비선형 센서 조합을 함께 학습", "압력·유량·진동·온도의 조건 조합을 분기 규칙으로 표현", "TN과 TP의 균형이 가장 좋아 F1이 최고"], 7.0, 4.45, 5.25, 1.65, size=15)

    slide = base_slide(prs)
    add_title(slide, "14-2. 결과 해석과 운영 관점", "모델 선택은 하나의 점수만이 아니라 정상 유지와 이상 탐지의 균형 문제다")
    add_text(slide, "정상 설비의 불필요한 경보를 최소화", 0.85, 1.55, 5.1, 0.32, size=20, color=TEAL, bold=True)
    add_text(slide, "PCA·Isolation Forest는 TN이 높지만 TP가 매우 낮다. 정상 상태 확인용 기준선에는 유용하나, 고장 탐지 단독 모델로는 부족하다.", 0.85, 2.0, 5.2, 1.0, size=16)
    add_text(slide, "실제 이상을 더 많이 놓치지 않기", 7.0, 1.55, 5.1, 0.32, size=20, color=ORANGE, bold=True)
    add_text(slide, "이동통계 Random Forest는 TP와 Recall이 높다. 다만 정상도 더 많이 경보하므로 정비 비용과 고장 누락 위험의 균형이 필요하다.", 7.0, 2.0, 5.2, 1.0, size=16)
    add_text(slide, "최종 선택", 0.85, 3.75, 2.0, 0.32, size=21, color=BLUE, bold=True)
    add_bullets(slide, ["원본 센서 + Random Forest", "F1 0.7027: TN과 TP의 균형이 가장 우수", "단일 시점의 센서 조합을 사용한 모델이며 시간 순서는 직접 학습하지 않음"], 0.85, 4.2, 5.4, 1.8, size=17)
    add_text(slide, "다음 개선 방향", 7.0, 3.75, 2.5, 0.32, size=21, color=BLUE, bold=True)
    add_bullets(slide, ["임계값을 낮춰 Recall 우선 운영 정책 실험", "최근 시퀀스를 직접 입력하는 LSTM·TCN·Autoencoder 비교", "changepoint 예측으로 이상 시작 시점 탐지"], 7.0, 4.2, 5.1, 1.8, size=17)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUTPUT)
    print(f"Saved presentation: {OUTPUT}")


if __name__ == "__main__":
    build_presentation()
