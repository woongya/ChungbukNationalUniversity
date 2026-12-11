# 반도체 BGA 솔더볼 비전 검사 기반 VAD · 정형 특징 이상 감지 및 2단계 운영 시스템

고해상도 반도체 BGA Tray 이미지(`10048 x 4096` TIFF, 트레이당 `15 x 8` Chip × `10 x 20` Ball = 24,000 Ball)에서 개별 솔더볼을 자동 분할·추출하고, **정상(Good) 데이터만으로 학습하는 비지도 이상 감지(VAD · Feature-AD/TAD · Hybrid)**와 **비용 최적화 2단계 운영 규칙(`T1 / T2`)**을 결합한 End-to-End 비전 검사·실험·발표 자동화 프로젝트입니다.

---

## 1. 프로젝트 목표 및 핵심 아이디어

- **극심한 클래스 불균형 대응 (비지도 이상 감지)**: 정상 볼(`TB_002` clean good)만으로 정상 분포를 학습하고, 미학습 트레이(`TB_001` Val, `TB_000` Test)에서 실제 현장 분포(경계 정상 포함)로 일반화 성능을 검증합니다.
- **도메인 기반 광학 단서(하단 3D 그림자) 도입**: 기존 원형도·직경 중심 규칙 검사에서는 납이 없거나 얇은 `미납/얇음` 불량이 평면 반사로 원형에 가깝게 인식되어 미탐(FN)되는 한계가 있습니다. 정상 3D 솔더볼 하단의 어두운 그림자(`shadow_contrast`, `lower_p15`, `bg_intensity`)를 ROI 배율(`scale=1.5`)과 정형 특징(12특징)에 반영하여 이를 해결합니다.
- **비용 기반 2단계 운영 규칙(`T1 / T2`)**: `Score < T1`은 자동 양품(Auto-Pass), `T1 <= Score < T2`는 재검사(Re-inspection), `Score >= T2`는 자동 불량(Auto-Reject)으로 분리하고, Val 데이터에서 총 운영 비용(`10*FN + 3*FP + 1*N_reinspect`)을 최소화하는 `T1`, `T2`를 동결하여 Test에 적용합니다.

---

## 2. 디렉토리 및 파일 구조

실행 번호(`01_`~`20_`) 순으로 기반 비전 파이프라인, GUI, 데이터 추출/검수/데이터셋 구축, 이상 감지 벤치마크·실험, 최종 발표 PPTX 생성 스크립트가 구성되어 있습니다. 번호가 붙은 모듈 간 참조는 `importlib.import_module()`을 사용합니다.

```text
Manuf_AI_Practice_final/
├── # [1단계: 기반 Tray/Chip/Ball 비전 분석 및 통합 GUI (01_~11_, widgets/)]
├── 01_bright_ratio_analyzer.py       # 1D 밝기 비율(Bright Ratio) 기울기 검출, 피크 추출 및 간격/그룹 기반 피크 필터링
├── 02_chip_corner_detector.py        # 4개 모서리 Crop, Bilateral Filter, Bright Ratio 기반 코너 좌표 추정 및 시각화
├── 03_chip_splitter.py               # Tray 코너 기반 15x8 Chip 분할, 개별 Chip 코너 보정, Perspective Rectification 및 Ball 중심 투영
├── 04_ball_analysis.py               # Ball 중심 검출, ROI 분할 및 9개 특징 추출, 불량 확률 예측(RF/LR), 지도학습 모델 저장/로드
├── 05_tray_ball_analysis_pipeline.py # CLI 진입점, Tray ROI/코너 검출, Ball/Chip 통합 분석, Chip Risk 및 T1/T2 Grid Search
├── 06_reinspection_optimizer.py      # Chip별 기대 손실/재검사 비용 계산 및 0/1 Knapsack DP 기반 재검사 대상 최적화
├── 07_training_data_service.py       # 대표성/다양성 기반 학습 후보 선정, Ball ROI 미리보기, CSV/ROI 라벨 관리
├── 08_gui_utils.py                   # GUI 공용 유틸리티 (이미지 변환/리사이즈, 코너/그리드/불량 오버레이, 통계 포맷)
├── 09_gui.py                         # 메인 Tkinter GUI 애플리케이션 (TrayInspectionApp)
├── 10_build_presentation_assets.py   # 기반 파이프라인 분석 결과로 차트·히스토그램·등급맵·지표 JSON 생성
├── 11_ImageCanvas.py                 # 리팩토링용 TODO 플레이스홀더 (실제 구현은 widgets/image_canvas.py)
├── widgets/                          # 09_gui.py 하위 탭 및 커스텀 캔버스 위젯 패키지
│   ├── __init__.py
│   ├── image_canvas.py               # Zoom +/- 및 스크롤 지원 이미지 뷰어 캔버스 (ImageCanvas)
│   ├── tray_canvas.py                # 15x8 Chip 등급(A/B/C) 및 재검사 순위 표시 캔버스 (클릭/더블클릭 지원)
│   ├── process_tab.py                # 좌상/우상/좌하/우하 4개 코너 탐색 중간 단계 시각화 탭
│   ├── split_chip_tab.py             # 분리된 칩 6-뷰, Ball View/Contour View, Ball 판정 기준 및 Pseudo Score 설정 탭
│   ├── statistics_tab.py             # 요약/분포/위치(Heatmap)/특징(산점도·비교) 4개 하위 탭 통계 시각화
│   └── training_data_tab.py          # 학습 후보 목록, ROI 미리보기, 라벨링(양품/불량/보류), 지도학습 실행 탭
│
├── # [2단계: 개별 Ball 추출, 육안 검수/라벨링, 데이터셋 구축 (12_~15_)]
├── 12_ball_image_extractor.py        # Tray 이미지에서 개별 Ball ROI 추출(--scale 1.3/1.5/1.8 등), good/warning/defect 자동 분류 및 balls_metadata.csv 저장
├── 13_sample_balls_for_review.py     # good/warning/defect 클래스별 N개 랜덤 추출 및 육안 확인용 Contact Sheet(*_grid.png) 생성
├── 14_defect_ball_labeler_ui.py      # 3단 육안 검수·라벨링 전용 Tkinter UI (고해상도 원본 Tray 줌/더블클릭 매핑, 1px 정원/윤곽선 오버레이, 하단 그림자 스캔, 7종 복수 불량유형 단축키 라벨링)
├── 15_dataset_builder.py             # Tray 단위 분리(Train=TB_002 good only, Val=TB_001, Test=TB_000) + 하단 그림자 3특징 추가 데이터셋 구축
│
├── # [3단계: VAD/TAD 벤치마크, 운영 규칙 및 입력 설계 실험 (16_~18_)]
├── 16_vad_tad_benchmark.py           # VAD 3종 + Feature-AD(TAD) 5구성 + Hybrid Late Fusion 9종 벤치마크, ROC/PR 곡선 및 ConvAE 이상 히트맵 생성
├── 17_operation_rule_exp.py          # 단일 임계값 3종(P99/F1Max/HighRecall) vs 2단계 비용 최적화(T1/T2) 비교 실험 및 비용/분포/혼동행렬 시각화
├── 18_input_design_exp.py            # 입력 설계 Ablation 실험 (A: ROI 배율 1.3/1.5/1.8, B: Raw/CLAHE/Blur 전처리, C: 기존 9특징 vs +그림자 12특징)
│
├── # [4단계: 최종 발표 자료(.pptx) 자동 생성 (19_~20_)]
├── 19_build_final_pptx.py            # 통합 발표본(VAD + Feature-AD + Hybrid) PPTX 자동 생성 (제조AI실제_기말프로젝트_최종발표.pptx)
├── 20_build_vad_only_pptx.py         # VAD 전용 발표본 및 추가 분석 차트(2D T1/T2 비용 표면 히트맵, FN/FP 사후 오류 진단 등) 생성 (제조AI실제_기말프로젝트_최종발표_VAD.pptx)
│
├── datas/                            # 원본 BGA Tray 이미지 (TB_000.tiff, TB_001.tiff, TB_002.tiff)
├── outputs/                          # 추출 Ball 이미지(extracted_balls_1.3/1.5/1.8), 검수 샘플, 데이터셋(datasets/), 실험 결과(experiments/)
├── Info.txt                          # 수동 확정 불량 수량 메모 (총 182건: TB_000 94, TB_001 50, TB_002 38)
└── 제조AI실제_기말프로젝트양식.pptx     # 19_, 20_ 스크립트가 사용하는 발표 템플릿
```

---

## 3. 핵심 방법론 및 실험 설계

### 3.1 수동 라벨링 및 Tray 단위 데이터셋 구축 (`14_`, `15_`)

- **전용 라벨링 UI (`14_defect_ball_labeler_ui.py`)**:
  - 3단 패널 구성: `[원본 Tray 고해상도 뷰어]` | `[Ball 필터/정렬 리스트 + 사용자 불량 확정 리스트 + 바로 찾기]` | `[원본 확대 / 1px 정원·윤곽선 오버레이 / 7종 복수 불량유형 라벨링 / 메타데이터]`
  - 지원 불량 유형(단축키 `1~7` 복수 선택): `미납/얇음`, `부풀음`, `눌림`, `일그러짐`, `축소`, `오염/이물`, `기타` (`D`: 불량 확정, `G`: 정상 처리, `U`: 취소)
  - `하단 그림자 스캔` 기능으로 `shadow_contrast`를 계산·캐싱(`shadow_metrics_cache.csv`)하여 미탐(`good`으로 분류된 미납/납작 볼)을 빠르게 색출
  - 확정 라벨은 `<선택폴더>/confirmed_defects/manual_labels.csv`에 저장 (총 **182건** 확정: `TB_000` 94건, `TB_001` 50건, `TB_002` 38건)
- **데이터셋 분할 정책 (`15_dataset_builder.py`)**:
  - 데이터 누수 방지를 위해 **Tray 단위 완전 분리** 적용
  - `Train (TB_002.tiff)`: `status == 'good'`이면서 수동 불량에 포함되지 않은 깨끗한 정상 볼 **3,000개** (불량 0개)
  - `Val (TB_001.tiff)`: 비확정 전체 볼(good + warning + 미확정 경계 포함) 중 정상 **500개** + 수동 확정 불량 **50개**
  - `Test (TB_000.tiff)`: 비확정 전체 볼 중 정상 **500개** + 수동 확정 불량 **94개**

### 3.2 입력 설계 및 특징 공학 (`18_input_design_exp.py`)

1. **ROI 배율 비교 (Experiment A)**: `scale 1.3` vs `1.5` vs `1.8` (`VAD_ConvAE`, `TAD_Mahalanobis_12feat`) — 하단 3D 그림자를 온전히 담되 인접 볼 간섭을 피하는 `scale=1.5` 검증
2. **영상 전처리 비교 (Experiment B)**: `Raw Grayscale (24x24, [0, 1])` vs `CLAHE (clipLimit=2.0)` vs `Gaussian Blur (3x3)` — 국소 대비 평탄화(CLAHE)가 하단 그림자 단서를 왜곡하는 현상 검증
3. **정형 특징 공학 비교 (Experiment C)**:
   - 기존 9개 특징 (`BASE_TABULAR_COLS`): `area`, `diameter`, `diameter_deviation`, `circularity`, `aspect_ratio`, `fill_ratio`, `solidity`, `mean_intensity`, `std_intensity`
   - 추가 3개 하단 그림자 특징 (`SHADOW_COLS`): `shadow_contrast` (`bg_intensity - lower_p15`), `lower_p15` (하단 65%~100% 영역 15백분위 밝기), `bg_intensity` (상단·좌우 배경 중앙값)
   - 4개 TAD 모델(`IForest`, `OC-SVM`, `LOF`, `Mahalanobis`)에서 9특징 vs 12특징 성능 비교

### 3.3 이상 감지 모델 후보 9종 (`16_vad_tad_benchmark.py`)

- **VAD (이미지 기반, `24x24` Grayscale)**
  - `VAD_ConvAE`: PyTorch Convolutional Autoencoder (Encoder `1->16->32->64`, Latent 24D, Decoder 대칭, Loss `0.5*MSE + 0.5*L1`, Score `2.0*mean_mse + 0.5*top10%_abs_err`, 픽셀 오차 히트맵 XAI 제공)
  - `VAD_PatchKNN`: 위치별 `6x6` 패치(`stride=3`) 메모리 뱅크(코어셋 600장) 기반 `k=5` 최근접 거리 (`0.7*top5_patch + 0.3*mean_patch`)
  - `VAD_ImagePCA`: 32주성분 PCA 복원 오차 + 잠재공간 Mahalanobis 거리 (`recon_err + 0.5*maha`)
- **Feature-AD / TAD (정형 특징 기반)**
  - `TAD_IForest_9feat` (기존 9특징), `TAD_IForest_12feat` (`n_estimators=200`)
  - `TAD_OCSVM_12feat` (`kernel="rbf"`, `nu=0.05`)
  - `TAD_LOF_12feat` (`n_neighbors=25`, `novelty=True`)
  - `TAD_Mahalanobis_12feat` (`RobustScaler` + `LedoitWolf` 공분산 추정)
- **Hybrid (Score-level Late Fusion)**
  - Val AUROC 기준 1위 VAD 모델과 1위 TAD 모델을 **Train 정상 점수 평균·표준편차로 Z-score 표준화** 후 `0.5 * Z_VAD + 0.5 * Z_TAD` 결합

### 3.4 운영 규칙 최적화 (`17_operation_rule_exp.py`)

Val 예측 점수에서 임계값을 결정·동결한 뒤 Test에서 4가지 운영 규칙을 비교합니다.

- `Single_P99`: Val 정상 점수 99% 분위수 단일 임계값
- `Single_F1Max`: Val F1 최대화 단일 임계값
- `Single_HighRecall`: Val Recall ≥ 96% 달성 단일 임계값
- `TwoStage_CostOpt` (제안): 재검사 비율 ≤ 20% 제약 하에 Val 점수 상위 50%~99.5% 65단계 Grid Search로 비용함수 `Total Cost = 10 * FN + 3 * FP + 1 * N_reinspect`를 최소화하는 `(T1, T2)` 쌍 탐색

---

## 4. 환경 설정 및 주요 라이브러리

별도의 `requirements.txt`는 없으며, 전체 스크립트 실행에 필요한 주요 Python 패키지는 다음과 같습니다.

```bash
pip install numpy pandas opencv-python scikit-learn scipy torch matplotlib python-pptx
```

- GUI 도구(`09_gui.py`, `14_defect_ball_labeler_ui.py`)는 Python 표준 라이브러리 `tkinter`를 사용합니다.

---

## 5. 실행 순서 및 사용 예시

### 5.1 End-to-End 실험 파이프라인 실행 순서

```bash
# 1) 개별 Ball 이미지 추출 및 자동 분류 (예: ROI 배율 1.3 / 1.5 / 1.8)
python 12_ball_image_extractor.py --input datas --output outputs/extracted_balls_1.5 --scale 1.5

# (선택) 2) 클래스별 랜덤 샘플링 및 Contact Sheet 생성
python 13_sample_balls_for_review.py --source outputs/extracted_balls_1.5 --output outputs/review_samples --count 100

# 3) 전용 육안 검수·라벨링 UI 실행 -> confirmed_defects/manual_labels.csv 저장
python 14_defect_ball_labeler_ui.py

# 4) Tray 단위 분리 이상 감지 데이터셋 구축 (Train=TB_002, Val=TB_001, Test=TB_000)
python 15_dataset_builder.py --source outputs/extracted_balls_1.5 --output outputs/datasets/scale_1.5

# 5) VAD + TAD + Hybrid 9종 모델 벤치마크
python 16_vad_tad_benchmark.py --dataset-dir outputs/datasets/scale_1.5 --output-dir outputs/experiments/scale_1.5/16_benchmark

# 6) 단일 임계값 vs 2단계(T1/T2) 운영 규칙 비용 최적화 실험
python 17_operation_rule_exp.py --benchmark-dir outputs/experiments/scale_1.5/16_benchmark --output-dir outputs/experiments/scale_1.5/17_operation_rules

# 7) 입력 설계 Ablation 실험 (ROI 배율 1.3/1.5/1.8, 전처리 Raw/CLAHE/Blur, 9특징 vs 12특징)
python 18_input_design_exp.py --output-dir outputs/experiments/18_input_design

# 8) 최종 발표 자료(.pptx) 자동 생성
# (참고: 19_build_final_pptx.py는 20_이 생성하는 vad_t1_t2_grid_heatmap.png를 참조하므로 20_을 먼저 실행 권장)
python 20_build_vad_only_pptx.py
python 19_build_final_pptx.py
```

### 5.2 기반 Tray 검사 GUI / CLI 실행

```bash
# 통합 Tray/Chip/Ball 분석 및 재검사 DP 최적화 GUI
python 09_gui.py

# 기반 CLI 파이프라인 실행
python 05_tray_ball_analysis_pipeline.py --image-dir datas --output-dir outputs
```

---

## 6. 주요 생성 산출물 (Outputs)

| 단계 | 스크립트 | 주요 산출물 경로 및 내용 |
| :--- | :--- | :--- |
| Ball 추출 | `12_ball_image_extractor.py` | `outputs/extracted_balls_<scale>/` (`good/`, `warning/`, `defect/` PNG 및 `balls_metadata.csv`) |
| 육안 샘플링 | `13_sample_balls_for_review.py` | `outputs/review_samples/` (`good_grid.png`, `warning_grid.png`, `defect_grid.png`, `sampled_metadata.csv`) |
| 수동 라벨링 | `14_defect_ball_labeler_ui.py` | `<추출폴더>/confirmed_defects/manual_labels.csv`, `shadow_metrics_cache.csv` |
| 데이터셋 구축 | `15_dataset_builder.py` | `outputs/datasets/scale_<scale>/` (`train/`, `val/`, `test/`, `train.csv`, `val.csv`, `test.csv`, `dataset_summary.json`, `dataset_samples_grid.png`) |
| 모델 벤치마크 | `16_vad_tad_benchmark.py` | `outputs/experiments/scale_1.5/16_benchmark/` (`model_comparison.csv`, `defect_type_recall.csv`, `val_predictions.csv`, `test_predictions.csv`, `benchmark_summary.json`, `roc_curves.png`, `pr_curves.png`, `vad_convae_heatmaps.png`) |
| 운영 규칙 실험 | `17_operation_rule_exp.py` | `outputs/experiments/scale_1.5/17_operation_rules/` (`operation_rule_comparison.csv`, `operation_rule_summary.json`, `score_distribution_t1_t2.png`, `cost_comparison_chart.png`, `confusion_matrices.png`) |
| 입력 설계 실험 | `18_input_design_exp.py` | `outputs/experiments/18_input_design/` (`input_roi_scale_comparison.csv`, `input_preprocessing_comparison.csv`, `input_feature_ablation.csv`, `roi_scale_visual_comparison.png`, `preprocessing_visual_comparison.png`, `input_design_summary_chart.png`) |
| 발표 자료 생성 | `19_build_final_pptx.py`, `20_build_vad_only_pptx.py` | `제조AI실제_기말프로젝트_최종발표.pptx`, `제조AI실제_기말프로젝트_최종발표_VAD.pptx`, `outputs/experiments/20_vad_only_assets/` (`vad_roc_pr_curves.png`, `vad_input_design_chart.png`, `vad_score_dist_t1_t2.png`, `vad_posthoc_error_diagnosis.png`, `vad_t1_t2_grid_heatmap.png`) |
