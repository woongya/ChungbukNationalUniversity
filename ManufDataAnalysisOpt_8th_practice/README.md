# 제조 데이터 분석 및 최적화 8주차 실습 (ManufDataAnalysisOpt_8th_practice)

본 프로젝트는 제조 최적화의 기초가 되는 **동적 계획법(Dynamic Programming)**과 **선형 계획법(Linear Programming) vs. AI 기반 블랙박스 최적화(Optuna)**를 실습하고 비교하기 위한 코드 모음입니다.

---

## 디렉터리 및 파일 구조

```text
ManufDataAnalysisOpt_8th_practice/
├── Knapsack dynamic programming/
│   └── knap_dp.py            # 0/1 배낭 문제 DP 테이블 순차 시각화 스크립트
└── Linear programming/
    ├── environment.py        # 원료 배합(Formulation) 최적화 환경 및 평가 모듈
    ├── pulp_optimizer.py     # PuLP(CBC 솔버) 기반 수리적 선형 계획법 최적화기
    ├── optuna_optimizer.py   # Optuna 기반 AI(블랙박스) 탐색 최적화기
    └── main.py               # PuLP와 Optuna 최적화 결과 비교 실행 스크립트
```

---

## 세부 모듈 및 핵심 알고리즘

### 1. 동적 계획법 (`Knapsack dynamic programming/`)
- **`knap_dp.py`**
  - **문제 정의**: 최대 용량 `7`인 배낭에 4개의 아이템 A(무게 2, 가치 3), B(무게 3, 가치 4), C(무게 4, 가치 5), D(무게 5, 가치 8)를 담아 총 가치를 최대화하는 0/1 배낭 문제(0/1 Knapsack Problem).
  - **핵심 알고리즘**: 2차원 DP 테이블 `dp[i][w]`를 순차적으로 채우는 점화식 `dp[i][w] = max(dp[i-1][w], value + dp[i-1][w - weight])`을 적용합니다.
  - **특징**: 각 셀 `(i, w)`을 계산할 때마다 콘솔 화면을 갱신(`clear_screen`, `time.sleep(1.2)`)하여 현재 계산 중인 칸(`[값]`)과 점화식 선택 근거(넣기 vs. 안 넣기)를 애니메이션 형태로 단계별 시각화합니다.

### 2. 선형 계획법 vs. AI 최적화 (`Linear programming/`)
- **`environment.py` (`FormulationEnv`)**
  - 3가지 원료 `A`, `B`, `C`의 단가(원/g), 유효성분 비율, 불순물 비율을 정의하고 배합 결과를 평가합니다.
    - `A`: 비용 10원/g, 유효성분 10%, 불순물 5%
    - `B`: 비용 15원/g, 유효성분 20%, 불순물 2%
    - `C`: 비용 20원/g, 유효성분 50%, 불순물 1%
  - **제약 조건**: 목표 총 중량 `100.0g`, 최소 유효성분 비율 `30%` 이상(30g 이상), 최대 불순물 비율 `3%` 이하(3g 이하).
- **`pulp_optimizer.py` (`PuLPOptimizer`)**
  - `pulp` 라이브러리와 `PULP_CBC_CMD` 솔버를 사용해 비용 최소화(`LpMinimize`) 선형 계획(LP) 문제를 정식화하고 전역 최적해(`Optimal`)를 정확히 도출합니다.
- **`optuna_optimizer.py` (`AIOptimizer`)**
  - `optuna`를 이용해 3개 원료의 가중치(`w_a`, `w_b`, `w_c` ∈ `[0, 10]`)를 탐색한 뒤 합이 `100g`이 되도록 정규화합니다.
  - 제약 조건(유효성분 부족, 불순물 초과)을 직접 강제할 수 없으므로 위반량에 `5000`을 곱한 **소프트 페널티(Soft Penalty)**를 목적 함수(`cost + penalty`)에 합산하여 최소화합니다.
- **`main.py`**
  - `FormulationEnv`를 생성하고 `PuLPOptimizer`와 `AIOptimizer(n_trials=1000)`를 순차 실행하여 최적 투입량(`x_A`, `x_B`, `x_C`)과 최소 비용을 콘솔에 비교 출력합니다.

---

## 주요 라이브러리 및 실행 방법

### 필요 라이브러리
- Python 표준 라이브러리 (`os`, `time`) — `knap_dp.py`
- `pulp` — 수리적 선형 계획법 솔버
- `optuna` — 하이퍼파라미터/블랙박스 최적화 프레임워크

```bash
pip install pulp optuna
```

### 실행 순서 및 명령어
1. **0/1 배낭 문제 DP 테이블 시각화 실행**
   ```bash
   cd "Knapsack dynamic programming"
   python knap_dp.py
   ```
2. **원료 배합 최적화(PuLP vs. Optuna) 비교 실행**
   ```bash
   cd "Linear programming"
   python main.py
   ```

---

## 예상 출력 결과
- **`knap_dp.py`**: 콘솔 화면에 `5 × 8` 크기의 DP 테이블이 한 칸씩 채워지며 각 단계의 점화식 비교 과정이 출력되고, 최종적으로 `DP 테이블 채우기 완료!` 메시지와 함께 최적 해가 완성됩니다.
- **`main.py`**: PuLP(수리적 최적화)와 Optuna(AI 최적화, 1,000회 시행) 각각의 원료 `A`, `B`, `C` 최적 투입량(g)과 최소 비용(원)이 콘솔에 출력됩니다.
