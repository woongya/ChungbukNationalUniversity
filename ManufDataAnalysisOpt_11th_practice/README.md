# 제조 데이터 분석 및 최적화 11주차 실습 (ManufDataAnalysisOpt_11th_practice)

본 프로젝트는 **가구 공장 생산 계획 최적화 문제**라는 동일한 공통 환경(`ProductionEnv`)을 대상으로 **6가지 대표 최적화 알고리즘(LP, IP, DP, Greedy, GA, AI/Optuna)**을 직접 구현·실행하고, 각 기법의 최적성, 정수해 여부, 풀이 시간 및 특성을 비교·시각화하는 실습 코드입니다.

---

## 디렉터리 및 파일 구조

```text
ManufDataAnalysisOpt_11th_practice/
├── environment.py              # 공장 생산 계획 공통 문제 정의 및 평가 환경 (ProductionEnv)
├── 1_lp_solver.py              # Solver 1: 선형 계획법 (PuLP, 연속 변수)
├── 2_ip_solver.py              # Solver 2: 정수 계획법 (PuLP, 정수 변수) + LP vs IP 단독 비교
├── 3_dp_solver.py              # Solver 3: 동적 계획법 (다단계 열거 + 1D/2D 콘솔 애니메이션)
├── 4_greedy_solver.py          # Solver 4: 탐욕 알고리즘 (정규화 자원 효율 기반)
├── 4_greedy_solver_00_log.py   # Solver 4 변형: 단계별 자원 차감 내역 상세 로그 출력 버전
├── 5_ga_solver.py              # Solver 5: 유전 알고리즘 (토너먼트 선택, 균일 교차, 변이, 엘리트 보존)
├── 6_ai_solver.py              # Solver 6: 베이지안 블랙박스 최적화 (Optuna TPESampler)
├── main_compare.py             # 6가지 솔버 통합 실행 및 비교 요약표/차트 생성 메인 스크립트
├── visualizer.py               # 콘솔 ASCII 차트 및 Matplotlib 4분할 비교 그래프 생성 모듈
└── comparison_results.png      # main_compare.py 실행 시 생성되는 비교 차트 이미지
```

---

## 문제 정의 (`environment.py`)

가구 공장에서 3종류의 제품(`의자`, `책상`, `선반`)을 생산할 때, 3가지 자원 제약 내에서 **총 이익(만원)을 최대화**하는 제품별 생산량을 결정합니다.

| 제품 | 이익 (만원/개) | 기계A 가공 (시간/개) | 기계B 조립 (시간/개) | 원자재 (kg/개) |
| :--- | :---: | :---: | :---: | :---: |
| **의자** | 5 | 2 | 1 | 3 |
| **책상** | 7 | 3 | 2 | 2 |
| **선반** | 3 | 1 | 2 | 4 |
| **자원 한계** | - | **40 시간** | **30 시간** | **45 kg** |

- `ProductionEnv.evaluate(quantities)`: 총 이익, 자원별 사용량·초과량, 실현 가능 여부(`feasible`) 반환.
- `ProductionEnv.get_max_quantity(product_idx)`: 단일 제품 기준 이론적 최대 생산 가능량 계산.

---

## 알고리즘별 구현 요약

1. **`1_lp_solver.py` (`LPSolver`)**
   - `pulp` (`PULP_CBC_CMD`)를 사용해 연속 결정 변수(`cat='Continuous'`)로 최대화 문제를 풀이합니다.
   - 수학적 전역 최적 상한을 빠르게 구하지만, 소수점 생산량이 발생할 수 있습니다.
2. **`2_ip_solver.py` (`IPSolver`)**
   - `pulp`에서 결정 변수 타입을 정수(`cat='Integer'`)로 설정해 Branch & Bound 방식으로 현실적인 정수 최적해를 구합니다.
   - 단독 실행 시 `1_lp_solver.py`와 나란히 결과를 비교합니다.
3. **`3_dp_solver.py` (`DPSolver`)**
   - `solve()`: 의자(`x0`) → 책상(`x1`) → 남은 자원으로 선반(`x2`) 최대 생산의 다단계 결정 구조로 모든 유효 조합을 체계적으로 탐색해 정수 최적해를 보장합니다.
   - 단독 실행 시 `[1] 풀 시나리오 2D DP 테이블 애니메이션(demo_animation)`, `[2] 원자재 제약 간소화 무한 배낭 1D DP 애니메이션(demo_animation_simple)`, `[3] 애니메이션 없이 풀이만` 중 선택할 수 있습니다.
4. **`4_greedy_solver.py` / `4_greedy_solver_00_log.py` (`GreedySolver`)**
   - 각 제품의 `이익 / (정규화된 자원 소모 비율 합)`으로 효율을 계산한 뒤, 효율이 높은 제품부터 남은 자원으로 최대 생산량을 순차 배정합니다.
   - `4_greedy_solver_00_log.py`는 각 제품 배정 전후의 잔여 자원 변화와 차감량을 단계별로 상세 출력하는 로그 버전입니다.
5. **`5_ga_solver.py` (`GASolver`)**
   - 외부 라이브러리 없이 순수 Python(`random.Random(seed=42)`)으로 구현한 유전 알고리즘입니다.
   - 주요 설정: `pop_size=60`, `n_generations=100`, `crossover_rate=0.8`(균일 교차), `mutation_rate=0.15`(최대 생산량 ±30% 범위 정수 변이), `tournament_size=3`, 엘리트 보존 상위 2개체, 제약 초과량당 페널티 가중치 `50`.
6. **`6_ai_solver.py` (`AISolver`)**
   - `optuna`의 `TPESampler(seed=42)`를 사용해 `n_trials=500`회 정수 생산량을 탐색합니다.
   - 자원 초과량 × `100`의 소프트 페널티를 적용하여 `-(profit - penalty)`를 최소화(= 이익 최대화)합니다.
7. **`visualizer.py`**
   - 콘솔 ASCII 막대/표 차트를 기본 출력하며, `matplotlib`이 설치된 경우 `comparison_results.png`에 2×2 비교 차트(이익 비교 막대그래프, 로그 스케일 실행 시간 비교, 5개 항목 레이더 차트, 제품별 생산량 비교)를 저장하고 표시합니다.

---

## 주요 라이브러리 및 실행 방법

### 필요 라이브러리
- 필수(솔버별): `pulp` (LP/IP), `optuna` (AI)
- 선택(시각화/표 출력): `matplotlib`, `numpy`, `tabulate` (`2_ip_solver.py` 단독 실행 시 import)

```bash
pip install pulp optuna matplotlib numpy tabulate
```

### 실행 순서 및 명령어
1. **문제 환경 확인 (선택)**
   ```bash
   python environment.py
   ```
2. **개별 솔버 단독 실행 (선택)**
   ```bash
   python 1_lp_solver.py
   python 2_ip_solver.py
   python 3_dp_solver.py
   python 4_greedy_solver.py
   python 4_greedy_solver_00_log.py
   python 5_ga_solver.py
   python 6_ai_solver.py
   ```
3. **6개 알고리즘 통합 비교 및 차트 생성 (권장)**
   ```bash
   python main_compare.py
   ```

---

## 예상 출력 결과
- **콘솔 출력 (`main_compare.py`)**:
  - 공장 생산 계획 문제 테이블 및 6개 알고리즘의 순차 실행 결과(이익, 풀이 시간, 제품별 생산량)
  - IP 최적해 기준 비교 요약표(이익, 최적해 여부, 정수해 여부, 시간) 및 자원 사용률 게이지 바
  - ASCII 비교 차트 4종(이익, 실행 시간, 제품별 생산량, 5개 지표 별점)
- **파일 출력**:
  - `comparison_results.png`: `matplotlib` 기반 2×2 알고리즘 비교 차트 이미지
