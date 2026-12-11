from __future__ import annotations

from dataclasses import dataclass
from math import ceil

import numpy as np
import pandas as pd


@dataclass
class ReinspectionPlan:
    candidates_df: pd.DataFrame
    summary: dict[str, float | int]


def build_reinspection_candidates(
    ball_df: pd.DataFrame,
    chip_df: pd.DataFrame,
    high_risk_threshold: float,
    fn_cost: float,
    base_reinspect_cost: float,
    high_risk_reinspect_cost: float,
) -> pd.DataFrame:
    if ball_df.empty or chip_df.empty:
        return pd.DataFrame()

    rows: list[dict[str, float | int | str]] = []
    for _, chip_row in chip_df.iterrows():
        chip_row_idx = int(chip_row["chip_row"])
        chip_col_idx = int(chip_row["chip_col"])
        local_balls = ball_df[
            (ball_df["chip_row"] == chip_row_idx)
            & (ball_df["chip_col"] == chip_col_idx)
        ].copy()
        if local_balls.empty:
            continue

        defect_probs = local_balls["defect_prob"].clip(0.0, 1.0).to_numpy(dtype=float)
        high_risk_count = int((defect_probs >= high_risk_threshold).sum())
        expected_defect_count = float(defect_probs.sum())
        chip_defect_probability = float(1.0 - np.prod(1.0 - defect_probs))
        inspect_cost = float(base_reinspect_cost + high_risk_reinspect_cost * high_risk_count)
        escape_cost = float(fn_cost * expected_defect_count)
        net_gain = float(escape_cost - inspect_cost)
        rows.append(
            {
                "chip_row": chip_row_idx,
                "chip_col": chip_col_idx,
                "risk_score": float(chip_row.get("risk_score", 0.0) or 0.0),
                "pred_grade": str(chip_row.get("pred_grade", "")),
                "chip_defect_probability": chip_defect_probability,
                "expected_defect_count": expected_defect_count,
                "high_risk_ball_count": high_risk_count,
                "reinspect_cost": inspect_cost,
                "expected_escape_cost": escape_cost,
                "priority_gain": net_gain,
            }
        )

    if not rows:
        return pd.DataFrame()

    return pd.DataFrame(rows).sort_values(
        ["priority_gain", "risk_score", "expected_defect_count"],
        ascending=[False, False, False],
    ).reset_index(drop=True)


def optimize_reinspection_plan(
    candidates_df: pd.DataFrame,
    capacity_budget: int,
) -> ReinspectionPlan:
    if candidates_df.empty:
        return ReinspectionPlan(
            candidates_df=pd.DataFrame(),
            summary={
                "capacity_budget": int(max(capacity_budget, 0)),
                "selected_count": 0,
                "used_budget": 0,
                "total_expected_escape_cost": 0.0,
                "selected_escape_cost": 0.0,
                "selected_reinspect_cost": 0.0,
                "optimized_total_cost": 0.0,
                "baseline_total_cost": 0.0,
                "saved_cost": 0.0,
            },
        )

    capacity_budget = int(max(capacity_budget, 0))
    plan_df = candidates_df.copy().reset_index(drop=True)
    plan_df["budget_weight"] = plan_df["reinspect_cost"].apply(lambda value: max(1, int(ceil(float(value))))).astype(int)
    plan_df["dp_value"] = plan_df["priority_gain"].clip(lower=0.0).astype(float)
    plan_df["reinspect_selected"] = 0

    weights = plan_df["budget_weight"].to_list()
    values = plan_df["dp_value"].to_list()
    count = len(plan_df)

    dp = [[0.0] * (capacity_budget + 1) for _ in range(count + 1)]
    keep = [[False] * (capacity_budget + 1) for _ in range(count + 1)]

    for idx in range(1, count + 1):
        weight = weights[idx - 1]
        value = values[idx - 1]
        for budget in range(capacity_budget + 1):
            best_without = dp[idx - 1][budget]
            best_with = float("-inf")
            if weight <= budget:
                best_with = dp[idx - 1][budget - weight] + value
            if best_with > best_without:
                dp[idx][budget] = best_with
                keep[idx][budget] = True
            else:
                dp[idx][budget] = best_without

    selected_indices: list[int] = []
    budget = capacity_budget
    for idx in range(count, 0, -1):
        if not keep[idx][budget]:
            continue
        selected_index = idx - 1
        selected_indices.append(selected_index)
        budget -= weights[selected_index]

    if selected_indices:
        plan_df.loc[selected_indices, "reinspect_selected"] = 1

    plan_df["reinspect_action"] = plan_df["reinspect_selected"].map({1: "reinspect", 0: "pass"})
    plan_df = plan_df.sort_values(
        ["reinspect_selected", "priority_gain", "risk_score"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    plan_df["selection_rank"] = 0
    selected_mask = plan_df["reinspect_selected"] == 1
    plan_df.loc[selected_mask, "selection_rank"] = np.arange(1, int(selected_mask.sum()) + 1, dtype=int)

    total_expected_escape_cost = float(plan_df["expected_escape_cost"].sum())
    selected_escape_cost = float(plan_df.loc[selected_mask, "expected_escape_cost"].sum())
    selected_reinspect_cost = float(plan_df.loc[selected_mask, "reinspect_cost"].sum())
    optimized_total_cost = float(selected_reinspect_cost + (total_expected_escape_cost - selected_escape_cost))
    saved_cost = float(total_expected_escape_cost - optimized_total_cost)

    summary = {
        "capacity_budget": capacity_budget,
        "selected_count": int(selected_mask.sum()),
        "used_budget": int(plan_df.loc[selected_mask, "budget_weight"].sum()),
        "total_expected_escape_cost": total_expected_escape_cost,
        "selected_escape_cost": selected_escape_cost,
        "selected_reinspect_cost": selected_reinspect_cost,
        "optimized_total_cost": optimized_total_cost,
        "baseline_total_cost": total_expected_escape_cost,
        "saved_cost": saved_cost,
    }
    return ReinspectionPlan(candidates_df=plan_df, summary=summary)
