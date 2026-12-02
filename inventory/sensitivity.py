"""민감도 분석: 연 보관비율 × 목표 서비스수준(전 등급 공통) 조합마다 3단계 계획을 다시 계산한다.

조합마다 학습 기간으로 손잡이를 정하고(재튜닝은 조합 안에서만), 시험 기간으로 평가한다.
목표 서비스수준은 정책 튜닝 목표이자 품절비 배수 α/(1−α)의 입력이다 (cost_model).
시험 결과를 보고 조합을 고르지 않는다 — 결과 표는 "값이 바뀌면 결론이 얼마나 흔들리나"를 보는 용도.
"""

from typing import Sequence

import pandas as pd

import config
from inventory import groups, planner

COST_COLS = ("holding_cost", "ordering_cost", "shortage_cost", "total_cost")


def _summary(it: pd.DataFrame) -> dict:
    return {"n_series": len(it), **{c: float(it[c].sum()) for c in COST_COLS},
            "mean_fill_rate": float(it["fill_rate_test"].mean()),
            "met_share": float(it["met_test"].astype(bool).mean()),
            "mean_cycle_service_level": float(it["cycle_service_level"].mean())}


def run_grid(rows: Sequence[dict], holding_rates: Sequence[float] = config.INV_SENS_HOLDING_RATES,
             service_levels: Sequence[float] = config.INV_SENS_SERVICE_LEVELS, workers: int = 1) -> pd.DataFrame:
    """조합 × (그룹 4개 + 전체) 행의 표: 비용 4종 합계, 평균 충족률, 목표 달성 비율, 평균 주기 서비스수준."""
    out = []
    for h in holding_rates:
        for a in service_levels:
            res = planner.plan_all(rows, {"h": h, "target_fill": a}, workers)
            it = pd.DataFrame(res["items"], columns=planner.PLAN_COLUMNS)
            it = it[it["excluded_reason"].isna()]
            head = {"holding_rate": h, "service_level": a}
            for k in groups.ordered_keys():
                g = it[it["quadrant"] == k]
                out.append({**head, "group": groups.group_label(k), "model": groups.group_model(k), **_summary(g)})
            out.append({**head, "group": "전체", "model": "", **_summary(it)})
    return pd.DataFrame(out)
