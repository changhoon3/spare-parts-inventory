"""Base Stock 정책 (R = 1).  매주 목표재고 S까지 주문.

S = 학습기간 L'주 누적수요 경험분포의 p 분위수 (시계열이 없으면 정규근사 μL' + z_p·σ√L').
"""

import math
from dataclasses import dataclass
from typing import ClassVar

from scipy.stats import norm

import config
from inventory.models.base import Policy, eoq_raw, json_safe, param_dict, rolling_sum_quantile

META = {
    "id": "BaseStock",
    "name_ko": "기준재고(Base Stock) 정책",
    "plain_ko": "매주 쓴 만큼 다시 채워서 목표 재고를 유지해요",
    "name_en": "Base stock policy",
    "summary": "매주 점검해 목표재고 S까지 채워 주문한다 (주문주기 1주).",
    "formula_latex": r"S = F^{-1}_{\sum_{L'} D}(p),\quad \text{order} = S - IP \ \text{every week}",
    "inputs": [
        {"name": "mu", "unit": "개/주", "desc": "학습기간 주간 수요 평균"},
        {"name": "sigma", "unit": "개/주", "desc": "학습기간 주간 수요 표준편차 (정규근사일 때)"},
        {"name": "L_prime", "unit": "주", "desc": "리드타임 + 점검 1주"},
        {"name": "train_series", "unit": "개/주", "desc": "학습기간 주간 수요 (경험분포 분위수용, 선택)"},
        {"name": "unit_cost", "unit": "통화/개", "desc": "단가 c"},
        {"name": "h", "unit": "1/년", "desc": "연 보유비율"},
        {"name": "order_cost", "unit": "통화/건", "desc": "발주 1건 비용 S_o"},
    ],
    "knob": {"name": "p", "range": list(config.INV_P_RANGE), "desc": "L'주 누적수요 분위수"},
    "review_type": "periodic",
    "order_qty_rule": "공식: μ (매주 지난주 수요만큼 보충)",
}


def compute(p: dict, knob: float) -> dict:
    """S, 안전재고, 공식상 주문량(μ)·주기(1주), 연 비용 근사를 계산한다 (순수 함수)."""
    mu, sigma, Lp = p["mu"], p["sigma"], int(p["L_prime"])
    H = p["h"] * p["unit_cost"]
    series = p.get("train_series")
    if series is not None and len(series):
        S = rolling_sum_quantile(series, Lp, knob)
        how = "empirical_quantile"
    else:
        S = mu * Lp + float(norm.ppf(knob)) * sigma * math.sqrt(Lp)
        how = "normal_approx"
    eoq = eoq_raw(mu, p["unit_cost"], p["order_cost"], p["h"])
    safety = S - mu * Lp
    return json_safe({
        "model": META["id"], "knob": knob, "s": None, "S": S, "Q": None, "T": 1, "S_method": how,
        "eoq_raw": eoq, "q_floor_hit": round(eoq) < config.INV_Q_MIN,
        "order_qty": mu, "order_cycle_weeks": 1.0,
        "safety_stock": safety, "max_inventory": S,
        "annual_cost_formula": H * (mu / 2 + safety) + p["order_cost"] * config.INV_WEEKS_PER_YEAR,
    })


@dataclass
class BaseStock(Policy):
    """R = 1: S = 학습기간 L'주 누적수요 경험분포의 p 분위수. 매주 S − IP 주문."""
    name: ClassVar[str] = "BaseStock"
    knob_name: ClassVar[str] = "p"

    @classmethod
    def fit(cls, params_row, train_series, knob, *, S_order=config.INV_S_ORDER, h=config.INV_HOLDING_RATE):
        p = param_dict(params_row, S_order, h)
        p["train_series"] = train_series
        r = compute(p, knob)
        return cls(knob=knob, mu=params_row["mu_week"], L_prime=int(params_row["L_prime"]), S=r["S"], R=1)

    def decide(self, t: int, ip: float) -> int:
        return max(0, math.ceil(self.S - ip))

    def max_inventory(self) -> float:
        return self.S

