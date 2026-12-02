"""(s, S) 정책.  IP ≤ s이면 S − IP 주문.

s = μL' + k·σ·√L',  S = s + Q_eoq (Q_eoq = max(1, round(√(2·D·S_o/H)))).
공식상 주문량 = S − s + E[U], E[U] ≈ (σ² + μ²)/(2μ) (점검 시 s 아래로 내려간 양의 평균 근사).
"""

import math
from dataclasses import dataclass
from typing import ClassVar

import config
from inventory.models.base import Policy, eoq_raw, json_safe, mean_undershoot, param_dict, q_eoq, reorder_point

META = {
    "id": "sS",
    "name_ko": "(s,S) 정책",
    "plain_ko": "재고가 재주문점 아래로 내려가면 목표 재고까지 채워서 주문해요",
    "name_en": "(s,S) policy",
    "summary": "재고포지션이 s 이하로 떨어지면 목표재고 S까지 채워 주문한다.",
    "formula_latex": r"s = \mu L' + k\,\sigma\sqrt{L'},\quad S = s + Q_{EOQ},\quad "
                     r"\text{order} = S - IP \ \text{if}\ IP \le s",
    "inputs": [
        {"name": "mu", "unit": "개/주", "desc": "학습기간 주간 수요 평균"},
        {"name": "sigma", "unit": "개/주", "desc": "학습기간 주간 수요 표준편차"},
        {"name": "sigma_L", "unit": "주", "desc": "실측 리드타임 표준편차 (stockpyl 방식)"},
        {"name": "L_prime", "unit": "주", "desc": "리드타임 + 점검 1주"},
        {"name": "unit_cost", "unit": "통화/개", "desc": "단가 c"},
        {"name": "h", "unit": "1/년", "desc": "연 보유비율"},
        {"name": "order_cost", "unit": "통화/건", "desc": "발주 1건 비용 S_o"},
    ],
    "knob": {"name": "k", "range": list(config.INV_K_RANGE), "desc": "안전계수"},
    "review_type": "continuous",
    "order_qty_rule": "공식: S − s + E[U], E[U] ≈ (σ² + μ²)/(2μ)",
}


def compute(p: dict, knob: float) -> dict:
    """닫힌 식으로 s, S, Q, 공식상 주문량·주기, 안전재고, 연 비용 근사를 계산한다 (순수 함수)."""
    mu, sigma, Lp = p["mu"], p["sigma"], int(p["L_prime"])
    H = p["h"] * p["unit_cost"]
    eoq = eoq_raw(mu, p["unit_cost"], p["order_cost"], p["h"])
    s = reorder_point(mu, sigma, Lp, knob)
    Q = q_eoq(mu, p["unit_cost"], p["order_cost"], p["h"])
    S = s + Q
    floor_hit = round(eoq) < config.INV_Q_MIN
    qty = S - s + mean_undershoot(mu, sigma)
    safety = s - mu * Lp
    D = config.INV_WEEKS_PER_YEAR * mu
    return json_safe({
        "model": META["id"], "knob": knob, "s": s, "S": S, "Q": Q, "T": None,
        "eoq_raw": eoq, "q_floor_hit": floor_hit,
        "order_qty": qty, "order_cycle_weeks": qty / mu if mu > 0 else None,
        "safety_stock": safety, "max_inventory": S,
        "annual_cost_formula": H * (qty / 2 + safety) + (p["order_cost"] * D / qty if qty > 0 else 0.0)
    })


@dataclass
class sS(Policy):
    """(s, S): s는 EOQ_ROP와 같고 S = s + Q_eoq. IP ≤ s이면 S − IP 주문."""
    name: ClassVar[str] = "sS"
    knob_name: ClassVar[str] = "k"

    @classmethod
    def fit(cls, params_row, train_series, knob, *, S_order=config.INV_S_ORDER, h=config.INV_HOLDING_RATE):
        r = compute(param_dict(params_row, S_order, h), knob)
        return cls(knob=knob, mu=params_row["mu_week"], L_prime=int(params_row["L_prime"]),
                   s=r["s"], S=r["S"], Q=r["Q"])

    def decide(self, t: int, ip: float) -> int:
        return math.ceil(self.S - ip) if ip <= self.s else 0

    def max_inventory(self) -> float:
        return self.S

