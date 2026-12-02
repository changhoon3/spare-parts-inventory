"""EOQ 정책 (매주 점검, 재주문점 + EOQ 수량).

주문량 Q는 stockpyl 원본 economic_order_quantity(K, h, λ)로 구한다 (vendor/stockpyl_eoq.py, 수정 없음).
  K = 발주 1건 비용 S_o, h = 연 보유비용 H = h·c, λ = 연 수요 D = 52μ  →  Q* = √(2Kλ/h)
  Q = max(round(Q*), INV_Q_MIN)
언제 주문할지는 재주문점 s = μL' + k·σ·√L' (CLAUDE.md EOQ_ROP 식). IP ≤ s이면 IP > s가 될 때까지 Q의 배수를 주문.
연 비용 근사 = stockpyl g(Q) = Kλ/Q + hQ/2 에 안전재고 보유비 H·(s − μL')를 더한 값.
"""

import math
from dataclasses import dataclass
from typing import ClassVar

import config
from inventory.models.base import ReorderPointNQ, json_safe, param_dict, reorder_point
from inventory.models.vendor.stockpyl_eoq import economic_order_quantity

META = {
    "id": "EOQ",
    "name_ko": "EOQ 정책",
    "plain_ko": "재고가 재주문점 아래로 내려가면 비용이 가장 적게 드는 양(EOQ)만큼 주문해요",
    "name_en": "Economic order quantity with reorder point",
    "summary": "재고포지션이 재주문점 s 이하로 떨어지면 EOQ 수량 Q(의 배수)를 주문한다. Q는 stockpyl.eoq로 계산.",
    "formula_latex": r"Q = \max(\mathrm{round}(\sqrt{2K\lambda/h}),\,Q_{min}),\quad s = \mu L' + k\,\sigma\sqrt{L'}",
    "inputs": [
        {"name": "mu", "unit": "개/주", "desc": "학습기간 주간 수요 평균 (λ = 52μ)"},
        {"name": "sigma", "unit": "개/주", "desc": "학습기간 주간 수요 표준편차"},
        {"name": "L_prime", "unit": "주", "desc": "리드타임 + 점검 1주"},
        {"name": "unit_cost", "unit": "통화/개", "desc": "단가 c"},
        {"name": "h", "unit": "1/년", "desc": "연 보유비율"},
        {"name": "order_cost", "unit": "통화/건", "desc": "발주 1건 비용 K = S_o"},
    ],
    "knob": {"name": "k", "range": list(config.INV_K_RANGE), "desc": "안전계수"},
    "review_type": "continuous",
    "order_qty_rule": "공식: Q",
}


def compute(p: dict, knob: float) -> dict:
    """Q, s, 공식상 주문주기(Q/μ), 안전재고, 연 비용 근사를 계산한다 (순수 함수)."""
    mu, Lp = p["mu"], int(p["L_prime"])
    H = p["h"] * p["unit_cost"]                                   # 연 보유비용 (개당)
    lam = config.INV_WEEKS_PER_YEAR * mu                          # 연 수요
    q_star, _ = economic_order_quantity(p["order_cost"], H, lam)
    Q = max(int(round(q_star)), config.INV_Q_MIN)
    s = reorder_point(mu, p["sigma"], Lp, knob)
    safety = s - mu * Lp
    g_q = economic_order_quantity(p["order_cost"], H, lam, order_quantity=Q)[1]
    return json_safe({
        "model": META["id"], "knob": knob,
        "s": s, "S": None, "Q": Q, "T": None,
        "eoq_raw": q_star, "q_floor_hit": round(q_star) < config.INV_Q_MIN,
        "order_qty": Q, "order_cycle_weeks": Q / mu if mu > 0 else math.inf,
        "safety_stock": safety, "max_inventory": s + Q,
        "annual_cost_formula": g_q + H * safety,
    })


@dataclass
class EOQ(ReorderPointNQ):
    """(s, nQ) 주문 규칙, Q = stockpyl EOQ."""
    name: ClassVar[str] = "EOQ"

    @classmethod
    def fit(cls, params_row, train_series, knob, *, S_order=config.INV_S_ORDER, h=config.INV_HOLDING_RATE):
        r = compute(param_dict(params_row, S_order, h), knob)
        return cls(knob=knob, mu=params_row["mu_week"], L_prime=int(params_row["L_prime"]), s=r["s"], Q=r["Q"])
