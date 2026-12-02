"""연속점검 (s, Q) 정책 (매주 점검, nQ 주문).

IP ≤ s이면 IP > s가 될 때까지 Q의 최소 배수(nQ)를 주문. 공식상 주문주기 = Q/μ.
Q = max(round(EOQ), INV_Q_MIN), EOQ = √(2·D·S_o/H).  s = μL' + k·σ_LTD.
σ_LTD = √(L'σ² + μ²σ_L²).
기존 EOQ_ROP와 주문 규칙은 같지만 파라미터가 다르다 (s에 리드타임 변동 포함, S_o는 부품별, Q 하한 INV_Q_MIN).
"""

from dataclasses import dataclass
from typing import ClassVar

import config
from inventory.models.base import ReorderPointNQ, eoq_raw, json_safe, param_dict, sigma_ltd

_INPUTS = [
    {"name": "mu", "unit": "개/주", "desc": "학습기간 주간 수요 평균"},
    {"name": "sigma", "unit": "개/주", "desc": "학습기간 주간 수요 표준편차"},
    {"name": "sigma_L", "unit": "주", "desc": "실측 리드타임 표준편차"},
    {"name": "L_prime", "unit": "주", "desc": "리드타임 + 점검 1주"},
    {"name": "unit_cost", "unit": "통화/개", "desc": "단가 c"},
    {"name": "h", "unit": "1/년", "desc": "연 보유비율"},
    {"name": "order_cost", "unit": "통화/건", "desc": "발주 1건 비용 S_o"},
]

META = {
    "id": "SQ",
    "name_ko": "연속점검 (s,Q) 정책",
    "plain_ko": "재고가 정해진 선(재주문점) 아래로 내려가면 정해진 양을 주문해요",
    "name_en": "Continuous review (s,Q)",
    "summary": "재고포지션이 재주문점 s 이하로 떨어지면 고정 수량 Q(의 배수)를 주문한다.",
    "formula_latex": r"Q = \max(\mathrm{round}(\sqrt{2DS_o/H}),\,Q_{min}),\quad "
                     r"s = \mu L' + k\sqrt{L'\sigma^2 + \mu^2\sigma_L^2}",
    "inputs": _INPUTS,
    "knob": {"name": "k", "range": list(config.INV_K_RANGE), "desc": "안전계수"},
    "review_type": "continuous",
    "order_qty_rule": "공식: Q",
}


def compute(p: dict, knob: float) -> dict:
    """Q, s, 공식상 주문주기(Q/μ), 안전재고, 연 비용 근사를 계산한다 (순수 함수)."""
    mu, Lp = p["mu"], int(p["L_prime"])
    H = p["h"] * p["unit_cost"]
    eoq = eoq_raw(mu, p["unit_cost"], p["order_cost"], p["h"])
    sltd = sigma_ltd(p["sigma"], mu, Lp, p["sigma_L"])
    Q = max(int(round(eoq)), config.INV_Q_MIN)
    s = mu * Lp + knob * sltd
    floor_hit = round(eoq) < config.INV_Q_MIN
    safety = s - mu * Lp
    D = config.INV_WEEKS_PER_YEAR * mu
    return json_safe({
        "model": META["id"], "knob": knob, "s": s, "S": None, "Q": Q, "T": None,
        "sigma_ltd": sltd, "eoq_raw": eoq, "q_floor_hit": floor_hit,
        "order_qty": float(Q), "order_cycle_weeks": Q / mu if mu > 0 else None,
        "safety_stock": safety, "max_inventory": s + Q,
        "annual_cost_formula": H * (Q / 2 + safety) + p["order_cost"] * D / Q
    })


@dataclass
class SQ(ReorderPointNQ):
    name: ClassVar[str] = "SQ"

    @classmethod
    def fit(cls, params_row, train_series, knob, *, S_order=config.INV_S_ORDER, h=config.INV_HOLDING_RATE):
        r = compute(param_dict(params_row, S_order, h), knob)
        return cls(knob=knob, mu=params_row["mu_week"], L_prime=int(params_row["L_prime"]), s=r["s"], Q=r["Q"])

