"""안전재고 기준재고(Safety Base Stock) 정책 (R = 1).  매주 목표재고 S까지 주문.

정규분포 + 비용 비율(임계비율)로 안전재고를 정한다 — 시뮬레이션 튜닝 없음.
1. 임계비율 CR = p / (p + h)        (p = 품절 1개·1주 비용, h = 보관 1개·1주 비용, cost_model과 같은 값)
   penalty_unit = "per_unit"(결품 1개당 1회)이면 CR = 1 − h·R / p
2. z = Φ⁻¹(CR),  z < 0이면 0으로 막고 z_clamped 표시 (음수 안전재고 금지)
3. 보호기간 T = R + L = L',  SS = z · σ · √T   (use_lt_variability면 σ√T 대신 σ_T = √(T·σ² + μ²·σ_L²))
4. S = μ·T + SS,  S·SS는 정수로 올림
5. 매주 q = max(0, S − IP),  IP = 보유 + 주문 중 − backorder
σ = 0이거나 학습기간 수요 > 0인 주가 INV_SSBS_MIN_WEEKS 미만이면 SS = 0, low_data 표시.

분석적 기대비용 (R = 1, 기말 정산): G(z) = φ(z) − z·(1 − Φ(z)),
E[B] = σ√T·G(z), E[I] = SS + σ√T·G(z), 주당 C = K/R + h·E[I] + p·E[B].
z가 최적(Φ(z) = CR)이면 C = K/R + (h+p)·σ√T·φ(z) (테스트로 검산).
손잡이 = CR. planner는 이 모델의 손잡이를 이분탐색하지 않고 fixed_knob(비용 비율)으로 정한다.
"""

import math
from dataclasses import dataclass
from typing import Any, ClassVar, Mapping, Optional

from scipy.stats import norm

import config
from inventory import cost_model
from inventory.models.base import Policy, eoq_raw, json_safe, param_dict, sigma_ltd

META = {
    "id": "SafetyBaseStock",
    "name_ko": "안전재고 기준재고(Base Stock) 정책",
    "plain_ko": "매주 쓴 만큼 다시 채우되, 품절비와 보관비의 비율로 정한 안전재고를 얹어 둬요",
    "name_en": "Base stock with cost-ratio safety stock",
    "summary": "매주 점검해 S = μT + z·σ√T까지 채워 주문한다. z = Φ⁻¹(p/(p+h)) (주문주기 1주).",
    "formula_latex": r"z = \Phi^{-1}\!\left(\frac{p}{p+h}\right),\quad SS = z\,\sigma\sqrt{T},\quad "
                     r"S = \mu T + SS,\quad \text{order} = S - IP \ \text{every week}",
    "inputs": [
        {"name": "mu", "unit": "개/주", "desc": "학습기간 주간 수요 평균"},
        {"name": "sigma", "unit": "개/주", "desc": "학습기간 주간 수요 표준편차"},
        {"name": "sigma_L", "unit": "주", "desc": "실측 리드타임 표준편차 (use_lt_variability일 때)"},
        {"name": "L_prime", "unit": "주", "desc": "보호기간 T = 점검 1주 + 리드타임"},
        {"name": "unit_cost", "unit": "통화/개", "desc": "단가 c"},
        {"name": "h", "unit": "1/년", "desc": "연 보유비율"},
        {"name": "order_cost", "unit": "통화/건", "desc": "발주 1건 비용 K"},
        {"name": "shortage_per_week", "unit": "통화/개·주", "desc": "품절비 p (cost_model, 기대비용 계산용)"},
    ],
    "knob": {"name": "cr", "range": [0.0, 1.0], "desc": "임계비율 p/(p+h) — 비용에서 계산, 튜닝 안 함"},
    "review_type": "periodic",
    "order_qty_rule": "공식: μ (매주 지난주 수요만큼 보충)",
}
REVIEW_WEEKS = 1   # R


def critical_ratio(unit_cost: float, alpha: float, h: float = config.INV_HOLDING_RATE,
                   penalty_unit: str = config.INV_SSBS_PENALTY_UNIT) -> float:
    """CR. p·h는 cost_model의 주당 품절비·보관비 (p = α/(1−α)·h이므로 per_unit_period면 CR = α)."""
    hw = cost_model.holding_cost_per_week(unit_cost, h)
    p = cost_model.shortage_cost_per_week(unit_cost, None, holding_rate=h, alpha=alpha)
    if penalty_unit == "per_unit_period":
        return p / (p + hw)
    if penalty_unit == "per_unit":
        return 1 - hw * REVIEW_WEEKS / p
    raise ValueError(f"penalty_unit은 'per_unit_period' 또는 'per_unit': {penalty_unit}")


def loss_function(z: float) -> float:
    """표준정규 손실함수 G(z) = φ(z) − z·(1 − Φ(z))."""
    return float(norm.pdf(z) - z * norm.sf(z))


def compute(p: dict, knob: float) -> dict:
    """S, SS, z, 공식상 주문량(μ)·주기(1주), 분석적 기대비용(연)을 계산한다 (순수 함수). knob = CR."""
    mu, sigma, T = p["mu"], p["sigma"], int(p["L_prime"])
    use_lt = p.get("use_lt_variability", config.INV_SSBS_USE_LT_VARIABILITY)
    spread = sigma_ltd(sigma, mu, T, p.get("sigma_L", 0.0) or 0.0) if use_lt else sigma * math.sqrt(T)
    z_raw = float(norm.ppf(min(max(knob, 1e-12), 1 - 1e-12)))
    z = max(z_raw, 0.0)
    series = p.get("train_series")
    n_demand_weeks = int(sum(1 for d in series if d > 0)) if series is not None else None
    low_data = sigma <= 0 or (n_demand_weeks is not None and n_demand_weeks < config.INV_SSBS_MIN_WEEKS)
    ss_raw = 0.0 if low_data else z * spread
    SS = math.ceil(ss_raw)
    S = math.ceil(mu * T + ss_raw)
    # 분석적 기대비용 (주당, 올림 전 값). h_w·p_w = 1개·1주 보관비·품절비
    H = p["h"] * p["unit_cost"]
    h_w = H / config.INV_WEEKS_PER_YEAR
    p_w = p.get("shortage_per_week")
    eb = spread * loss_function(z)
    ei = ss_raw + eb
    weekly = (p["order_cost"] / REVIEW_WEEKS + h_w * ei + p_w * eb) if p_w is not None else None
    eoq = eoq_raw(mu, p["unit_cost"], p["order_cost"], p["h"])
    return json_safe({
        "model": META["id"], "knob": knob, "s": None, "S": S, "Q": None, "T": REVIEW_WEEKS,
        "z": z, "z_clamped": z_raw < 0, "low_data": bool(low_data), "sigma_T": spread,
        "expected_backorder": eb, "expected_on_hand": ei, "expected_weekly_cost": weekly,
        "eoq_raw": eoq, "q_floor_hit": round(eoq) < config.INV_Q_MIN,
        "order_qty": mu, "order_cycle_weeks": 1.0,
        "safety_stock": SS, "max_inventory": S,
        "annual_cost_formula": weekly * config.INV_WEEKS_PER_YEAR if weekly is not None else None,
    })


@dataclass
class SafetyBaseStock(Policy):
    """R = 1: S = μT + z·σ√T, z = Φ⁻¹(CR). 매주 S − IP 주문."""
    name: ClassVar[str] = "SafetyBaseStock"
    knob_name: ClassVar[str] = "cr"

    @classmethod
    def fixed_knob(cls, row: Mapping[str, Any], target: float, h: float) -> Optional[float]:
        """손잡이를 튜닝하지 않고 비용 비율로 정한다 (planner가 호출)."""
        return critical_ratio(float(row["unit_cost"]), target, h)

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
