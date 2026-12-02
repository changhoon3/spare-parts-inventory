"""재고 비용: 보관비 + 주문비 + 품절비 (README '비용 파라미터 설정 근거', 출처 [S#]).

- 주당 보관비 h = 연 보관비율 × 단가 / 52 [S1][S2][S3]
- 품절비 b = α/(1−α) × h (미충족 1개 × 1주당). Base stock 최적 조건 α = b/(b+h)를 거꾸로 푼 값 [S5][S6][S7]
- 미충족 수요는 backorder(이월): 못 채운 수량이 남아 있는 주마다 품절비를 부과한다 (config.INV_UNMET_DEMAND).
- 주문비는 기존 로직 그대로: 주문한 주에 발주 1건 비용(부품별 fixed_ordering_cost 등)을 더한다.
"""

from typing import Optional

import config


def holding_cost_per_week(unit_cost: float, holding_rate: Optional[float] = None) -> float:
    """1개를 1주 보관하는 비용 = 연 보관비율 × 단가 / 52."""
    rate = config.INV_HOLDING_RATE if holding_rate is None else holding_rate
    return rate * unit_cost / config.INV_WEEKS_PER_YEAR


def shortage_multiplier(alpha: float) -> float:
    """품절비 배수 α/(1−α). α는 목표 서비스수준(0 < α < 1)."""
    if not 0 < alpha < 1:
        raise ValueError(f"목표 서비스수준 alpha는 0과 1 사이여야 합니다: {alpha}")
    return alpha / (1 - alpha)


def service_level(criticality: Optional[str]) -> float:
    """중요도 → 목표 서비스수준. 없거나 모르는 값이면 INV_DEFAULT_SERVICE_LEVEL."""
    if isinstance(criticality, str) and criticality in config.INV_TARGET_FILL:
        return config.INV_TARGET_FILL[criticality]
    return config.INV_DEFAULT_SERVICE_LEVEL


def shortage_cost_per_week(unit_cost: float, criticality: Optional[str], *, holding_rate: Optional[float] = None,
                           alpha: Optional[float] = None) -> float:
    """미충족 1개 × 1주당 품절비 b = α/(1−α) × 주당 보관비. alpha를 주면 중요도 대신 그 값을 쓴다."""
    a = service_level(criticality) if alpha is None else alpha
    return shortage_multiplier(a) * holding_cost_per_week(unit_cost, holding_rate)


def weekly_cost(unit_cost: float, criticality: Optional[str], net_inventory: float, ordered: int, order_cost: float,
                *, holding_rate: Optional[float] = None, alpha: Optional[float] = None) -> tuple[float, float, float]:
    """한 주의 (보관비, 주문비, 품절비).

    net_inventory = 주말 보유재고 − 미충족(backorder) 수량. 양수면 보관비만, 음수면 품절비만 생긴다.
    ordered = 이번 주 주문 건수(0 또는 1). 주문비 = 건수 × 발주 1건 비용 (기존 로직 그대로).
    """
    h = holding_cost_per_week(unit_cost, holding_rate)
    holding = h * max(net_inventory, 0)
    shortage = 0.0
    if net_inventory < 0:
        shortage = shortage_cost_per_week(unit_cost, criticality, holding_rate=holding_rate, alpha=alpha) * -net_inventory
    return holding, ordered * order_cost, shortage
