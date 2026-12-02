"""비용 모델 테스트 (README '비용 파라미터 설정 근거'): 단가 1,000,000원 기준 손계산, 부호 규칙, 시뮬레이터 연결."""

import numpy as np
import pytest

import config
from inventory import cost_model as cm
from inventory.policies import fit_policy
from inventory.simulate import make_lead_time_sampler, simulate

C = 1_000_000.0


def test_config_holding_rate_matches_components() -> None:
    assert sum(config.INV_HOLDING_COMPONENTS.values()) == pytest.approx(0.155)   # 15.5% → 15% 반올림
    assert config.INV_HOLDING_RATE == 0.15 and config.INV_WEEKS_PER_YEAR == 52


def test_holding_cost_per_week() -> None:
    assert cm.holding_cost_per_week(C) == pytest.approx(2884.615384, abs=0.01)     # 0.15 × 100만 / 52


@pytest.mark.parametrize("alpha,mult,b", [(0.95, 19.0, 54807.69), (0.90, 9.0, 25961.54), (0.85, 5.6667, 16346.15)])
def test_shortage_multiplier_and_cost(alpha: float, mult: float, b: float) -> None:
    assert cm.shortage_multiplier(alpha) == pytest.approx(mult, abs=1e-4)
    assert cm.shortage_cost_per_week(C, None, alpha=alpha) == pytest.approx(b, abs=0.01)


def test_shortage_three_units_two_weeks() -> None:
    week = cm.weekly_cost(C, None, -3, 0, 0.0, alpha=0.95)
    assert week[2] * 2 == pytest.approx(328846.15, abs=0.01)                        # 3개 × 2주 × 54,807.69


def test_sign_rules_and_order_cost() -> None:
    h, o, s = cm.weekly_cost(C, "B", 5, 1, 300.0)
    assert h == pytest.approx(5 * cm.holding_cost_per_week(C)) and o == 300.0 and s == 0.0
    h, o, s = cm.weekly_cost(C, "B", -2, 0, 300.0)
    assert h == 0.0 and o == 0.0 and s > 0
    assert cm.weekly_cost(C, "B", 0, 0, 300.0) == (0.0, 0.0, 0.0)


def test_criticality_uses_target_fill_and_default() -> None:
    assert cm.service_level("A") == config.INV_TARGET_FILL["A"]
    assert cm.service_level(None) == cm.service_level("Z") == config.INV_DEFAULT_SERVICE_LEVEL
    assert cm.shortage_cost_per_week(C, "A") == pytest.approx(
        config.INV_TARGET_FILL["A"] / (1 - config.INV_TARGET_FILL["A"]) * cm.holding_cost_per_week(C))


@pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1, 1.5])
def test_alpha_out_of_range_raises(alpha: float) -> None:
    with pytest.raises(ValueError):
        cm.shortage_multiplier(alpha)


def test_simulator_weekly_costs_match_aggregate() -> None:
    """매주 weekly_cost를 더한 값 = 보관비·주문비 기존 합계, 품절비 = 미충족 개·주 × b."""
    row = {"mu_week": 3.0, "sigma_week": 1.0, "unit_cost": 1000.0, "L_weeks": 2, "L_prime": 3}
    demand = np.array([3, 9, 0, 7, 8, 1, 6, 9, 2, 3] * 5)
    pol = fit_policy("sS", row, demand, 0.0, S_order=50.0, h=0.15)
    sampler = make_lead_time_sampler(2, len(demand))
    base = simulate(pol, demand, sampler, 1000.0, 0.15, 50.0)
    full = simulate(pol, demand, sampler, 1000.0, 0.15, 50.0, criticality="B")
    assert full.holding_cost == pytest.approx(base.holding_cost) and full.ordering_cost == pytest.approx(base.ordering_cost)
    assert base.shortage_cost == 0.0 and full.backorder_unit_weeks > 0
    assert full.shortage_cost == pytest.approx(full.backorder_unit_weeks * cm.shortage_cost_per_week(1000.0, "B"))
    assert full.total_cost == pytest.approx(full.holding_cost + full.ordering_cost + full.shortage_cost)
    assert full.cycle_service_level == pytest.approx(1 - full.stockout_weeks / len(demand))
