"""정책·시뮬레이터(계산 엔진) 테스트."""

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest

from inventory import policies as P
from inventory.simulate import make_lead_time_sampler, simulate, simulate_test


def row(**kw) -> dict:
    base = {"part_id": "P1", "site_id": "S1", "mu_week": 10.0, "sigma_week": 0.0,
            "unit_cost": 1.0, "L_weeks": 0, "L_prime": 1}
    base.update(kw)
    return base


def test_eoq_rop_cost_close_to_eoq_formula() -> None:
    """매주 수요 10, L = 0, 안전재고 0(k = 0) → 연간 비용이 √(2·D·S·h·c)에 가깝다."""
    mu, c, h = 10.0, 1.0, 0.2
    D = 52 * mu
    S_order = 200 ** 2 * h * c / (2 * D)               # Q_eoq = 200이 되도록
    years = 10
    demand = [10] * (52 * years)
    pol = P.EOQ_ROP.fit(row(), np.array(demand), knob=0.0, S_order=S_order, h=h)
    assert pol.Q == 200 and pol.s == pytest.approx(10.0)
    res = simulate(pol, demand, make_lead_time_sampler(0, len(demand)), c, h, S_order)
    formula = math.sqrt(2 * D * S_order * h * c) * years
    # 주말 재고로 보유비용을 세므로 평균 재고가 (Q + μ)/2 → 보유비용 +5%, 총비용 약 +2.5%
    assert res.total_cost == pytest.approx(formula, rel=0.05)
    assert res.fill_rate == 1.0


@dataclass
class _Logged(P.BaseStock):
    """decide 결과를 기록하는 BaseStock."""
    name: ClassVar[str] = "LoggedBaseStock"

    def __post_init__(self) -> None:
        self.log: list[int] = []

    def decide(self, t: int, ip: float) -> int:
        q = super().decide(t, ip)
        self.log.append(q)
        return q


def test_base_stock_orders_last_week_demand() -> None:
    rng = np.random.default_rng(0)
    demand = rng.integers(0, 6, size=40).tolist()
    pol = _Logged(mu=2.5, L_prime=3, S=30.0, R=1)
    simulate(pol, demand, make_lead_time_sampler(2, len(demand)), c=1.0)
    # 매주 점검 시점의 주문량 = 그 주(다음 주 입장에서 직전 주) 수요
    assert pol.log == demand


def test_huge_target_gives_full_fill_rate() -> None:
    demand = np.random.default_rng(1).integers(0, 20, size=104).tolist()
    pol = P.BaseStock(mu=10, L_prime=5, S=10_000.0)
    res = simulate(pol, demand, make_lead_time_sampler(4, len(demand)), c=1.0)
    assert res.fill_rate == 1.0 and res.stockout_weeks == 0
    pol2 = P.EOQ_ROP.fit(row(sigma_week=5.0, L_weeks=4, L_prime=5), np.array(demand), knob=1000.0)
    assert simulate(pol2, demand, make_lead_time_sampler(4, len(demand)), c=1.0).fill_rate == 1.0


def test_same_seed_same_result() -> None:
    rng = np.random.default_rng(2)
    series = rng.integers(0, 8, size=104)
    r = row(mu_week=float(series.mean()), sigma_week=float(series.std(ddof=1)), unit_cost=50.0,
            L_weeks=3, L_prime=4)
    knobs = {"EOQ_ROP": 1.0, "sS": 1.0, "BaseStock": 0.9, "RS_Newsvendor": 0.9, "LastYearCopy": 0.0}
    samples = [2, 3, 3, 4, 5, 6]

    def run() -> list:
        sampler = make_lead_time_sampler(3, len(series), samples, seed=7)
        return [simulate(P.fit_policy(n, r, series, k), series, sampler, 50.0) for n, k in knobs.items()]
    assert run() == run()
    # 같은 seed면 정책과 무관하게 t주 주문의 리드타임이 같다
    s1 = make_lead_time_sampler(3, 104, samples, seed=11)
    s2 = make_lead_time_sampler(3, 104, samples, seed=11)
    assert [s1(t) for t in range(104)] == [s2(t) for t in range(104)]
    s3 = make_lead_time_sampler(3, 104, samples, seed=12)
    assert [s1(t) for t in range(104)] != [s3(t) for t in range(104)]


@dataclass
class _OneOrder(P.Policy):
    """초기 재고 0, 0주에 5개 한 번만 주문."""
    name: ClassVar[str] = "OneOrder"

    def decide(self, t: int, ip: float) -> int:
        return 5 if t == 0 else 0

    def max_inventory(self) -> float:
        return 0.0


def test_backorder_filled_first_by_next_arrival() -> None:
    # 0주: 재고 0, 수요 3 → backorder 3, 5개 주문(L = 0 → 1주 시작 도착)
    # 1주: 도착 5 → backorder 3 먼저 → 보유 2 → 수요 1 즉시 충족 → 주말 1
    c, h = 52.0, 1.0                                   # 주당 보유비용 = 보유 × 1
    res = simulate(_OneOrder(), [3, 1], make_lead_time_sampler(0, 2), c=c, h=h, S_order=0.0)
    assert res.end_backorder == 0
    assert res.fill_rate == pytest.approx(1 / 4)       # 즉시 충족 1 / 전체 수요 4
    assert res.holding_cost == pytest.approx(0 + 1)    # 주말 보유 0, 1
    assert res.stockout_weeks == 1


def test_eoq_rop_orders_multiple_of_q() -> None:
    pol = P.EOQ_ROP(s=20.0, Q=7)
    assert pol.decide(0, 21) == 0
    assert pol.decide(0, 20) == 7          # IP ≤ s → 20 + 7 > 20
    assert pol.decide(0, -10) == 35        # -10 + 35 = 25 > 20, -10 + 28 = 18 ≤ 20


def test_rs_orders_only_every_r_weeks_and_fit() -> None:
    series = np.array([2, 0, 4, 1, 3, 0, 2, 5] * 13)
    r = row(mu_week=float(series.mean()), unit_cost=10.0, L_weeks=2, L_prime=3)
    pol = P.RS_Newsvendor.fit(r, series, knob=0.9, S_order=50.0, h=0.2)
    assert pol.R == max(1, round(pol.Q / r["mu_week"]))
    assert pol.S == P.rolling_sum_quantile(series, pol.R + 2, 0.9)
    assert [pol.decide(t, -1e9) > 0 for t in range(2 * pol.R)] == [t % pol.R == 0 for t in range(2 * pol.R)]


def test_rolling_sum_quantile_is_empirical() -> None:
    x = np.array([1, 2, 3, 4, 5])
    # 2주 합: 3, 5, 7, 9 → 경험분포 50% 분위수 = 5, 100% = 9
    assert P.rolling_sum_quantile(x, 2, 0.5) == 5
    assert P.rolling_sum_quantile(x, 2, 1.0) == 9


def test_simulate_test_fits_on_training_demand_only() -> None:
    """BaseStock의 S는 학습 수요의 분위수여야 하고, 시험 수요를 바꿔도 정책 파라미터는 그대로다."""
    pols = ["EOQ_ROP", "sS", "BaseStock", "RS_Newsvendor", "LastYearCopy"]
    params = pd.DataFrame([{"part_id": "P1", "site_id": "S1", "demand_type": "LowFOC_LowVar",
                            "criticality_class": "B", "target_fill": 0.95, "mu_week": 2.0, "sigma_week": 1.0,
                            "unit_cost": 100.0, "L_weeks": 2, "L_prime": 3}])
    idx = pd.MultiIndex.from_tuples([("P1", "S1")])
    train = pd.DataFrame([[2] * 104], index=idx)
    tuned = pd.DataFrame([{"part_id": "P1", "site_id": "S1", "policy": p, "knob": 0.9 if p in
                           ("BaseStock", "RS_Newsvendor") else 1.0} for p in pols])
    a = simulate_test(params, train, pd.DataFrame([[0] * 52], index=idx), tuned)
    b = simulate_test(params, train, pd.DataFrame([[50] * 52], index=idx), tuned)
    cols = ["policy", "knob", "s", "S", "Q", "R"]
    pd.testing.assert_frame_equal(a[cols], b[cols])
    assert a.set_index("policy").loc["BaseStock", "S"] == 6.0      # 학습 3주 누적 = 2·3
    assert (b["fill_rate"] < a["fill_rate"]).all()                   # 시험 수요는 시뮬레이션에만 반영


def test_last_year_copy_orders_copied_demand_over_protection_period() -> None:
    """작년 그대로: 학습 마지막 52주를 복사, t주 목표 = t+1 ~ t+1+L주 예측 합, 초기 재고 = 0 ~ L주 합."""
    train = np.r_[np.full(10, 99), np.arange(52)]          # 앞 10주는 버려짐
    pol = P.LastYearCopy.fit(row(mu_week=25.5, L_weeks=1, L_prime=2), train, knob=3.0)
    assert pol.max_inventory() == 0 + 1
    assert pol.decide(0, 0) == 1 + 2 and pol.decide(0, 10) == 0
    assert pol.decide(50, 0) == 51 + 0                       # 52주를 넘으면 처음으로 돌아감
