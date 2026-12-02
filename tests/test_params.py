"""2단계 파라미터 테스트: 상수 수요의 mu·sigma, S 보정식 손계산, 실측 LT 주 변환과 누수 필터."""

import math

import numpy as np
import pandas as pd
import pytest

import config
from inventory import params

WEEKS = pd.date_range("2022-01-03", periods=10, freq="7D")


def make_hist(series: dict[tuple[str, str], list[int]]) -> pd.DataFrame:
    rows = [{"date": WEEKS[i], "part_id": pid, "site_id": sid, "consumption_qty": q}
            for (pid, sid), qs in series.items() for i, q in enumerate(qs)]
    return pd.DataFrame(rows)


PARTS = pd.DataFrame({
    "part_id": ["P1", "P2"],
    "unit_cost": [100.0, 50.0],
    "criticality_class": ["A", "C"],
    "lead_time_days": [8, 14],   # ceil(8/7)=2, ceil(14/7)=2
    "fixed_ordering_cost": [250.0, 0.0],   # ε는 FOC > 0인 부품이 있어야 정해짐
})


def test_constant_demand_has_zero_sigma_and_exact_mu() -> None:
    hist = make_hist({("P1", "S1"): [3] * 10, ("P2", "S1"): [7] * 10})
    p = params.build_params(hist, PARTS, lt_samples={}).set_index("part_id")
    assert p.loc["P1", "mu_week"] == 3.0
    assert p.loc["P1", "sigma_week"] == 0.0
    assert p.loc["P2", "mu_week"] == 7.0
    assert p.loc["P1", "D_annual"] == 156.0           # 52 × 3
    # 상수 수요 + 실측 LT 없음(sigma_L = 0)이면 sigma_LTD = 0
    assert p.loc["P1", "sigma_LTD"] == 0.0


def test_sigma_uses_ddof_1_and_other_columns() -> None:
    qs = [0, 2, 4, 0, 2, 4, 0, 2, 4, 2]
    hist = make_hist({("P1", "S1"): qs})
    p = params.build_params(hist, PARTS, lt_samples={"P1": [2, 3, 3, 4]}).iloc[0]
    assert p["sigma_week"] == pytest.approx(np.std(qs, ddof=1))
    assert p["target_fill"] == config.INV_TARGET_FILL["A"]
    assert p["L_weeks"] == 2 and p["L_prime"] == 3
    assert p["L_obs_mean"] == pytest.approx(3.0)
    sigma_l = np.std([2, 3, 3, 4], ddof=1)
    assert p["sigma_L"] == pytest.approx(sigma_l)
    expect = math.sqrt(3 * np.std(qs, ddof=1) ** 2 + np.mean(qs) ** 2 * sigma_l ** 2)
    assert p["sigma_LTD"] == pytest.approx(expect)


def test_s_calibration_matches_hand_calculation() -> None:
    # √(52·100) + √(104·50) = 2√5200,  (2√5200 / 10)² = 4·5200/100 = 208,  S = (0.2/2)·208 = 20.8
    s = params.calibrate_s_order(D=[52, 104], c=[100, 50], n_cur=10, h=0.20)
    assert s == pytest.approx(20.8)


def test_s_calibration_reproduces_current_order_count() -> None:
    """보정된 S로 EOQ 연간 발주 횟수 Σ√(D·h·c/(2S))를 계산하면 N_cur로 돌아와야 한다."""
    D, c, n_cur, h = np.array([30.0, 200.0, 5.0]), np.array([10.0, 2000.0, 75.0]), 40.0, 0.2
    s = params.calibrate_s_order(D, c, n_cur, h)
    assert np.sqrt(D * h * c / (2 * s)).sum() == pytest.approx(n_cur)


def test_lead_time_samples_ceil_weeks_and_no_leak() -> None:
    po = pd.DataFrame({
        "part_id": ["P1", "P1", "P1", "P2"],
        "order_date": pd.to_datetime(["2023-01-02", "2023-01-02", "2023-12-25", "2024-02-05"]),
        "receipt_date": pd.to_datetime(["2023-01-09", "2023-01-10", "2024-01-15", "2024-02-20"]),
    })
    # 7일 -> 1주, 8일 -> 2주, 입고가 2024년인 PO와 2024년 발주는 제외
    assert params.lead_time_samples(po, "2024-01-01") == {"P1": [1, 2]}
    # 누수 필터를 끄면 학습기간 발주는 입고 시점과 무관하게 포함 (21일 -> 3주)
    assert params.lead_time_samples(po, "2024-01-01", receipt_in_train=False) == {"P1": [1, 2, 3]}


def test_annual_po_count_counts_orders_placed_in_train() -> None:
    po = pd.DataFrame({"order_date": pd.to_datetime(["2022-03-07", "2023-06-05", "2023-12-25", "2024-01-01"])})
    assert params.annual_po_count(po, "2024-01-01", years=2.0) == 1.5
