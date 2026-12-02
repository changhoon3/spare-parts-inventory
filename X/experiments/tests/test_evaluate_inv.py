"""5단계 평가 테스트: 방식 조립(oracle 규칙), 누수 없음(fit은 학습 수요), Wilcoxon 짝, 최종 정책표."""

import numpy as np
import pandas as pd
import pytest

from inventory import evaluate_inv as ev

POLS = ["EOQ_ROP", "sS", "BaseStock", "RS_Newsvendor", "CurrentRule"]


def sims_frame(rows: list[tuple]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["part_id", "site_id", "demand_type", "policy", "total_cost", "fill_rate"])
    df["target_fill"] = 0.95
    df["criticality_class"] = "B"
    df["test_met"] = df["fill_rate"] >= df["target_fill"]
    return df


def test_assemble_methods_and_oracle_rule() -> None:
    rows = []
    # P1: sS 최저비용이지만 미달 → oracle은 만족한 것 중 최저(RS_Newsvendor)
    for pol, cost, fill in zip(POLS, [100, 50, 300, 80, 10], [.96, .90, .99, .97, .99]):
        rows.append(("P1", "S1", "HighFOC_LowVar", pol, cost, fill))
    # P2: 후보 모두 미달 → fill 최고(BaseStock), CurrentRule은 후보 아님
    for pol, cost, fill in zip(POLS, [100, 90, 300, 80, 10], [.90, .91, .94, .93, .99]):
        rows.append(("P2", "S1", "LowFOC_HighVar", pol, cost, fill))
    items = ev.assemble_methods(sims_frame(rows), {"HighFOC_LowVar": "EOQ_ROP", "LowFOC_HighVar": "sS"})
    pick = items.set_index(["part_id", "method"])["policy"]
    assert pick[("P1", "single")] == "EOQ_ROP" and pick[("P1", "current")] == "CurrentRule"
    assert pick[("P1", "proposed")] == "EOQ_ROP" and pick[("P2", "proposed")] == "sS"
    assert pick[("P1", "oracle")] == "RS_Newsvendor"
    assert pick[("P2", "oracle")] == "BaseStock"
    assert len(items) == 2 * 4


def test_simulate_test_fits_on_training_demand_only() -> None:
    """BaseStock의 S는 학습 수요의 분위수여야 하고, 시험 수요를 바꿔도 정책 파라미터는 그대로다."""
    params = pd.DataFrame([{"part_id": "P1", "site_id": "S1", "demand_type": "LowFOC_LowVar",
                            "criticality_class": "B", "target_fill": 0.95, "mu_week": 2.0, "sigma_week": 1.0,
                            "unit_cost": 100.0, "L_weeks": 2, "L_prime": 3}])
    idx = pd.MultiIndex.from_tuples([("P1", "S1")])
    train = pd.DataFrame([[2] * 104], index=idx)
    tuned = pd.DataFrame([{"part_id": "P1", "site_id": "S1", "policy": p, "knob": 0.9 if p in
                           ("BaseStock", "RS_Newsvendor") else 1.0} for p in POLS])
    a = ev.simulate_test(params, train, pd.DataFrame([[0] * 52], index=idx), tuned)
    b = ev.simulate_test(params, train, pd.DataFrame([[50] * 52], index=idx), tuned)
    cols = ["policy", "knob", "s", "S", "Q", "R"]
    pd.testing.assert_frame_equal(a[cols], b[cols])
    assert a.set_index("policy").loc["BaseStock", "S"] == 6.0      # 학습 3주 누적 = 2·3
    assert (b["fill_rate"] < a["fill_rate"]).all()                   # 시험 수요는 시뮬레이션에만 반영


def test_paired_test_direction_and_subset() -> None:
    rows = []
    rng = np.random.default_rng(0)
    for i in range(30):
        base = 100 + rng.normal(0, 5)
        for m, cost, met in (("single", base, True), ("current", base * 1.3, True),
                             ("proposed", base * 0.9, i % 3 != 0), ("oracle", base * 0.85, True)):
            rows.append({"part_id": f"P{i}", "site_id": "S1", "method": m, "total_cost": cost, "test_met": met})
    items = pd.DataFrame(rows)
    r = ev.paired_test(items, "proposed", "single")
    assert r["n_pairs"] == 30 and r["median_diff"] < 0 and r["p_value"] < 0.001 and r["share_a_cheaper"] == 1.0
    r2 = ev.paired_test(items, "proposed", "single", only_both_met=True)
    assert r2["n_pairs"] == 20


def test_final_policy_uses_training_values() -> None:
    params = pd.DataFrame({"part_id": ["P1", "P2"], "site_id": ["S1", "S1"], "demand_type": ["HighFOC_LowVar", "LowFOC_HighVar"]})
    tuned = pd.DataFrame([
        {"part_id": "P1", "site_id": "S1", "demand_type": "HighFOC_LowVar", "policy": "sS", "knob": 1.2, "met": True,
         "out_order_cycle_weeks": 5.0, "out_order_qty": 7.0, "out_s": 3.5, "out_S": 10.5, "out_safety_stock": 1.0},
        {"part_id": "P1", "site_id": "S1", "demand_type": "HighFOC_LowVar", "policy": "EOQ_ROP", "knob": 0.5, "met": True,
         "out_order_cycle_weeks": 9.0, "out_order_qty": 9.0, "out_s": 2.0, "out_S": np.nan, "out_safety_stock": 0.1},
        {"part_id": "P2", "site_id": "S1", "demand_type": "LowFOC_HighVar", "policy": "RS_Newsvendor", "knob": 0.9,
         "met": False, "out_order_cycle_weeks": 4.0, "out_order_qty": 6.0, "out_s": np.nan, "out_S": 12.0,
         "out_safety_stock": 2.0},
    ])
    fp = ev.final_policy(params, tuned, {"HighFOC_LowVar": "sS", "LowFOC_HighVar": "RS_Newsvendor"}).set_index("part_id")
    assert list(fp.columns[:8]) == ["site_id", "demand_type", "model", "주문주기_주", "주문량", "재주문점_s",
                                    "목표재고_S", "안전재고"]
    assert fp.loc["P1", "model"] == "sS" and fp.loc["P1", "목표재고_S"] == 10.5
    assert fp.loc["P2", "주문주기_주"] == 4.0 and pd.isna(fp.loc["P2", "재주문점_s"])
