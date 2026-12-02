"""4단계 튜닝·선정 테스트: 이분탐색 최소성, unmet 처리, 승자·타입 모델 규칙, 덮어쓰기 보호."""

import numpy as np
import pandas as pd
import pytest

import config
from inventory import select
from inventory.policies import fit_policy
from inventory.simulate import make_lead_time_sampler, simulate


def make_row(**kw) -> dict:
    rng = np.random.default_rng(3)
    series = rng.integers(0, 7, size=104)
    row = {"part_id": "P1", "site_id": "S1", "demand_type": "HighFOC_LowVar", "criticality_class": "B",
           "target_fill": 0.95, "mu_week": float(series.mean()), "sigma_week": float(series.std(ddof=1)),
           "unit_cost": 200.0, "L_weeks": 3, "L_prime": 4}
    row.update(kw)
    return row, series


def fill_at(policy: str, row: dict, series: np.ndarray, knob: float) -> float:
    pol = fit_policy(policy, row, series, knob)
    return simulate(pol, series, make_lead_time_sampler(row["L_weeks"], len(series)), row["unit_cost"]).fill_rate


@pytest.mark.parametrize("policy", ["EOQ_ROP", "sS", "BaseStock", "RS_Newsvendor"])
def test_bisection_returns_minimal_knob(policy: str) -> None:
    row, series = make_row()
    sampler = make_lead_time_sampler(row["L_weeks"], len(series))
    r = select.tune_knob(policy, row, series, sampler, target=0.95)
    _, lo, hi, tol = select.knob_range(policy)
    assert r["met"] and r["fill_rate"] >= 0.95
    assert r["fill_rate"] == fill_at(policy, row, series, r["knob"])
    if r["knob"] > lo:
        assert fill_at(policy, row, series, max(lo, r["knob"] - tol)) < 0.95   # 허용오차만큼 낮추면 미달
    assert r["n_sims"] <= 2 + int(np.ceil(np.log2((hi - lo) / tol))) + 1    # 그리드 전수가 아님


def test_unreachable_target_gives_max_knob_and_unmet() -> None:
    row, series = make_row()
    sampler = make_lead_time_sampler(row["L_weeks"], len(series))
    r = select.tune_knob("EOQ_ROP", row, series, sampler, target=1.01)
    assert r["met"] is False and r["knob"] == select.knob_range("EOQ_ROP")[2] and r["n_sims"] == 1


def test_target_met_at_lower_bound_returns_lower_bound() -> None:
    row, series = make_row()
    sampler = make_lead_time_sampler(row["L_weeks"], len(series))
    r = select.tune_knob("BaseStock", row, series, sampler, target=0.0)
    assert r["met"] and r["knob"] == select.knob_range("BaseStock")[1]


def _tuned(rows: list[tuple]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["part_id", "site_id", "demand_type", "policy", "total_cost", "met", "fill_rate"])


def test_winner_is_cheapest_among_met_candidates() -> None:
    tuned = _tuned([
        ("P1", "S1", "HighFOC_LowVar", "EOQ_ROP", 100, True, .96), ("P1", "S1", "HighFOC_LowVar", "sS", 90, False, .90),
        ("P1", "S1", "HighFOC_LowVar", "BaseStock", 120, True, .97), ("P1", "S1", "HighFOC_LowVar", "RS_Newsvendor", 110, True, .95),
        ("P2", "S1", "HighFOC_LowVar", "EOQ_ROP", 50, False, .5), ("P2", "S1", "HighFOC_LowVar", "sS", 50, False, .5),
        ("P2", "S1", "HighFOC_LowVar", "BaseStock", 50, False, .5), ("P2", "S1", "HighFOC_LowVar", "RS_Newsvendor", 50, False, .5),
    ])
    w = select.pick_winners(tuned).set_index("part_id")
    assert w.loc["P1", "winner"] == "EOQ_ROP"          # sS가 더 싸지만 미달
    assert not w.loc["P1", "all_met"]
    assert pd.isna(w.loc["P2", "winner"]) and w.loc["P2", "n_met"] == 0


def test_type_model_uses_common_set_mean_cost() -> None:
    # 가설 모델이 sS가 아닌 타입을 config에서 고른다 (라벨 하드코딩 없이)
    typ, hyp = next((t, h) for t, h in config.INV_HYPOTHESIS_POLICY.items() if h != "sS")
    rows = []
    costs = {"P1": (10, 12, 30, 20), "P2": (14, 11, 30, 20), "P3": (1, 50, 1, 1)}   # P3은 sS 미달 → 공통 집합 제외
    for pid, cs in costs.items():
        for pol, c in zip(["EOQ_ROP", "sS", "BaseStock", "RS_Newsvendor"], cs):
            rows.append((pid, "S1", typ, pol, c, not (pid == "P3" and pol == "sS"), .95))
    tuned = _tuned(rows)
    w = select.pick_winners(tuned)
    m = select.type_model_map(select.type_summary(tuned, w))[typ]
    assert m["n_common"] == 2
    assert m["model"] == "sS"                          # 공통 집합 평균: EOQ 12, sS 11.5
    assert m["matches_hypothesis"] is False and m["hypothesis"] == hyp


def test_save_selection_refuses_overwrite(tmp_path) -> None:
    empty = pd.DataFrame({"a": [1]})
    select.save_selection(tmp_path, empty, empty, empty, {}, {})
    with pytest.raises(FileExistsError):
        select.save_selection(tmp_path, empty, empty, empty, {}, {})
    select.save_selection(tmp_path, empty, empty, empty, {}, {}, overwrite=True)
