"""6단계 테스트: 층화 표본, 절감률 계산, 타입 변화 손실의 부호와 제외 규칙."""

import pandas as pd
import pytest

from inventory import sensitivity as sv


def test_stratified_sample_keeps_type_ratio() -> None:
    params = pd.DataFrame({"part_id": [f"P{i:03d}" for i in range(100)], "site_id": "S1",
                           "demand_type": ["HighFOC_LowVar"] * 60 + ["LowFOC_HighVar"] * 40})
    s = sv.stratified_sample(params, 20)
    assert len(s) == 20 and (s["demand_type"] == "HighFOC_LowVar").sum() == 12
    assert len(sv.stratified_sample(params, 0)) == 100


def test_scenario_metrics_savings() -> None:
    items = pd.DataFrame({"method": ["single", "current", "proposed"] * 2,
                          "total_cost": [100, 200, 90, 100, 200, 90], "fill_rate": [.9] * 6,
                          "test_met": [True] * 6})
    m = sv.scenario_metrics(items)
    assert m["saving_vs_single_pct"] == pytest.approx(10.0)
    assert m["saving_vs_current_pct"] == pytest.approx(55.0)


def test_stability_losses_sign_and_exclusions() -> None:
    sims = pd.DataFrame([
        ("P1", "S1", "EOQ_ROP", 100.0, .95), ("P1", "S1", "sS", 120.0, .96),
        ("P2", "S1", "EOQ_ROP", 50.0, .95), ("P2", "S1", "sS", 40.0, .95),
        ("P3", "S1", "EOQ_ROP", 10.0, .95), ("P3", "S1", "sS", 10.0, .95),
    ], columns=["part_id", "site_id", "policy", "total_cost", "fill_rate"])
    types = pd.DataFrame({"part_id": ["P1", "P2", "P3", "P4"], "site_id": "S1",
                          "demand_type": ["HighFOC_LowVar", "HighFOC_HighVar", "HighFOC_LowVar", "HighFOC_LowVar"],
                          "demand_type_test": ["HighFOC_HighVar", "HighFOC_LowVar", "HighFOC_LowVar", "NoDemand"]})
    mapping = {"HighFOC_LowVar": "EOQ_ROP", "HighFOC_HighVar": "sS", "LowFOC_LowVar": "sS", "LowFOC_HighVar": "sS"}
    out = sv.stability_losses(sims, types, mapping, "m").set_index("part_id")
    assert list(out.index) == ["P1", "P2"]            # P3 타입 유지, P4 시험 NoDemand 제외
    assert out.loc["P1", "loss"] == -20.0             # 학습 타입 모델(EOQ) 100 − 시험 타입 모델(sS) 120
    assert out.loc["P2", "loss"] == -10.0             # sS 40 − EOQ 50
    same = sv.stability_losses(sims, types, {k: "sS" for k in mapping}, "all sS")
    assert (same["loss"] == 0).all()                  # 모든 타입이 같은 모델이면 손실 0
    s = sv.stability_summary(pd.concat([out.reset_index(), same]))
    assert s.set_index("mapping").loc["all sS", "n_model_differs"] == 0
