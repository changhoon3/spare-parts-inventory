"""stockpyl 이식 검증: 공식 문서 예제 값과 일치, 모델 stockpyl 방식의 성질, heuristic과의 관계."""

import json
import math

import numpy as np
import pytest

import config
from inventory.models import POLICY_CLASSES, get_model, methods_of, policy_name
from inventory.models import stockpyl_port as sp
from inventory.models.base import param_dict
from inventory.policies import POLICIES

# ---------------- stockpyl 문서 예제 (Fundamentals of Supply Chain Theory, 2nd ed.) ----------------


def test_rq_loss_function_approximation_matches_stockpyl_example() -> None:
    r, Q = sp.r_q_loss_function_approximation(0.225, 7.5, 8, 1300, 150, 1 / 12)
    assert r == pytest.approx(126.8670634479628, abs=1e-6)
    assert Q == pytest.approx(328.4491421980451, abs=1e-6)


def test_rq_optimal_r_for_q_matches_stockpyl_example() -> None:
    assert sp.r_q_optimal_r_for_q(300, 0.225, 7.5, 1300, 150, 1 / 12) == pytest.approx(129.4272799263067, abs=1e-6)


def test_ss_power_approximation_matches_stockpyl_example() -> None:
    s, S = sp.s_s_power_approximation(0.18, 0.70, 2.5, 50, 8)
    assert s == pytest.approx(40.19461695647407) and S == pytest.approx(74.29017010980579)


def test_newsvendor_normal_matches_stockpyl_example() -> None:
    S, cost = sp.newsvendor_normal(0.18, 0.70, 50, 8)
    assert S == pytest.approx(56.60395592743389) and cost == pytest.approx(1.9976051931766445)


def test_loss_function_identities() -> None:
    for z in (-2.0, 0.0, 1.3):
        L, Lb = sp.standard_normal_loss(z)
        assert Lb - L == pytest.approx(z)                        # L̄ − L = z
        L2, L2b = sp.standard_normal_second_loss(z)
        assert L2 + L2b == pytest.approx(0.5 * (z * z + 1))
    assert sp.stockout_cost_from_ratio(2.0, 0.75) == pytest.approx(6.0)   # cr = p/(p+h)


# ---------------- 모델 stockpyl 방식 ----------------
ROW = {"mu_week": 3.0, "sigma_week": 2.0, "sigma_L": 0.5, "L_weeks": 3, "L_prime": 4, "unit_cost": 400.0}


def p_of(order_cost: float) -> dict:
    return param_dict(ROW, order_cost, config.INV_HOLDING_RATE)


def test_registry_methods_and_policy_names() -> None:
    assert methods_of("SQ") == methods_of("sS") == methods_of("BaseStock") == ["heuristic", "stockpyl"]
    assert methods_of("EOQ") == ["heuristic"]
    assert policy_name("SQ", "stockpyl") == "SQ_stockpyl" and policy_name("EOQ", "stockpyl") == "EOQ"
    for name in ("SQ_stockpyl", "sS_stockpyl", "BaseStock_stockpyl"):
        assert POLICIES[name].knob_name == "cr" and POLICIES[name] is POLICY_CLASSES[name]
        assert POLICIES[name].method == "stockpyl"


def test_sq_stockpyl_uses_loss_function_approximation() -> None:
    r = get_model("SQ").compute(p_of(300.0), 0.95, "stockpyl")
    H_w = config.INV_HOLDING_RATE * 400 / 52
    p_w = H_w * 0.95 / 0.05
    sltd = math.sqrt(4 * 4 + 9 * 0.25)
    s_exp, q_exp = sp.r_q_loss_function_approximation_ltd(H_w, p_w, 300.0, 3.0, 12.0, sltd)
    assert r["s"] == pytest.approx(s_exp) and r["Q"] == max(round(q_exp), config.INV_Q_MIN)
    assert r["stockout_cost"] == pytest.approx(p_w) and r["method"] == "stockpyl"


def test_sq_stockpyl_zero_order_cost_falls_back_to_q_min() -> None:
    r = get_model("SQ").compute(p_of(0.0), 0.95, "stockpyl")
    assert r["Q"] == config.INV_Q_MIN and r["q_floor_hit"] is True
    H_w = config.INV_HOLDING_RATE * 400 / 52
    assert r["s"] == pytest.approx(sp.r_q_optimal_r_for_q_ltd(config.INV_Q_MIN, H_w, H_w * 19, 12.0,
                                                              math.sqrt(16 + 2.25)))


@pytest.mark.parametrize("model_id,order_cost", [("SQ", 300.0), ("sS", 300.0), ("SQ", 0.0), ("sS", 0.0)])
def test_stockpyl_reorder_level_increases_with_critical_ratio(model_id: str, order_cost: float) -> None:
    levels = [get_model(model_id).compute(p_of(order_cost), cr, "stockpyl")["s"] for cr in (0.6, 0.8, 0.95, 0.99)]
    assert levels == sorted(levels) and len(set(levels)) == 4             # 이분탐색 단조성의 근거


def test_ss_stockpyl_power_approximation_and_degenerate() -> None:
    r = get_model("sS").compute(p_of(300.0), 0.9, "stockpyl")
    H_w = config.INV_HOLDING_RATE * 400 / 52
    s, S = sp.s_s_power_approximation_ltd(H_w, H_w * 9, 300.0, 3.0, 2.0, 12.0, math.sqrt(16 + 2.25))
    assert r["s"] == pytest.approx(s) and r["S"] == pytest.approx(S)
    d = get_model("sS").compute(p_of(0.0), 0.9, "stockpyl")
    assert d["degenerate_base_stock"] is True and d["S"] - d["s"] == pytest.approx(1.0)


def test_base_stock_stockpyl_equals_heuristic_quantile() -> None:
    series = np.array([0, 3, 5, 1, 2, 7, 0, 4] * 13)
    p = {**p_of(0.0), "train_series": series}
    for q in (0.7, 0.9, 0.97):
        h = get_model("BaseStock").compute(p, q, "heuristic")
        s = get_model("BaseStock").compute(p, q, "stockpyl")
        assert h["S"] == s["S"] and s["S_method"] == "newsvendor_discrete"


def test_eoq_ignores_method_and_json() -> None:
    a = get_model("EOQ").compute(p_of(300.0), 1.0, "heuristic")
    b = get_model("EOQ").compute(p_of(300.0), 1.0, "stockpyl")
    assert {k: v for k, v in a.items() if k != "method"} == {k: v for k, v in b.items() if k != "method"}
    assert b["method_applied"] == "heuristic"
    for m in ("SQ", "sS", "BaseStock"):
        json.dumps(get_model(m).compute(p_of(300.0), 0.9, "stockpyl"))
        json.dumps(get_model(m).compute(p_of(0.0), 0.9, "stockpyl"))
    with pytest.raises(ValueError):
        get_model("SQ").compute(p_of(300.0), 0.9, "nope")
