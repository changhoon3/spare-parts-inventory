"""3단계 모델 테스트: 손계산 예시, EOQ(stockpyl 원본 사본) 검증, SafetyBaseStock(표준정규표·기대비용 검산·예외), 레지스트리·META·JSON, compute와 Policy 일치."""

import base64
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

import config
from inventory.models import MODEL_REGISTRY, POLICY_CLASSES, get_model, list_models
from inventory.models.base import META_FIELDS, param_dict
from inventory.models.vendor.stockpyl_eoq import economic_order_quantity
from inventory.simulate import make_lead_time_sampler, simulate

# 손계산 기준: μ = 10, σ = 3, L' = 3 (L = 2), σ_L = 0, S_o = 100, H = h·c = 0.2 × 260 = 52
P = {"mu": 10.0, "sigma": 3.0, "sigma_L": 0.0, "L": 2, "L_prime": 3, "unit_cost": 260.0, "h": 0.2,
     "order_cost": 100.0}
ROW = {"mu_week": 10.0, "sigma_week": 3.0, "sigma_L": 0.0, "L_weeks": 2, "L_prime": 3, "unit_cost": 260.0}
EOQ = math.sqrt(2 * 520 * 100 / 52)        # √2000 = 44.72


def test_safety_base_stock_hand_example() -> None:
    """CR 0.9 → z = 1.2816 (표준정규표), SS = z·σ·√T = 1.2816·3·√3 = 6.66 → 7, S = ⌈30 + 6.66⌉ = 37."""
    r = get_model("SafetyBaseStock").compute(P, knob=0.9)
    assert r["z"] == pytest.approx(1.2816, abs=1e-4)
    assert r["safety_stock"] == 7 and r["S"] == 37 and r["max_inventory"] == 37
    assert r["order_cycle_weeks"] == 1.0 and r["z_clamped"] is False and r["low_data"] is False


def test_standard_normal_loss_function_table() -> None:
    """교재 표준정규 손실함수 표: G(0) = 0.3989, G(1.0) = 0.0833, G(1.28) = 0.0475, G(2.0) = 0.0085."""
    G = get_model("SafetyBaseStock").loss_function
    for z, g in [(0.0, 0.3989), (1.0, 0.0833), (1.28, 0.0475), (2.0, 0.0085)]:
        assert G(z) == pytest.approx(g, abs=1e-4)


def test_safety_base_stock_expected_cost_identity() -> None:
    """z가 최적(Φ(z) = p/(p+h))이면 C = K/R + h·E[I] + p·E[B] = K/R + (h+p)·σ√T·φ(z)."""
    from scipy.stats import norm
    mod = get_model("SafetyBaseStock")
    hw = 0.2 * 260 / 52
    pw = 9 * hw                                                        # α = 0.9 → p = 9h
    r = mod.compute({**P, "shortage_per_week": pw}, knob=pw / (pw + hw))
    spread = 3 * math.sqrt(3)
    assert r["expected_weekly_cost"] == pytest.approx(100 + (hw + pw) * spread * norm.pdf(r["z"]))
    assert r["annual_cost_formula"] == pytest.approx(52 * r["expected_weekly_cost"])


def test_safety_base_stock_exceptions_and_options() -> None:
    mod = get_model("SafetyBaseStock")
    neg = mod.compute(P, knob=0.3)                                     # p < h → z < 0 → 0으로 막음
    assert neg["z"] == 0.0 and neg["z_clamped"] is True and neg["safety_stock"] == 0 and neg["S"] == 30
    sparse = np.zeros(104, int)
    sparse[:config.INV_SSBS_MIN_WEEKS - 1] = 5                          # 수요 있는 주가 최소보다 1주 적음
    low = mod.compute({**P, "train_series": sparse}, knob=0.9)
    assert low["low_data"] is True and low["safety_stock"] == 0 and low["S"] == 30
    assert mod.compute({**P, "sigma": 0.0}, knob=0.9)["low_data"] is True
    lt = mod.compute({**P, "sigma_L": 1.0, "use_lt_variability": True}, knob=0.9)
    assert lt["sigma_T"] == pytest.approx(math.sqrt(3 * 9 + 100 * 1))   # √(T·σ² + μ²·σ_L²)
    assert lt["S"] > 37


def test_critical_ratio_equals_target_with_cost_model_penalty() -> None:
    """품절비 p = α/(1−α)·h (cost_model)이면 CR = p/(p+h) = α. per_unit이면 CR = 1 − h·R/p."""
    mod = get_model("SafetyBaseStock")
    for a in (0.80, 0.85, 0.90):
        assert mod.critical_ratio(1000.0, a) == pytest.approx(a)
        assert mod.critical_ratio(1000.0, a, penalty_unit="per_unit") == pytest.approx(1 - (1 - a) / a)
    assert POLICY_CLASSES["SafetyBaseStock"].fixed_knob({"unit_cost": 50.0}, 0.85, 0.15) == pytest.approx(0.85)
    assert POLICY_CLASSES["sS"].fixed_knob({"unit_cost": 50.0}, 0.85, 0.15) is None


def test_ss_hand_example() -> None:
    r = get_model("sS").compute(P, knob=1.0)
    s = 30 + 3 * math.sqrt(3)
    assert r["s"] == pytest.approx(s) and r["Q"] == 45 and r["S"] == pytest.approx(s + 45)
    assert r["order_qty"] == pytest.approx(45 + (9 + 100) / 20)        # S − s + (σ² + μ²)/(2μ)
    assert r["order_cycle_weeks"] == pytest.approx((45 + 5.45) / 10)


def test_base_stock_hand_example() -> None:
    r = get_model("BaseStock").compute(P, knob=0.95)
    assert r["S"] == pytest.approx(30 + 1.6448536 * math.sqrt(27), rel=1e-6)   # 정규근사
    assert r["order_qty"] == 10.0 and r["order_cycle_weeks"] == 1.0 and r["S_method"] == "normal_approx"
    series = [8, 12, 10, 9, 11, 10] * 4
    r2 = get_model("BaseStock").compute({**P, "train_series": series}, knob=0.5)
    sums = np.convolve(series, np.ones(3), mode="valid")
    assert r2["S"] == np.quantile(sums, 0.5, method="inverted_cdf") and r2["S_method"] == "empirical_quantile"


def test_vendored_stockpyl_eoq_is_unmodified_and_matches_doc_example() -> None:
    """원본 사본이 stockpyl 1.0.2 wheel RECORD의 해시와 같고, 원본 문서 예제(Example 3.1)를 그대로 낸다."""
    path = Path(__file__).resolve().parents[1] / "inventory" / "models" / "vendor" / "stockpyl_eoq.py"
    digest = base64.urlsafe_b64encode(hashlib.sha256(path.read_bytes()).digest()).rstrip(b"=").decode()
    assert digest == "U5VoBDc9zecYOT4KcOoh2YmHgOkuLh5G9gSWlAPWg1c"
    assert economic_order_quantity(8, 0.225, 1300) == (304.0467800264368, 68.41052550594829)


def test_eoq_hand_example() -> None:
    r = get_model("EOQ").compute(P, knob=1.0)
    assert r["eoq_raw"] == pytest.approx(EOQ)                           # √(2Kλ/h) = √(2·100·520/52)
    assert r["Q"] == 45 and r["s"] == pytest.approx(30 + 3 * math.sqrt(3))   # μL' + kσ√L'
    assert r["order_cycle_weeks"] == pytest.approx(4.5) and r["max_inventory"] == pytest.approx(r["s"] + 45)
    assert r["annual_cost_formula"] == pytest.approx(100 * 520 / 45 + 52 * 45 / 2 + 52 * 3 * math.sqrt(3))
    assert r["T"] is None


def test_eoq_policy_orders_multiples_of_q_and_zero_cost_floor() -> None:
    pol = POLICY_CLASSES["EOQ"].fit(ROW, np.zeros(10), 1.0, S_order=100.0, h=0.2)
    for ip in (pol.s, pol.s - 1, pol.s - 300):
        q = pol.decide(0, ip)
        assert q % pol.Q == 0 and ip + q > pol.s
    assert pol.decide(0, pol.s + 1) == 0
    r0 = get_model("EOQ").compute({**P, "order_cost": 0.0}, knob=1.0)
    assert r0["Q"] == config.INV_Q_MIN and r0["q_floor_hit"] is True and r0["eoq_raw"] == 0.0


def test_registry_meta_and_json() -> None:
    assert set(MODEL_REGISTRY) == {"SafetyBaseStock", "sS", "BaseStock", "EOQ"}
    assert len(list_models()) == 4
    for meta in list_models():
        assert all(f in meta for f in META_FIELDS)
        assert {"name", "range"} <= set(meta["knob"])
        assert not any("group" in k for k in meta)                       # 그룹 정보는 META에 없음
        mod = get_model(meta["id"])
        knob = 0.9 if meta["knob"]["name"] in ("p", "cr") else 1.0
        json.dumps(mod.compute(P, knob))
        json.dumps(mod.compute({**P, "mu": 0.0, "order_cost": 0.0}, knob))     # 0 나눗셈·NaN도 JSON 가능
    json.dumps(list_models(), ensure_ascii=False)


@pytest.mark.parametrize("model_id", ["SafetyBaseStock", "sS", "BaseStock", "EOQ"])
def test_policy_matches_compute_and_simulates(model_id: str) -> None:
    series = np.array([8, 12, 10, 9, 11, 10, 0, 15] * 13)
    knob = 0.9 if get_model(model_id).META["knob"]["name"] in ("p", "cr") else 1.0
    pol = POLICY_CLASSES[model_id].fit(ROW, series, knob, S_order=100.0, h=0.2)
    r = get_model(model_id).compute({**param_dict(ROW, 100.0, 0.2), "train_series": series}, knob)
    assert pol.max_inventory() == pytest.approx(r["max_inventory"])
    res = simulate(pol, series[:52], make_lead_time_sampler(2, 52), c=260.0, h=0.2, S_order=100.0)
    assert 0 <= res.fill_rate <= 1 and res.n_orders > 0

