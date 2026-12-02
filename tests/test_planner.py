"""3단계 계획 테스트: 키 → 모델 매핑, NoDemand 제외, 이름 변경(숫자 불변), relabel-only CLI, utf-8-sig 저장."""

import copy
import json

import numpy as np
import pandas as pd
import pytest

import config
import main
from inventory import groups, planner

QUADS = ["Q1", "Q2", "Q3", "Q4"]
NEW_NAMES = {"label": "알파", "code": "alpha", "display_name": "고변동 저비용형"}


def make_rows() -> list[dict]:
    """사분면별 시리즈 1개씩 + NoDemand 1개. 학습 104주, 시험 52주."""
    rng = np.random.default_rng(5)
    rows = []
    for i, q in enumerate([*QUADS, None]):
        train = rng.poisson(3, 104).tolist() if q else [0] * 104
        test = rng.poisson(3, 52).tolist()
        a = np.asarray(train, float)
        rows.append({
            "part_id": f"P{i}", "site_id": "S1", "quadrant": q, "demand_type": q or config.INV_NO_DEMAND,
            "criticality_class": "B", "target_fill": 0.9, "mu_week": float(a.mean()),
            "sigma_week": float(a.std(ddof=1)), "sigma_L": 0.5, "L_weeks": 2, "L_prime": 3, "unit_cost": 300.0,
            config.INV_FOC_COL: 0.0 if q in ("Q2", "Q3") else 250.0,
            "order_cost_mode": "foc", "index": i, "train_series": train, "test_series": test, "lt_samples": None,
        })
    return rows


def test_key_to_model_and_no_demand_excluded() -> None:
    results = [planner.plan_series(r) for r in make_rows()]
    items = pd.DataFrame(results)
    live = items[items["excluded_reason"].isna()].set_index("quadrant")
    for q in QUADS:
        assert live.loc[q, "model"] == groups.group_model(q)
        assert live.loc[q, "policy_group"] == groups.group_label(q)
        assert live.loc[q, "policy_group_code"] == groups.group_code(q)
    nd = results[-1]                                                    # 결과 dict 자체는 None
    assert nd["model"] is None and all(nd[c] is None for c in groups.COLUMNS)
    assert "NoDemand" in nd["excluded_reason"]
    assert bool(live.loc["Q2", "q_floor_hit"]) is True                   # FOC = 0 → EOQ = 0 → Q 하한
    assert live.loc["Q2", "order_cost"] == 0.0 and live.loc["Q1", "order_cost"] == 250.0
    json.dumps(items.to_dict("records"))


def test_overrides_change_model_target_and_cost() -> None:
    row = make_rows()[0]
    base = planner.plan_series(row)
    alt = planner.plan_series(row, {"model": "SafetyBaseStock", "target_fill": 0.8, "order_cost": "calibrated", "h": 0.3})
    assert alt["model"] == "SafetyBaseStock" and alt["target_fill"] == 0.8
    assert alt["knob"] == pytest.approx(0.8) and alt["knob_name"] == "cr"      # 튜닝 없이 CR = α
    assert alt["order_cost"] == config.INV_S_ORDER and alt["order_cost_source"] == "calibrated"
    assert planner.plan_series(row, {"order_cost": 123.0})["order_cost_source"] == "override"
    assert base["model"] == groups.group_model("Q1")


def _rename_q2(monkeypatch: pytest.MonkeyPatch) -> None:
    g = copy.deepcopy(config.INV_GROUPS)
    g["Q2"].update(NEW_NAMES)
    monkeypatch.setattr(config, "INV_GROUPS", g)


def test_rename_changes_only_names(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = make_rows()
    before = planner.plan_all(rows)
    _rename_q2(monkeypatch)
    after = planner.plan_all(rows)
    b = pd.DataFrame(before["items"], columns=planner.PLAN_COLUMNS)
    a = pd.DataFrame(after["items"], columns=planner.PLAN_COLUMNS)
    num = planner.numeric_columns(b)
    pd.testing.assert_frame_equal(b[num], a[num])
    q2 = a[a["quadrant"] == "Q2"].iloc[0]
    assert (q2["policy_group"], q2["policy_group_code"], q2["policy_group_name"]) == (
        NEW_NAMES["label"], NEW_NAMES["code"], NEW_NAMES["display_name"])
    s = {r["quadrant"]: r for r in after["group_summary"]}
    assert s["Q2"]["policy_group"] == NEW_NAMES["label"] and s["Q2"]["policy_group_name"] == NEW_NAMES["display_name"]
    assert [r["quadrant"] for r in after["group_summary"]] == groups.ordered_keys()
    assert {r["key"]: r["label"] for r in after["meta"]["groups"]}["Q2"] == NEW_NAMES["label"]
    sb = pd.DataFrame(before["group_summary"]).drop(columns=list(groups.COLUMNS))
    sa = pd.DataFrame(after["group_summary"]).drop(columns=list(groups.COLUMNS))
    pd.testing.assert_frame_equal(sb, sa)


def test_relabel_only_cli_and_utf8_sig(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    rows = make_rows()
    result = planner.plan_all(rows, meta={"order_cost_mode": "foc"})
    out = tmp_path / config.INV_STAGE_DIRS["plan"]
    out.mkdir()
    (out / "plan.json").write_text(json.dumps({"meta": result["meta"], "items": result["items"]},
                                              ensure_ascii=False), encoding="utf-8")
    classes_dir = tmp_path / config.INV_STAGE_DIRS["classify"]
    classes_dir.mkdir()
    pd.DataFrame({"part_id": [r["part_id"] for r in rows], "site_id": "S1",
                  "quadrant": [r["quadrant"] for r in rows],
                  "sep_x": [1.0, -1.0, -1.0, 1.0, np.nan], "sep_y": [1.0, 1.0, -1.0, -1.0, np.nan]}
                 ).to_csv(classes_dir / "demand_classes.csv", index=False, encoding="utf-8-sig")
    _rename_q2(monkeypatch)
    main.main(["plan-inventory", "--relabel-only", "--out-dir", str(out), "--classes-dir", str(classes_dir),
               "--no-show"])
    plan = pd.read_csv(out / "plan.csv", encoding="utf-8-sig")
    q2 = plan[plan["quadrant"] == "Q2"].iloc[0]
    assert q2["policy_group"] == NEW_NAMES["label"] and q2["policy_group_code"] == NEW_NAMES["code"]
    for q in ("Q1", "Q3", "Q4"):                                           # 한글 label이 깨지지 않음
        assert plan.loc[plan["quadrant"] == q, "policy_group"].iloc[0] == groups.group_label(q)
    summary = json.loads((out / "group_summary.json").read_text(encoding="utf-8"))
    assert {r["quadrant"]: r["policy_group"] for r in summary["groups"]}["Q2"] == NEW_NAMES["label"]
    new_items = pd.DataFrame(json.loads((out / "plan.json").read_text(encoding="utf-8"))["items"],
                             columns=planner.PLAN_COLUMNS)
    old_items = pd.DataFrame(result["items"], columns=planner.PLAN_COLUMNS)
    num = planner.numeric_columns(old_items)
    pd.testing.assert_frame_equal(old_items[num], new_items[num])
    assert (out / "group_scatter.png").exists() and (out / "models.json").exists()


def test_plan_refuses_overwrite_without_flag(tmp_path) -> None:
    out = tmp_path / config.INV_STAGE_DIRS["plan"]
    out.mkdir()
    (out / "plan.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="이미 있습니다"):
        main.main(["plan-inventory", "--out-dir", str(out), "--no-show"])


def test_equal_service_cost_interpolates_and_skips_out_of_range() -> None:
    curves = pd.DataFrame([
        ("group", 0.0, 100.0, 0.70), ("group", 0.1, 120.0, 0.80), ("group", 0.2, 150.0, 0.95),
        ("sS", 0.0, 90.0, 0.60), ("sS", 0.1, 110.0, 0.70), ("sS", 0.2, 140.0, 0.90),
    ], columns=["method", "demand_margin", "total_cost", "met_share"])
    eq = planner.equal_service_cost(curves).set_index("group_margin")
    assert eq.loc[0.0, "single_cost_at_same_service"] == 110.0 and eq.loc[0.0, "saving_pct"] == pytest.approx(100 / 11)
    assert eq.loc[0.1, "single_cost_at_same_service"] == pytest.approx(125.0)          # 0.70~0.90 사이 선형 보간
    assert np.isnan(eq.loc[0.2, "single_cost_at_same_service"])                       # 범위 밖 → 외삽 안 함


def test_compare_single_runs_same_rows_for_each_method() -> None:
    out = planner.compare_single(make_rows(), margins=(0.0, 0.1), models=("sS",))
    assert list(out["method"]) == ["group", "sS", "group", "sS"] and (out["n_series"] == len(QUADS)).all()
    g = out[out["method"] == "group"].set_index("demand_margin")
    assert g.loc[0.0, "total_cost"] == pytest.approx(
        pd.DataFrame([planner.plan_series({**r, "demand_margin": 0.0}) for r in make_rows()])["total_cost"].sum())
