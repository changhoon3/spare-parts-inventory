"""1단계 고정주문비용 × CV² 분류 테스트: ε 경계, CV² 경계, 분리 변환 불변식, 학습 meta 재사용, NoDemand, FOC 누락."""

import numpy as np
import pandas as pd
import pytest

import config
from inventory.classifier import classify as run_classifier
from inventory import demand

M = config.INV_SEP_MARGIN
WEEKS = pd.date_range("2022-01-03", periods=12, freq="7D")


def make_hist(series: dict[tuple[str, str], list[int]]) -> pd.DataFrame:
    rows = [{"date": WEEKS[i], "part_id": pid, "site_id": sid, "consumption_qty": q}
            for (pid, sid), qs in series.items() for i, q in enumerate(qs)]
    return pd.DataFrame(rows)


# FOC > 0 부품: P1(5), P2(100), P3(300) → 양수 중앙값 100, ε = 0.05 × 100 = 5 (P1은 정확히 ε)
PARTS = pd.DataFrame({"part_id": ["P0", "P1", "P2", "P3"], "fixed_ordering_cost": [0.0, 5.0, 100.0, 300.0]})
STEADY = [10, 11, 9, 10, 10, 11, 9, 10, 10, 11, 9, 10]      # CV² 작음
JUMPY = [1, 20, 1, 20, 1, 20, 1, 20, 1, 20, 1, 20]          # CV² 큼


def test_epsilon_from_positive_part_median_and_low_high_split() -> None:
    hist = make_hist({("P0", "S1"): STEADY, ("P1", "S1"): JUMPY, ("P2", "S1"): JUMPY, ("P3", "S1"): STEADY,
                      ("P3", "S2"): STEADY, ("P3", "S3"): STEADY})   # P3 시리즈가 많아도 ε는 부품 단위
    cls = demand.classify(hist, parts=PARTS).set_index(["part_id", "site_id"])
    meta = cls.attrs["classify_meta"]
    assert meta["eps"] == pytest.approx(5.0)
    assert meta["eps_basis"]["positive_foc_median"] == 100.0 and meta["eps_basis"]["n_positive_parts"] == 3
    assert meta["eps_basis"]["n_zero_parts"] == 1
    assert cls.loc[("P0", "S1"), "demand_type"] == "LowFOC_LowVar"     # FOC = 0 → 낮음
    assert cls.loc[("P1", "S1"), "demand_type"] == "LowFOC_HighVar"    # FOC = ε (> 0) → 낮음
    assert cls.loc[("P2", "S1"), "demand_type"] == "HighFOC_HighVar"
    assert cls.loc[("P3", "S2"), "demand_type"] == "HighFOC_LowVar"
    assert cls.loc[("P2", "S1"), "quadrant"] == "Q1" and cls.loc[("P0", "S1"), "quadrant"] == "Q3"
    assert "ADI" not in cls.columns


def test_threshold_boundaries() -> None:
    eps = 10.0
    df = pd.DataFrame({"FOC": [0.0, 10.0, np.nextafter(10.0, np.inf), 10.0],
                       "CV2": [0.3, 0.3, 0.3, 0.49]})
    out = run_classifier(df, "foc_cv2", "FOC", "CV2", x_thr=eps)
    assert out["x_high"].tolist() == [False, False, True, False]   # FOC = ε는 낮음, ε 바로 위는 높음
    assert out["y_high"].tolist() == [False, False, False, True]   # CV² = 0.49는 높음
    assert out["label"].tolist() == ["LowFOC_LowVar", "LowFOC_LowVar", "HighFOC_LowVar", "LowFOC_HighVar"]
    with pytest.raises(ValueError):
        run_classifier(df, "foc_cv2", "FOC", "CV2")                  # ε 없이 호출 금지


def test_separation_signs_match_rule_and_margin() -> None:
    rng = np.random.default_rng(0)
    foc = np.concatenate([[0.0, 10.0, np.nextafter(10.0, np.inf)], rng.choice([0.0, 3.0, 50.0, 800.0], 200)])
    cv2 = np.concatenate([[0.49, 0.49, 0.49], rng.uniform(0, 1.5, 200)])
    df = run_classifier(pd.DataFrame({"FOC": foc, "CV2": cv2}), "foc_cv2", "FOC", "CV2", x_thr=10.0)
    sx, sy = demand.separate_quadrants(df["FOC"], df["CV2"], df["x_high"], df["y_high"],
                                       eps=10.0, cv2_thr=0.49, s_a=1.3, s_b=0.2, m=M)
    quad = np.select([(sx > 0) & (sy > 0), (sx < 0) & (sy > 0), (sx < 0) & (sy < 0), (sx > 0) & (sy < 0)],
                     ["Q1", "Q2", "Q3", "Q4"], "?")
    expect = [config.INV_FOC_QUADRANTS[(bool(a), bool(b))] for a, b in zip(df["x_high"], df["y_high"])]
    assert quad.tolist() == expect
    assert (np.abs(sx) >= M).all() and (np.abs(sy) >= M).all()
    # 기준값과 같은 점은 0이 아니라 정확히 ±m (부호는 규칙에서)
    assert sx[1] == pytest.approx(-M) and sy[0] == pytest.approx(M)


def test_test_period_uses_training_meta() -> None:
    train = make_hist({("P0", "S1"): STEADY, ("P2", "S1"): JUMPY, ("P3", "S1"): STEADY})
    test = make_hist({("P0", "S1"): [1, 5] * 6, ("P2", "S1"): [3, 4] * 6, ("P3", "S1"): [2, 9] * 6})
    meta = demand.classify(train, parts=PARTS).attrs["classify_meta"]
    applied = demand.classify(test, parts=PARTS, meta=meta)
    refit = demand.classify(test, parts=PARTS)
    assert applied.attrs["classify_meta"] is meta
    assert refit.attrs["classify_meta"]["s_b"] != meta["s_b"]          # 다시 맞추면 달라지는 값
    row = applied.set_index("part_id").loc["P2"]
    a = abs(np.log1p(row["fixed_ordering_cost"]) - np.log1p(meta["eps"]))
    b = abs(np.log1p(row["CV2"]) - np.log1p(0.49))
    assert row["sep_x"] == pytest.approx(M + a / meta["s_a"])
    assert row["sep_y"] == pytest.approx(-(M + b / meta["s_b"]))


def test_no_demand_series() -> None:
    hist = make_hist({("P0", "S1"): [0] * 12, ("P2", "S1"): STEADY, ("P3", "S1"): JUMPY})
    cls = demand.classify(hist, parts=PARTS).set_index("part_id")
    row = cls.loc["P0"]
    assert row["demand_type"] == config.INV_NO_DEMAND
    assert pd.isna(row["CV2"]) and pd.isna(row["cv2_high"]) and pd.isna(row["quadrant"])
    assert np.isnan(row["sep_x"]) and np.isnan(row["sep_y"])
    assert bool(row["low_data"]) is True and not bool(row["foc_high"])
    assert cls.loc["P2", "demand_type"] == "HighFOC_LowVar"               # 다른 시리즈는 정상


def test_missing_foc_part_raises() -> None:
    hist = make_hist({("P9", "S1"): STEADY, ("P2", "S1"): STEADY})
    assert demand.missing_foc_parts(hist, PARTS) == ["P9"]
    with pytest.raises(ValueError, match="P9"):
        demand.classify(hist, parts=PARTS)

