"""1단계 수요 통계 테스트: CV² 식, 수요 주 0~1개 처리, 평균·표준편차, 날짜 분리, 기존 quadrant 분류기 보존."""

import numpy as np
import pandas as pd
import pytest

import config
from inventory import demand

WEEKS = pd.date_range("2022-01-03", periods=12, freq="7D")  # 월요일 12주


def make_hist(series: dict[str, list[int]]) -> pd.DataFrame:
    """{part_id: 주간 수요 리스트} -> 이력 DataFrame (site_id는 S1 하나)."""
    rows = [
        {"date": WEEKS[i], "part_id": pid, "site_id": "S1", "consumption_qty": q}
        for pid, qs in series.items() for i, q in enumerate(qs)
    ]
    return pd.DataFrame(rows)


def stats_by_part(series: dict[str, list[int]]) -> pd.DataFrame:
    return demand.demand_stats(make_hist(series)).set_index("part_id")


def test_cv2_uses_only_positive_weeks_with_ddof0() -> None:
    qs = [1, 0, 20, 0, 1, 0, 20, 0, 1, 0, 20, 0]
    s = stats_by_part({"P": qs})
    pos = np.array([q for q in qs if q > 0], dtype=float)
    assert s.loc["P", "CV2"] == pytest.approx((pos.std(ddof=0) / pos.mean()) ** 2)
    assert s.loc["P", "n_demand"] == 6 and s.loc["P", "n_weeks"] == 12
    assert "ADI" not in s.columns


def test_constant_positive_demand_has_zero_cv2() -> None:
    assert stats_by_part({"P": [5, 0] * 6}).loc["P", "CV2"] == pytest.approx(0.0)


def test_one_demand_week_is_flagged_low_data() -> None:
    row = stats_by_part({"ONE": [0] * 11 + [7]}).loc["ONE"]
    assert row["n_demand"] == 1
    assert row["CV2"] == pytest.approx(0.0)          # 값 1개의 std는 0
    assert bool(row["low_data"]) is True


def test_zero_demand_weeks_have_undefined_cv2() -> None:
    s = stats_by_part({"NONE": [0] * 12, "OK": [3] * 12})
    assert s.loc["NONE", "n_demand"] == 0 and pd.isna(s.loc["NONE", "CV2"])
    assert bool(s.loc["NONE", "low_data"]) is True
    assert s.loc["OK", "CV2"] == pytest.approx(0.0)   # 다른 시리즈에 영향 없음


def test_mean_and_std_week_include_zero_weeks() -> None:
    qs = [4, 0] * 6
    row = stats_by_part({"P": qs}).loc["P"]
    assert row["mean_week"] == pytest.approx(2.0)
    assert row["std_week"] == pytest.approx(np.std(qs, ddof=config.INV_STD_DDOF))


def test_split_by_date_boundary() -> None:
    hist = pd.DataFrame({
        "date": pd.to_datetime(["2023-12-25", "2024-01-01", "2024-01-08"]),
        "part_id": "P", "site_id": "S1", "consumption_qty": [1, 2, 3],
    })
    train, test = demand.split_by_date(hist, "2024-01-01")
    assert train["consumption_qty"].tolist() == [1]
    assert test["consumption_qty"].tolist() == [2, 3]
