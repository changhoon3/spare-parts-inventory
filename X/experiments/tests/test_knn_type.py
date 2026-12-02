"""7단계 테스트: knn.py n차원 입력, GroupKFold 그룹 분리, 인코더(학습 fold 표준화·미지 범주), 사이트 펼치기."""

import numpy as np
import pandas as pd
import pytest

from inventory import knn_type as kt
from knn import knn_predict


def test_knn_predict_accepts_n_features() -> None:
    """기존 knn.py가 2개 초과 특징을 그대로 받는다 (일반화 불필요의 근거)."""
    rng = np.random.default_rng(0)
    a = rng.normal(0, 0.1, size=(20, 6))
    b = rng.normal(5, 0.1, size=(20, 6))
    X = np.vstack([a, b])
    y = np.array(["A"] * 20 + ["B"] * 20)
    res = knn_predict(X, y, np.array([[0.0] * 6, [5.0] * 6]), k=5)
    assert res.labels.tolist() == ["A", "B"] and res.nn_idx.shape == (2, 5)


def test_group_kfold_keeps_groups_together_and_covers_all() -> None:
    groups = np.repeat([f"P{i}" for i in range(23)], 6)
    masks = kt.group_kfold(groups, 5, seed=1)
    assert len(masks) == 5
    assert np.array_equal(np.sum(masks, axis=0), np.ones(len(groups)))     # 각 행은 정확히 한 fold
    for m in masks:
        assert not set(groups[m]) & set(groups[~m])                       # 그룹이 학습/검증에 나뉘지 않음
    sizes = sorted(len(set(groups[m])) for m in masks)
    assert sizes[-1] - sizes[0] <= 1


def _parts(n: int, family: str = "Engine") -> pd.DataFrame:
    return pd.DataFrame({"part_id": [f"P{i}" for i in range(n)], "site_id": "SITE01",
                         "unit_cost": np.linspace(100, 1000, n), "lead_time_days": 20,
                         "criticality_class": "A", "part_family": family, "is_repairable": "No",
                         "supplier_risk_class": "Low", "demand_type": "HighFOC_LowVar"})


def test_encoder_uses_training_stats_and_zeroes_unseen_category() -> None:
    train = _parts(10)
    enc = kt.FeatureEncoder.fit(train)
    Xtr = enc.transform(train)
    assert Xtr[:, 0].mean() == pytest.approx(0.0) and Xtr[:, 0].std() == pytest.approx(1.0)
    new = _parts(1, family="Cabin")                                   # 학습에 없던 part_family
    raw = kt.FeatureEncoder.raw(new, enc.levels)
    fam_cols = [i for i, n in enumerate(enc.feature_names()) if n.startswith("part_family=")]
    assert raw[0, fam_cols].sum() == 0                                 # 미지 범주 → 원-핫 모두 0
    assert enc.feature_names()[:2] == ["log_unit_cost", "log_lead_time_days"]


def test_expand_sites_and_attach_models() -> None:
    new = pd.DataFrame({"part_id": ["N1"], "unit_cost": [1.0]})
    out = kt.expand_sites(new, ["S1", "S2", "S3"])
    assert out["site_id"].tolist() == ["S1", "S2", "S3"] and (out["part_id"] == "N1").all()
    pred = pd.DataFrame({"predicted_type": ["LowFOC_HighVar", "HighFOC_LowVar"]})
    assert kt.attach_models(pred, {"LowFOC_HighVar": "RS_Newsvendor", "HighFOC_LowVar": "sS"})["model"].tolist() == \
        ["RS_Newsvendor", "sS"]
    assert kt.missing_columns(new) == ["lead_time_days", "criticality_class", "part_family",
                                       "is_repairable", "supplier_risk_class"]
