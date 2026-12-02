"""7단계: 수요 이력이 없는 신규 부품의 수요 타입을 부품 속성 + 기지로 KNN 예측한다.

- 라벨: 1단계 학습기간 demand_type, 단위 (part_id, site_id)
- 특징: log(unit_cost), log(lead_time_days) + criticality_class, part_family, is_repairable,
        supplier_risk_class, site_id 원-핫. 모든 열을 학습 fold의 평균·표준편차로 표준화한다.
- 검증: part_id 기준 GroupKFold (같은 부품의 6개 기지가 학습/검증에 나뉘지 않게)
- KNN은 기존 knn.py(knn_predict, fit_scaler, standardize)를 그대로 쓴다 (이미 n차원 입력을 받음).
"""

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

import config
from knn import fit_scaler, knn_predict, standardize

KEYS = config.INV_SERIES_KEYS
TYPE = config.INV_DEMAND_TYPE_COL
LOG_NUMERIC = ("unit_cost", "lead_time_days")
CATEGORICAL = ("criticality_class", "part_family", "is_repairable", "supplier_risk_class", "site_id")


def build_dataset(labels: pd.DataFrame, parts: pd.DataFrame) -> pd.DataFrame:
    """(part_id, site_id, demand_type) 라벨에 parts_master 속성을 붙인다."""
    cols = ["part_id", *LOG_NUMERIC, *[c for c in CATEGORICAL if c != "site_id"]]
    return labels[[*KEYS, TYPE]].merge(parts[cols], on="part_id", how="left", validate="many_to_one")


@dataclass
class FeatureEncoder:
    """학습 데이터로 범주 수준과 표준화 파라미터를 정하고, 같은 변환을 다른 데이터에 적용한다.

    학습에 없던 범주는 해당 원-핫 열이 모두 0이 된다.
    """
    levels: dict[str, list[str]]
    mean: np.ndarray
    std: np.ndarray

    @staticmethod
    def raw(df: pd.DataFrame, levels: dict[str, list[str]]) -> np.ndarray:
        num = [np.log(pd.to_numeric(df[c], errors="raise").to_numpy(float)) for c in LOG_NUMERIC]
        oh = [(df[c].astype(str).to_numpy()[:, None] == np.array(levels[c])[None, :]).astype(float)
              for c in CATEGORICAL]
        return np.column_stack([*num, *oh])

    @classmethod
    def fit(cls, df: pd.DataFrame) -> "FeatureEncoder":
        levels = {c: sorted(df[c].astype(str).unique()) for c in CATEGORICAL}
        mean, std = fit_scaler(cls.raw(df, levels))
        return cls(levels, mean, std)

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        return standardize(self.raw(df, self.levels), self.mean, self.std)

    def feature_names(self) -> list[str]:
        return [f"log_{c}" for c in LOG_NUMERIC] + [f"{c}={v}" for c in CATEGORICAL for v in self.levels[c]]


def group_kfold(groups: Sequence[str], n_splits: int = 5, seed: int = config.INV_SEED) -> list[np.ndarray]:
    """그룹(part_id) 단위 K-fold. 고유 그룹을 seed로 섞은 뒤 n_splits개로 균등 분할한다.

    반환: 각 fold의 검증 행 불리언 마스크 목록 (같은 그룹은 항상 같은 fold).
    """
    groups = np.asarray(groups)
    uniq = np.array(sorted(set(groups)))
    perm = np.random.default_rng(seed).permutation(uniq)
    return [np.isin(groups, chunk) for chunk in np.array_split(perm, n_splits)]


def fit_predict(train: pd.DataFrame, query: pd.DataFrame, k: int, metric: str = config.METRIC,
                weights: str = config.WEIGHTS) -> pd.DataFrame:
    """train으로 인코더를 맞추고 query의 타입을 예측한다. vote, vote_share, nearest_distance 포함."""
    enc = FeatureEncoder.fit(train)
    res = knn_predict(enc.transform(train), train[TYPE].to_numpy(), enc.transform(query), k, metric, weights)
    out = query.copy()
    out["predicted_type"] = res.labels
    out["vote"] = [f"{c}/{k}" for c in res.vote_count]
    out["vote_share"] = res.vote_share.round(4)
    out["vote_tie"] = res.is_tie
    out["nearest_distance"] = res.nn_dist[:, 0].round(4)
    return out


def cross_validate(data: pd.DataFrame, ks: Sequence[int], n_splits: int = 5,
                   seed: int = config.INV_SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """part_id GroupKFold로 k별 정확도와 최빈 타입 기준선을 구한다.

    반환: (fold × k 정확도 표, 행별 out-of-fold 예측 — k마다 predicted_k{k} 열)
    """
    rows = []
    oof = data[[*KEYS, TYPE]].copy()
    oof["fold"] = -1
    for f, test_mask in enumerate(group_kfold(data["part_id"], n_splits, seed)):
        tr, te = data[~test_mask], data[test_mask]
        oof.loc[test_mask, "fold"] = f
        mode = tr[TYPE].mode().iloc[0]
        oof.loc[test_mask, "predicted_baseline"] = mode
        rows.append({"fold": f, "k": "baseline", "n_test": len(te), "accuracy": float((te[TYPE] == mode).mean())})
        for k in ks:
            pred = fit_predict(tr, te, k)
            oof.loc[test_mask, f"predicted_k{k}"] = pred["predicted_type"].to_numpy()
            rows.append({"fold": f, "k": str(k), "n_test": len(te),
                         "accuracy": float((pred["predicted_type"] == te[TYPE]).mean())})
    return pd.DataFrame(rows), oof


def confusion(true: pd.Series, pred: pd.Series, order: Sequence[str]) -> pd.DataFrame:
    """행 = 실제 타입, 열 = 예측 타입."""
    cm = pd.crosstab(pd.Series(true.to_numpy(), name="true"), pd.Series(pred.to_numpy(), name="predicted"))
    return cm.reindex(index=order, columns=order, fill_value=0)


def expand_sites(new_parts: pd.DataFrame, sites: Sequence[str]) -> pd.DataFrame:
    """site_id가 없는 신규 부품 표를 모든 기지로 펼친다 (있으면 그대로)."""
    if "site_id" in new_parts.columns:
        return new_parts.copy()
    return new_parts.merge(pd.DataFrame({"site_id": list(sites)}), how="cross")


def attach_models(pred: pd.DataFrame, type_model: dict[str, str]) -> pd.DataFrame:
    """예측 타입 → 4단계 확정 모델."""
    out = pred.copy()
    out["model"] = out["predicted_type"].map(type_model)
    return out


def missing_columns(df: pd.DataFrame) -> list[str]:
    """예측에 필요한데 없는 컬럼."""
    need = ["part_id", *LOG_NUMERIC, *[c for c in CATEGORICAL if c != "site_id"]]
    return [c for c in need if c not in df.columns]
