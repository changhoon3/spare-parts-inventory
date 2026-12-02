"""예측 평가: 정확도, 혼동행렬, k별 정확도, sklearn 결과 비교."""

from typing import Iterable

import pandas as pd
from sklearn.neighbors import KNeighborsClassifier

from model_store import KNNModel


def accuracy(y_true: pd.Series, y_pred: pd.Series) -> float:
    """정확도 = 맞춘 행 수 / 전체 행 수."""
    return float((pd.Series(y_true).to_numpy() == pd.Series(y_pred).to_numpy()).mean())


def confusion_matrix(y_true: pd.Series, y_pred: pd.Series, labels: list[str]) -> pd.DataFrame:
    """행=정답, 열=예측인 혼동행렬."""
    cm = pd.crosstab(pd.Series(y_true.to_numpy(), name="true"),
                     pd.Series(pd.Series(y_pred).to_numpy(), name="predicted"))
    return cm.reindex(index=labels, columns=labels, fill_value=0)


def k_curve(model: KNNModel, df: pd.DataFrame, y_true: pd.Series, ks: Iterable[int],
            metric: str, weights: str) -> pd.DataFrame:
    """k 값별 정확도 표 (k, accuracy, ties)."""
    rows = []
    for k in ks:
        pred = model.predict(df, k=k, metric=metric, weights=weights)
        rows.append({"k": k, "accuracy": accuracy(y_true, pred["predicted_label"]),
                     "ties": int(pred["vote_tie"].sum())})
    return pd.DataFrame(rows)


def best_k(curve: pd.DataFrame) -> int:
    """정확도가 가장 높은 k. 같으면 더 작은(단순한) k."""
    return int(curve.sort_values(["accuracy", "k"], ascending=[False, True]).iloc[0]["k"])


def compare_with_sklearn(model: KNNModel, df: pd.DataFrame, pred: pd.DataFrame,
                         k: int, metric: str, weights: str) -> dict:
    """같은 표준화 데이터로 sklearn KNeighborsClassifier를 돌려 직접 구현 결과와 비교한다.

    sklearn은 동점 시 정렬상 앞선 그룹을 고르므로, 불일치가 동점 행에서만 나는지도 함께 확인한다.
    """
    X_train = model.scale(model.train[[model.x_col, model.y_col]].to_numpy(float))
    clf = KNeighborsClassifier(n_neighbors=k, metric=metric, weights=weights, algorithm="brute")
    clf.fit(X_train, model.train[model.label_col].to_numpy())
    sk = clf.predict(model.scale(model.xy(df)))
    mismatch = sk != pred["predicted_label"].to_numpy()
    ties = pred["vote_tie"].to_numpy()
    return {
        "n": len(df),
        "mismatch": int(mismatch.sum()),
        "mismatch_on_tie": int((mismatch & ties).sum()),
        "mismatch_non_tie": int((mismatch & ~ties).sum()),
        "ties": int(ties.sum()),
    }
