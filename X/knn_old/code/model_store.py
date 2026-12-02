"""고정 학습 데이터(model/) 저장·로드와 외부 호출용 예측 API.

사용 예 (다른 프로젝트에서):
    from model_store import load_model
    model = load_model()                  # 또는 load_model("path/to/model")
    out = model.predict(df, k=5)          # predicted_label, vote, vote_share, nearest_distance 추가
"""

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

import config
from classifier import quadrant_classify
from knn import KNNResult, fit_scaler, knn_predict, standardize


def build_model(
    labeled: pd.DataFrame,
    x_col: str,
    y_col: str,
    method: str,
    source_files: list[str],
    k: int = config.K,
    metric: str = config.METRIC,
    weights: str = config.WEIGHTS,
    label_col: str = config.LABEL_COL,
) -> tuple[pd.DataFrame, dict]:
    """label이 붙은 DataFrame(attrs에 thresholds 포함)으로 학습 데이터와 meta를 만든다."""
    train = labeled[[x_col, y_col, label_col]].reset_index(drop=True)
    mean, std = fit_scaler(train[[x_col, y_col]].to_numpy(float))
    xt, yt = labeled.attrs["thresholds"]
    meta = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_files": source_files,
        "n_train": len(train),
        "columns": {"x": x_col, "y": y_col, "label": label_col},
        "threshold": {"method": method, "x": xt, "y": yt,
                      "rule": "value <= threshold -> Low/Short"},
        "labels": labeled.attrs.get("label_order", sorted(train[label_col].unique())),
        "label_counts": {k_: int(v) for k_, v in train[label_col].value_counts().items()},
        "scaler": {"type": "standard", "mean": mean.tolist(), "std": std.tolist()},
        "knn_defaults": {"k": k, "metric": metric, "weights": weights},
    }
    return train, meta


def save_model(train: pd.DataFrame, meta: dict, model_dir: Path = config.MODEL_DIR,
               overwrite: bool = False) -> None:
    """학습 데이터와 meta.json을 저장한다. 이미 있으면 overwrite=True일 때만 덮어쓴다."""
    model_dir = Path(model_dir)
    meta_path = model_dir / config.META_NAME
    if meta_path.exists() and not overwrite:
        raise FileExistsError(f"고정된 학습 데이터가 이미 있습니다: {model_dir}\n"
                              "다시 만들려면 --overwrite 옵션을 명시하세요.")
    model_dir.mkdir(parents=True, exist_ok=True)
    train.to_csv(model_dir / config.TRAIN_DATA_NAME, index=False, encoding="utf-8-sig")
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


@dataclass
class KNNModel:
    """고정된 학습 데이터 + meta. 기준값·스케일러는 저장된 값만 사용하며 다시 계산하지 않는다."""
    train: pd.DataFrame
    meta: dict

    @property
    def x_col(self) -> str:
        return self.meta["columns"]["x"]

    @property
    def y_col(self) -> str:
        return self.meta["columns"]["y"]

    @property
    def label_col(self) -> str:
        return self.meta["columns"]["label"]

    @property
    def thresholds(self) -> tuple[float, float]:
        return self.meta["threshold"]["x"], self.meta["threshold"]["y"]

    @property
    def labels(self) -> list[str]:
        return list(self.meta["labels"])

    def scale(self, X: np.ndarray) -> np.ndarray:
        """meta에 저장된 학습 데이터 기준 평균/표준편차로 표준화한다."""
        s = self.meta["scaler"]
        return standardize(X, np.array(s["mean"]), np.array(s["std"]))

    def xy(self, df: pd.DataFrame) -> np.ndarray:
        """df에서 x, y 열을 수치 배열로 꺼낸다. 결측/비수치가 있으면 에러."""
        missing = [c for c in (self.x_col, self.y_col) if c not in df.columns]
        if missing:
            raise KeyError(f"컬럼이 없습니다: {missing}")
        X = df[[self.x_col, self.y_col]].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        if np.isnan(X).any():
            raise ValueError("x/y에 결측 또는 비수치 값이 있습니다. data_loader.clean_numeric으로 먼저 정리하세요.")
        return X

    def resolve_params(self, k: Optional[int], metric: Optional[str], weights: Optional[str]) -> tuple[int, str, str]:
        """인자 > meta.knn_defaults 순서로 KNN 설정을 정한다."""
        d = self.meta["knn_defaults"]
        return k or d["k"], metric or d["metric"], weights or d["weights"]

    def kneighbors(self, X: np.ndarray, k: Optional[int] = None, metric: Optional[str] = None,
                   weights: Optional[str] = None) -> KNNResult:
        """원본 스케일의 (n, 2) 배열에 대해 KNN 원시 결과(이웃 인덱스 포함)를 반환한다."""
        k, metric, weights = self.resolve_params(k, metric, weights)
        X_train = self.scale(self.train[[self.x_col, self.y_col]].to_numpy(float))
        return knn_predict(X_train, self.train[self.label_col].to_numpy(), self.scale(X),
                           k, metric, weights)

    def predict(self, df: pd.DataFrame, k: Optional[int] = None, metric: Optional[str] = None,
                weights: Optional[str] = None) -> pd.DataFrame:
        """df 복사본에 predicted_label, vote(예: 4/5), vote_share, vote_tie, nearest_distance를 추가해 반환한다."""
        k, metric, weights = self.resolve_params(k, metric, weights)
        res = self.kneighbors(self.xy(df), k, metric, weights)
        out = df.copy()
        out["predicted_label"] = res.labels
        out["vote"] = [f"{c}/{k}" for c in res.vote_count]
        out["vote_share"] = res.vote_share.round(4)
        out["vote_tie"] = res.is_tie
        out["nearest_distance"] = res.nn_dist[:, 0].round(4)
        return out

    def true_labels(self, df: pd.DataFrame) -> pd.Series:
        """정답 label. df에 label 컬럼이 있으면 그대로, 없으면 고정 기준값으로 계산한다."""
        if self.label_col in df.columns:
            return df[self.label_col]
        xt, yt = self.thresholds
        return quadrant_classify(df, self.x_col, self.y_col, method="custom",
                                 x_thr=xt, y_thr=yt, label_col=self.label_col)[self.label_col]

    def overlap_count(self, df: pd.DataFrame) -> int:
        """df의 (x, y) 쌍 중 학습 데이터에도 있는 행 수. 0보다 크면 평가가 낙관적일 수 있다."""
        train_pairs = set(map(tuple, self.train[[self.x_col, self.y_col]].to_numpy(float)))
        return sum(tuple(r) in train_pairs for r in self.xy(df))


def load_model(model_dir: Path = config.MODEL_DIR) -> KNNModel:
    """model/ 폴더에서 고정 학습 데이터와 meta.json을 읽어 KNNModel을 만든다."""
    model_dir = Path(model_dir)
    meta_path = model_dir / config.META_NAME
    if not meta_path.exists():
        raise FileNotFoundError(f"{meta_path}가 없습니다. 먼저 `python main.py train`을 실행하세요.")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    train = pd.read_csv(model_dir / config.TRAIN_DATA_NAME, encoding="utf-8-sig")
    return KNNModel(train=train, meta=meta)
