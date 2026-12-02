"""분류 로직.

모든 분류 함수는 공통 시그니처를 따른다:
    fn(df, x_col, y_col, **kwargs) -> DataFrame  (label 컬럼이 추가된 복사본)
기준선이 있는 방식은 df.attrs["thresholds"] = (x_thr, y_thr)를 설정해 plotter가 점선을 그리게 한다.
새 방식은 함수를 작성하고 @register("이름")만 붙이면 main.py의 --classifier로 선택할 수 있다.
"""

from typing import Callable, Optional

import pandas as pd

import config

Classifier = Callable[..., pd.DataFrame]
CLASSIFIERS: dict[str, Classifier] = {}


def register(name: str) -> Callable[[Classifier], Classifier]:
    """분류 함수를 CLASSIFIERS 레지스트리에 등록하는 데코레이터."""
    def deco(fn: Classifier) -> Classifier:
        CLASSIFIERS[name] = fn
        return fn
    return deco


def compute_threshold(series: pd.Series, method: str, custom: Optional[float] = None) -> float:
    """median / mean / custom 방식으로 기준값을 계산한다."""
    if method == "median":
        return float(series.median())
    if method == "mean":
        return float(series.mean())
    if method == "custom":
        if custom is None:
            raise ValueError("method='custom'이면 기준값을 직접 입력해야 합니다.")
        return float(custom)
    raise ValueError(f"알 수 없는 기준 방식: {method}")


@register("quadrant")
def quadrant_classify(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    method: str = config.THRESHOLD_METHOD,
    x_thr: Optional[float] = None,
    y_thr: Optional[float] = None,
    labels: dict[tuple[bool, bool], str] = config.QUADRANT_LABELS,
    label_col: str = config.LABEL_COL,
    **_: object,
) -> pd.DataFrame:
    """두 축의 기준값으로 4사분면 분류한다. 기준값과 같으면 낮은 쪽(<=)에 포함한다."""
    xt = compute_threshold(df[x_col], method, x_thr)
    yt = compute_threshold(df[y_col], method, y_thr)
    out = df.copy()
    out[label_col] = [labels[(x > xt, y > yt)] for x, y in zip(out[x_col], out[y_col])]
    out.attrs["thresholds"] = (xt, yt)
    out.attrs["label_order"] = list(labels.values())
    return out


@register("foc_cv2")
def foc_cv2_classify(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    x_thr: Optional[float] = None,
    y_thr: Optional[float] = None,
    labels: dict[tuple[bool, bool], str] = config.INV_DEMAND_TYPES,
    label_col: str = config.LABEL_COL,
    no_demand_label: str = config.INV_NO_DEMAND,
    **_: object,
) -> pd.DataFrame:
    """고정주문비용 × CV² 수요 분류. x = fixed_ordering_cost, y = CV².

    - X: x > ε(x_thr)이면 높음, x ≤ ε이면 낮음 ('0 또는 사실상 0'). ε는 데이터에서 계산해 넘겨야 한다.
    - Y: y ≥ y_thr(기본 0.49)이면 높음 (quadrant와 달리 기준값과 같으면 높은 쪽).
    y가 결측(수요 주 0개)이면 no_demand_label. 결과에 x_high, y_high 불리언 열을 함께 붙인다.
    """
    if x_thr is None:
        raise ValueError("foc_cv2 분류에는 ε(x_thr)가 필요합니다.")
    xt = float(x_thr)
    yt = config.INV_CV2_THRESHOLD if y_thr is None else float(y_thr)
    out = df.copy()
    x = pd.to_numeric(out[x_col], errors="coerce")
    y = pd.to_numeric(out[y_col], errors="coerce")
    if x.isna().any():
        raise ValueError(f"{x_col}에 결측 또는 비수치 값이 있습니다.")
    undefined = y.isna()
    out["x_high"] = x > xt
    out["y_high"] = (y >= yt).astype("boolean").mask(undefined)
    out[label_col] = [no_demand_label if bad else labels[(bool(xh), bool(yh))]
                      for xh, yh, bad in zip(out["x_high"], out["y_high"].fillna(False), undefined)]
    out.attrs["thresholds"] = (xt, yt)
    out.attrs["label_order"] = list(labels.values())
    return out


def classify(df: pd.DataFrame, name: str, x_col: str, y_col: str, **kwargs: object) -> pd.DataFrame:
    """이름으로 분류 함수를 찾아 실행한다."""
    if name not in CLASSIFIERS:
        raise ValueError(f"알 수 없는 분류 방식: {name} (가능: {list(CLASSIFIERS)})")
    return CLASSIFIERS[name](df, x_col, y_col, **kwargs)
