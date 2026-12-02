"""1단계: 주간 수요 이력 로드, 학습/시험 분리, (part_id, site_id)별 고정주문비용 × CV² 수요 분류.

- X = 부품 fixed_ordering_cost(FOC). ε = 비율 × median(FOC > 0인 부품). FOC ≤ ε 낮음, > ε 높음.
- Y = CV² = (수요 > 0인 주의 수요량 std(ddof=0) / mean)². 0.49 이상이면 높음.
- 분리 변환 좌표(sep_x, sep_y): 기준점을 원점으로 옮기고 축 주변에 폭 m의 빈 띠를 둔다.
ε, s_a, s_b, m은 학습기간 값으로만 정하고(classify_meta), 시험기간에는 그대로 적용한다.
"""

from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

import config
from inventory.classifier import classify as run_classifier

KEYS = config.INV_SERIES_KEYS
DATE = config.INV_DATE_COL
DEMAND = config.INV_DEMAND_COL
FOC = config.INV_FOC_COL
TYPE = config.INV_DEMAND_TYPE_COL


def load_history(path: Path = config.INV_HISTORY_PATH) -> pd.DataFrame:
    """주간 이력에서 date, site_id, part_id, consumption_qty만 읽는다.

    date가 월요일이 아니거나 (part_id, site_id, date)가 중복이면 경고를 출력한다(값은 고치지 않음).
    """
    hist = pd.read_csv(path, usecols=[DATE, *KEYS, DEMAND], parse_dates=[DATE], encoding="utf-8-sig")
    not_monday = int((hist[DATE].dt.weekday != 0).sum())
    dup = int(hist.duplicated([*KEYS, DATE]).sum())
    if not_monday or dup:
        print(f"[warn] 월요일이 아닌 date {not_monday}행, 중복 (part_id, site_id, date) {dup}행")
    return hist[[DATE, *KEYS, DEMAND]].sort_values([*KEYS, DATE]).reset_index(drop=True)


def load_parts(path: Path = config.INV_PARTS_PATH) -> pd.DataFrame:
    """부품 표(parts_master 컬럼 + fixed_ordering_cost)를 읽는다."""
    parts = pd.read_csv(path, encoding="utf-8-sig")
    if FOC not in parts.columns:
        raise KeyError(f"{Path(path).name}에 {FOC} 컬럼이 없습니다.")
    return parts


def split_by_date(hist: pd.DataFrame, split_date: str = config.INV_SPLIT_DATE) -> tuple[pd.DataFrame, pd.DataFrame]:
    """학습 = date < split_date, 시험 = date >= split_date."""
    cut = pd.Timestamp(split_date)
    return hist[hist[DATE] < cut].copy(), hist[hist[DATE] >= cut].copy()


def demand_stats(hist: pd.DataFrame, ddof: int = config.INV_STD_DDOF) -> pd.DataFrame:
    """시리즈별 수요 통계.

    - n_weeks: 기간 주 수, n_demand: 수요 > 0인 주 수
    - CV2 = (수요 > 0인 주의 수요량 std(ddof=0) / mean)² (n_demand = 0이면 NaN, 1이면 0)
    - mean_week, std_week: 0을 포함한 전체 주간 수요의 평균·표준편차 (std는 ddof 인자)
    - low_data: n_demand ≤ INV_LOW_DATA_MAX
    """
    g = hist.groupby(KEYS)[DEMAND]
    out = pd.DataFrame({
        "n_weeks": g.size(),
        "n_demand": (hist[DEMAND] > 0).groupby([hist[k] for k in KEYS]).sum().astype(int),
        "mean_week": g.mean(),
        "std_week": g.std(ddof=ddof),
    })
    pos = hist[hist[DEMAND] > 0].groupby(KEYS)[DEMAND]
    out["CV2"] = (pos.std(ddof=0) / pos.mean()) ** 2          # 수요 주 0개인 시리즈는 NaN
    out["low_data"] = out["n_demand"] <= config.INV_LOW_DATA_MAX
    return out.reset_index()[[*KEYS, "CV2", "n_demand", "n_weeks", "mean_week", "std_week", "low_data"]]


def missing_foc_parts(hist: pd.DataFrame, parts: pd.DataFrame) -> list[str]:
    """이력에는 있는데 부품 표에 없거나 FOC가 결측인 part_id 목록."""
    known = set(parts.loc[parts[FOC].notna(), "part_id"])
    return sorted(set(hist["part_id"]) - known)


def _log_gaps(foc: np.ndarray, cv2: np.ndarray, eps: float, cv2_thr: float) -> tuple[np.ndarray, np.ndarray]:
    """a = |log1p(foc) − log1p(ε)|, b = |log1p(cv2) − log1p(cv2_thr)|."""
    return np.abs(np.log1p(foc) - np.log1p(eps)), np.abs(np.log1p(cv2) - np.log1p(cv2_thr))


def fit_classify_meta(stats: pd.DataFrame, ratio: float = config.INV_FOC_ZERO_RATIO,
                      cv2_thr: float = config.INV_CV2_THRESHOLD, m: float = config.INV_SEP_MARGIN) -> dict:
    """학습기간 시리즈(stats: part_id, fixed_ordering_cost, CV2)에서 ε, s_a, s_b를 정한다.

    - ε = ratio × median(FOC > 0인 부품의 FOC) — 부품 단위(중복 없이)로 계산
    - s_a, s_b = 학습 시리즈의 a, b 중앙값 (CV²가 정의된 시리즈만, 0이면 1)
    """
    by_part = stats.drop_duplicates("part_id")[FOC]
    positive = by_part[by_part > 0]
    if positive.empty:
        raise ValueError("FOC > 0인 부품이 없어 ε를 정할 수 없습니다.")
    pos_median = float(positive.median())
    eps = ratio * pos_median
    ok = stats["CV2"].notna()
    a, b = _log_gaps(stats.loc[ok, FOC].to_numpy(float), stats.loc[ok, "CV2"].to_numpy(float), eps, cv2_thr)
    s_a = float(np.median(a)) if len(a) else 1.0
    s_b = float(np.median(b)) if len(b) else 1.0
    return {
        "eps": eps,
        "eps_basis": {"ratio": ratio, "positive_foc_median": pos_median, "n_positive_parts": int(len(positive)),
                      "n_zero_parts": int((by_part == 0).sum()), "rule": "FOC <= eps -> low, FOC > eps -> high"},
        "cv2_threshold": cv2_thr,
        "cv2_rule": "CV2 >= threshold -> high",
        "margin_m": m,
        "s_a": s_a if s_a > 0 else 1.0,
        "s_b": s_b if s_b > 0 else 1.0,
        "transform": "sep_x = (+1 if foc_high else -1) * (m + |log1p(FOC) - log1p(eps)| / s_a); "
                     "sep_y = (+1 if cv2_high else -1) * (m + |log1p(CV2) - log1p(cv2_threshold)| / s_b)",
        "fitted_on": "training period series",
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }


def separate_quadrants(foc: np.ndarray, cv2: np.ndarray, x_high: np.ndarray, y_high: pd.Series,
                       eps: float, cv2_thr: float, s_a: float, s_b: float,
                       m: float = config.INV_SEP_MARGIN) -> tuple[np.ndarray, np.ndarray]:
    """분리 변환: 기준점을 원점으로 옮기고 축 주변에 폭 m의 빈 띠를 둔다 (순수 함수).

    sep_x = (+1 if x_high else −1) × (m + a / s_a),  sep_y = (+1 if y_high else −1) × (m + b / s_b)
    부호는 분류 규칙(x_high, y_high)에서 가져오므로 기준값과 같은 점도 0이 아니라 ±m에 놓인다.
    y_high가 결측(수요 주 0개)이면 두 좌표 모두 NaN.
    """
    y_high = pd.Series(y_high, dtype="boolean").reset_index(drop=True)
    known = y_high.notna().to_numpy()
    xs = np.where(np.asarray(x_high, bool), 1.0, -1.0)
    ys = np.where(y_high.fillna(False).to_numpy(bool), 1.0, -1.0)
    cv2 = np.where(known, np.asarray(cv2, float), cv2_thr)   # 결측 자리는 계산만 통과시키고 아래에서 NaN 처리
    a, b = _log_gaps(np.asarray(foc, float), cv2, eps, cv2_thr)
    sep_x = xs * (m + a / s_a)
    sep_y = ys * (m + b / s_b)
    sep_x[~known] = np.nan
    sep_y[~known] = np.nan
    return sep_x, sep_y


def classify(hist: pd.DataFrame, ddof: int = config.INV_STD_DDOF, *, parts: Optional[pd.DataFrame] = None,
             meta: Optional[dict] = None) -> pd.DataFrame:
    """시리즈별 수요 통계에 demand_type(고정주문비용 × CV²)과 분리 변환 좌표를 붙인다.

    parts를 생략하면 config.INV_PARTS_PATH를 읽는다. 이력의 모든 part_id에 FOC가 있어야 한다.
    meta를 주면(학습기간 값) ε·s_a·s_b를 다시 계산하지 않고 그대로 쓴다.
    결과 attrs["classify_meta"]에 실제로 쓴 meta를 담는다.
    """
    parts = load_parts() if parts is None else parts
    missing = missing_foc_parts(hist, parts)
    if missing:
        raise ValueError(f"FOC가 없는 part_id {len(missing)}개: {missing}")
    stats = demand_stats(hist, ddof).merge(parts[["part_id", FOC]], on="part_id", how="left",
                                           validate="many_to_one")
    meta = fit_classify_meta(stats) if meta is None else meta
    labeled = run_classifier(stats, "foc_cv2", FOC, "CV2", x_thr=meta["eps"], y_thr=meta["cv2_threshold"],
                             label_col=TYPE)
    labeled = labeled.rename(columns={"x_high": "foc_high", "y_high": "cv2_high"})
    labeled["quadrant"] = [config.INV_FOC_QUADRANTS[(bool(xh), bool(yh))] if pd.notna(yh) else np.nan
                           for xh, yh in zip(labeled["foc_high"], labeled["cv2_high"])]
    labeled["sep_x"], labeled["sep_y"] = separate_quadrants(
        labeled[FOC], labeled["CV2"], labeled["foc_high"], labeled["cv2_high"],
        meta["eps"], meta["cv2_threshold"], meta["s_a"], meta["s_b"], meta["margin_m"])
    cols = [*KEYS, "CV2", "n_demand", TYPE, "mean_week", "std_week", "n_weeks", "low_data",
            FOC, "foc_high", "cv2_high", "sep_x", "sep_y", "quadrant"]
    result = labeled[cols]
    result.attrs = {**labeled.attrs, "classify_meta": meta}
    return result


def type_order() -> list[str]:
    """보고용 타입 순서: Q1~Q4 + NoDemand."""
    return [*config.INV_DEMAND_TYPES.values(), config.INV_NO_DEMAND]


def build_demand_classes(
    train_cls: pd.DataFrame,
    test_cls: pd.DataFrame,
    parts: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """학습 분류(기본 컬럼) + 시험 분류(_test 접미사) + 부품 속성을 시리즈 단위로 합친다.

    시험기간 분류는 안정성 확인용 참고값이며, 이후 단계의 타입은 학습기간 분류(demand_type)를 쓴다.
    """
    static = [c for c in ("n_weeks", FOC) if c in test_cls.columns]  # 기간과 무관한 열은 한 번만
    test = test_cls.drop(columns=static).set_index(KEYS).add_suffix("_test").reset_index()
    out = train_cls.merge(test, on=KEYS, how="outer", validate="one_to_one")
    out["type_stable"] = out[TYPE] == out[f"{TYPE}_test"]
    if parts is not None:
        attrs = [c for c in config.INV_PART_ATTRS if c in parts.columns]
        out = out.merge(parts[["part_id", *attrs]], on="part_id", how="left", validate="many_to_one")
    return out.sort_values(KEYS).reset_index(drop=True)


def type_counts(demand_classes: pd.DataFrame) -> pd.DataFrame:
    """타입별 학습/시험 시리즈 수."""
    counts = pd.DataFrame({
        "train": demand_classes[TYPE].value_counts(),
        "test": demand_classes[f"{TYPE}_test"].value_counts(),
    }).reindex(type_order()).fillna(0).astype(int)
    counts = counts[(counts.sum(axis=1) > 0) | (counts.index != config.INV_NO_DEMAND)]
    counts.index.name = TYPE
    return counts.reset_index()


def stability_crosstab(demand_classes: pd.DataFrame) -> pd.DataFrame:
    """행 = 학습기간 타입, 열 = 시험기간 타입인 교차표 (합계 포함)."""
    seen = set(demand_classes[TYPE]) | set(demand_classes[f"{TYPE}_test"])
    order = [x for x in type_order() if x in seen or x != config.INV_NO_DEMAND]
    ct = pd.crosstab(demand_classes[TYPE], demand_classes[f"{TYPE}_test"])
    ct = ct.reindex(index=order, columns=order, fill_value=0)
    ct.index.name, ct.columns.name = "train_type", "test_type"
    ct["total"] = ct.sum(axis=1)
    ct.loc["total"] = ct.sum(axis=0)
    return ct


def classify_test(file_id: Optional[str] = None, classes_dir: Path = config.INV_RESULTS_DIR / config.INV_STAGE_DIRS["classify"],
                  store=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """시험 파일(기본: 활성 시험 파일)의 시리즈별 그룹을 학습 meta(ε·CV² 기준·s_a·s_b)로 계산한다 (재계산 없음).

    반환: (시리즈별 표, 학습 그룹 × 시험 그룹 교차표)
    표 컬럼: part_id, site_id, train_quadrant, train_type, test_quadrant, test_type, test_sep_x, test_sep_y,
            changed. 적용 모델은 항상 학습 그룹 기준이고, 시험 그룹은 분류가 유지되는지 확인용이다.
    학습에 없는 시리즈는 빠진다.
    """
    import json

    from inventory import datasets

    meta = json.loads((Path(classes_dir) / "classify_meta.json").read_text(encoding="utf-8"))
    train = pd.read_csv(Path(classes_dir) / "demand_classes.csv", encoding="utf-8-sig")
    test_hist = datasets.load_test_history(file_id, store)
    cls = classify(test_hist, meta=meta)
    out = train[[*KEYS, "quadrant", TYPE]].rename(columns={"quadrant": "train_quadrant", TYPE: "train_type"}).merge(
        cls[[*KEYS, "quadrant", TYPE, "sep_x", "sep_y"]].rename(
            columns={"quadrant": "test_quadrant", TYPE: "test_type", "sep_x": "test_sep_x", "sep_y": "test_sep_y"}),
        on=KEYS, how="inner")
    out["changed"] = out["train_type"] != out["test_type"]
    order = type_order()
    ct = pd.crosstab(out["train_type"], out["test_type"]).reindex(
        index=[t for t in order if t in set(out["train_type"])],
        columns=[t for t in order if t in set(out["test_type"])], fill_value=0)
    ct.index.name, ct.columns.name = "train_type", "test_type"
    return out.sort_values(KEYS).reset_index(drop=True), ct
