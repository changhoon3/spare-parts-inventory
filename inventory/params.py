"""2단계: 학습기간 데이터만으로 시리즈별 정책 파라미터를 추정하고 발주비용 S를 보정한다."""

from pathlib import Path

import numpy as np
import pandas as pd

import config
from inventory import demand

KEYS = config.INV_SERIES_KEYS
DATE = config.INV_DATE_COL
DEMAND = config.INV_DEMAND_COL


def load_po(path: Path = config.INV_PO_PATH) -> pd.DataFrame:
    """발주 이력을 읽는다 (order_date, receipt_date는 날짜형)."""
    po = pd.read_csv(path, encoding="utf-8-sig")
    for c in ("order_date", "promised_date", "receipt_date"):
        if c in po:
            po[c] = pd.to_datetime(po[c])
    return po


def train_years(hist_train: pd.DataFrame) -> float:
    """학습기간 길이(년) = 주 수 / 52."""
    return hist_train[DATE].nunique() / config.INV_WEEKS_PER_YEAR


def annual_po_count(po: pd.DataFrame, split_date: str, years: float) -> float:
    """N_cur: 학습기간에 발주된(order_date < split_date) PO 건수의 연평균."""
    return float((po["order_date"] < pd.Timestamp(split_date)).sum()) / years


def calibrate_s_order(D: np.ndarray, c: np.ndarray, n_cur: float,
                      h: float = config.INV_HOLDING_RATE) -> float:
    """현재 발주 업무량 유지 기준 S = (h/2) · (Σ√(D·c) / N_cur)².

    EOQ에서 시리즈별 연간 발주 횟수는 √(D·h·c / (2S))이고, 그 합을 N_cur와 같게 두면 이 식이 된다.
    """
    D, c = np.asarray(D, float), np.asarray(c, float)
    return float(h / 2 * (np.sqrt(D * c).sum() / n_cur) ** 2)


def lead_time_samples(po: pd.DataFrame, split_date: str,
                      receipt_in_train: bool = config.INV_LT_RECEIPT_IN_TRAIN) -> dict[str, list[int]]:
    """품목별 실측 리드타임(주) 목록. 주 = ceil((receipt_date − order_date) 일수 / 7).

    학습기간에 발주된 PO만 쓰며, receipt_in_train=True면 입고도 학습기간 안인 PO만 쓴다(누수 방지).
    """
    cut = pd.Timestamp(split_date)
    sel = po[po["order_date"] < cut]
    if receipt_in_train:
        sel = sel[sel["receipt_date"] < cut]
    weeks = np.ceil((sel["receipt_date"] - sel["order_date"]).dt.days / 7).astype(int)
    return {pid: sorted(w.tolist()) for pid, w in weeks.groupby(sel["part_id"])}


def lead_time_stats(samples: dict[str, list[int]], ddof: int = config.INV_SIGMA_DDOF) -> pd.DataFrame:
    """품목별 실측 리드타임 표본 수·평균·표준편차(주)."""
    rows = []
    for pid, w in samples.items():
        a = np.asarray(w, float)
        rows.append({"part_id": pid, "n_lt_obs": len(a), "L_obs_mean": a.mean(),
                     "sigma_L": a.std(ddof=ddof) if len(a) > ddof else 0.0})
    return pd.DataFrame(rows, columns=["part_id", "n_lt_obs", "L_obs_mean", "sigma_L"])  # 샘플 0개여도 컬럼 유지


def weekly_demand_matrix(hist_train: pd.DataFrame) -> pd.DataFrame:
    """경험분포용 학습기간 주간 수요: 행 = (part_id, site_id), 열 = 주(날짜 문자열), 값 = 수요."""
    wide = hist_train.pivot_table(index=KEYS, columns=DATE, values=DEMAND, aggfunc="sum", fill_value=0)
    wide.columns = [d.strftime("%Y-%m-%d") for d in wide.columns]
    return wide


def inflate_for_fit(row: dict, series, margin: float) -> tuple[dict, np.ndarray]:
    """수요 여유: 정책 fit에 쓰는 학습 수요 통계와 주간 수요를 (1 + margin)배로 키운 사본.

    margin = 0이면 그대로 돌려준다 (기존 결과와 완전히 같음). 시뮬레이션 수요는 바꾸지 않는다.
    """
    if not margin:
        return row, np.asarray(series)
    f = 1.0 + float(margin)
    out = dict(row)
    for c in config.INV_MARGIN_SCALED_COLS:
        if c in out and out[c] is not None:
            out[c] = float(out[c]) * f
    return out, np.asarray(series, float) * f


def build_params(
    hist_train: pd.DataFrame,
    parts: pd.DataFrame,
    lt_samples: dict[str, list[int]],
    ddof: int = config.INV_SIGMA_DDOF,
) -> pd.DataFrame:
    """(part_id, site_id)별 정책 파라미터 한 행.

    mu_week, sigma_week(ddof=1), D_annual, unit_cost, criticality_class, target_fill, demand_type,
    L_weeks = ceil(lead_time_days/7), L_prime = L_weeks + 1, 실측 LT 평균·sigma_L,
    sigma_LTD = √(L'·σ² + μ²·σ_L²).
    """
    g = hist_train.groupby(KEYS)[DEMAND]
    p = pd.DataFrame({"mu_week": g.mean(), "sigma_week": g.std(ddof=ddof), "n_weeks": g.size()}).reset_index()
    p["D_annual"] = config.INV_WEEKS_PER_YEAR * p["mu_week"]

    cls = demand.classify(hist_train, parts=parts)[[*KEYS, config.INV_DEMAND_TYPE_COL]]
    p = p.merge(cls, on=KEYS, how="left", validate="one_to_one")
    attrs = parts[["part_id", "unit_cost", "criticality_class", "lead_time_days"]]
    p = p.merge(attrs, on="part_id", how="left", validate="many_to_one")
    p["target_fill"] = p["criticality_class"].map(config.INV_TARGET_FILL)

    p["L_weeks"] = np.ceil(p["lead_time_days"] / 7).astype(int)
    p["L_prime"] = p["L_weeks"] + 1
    p = p.merge(lead_time_stats(lt_samples, ddof), on="part_id", how="left", validate="many_to_one")
    p["n_lt_obs"] = p["n_lt_obs"].fillna(0).astype(int)
    p["L_obs_mean"] = p["L_obs_mean"].astype(float)
    p["sigma_L"] = p["sigma_L"].astype(float).fillna(0.0)  # 실측이 없으면 리드타임 변동 0으로 둔다
    p["sigma_LTD"] = np.sqrt(p["L_prime"] * p["sigma_week"] ** 2 + p["mu_week"] ** 2 * p["sigma_L"] ** 2)

    cols = [*KEYS, "mu_week", "sigma_week", "D_annual", "n_weeks", "unit_cost", "criticality_class",
            "target_fill", config.INV_DEMAND_TYPE_COL, "lead_time_days", "L_weeks", "L_prime",
            "n_lt_obs", "L_obs_mean", "sigma_L", "sigma_LTD"]
    return p[cols].sort_values(KEYS).reset_index(drop=True)

