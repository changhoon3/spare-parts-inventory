"""3단계 서비스 계층: 사분면 → 그룹 → 그룹별 고정 모델로 시리즈별 최종 재고 계획을 계산한다.

나중에 HTML/API가 호출할 진입점. 이 모듈의 함수는 print·파일 쓰기를 하지 않는다 (저장·그림은 CLI 쪽).
- 손잡이(k 또는 p): 기존 select.tune_knob 이분탐색으로 학습기간 104주에서 target_fill을 만족하는 최소값.
  단 fixed_knob이 있는 모델(SafetyBaseStock: 임계비율 CR = p/(p+h))은 튜닝 없이 비용 비율로 정한다.
- 시험기간(2024년 52주): 학습기간 값으로 fit한 그대로 시뮬레이션 (재튜닝 없음).
- 비용 열(holding/ordering/shortage/total_cost)은 시험기간 시뮬레이션을 연 단위로 환산한 값.
  품절비는 cost_model(b = α/(1−α) × 주당 보관비, α = 목표 충족률)로 시험 시뮬레이션에서만 계산한다.
- 그룹은 키(사분면)로 구분하고 이름 컬럼은 inventory.groups에서 가져온다.
"""

from concurrent.futures import ProcessPoolExecutor
from numbers import Number
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd

import config
from inventory import cost_model, groups, select
from inventory.models import get_model
from inventory.models.base import json_safe, param_dict
from inventory.params import inflate_for_fit
from inventory.policies import POLICIES, fit_policy
from inventory.simulate import make_lead_time_sampler, series_seed, simulate

KEYS = config.INV_SERIES_KEYS

PLAN_COLUMNS = [
    "part_id", "site_id", "quadrant", "policy_group", "policy_group_code", "policy_group_name", "model",
    "order_cost_source", "order_cost", "knob", "met_train", "review_type", "order_cycle_weeks",
    "sim_order_interval_weeks", "order_qty", "reorder_point_s", "order_up_to_S", "safety_stock",
    "avg_inventory", "max_inventory", "holding_cost", "ordering_cost", "shortage_cost", "total_cost",
    "fill_rate_train", "fill_rate_test", "cycle_service_level", "met_test", "q_floor_hit",
    # 보조 열
    "demand_type", "criticality_class", "target_fill", "knob_name", "period_weeks", "sim_avg_order_qty",
    "eoq_raw", "annual_cost_formula", "excluded_reason", "test_note",
]
NAME_COLUMNS = list(groups.COLUMNS)


def build_rows(params: pd.DataFrame, demand_classes: pd.DataFrame, parts: pd.DataFrame,
               train_weeks: pd.DataFrame, test_weeks: pd.DataFrame,
               order_cost_mode: str = config.INV_ORDER_COST_MODE,
               lt_samples: Optional[dict[str, list[int]]] = None,
               demand_margin: float = config.INV_DEMAND_MARGIN) -> list[dict]:
    """plan_series 입력 행을 만든다. 순번(index)은 params를 (part_id, site_id)로 정렬한 순서 = 4단계와 같은 seed 순서."""
    p = params.sort_values(KEYS).reset_index(drop=True)
    p = p.merge(demand_classes[[*KEYS, "quadrant"]], on=KEYS, how="left", validate="one_to_one")
    p = p.merge(parts[["part_id", config.INV_FOC_COL]], on="part_id", how="left", validate="many_to_one")
    rows = []
    for i, r in enumerate(p.to_dict("records")):
        key = (r["part_id"], r["site_id"])
        r.update(index=i, order_cost_mode=order_cost_mode, demand_margin=demand_margin,
                 train_series=train_weeks.loc[key].to_numpy(int).tolist(),
                 test_series=(test_weeks.loc[key].to_numpy(int).tolist() if key in test_weeks.index else None),
                 lt_samples=(lt_samples or {}).get(r["part_id"]) if lt_samples is not None else None)
        rows.append(r)
    return rows


def _order_cost(row: dict, overrides: dict) -> tuple[float, str]:
    """발주 1건 비용과 출처. overrides['order_cost']는 숫자(직접 값) 또는 'foc'/'calibrated'."""
    oc = overrides.get("order_cost", row.get("order_cost_mode", config.INV_ORDER_COST_MODE))
    if isinstance(oc, Number) and not isinstance(oc, bool):
        return float(oc), "override"
    if oc == "foc":
        return float(row[config.INV_FOC_COL]), "foc"
    if oc == "calibrated":
        return float(config.INV_S_ORDER), "calibrated"
    raise ValueError(f"order_cost는 숫자, 'foc', 'calibrated' 중 하나여야 합니다: {oc}")


def _excluded(row: dict, reason: str) -> dict:
    out = {c: None for c in PLAN_COLUMNS}
    out.update({k: row.get(k) for k in ("part_id", "site_id", "quadrant", "demand_type", "criticality_class",
                                        "target_fill")})
    out["excluded_reason"] = reason
    return out


def plan_series(row: dict, overrides: Optional[dict] = None) -> dict:
    """한 시리즈의 계획. overrides로 target_fill, h, order_cost, model, demand_margin을 바꿔 볼 수 있다.

    row: build_rows가 만든 dict (params 열 + quadrant + fixed_ordering_cost + train/test_series + lt_samples + index).
    """
    ov = overrides or {}
    key = groups.group_key(row.get("quadrant"))
    if key is None:
        return json_safe(_excluded(row, "NoDemand: 학습기간 수요 > 0인 주가 없어 그룹 없음"))
    model_id = ov.get("model") or groups.group_model(key)
    model = get_model(model_id)
    sim_policy = model_id                                  # 시뮬레이터 정책 이름 = 모델 id
    target = float(ov.get("target_fill", row["target_fill"]))
    h = float(ov.get("h", config.INV_HOLDING_RATE))
    S_o, source = _order_cost(row, ov)

    train = np.asarray(row["train_series"], int)
    has_test = row.get("test_series") is not None          # 시험 파일에 없는 시리즈면 시험 지표는 비움
    test = np.asarray(row["test_series"] if has_test else [], int)
    seed = series_seed(int(row["index"]))
    L = int(row["L_weeks"])
    sampler_train = make_lead_time_sampler(L, len(train), row.get("lt_samples"), seed)
    sampler_test = make_lead_time_sampler(L, len(test), row.get("lt_samples"), seed)

    fixed = POLICIES[sim_policy].fixed_knob(row, target, h)
    if fixed is None:
        tuned = select.tune_knob(sim_policy, row, train, sampler_train, target, S_order=S_o, h=h)
    else:                                                        # 비용 비율로 정한 손잡이: 학습기간 충족률만 확인
        r = simulate(fit_policy(sim_policy, row, train, fixed, S_order=S_o, h=h), train, sampler_train,
                     row["unit_cost"], h, S_o)
        tuned = {"knob": fixed, "met": r.fill_rate >= target, "fill_rate": r.fill_rate}
    knob = tuned["knob"]
    margin = float(ov.get("demand_margin", row.get("demand_margin", 0.0)) or 0.0)
    fit_row, fit_train = inflate_for_fit(row, train, margin)     # 수요 여유: fit만 키운 수요로
    policy = fit_policy(sim_policy, fit_row, fit_train, knob, S_order=S_o, h=h)
    fill_train = tuned["fill_rate"]
    if margin:                                                   # 여유를 둔 최종 정책의 학습기간 충족률
        fill_train = simulate(policy, train, make_lead_time_sampler(L, len(train), row.get("lt_samples"), seed),
                              row["unit_cost"], h, S_o).fill_rate
    res = (simulate(policy, test, sampler_test, row["unit_cost"], h, S_o, alpha=target)   # 시험: 품절비 포함
           if has_test else None)
    p = param_dict(fit_row, S_o, h)
    p["train_series"] = fit_train
    p["shortage_per_week"] = cost_model.shortage_cost_per_week(row["unit_cost"], None, holding_rate=h, alpha=target)
    f = model.compute(p, knob)

    years = len(test) / config.INV_WEEKS_PER_YEAR
    t = (lambda attr, scale=1.0: getattr(res, attr) / scale if has_test else None)
    out = {
        "part_id": row["part_id"], "site_id": row["site_id"], "quadrant": key,
        **groups.group_columns(key),
        "model": model_id, "order_cost_source": source, "order_cost": S_o, "knob": knob,
        "met_train": bool(tuned["met"]) and fill_train >= target, "review_type": model.META["review_type"],
        "order_cycle_weeks": f["order_cycle_weeks"], "sim_order_interval_weeks": t("avg_order_interval_weeks"),
        "order_qty": f["order_qty"], "reorder_point_s": f["s"], "order_up_to_S": f["S"],
        "safety_stock": f["safety_stock"], "avg_inventory": t("avg_onhand_value", row["unit_cost"]),
        "max_inventory": policy.max_inventory(),
        "holding_cost": t("holding_cost", years), "ordering_cost": t("ordering_cost", years),
        "shortage_cost": t("shortage_cost", years), "total_cost": t("total_cost", years),
        "cycle_service_level": t("cycle_service_level"),
        "fill_rate_train": fill_train, "fill_rate_test": t("fill_rate"),
        "met_test": (res.fill_rate >= target) if has_test else None, "q_floor_hit": bool(f["q_floor_hit"]),
        "demand_type": row.get("demand_type"), "criticality_class": row.get("criticality_class"),
        "target_fill": target, "knob_name": POLICIES[sim_policy].knob_name, "period_weeks": f.get("T"),
        "sim_avg_order_qty": t("avg_order_qty"), "eoq_raw": f["eoq_raw"],
        "annual_cost_formula": f["annual_cost_formula"], "excluded_reason": None,
        "test_note": None if has_test else "활성 시험 파일에 이 시리즈가 없어 시험 지표 없음",
    }
    return json_safe(out)


def _plan_chunk(args: tuple) -> list[dict]:
    rows, overrides = args
    return [plan_series(r, overrides) for r in rows]


def group_summary(items: pd.DataFrame) -> list[dict]:
    """그룹별 요약 (INV_GROUPS 순서). 숫자는 items에서만 계산하므로 이름을 바꿔도 값은 같다."""
    out = []
    for key in groups.ordered_keys():
        g = items[items["quadrant"] == key]
        g = g[g["excluded_reason"].isna()] if "excluded_reason" in g else g
        n = len(g)
        mean = (lambda c: float(g[c].astype(float).mean()) if n else None)
        out.append({
            "quadrant": key, **groups.group_columns(key), "model": groups.group_model(key), "n_series": n,
            "mean_total_cost": mean("total_cost"), "sum_total_cost": float(g["total_cost"].sum()) if n else 0.0,
            "mean_holding_cost": mean("holding_cost"), "mean_ordering_cost": mean("ordering_cost"),
            "mean_shortage_cost": mean("shortage_cost"),
            **{f"sum_{c}": float(g[c].sum()) if n else 0.0 for c in ("holding_cost", "ordering_cost", "shortage_cost")},
            "mean_cycle_service_level": mean("cycle_service_level"),
            "mean_fill_rate_train": mean("fill_rate_train"), "mean_fill_rate_test": mean("fill_rate_test"),
            "met_train_share": mean("met_train"), "met_test_share": mean("met_test"),
            "unmet_train": int((~g["met_train"].astype(bool)).sum()) if n else 0,
            "q_floor_hit": int(g["q_floor_hit"].astype(bool).sum()) if n else 0,
        })
    return json_safe(out)


def plan_all(rows: Sequence[dict], overrides: Optional[dict] = None, workers: int = 1,
             meta: Optional[dict] = None) -> dict[str, Any]:
    """전체 계획: {"meta", "items", "group_summary"}. workers > 1이면 시리즈를 나눠 병렬 계산."""
    rows = list(rows)
    chunks = [c for c in np.array_split(np.arange(len(rows)), max(1, workers) * 4) if len(c)]
    jobs = [([rows[i] for i in c], overrides) for c in chunks]
    if workers <= 1:
        parts = [_plan_chunk(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            parts = list(ex.map(_plan_chunk, jobs))
    items = [it for p in parts for it in p]
    df = pd.DataFrame(items, columns=PLAN_COLUMNS)
    m = {"groups": groups.groups_snapshot(), "overrides": overrides or {}, "n_items": len(items),
         "n_excluded": int(df["excluded_reason"].notna().sum()), **(meta or {})}
    return {"meta": json_safe(m), "items": items, "group_summary": group_summary(df)}


def compare_single(rows: Sequence[dict], margins: Sequence[float] = config.INV_COMPARE_MARGINS,
                   models: Sequence[str] = config.INV_COMPARE_SINGLE_MODELS, workers: int = 1) -> pd.DataFrame:
    """그룹별 모델("group") vs 전 시리즈 단일 모델, 수요 여유마다 시험기간 (총비용, 목표 달성 비율, 평균 충족률).

    모든 방식이 같은 수요·리드타임·발주비용·h·손잡이 튜닝 규칙을 쓴다 (모델만 다름).
    """
    out = []
    for m in margins:
        rs = [{**r, "demand_margin": m} for r in rows]
        for name, ov in [("group", None), *[(x, {"model": x}) for x in models]]:
            it = pd.DataFrame(plan_all(rs, ov, workers)["items"], columns=PLAN_COLUMNS)
            it = it[it["excluded_reason"].isna()]
            out.append({"method": name, "demand_margin": m, "n_series": len(it),
                        "total_cost": float(it["total_cost"].sum()),
                        **{c: float(it[c].sum()) for c in ("holding_cost", "ordering_cost", "shortage_cost")},
                        "met_share": float(it["met_test"].astype(bool).mean()),
                        "mean_fill_rate": float(it["fill_rate_test"].mean()),
                        "mean_cycle_service_level": float(it["cycle_service_level"].mean())})
    return pd.DataFrame(out)


def equal_service_cost(curves: pd.DataFrame, service: str = "met_share") -> pd.DataFrame:
    """그룹별 방식의 각 점과 같은 서비스 수준에서 단일 모델 비용(곡선 선형 보간)과 절감률.

    단일 모델 곡선 범위 밖이면 비용·절감률은 NaN (외삽하지 않음). 절감률 = (단일 − 그룹) / 단일 × 100.
    """
    g = curves[curves["method"] == "group"].sort_values("demand_margin")
    out = []
    for name, c in curves[curves["method"] != "group"].groupby("method", sort=False):
        c = c.sort_values(service)
        x, y = c[service].to_numpy(float), c["total_cost"].to_numpy(float)
        for _, r in g.iterrows():
            v = r[service]
            cost = float(np.interp(v, x, y)) if x.min() <= v <= x.max() else float("nan")
            out.append({"single": name, "service": service, "group_margin": r["demand_margin"], "service_level": v,
                        "group_cost": r["total_cost"], "single_cost_at_same_service": cost,
                        "saving_pct": (cost - r["total_cost"]) / cost * 100 if cost == cost else float("nan")})
    return pd.DataFrame(out)


def relabel(items: pd.DataFrame, meta: dict) -> tuple[pd.DataFrame, dict, list[dict]]:
    """숫자는 그대로 두고 그룹 이름 컬럼·meta의 그룹 정보·group_summary만 현재 INV_GROUPS로 다시 만든다."""
    new = groups.apply_group_columns(items)
    excluded = new["excluded_reason"].notna() if "excluded_reason" in new else pd.Series(False, index=new.index)
    for c in NAME_COLUMNS:
        new.loc[excluded, c] = None
    m = {**meta, "groups": groups.groups_snapshot()}
    return new, json_safe(m), group_summary(new)


def numeric_columns(df: pd.DataFrame) -> list[str]:
    """relabel 전후 비교용 숫자·불리언 열."""
    return [c for c in df.columns if c not in NAME_COLUMNS and pd.api.types.is_numeric_dtype(df[c])]
