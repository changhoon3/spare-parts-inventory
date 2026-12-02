"""6단계: 민감도(S, h, 목표 fill rate)와 분류 안정성. 이 실험 안에서만 4~5단계를 다시 돌린다(재튜닝 허용).

4~5단계 산출물 파일은 읽거나 쓰지 않고, 같은 함수를 메모리에서 다시 실행한다.
"""

from typing import Optional

import numpy as np
import pandas as pd

import config
from inventory import evaluate_inv as ev, select

KEYS = config.INV_SERIES_KEYS
TYPE = config.INV_DEMAND_TYPE_COL
COMPARED = ("single", "current", "proposed")


def stratified_sample(params: pd.DataFrame, n: int, seed: int = config.INV_SEED) -> pd.DataFrame:
    """타입 비율을 유지한 n개 시리즈 표본 (n <= 0 이거나 전체 이상이면 전체)."""
    if n <= 0 or n >= len(params):
        return params
    frac = n / len(params)
    parts = [g.sample(n=max(1, round(len(g) * frac)), random_state=seed) for _, g in params.groupby(TYPE)]
    return pd.concat(parts).sort_values(KEYS).reset_index(drop=True)


def run_scenario(params: pd.DataFrame, train_weeks: pd.DataFrame, test_weeks: pd.DataFrame,
                 S_order: float, h: float, target_fill: Optional[float] = None,
                 lt_samples: Optional[dict] = None, workers: int = 1) -> dict:
    """4단계(튜닝·모델 확정)와 5단계(시험 시뮬레이션·방식 조립)를 한 조합으로 다시 실행한다.

    target_fill을 주면 전 시리즈의 목표 fill rate를 그 값으로 바꾼다.
    """
    p = params.copy()
    if target_fill is not None:
        p["target_fill"] = target_fill
    tuned = select.tune_all(p, train_weeks, lt_samples=lt_samples, workers=workers, S_order=S_order, h=h)
    winners = select.pick_winners(tuned)
    mapping = select.type_model_map(select.type_summary(tuned, winners))
    type_model = {t: v["model"] for t, v in mapping.items()}
    sims = ev.simulate_test(p, train_weeks, test_weeks, tuned, lt_samples, S_order, h)
    items = ev.assemble_methods(sims, type_model)
    return {"tuned": tuned, "mapping": mapping, "type_model": type_model, "sims": sims, "items": items}


def scenario_metrics(items: pd.DataFrame) -> dict:
    """방식별 시험기간 총비용·평균 fill rate·목표 달성 비율과 ③의 ①·② 대비 절감률(%)."""
    g = items.groupby("method", observed=True)
    total, fill, met = g["total_cost"].sum(), g["fill_rate"].mean(), g["test_met"].mean()
    out = {}
    for m in COMPARED:
        out[f"cost_{m}"] = float(total[m])
        out[f"fill_{m}"] = float(fill[m])
        out[f"met_{m}"] = float(met[m])
    out["saving_vs_single_pct"] = (1 - total["proposed"] / total["single"]) * 100
    out["saving_vs_current_pct"] = (1 - total["proposed"] / total["current"]) * 100
    return out


def cost_service_points(items: pd.DataFrame, target: float) -> pd.DataFrame:
    """비용–서비스 곡선 점: 방식별 (시험기간 평균 fill rate, 총비용)."""
    g = items[items["method"].isin(COMPARED)].groupby("method", observed=True)
    return pd.DataFrame({"target_fill": target, "method": list(g.groups),
                         "mean_fill_rate": g["fill_rate"].mean().values,
                         "total_cost": g["total_cost"].sum().values,
                         "target_met_share": g["test_met"].mean().values})


def stability_losses(sims: pd.DataFrame, types: pd.DataFrame, type_model: dict[str, str],
                     mapping_name: str) -> pd.DataFrame:
    """학습 ↔ 시험 타입이 바뀐 시리즈에서 '학습 타입 모델'과 '시험 타입 모델'의 시험기간 비용 차이.

    loss = cost(학습 타입 모델) − cost(시험 타입 모델). 양수면 학습 분류를 따른 탓에 더 비싸졌다는 뜻.
    시험 타입이 NoDemand인 시리즈는 매핑할 모델이 없어 제외한다.
    types 컬럼: part_id, site_id, demand_type(학습), demand_type_test.
    """
    changed = types[(types[TYPE] != types[f"{TYPE}_test"]) & types[f"{TYPE}_test"].isin(type_model)].copy()
    changed["model_train"] = changed[TYPE].map(type_model)
    changed["model_test"] = changed[f"{TYPE}_test"].map(type_model)
    cost = sims.set_index([*KEYS, "policy"])[["total_cost", "fill_rate"]]
    idx_tr = pd.MultiIndex.from_frame(changed[[*KEYS, "model_train"]])
    idx_te = pd.MultiIndex.from_frame(changed[[*KEYS, "model_test"]])
    changed["cost_train_model"] = cost["total_cost"].reindex(idx_tr).to_numpy()
    changed["cost_test_model"] = cost["total_cost"].reindex(idx_te).to_numpy()
    changed["fill_train_model"] = cost["fill_rate"].reindex(idx_tr).to_numpy()
    changed["fill_test_model"] = cost["fill_rate"].reindex(idx_te).to_numpy()
    changed["loss"] = changed["cost_train_model"] - changed["cost_test_model"]
    changed["loss_pct"] = changed["loss"] / changed["cost_test_model"] * 100
    changed.insert(0, "mapping", mapping_name)
    return changed.reset_index(drop=True)


def stability_summary(losses: pd.DataFrame) -> pd.DataFrame:
    """매핑별 손실 분포 요약."""
    def q(s: pd.Series, p: float) -> float:
        return float(s.quantile(p)) if len(s) else np.nan
    rows = []
    for name, g in losses.groupby("mapping", sort=False):
        diff = g["model_train"] != g["model_test"]
        rows.append({"mapping": name, "n_changed_type": len(g), "n_model_differs": int(diff.sum()),
                     "loss_median": q(g["loss"], .5), "loss_pct_median": q(g["loss_pct"], .5),
                     "loss_pct_median_model_differs": q(g.loc[diff, "loss_pct"], .5),
                     "loss_pct_p90": q(g["loss_pct"], .9), "loss_sum": float(g["loss"].sum()),
                     "share_train_model_cheaper": float((g["loss"] < 0).mean()) if len(g) else np.nan})
    return pd.DataFrame(rows)
