"""4단계: 학습기간 104주 시뮬레이션으로 손잡이를 튜닝하고 타입별 모델을 확정한다.

1. 손잡이: fill rate가 손잡이에 대해 단조 증가한다고 보고, target_fill을 만족하는 최소 손잡이를 이분탐색.
   상한에서도 못 채우면 상한 + unmet.
2. 시리즈별 승자: 목표를 만족한 후보 4종 중 총비용 최소.
3. 타입별 모델: 후보 4종이 모두 목표를 만족한 시리즈(공통 집합)에서 평균 총비용이 가장 낮은 정책.
"""

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np
import pandas as pd

import config
from inventory.policies import POLICIES, fit_policy, policy_outputs
from inventory.simulate import SimResult, make_lead_time_sampler, series_seed, simulate

KEYS = config.INV_SERIES_KEYS
TYPE = config.INV_DEMAND_TYPE_COL


def knob_range(policy: str) -> tuple[str, float, float, float]:
    """정책의 손잡이 이름, 하한, 상한, 이분탐색 종료 폭."""
    name = POLICIES[policy].knob_name
    lo, hi = config.INV_KNOB_RANGES[name]
    return name, lo, hi, config.INV_KNOB_TOL[name]


def tune_knob(policy: str, row: dict, series: np.ndarray, sampler: Callable[[int], int],
              target: float, S_order: float = config.INV_S_ORDER,
              h: float = config.INV_HOLDING_RATE) -> dict:
    """target fill rate를 만족하는 최소 손잡이를 이분탐색으로 찾는다.

    불변식: fill(lo) < target ≤ fill(hi). hi − lo ≤ tol이 되면 hi를 답으로 쓴다.
    반환: knob, met, n_sims와 그 손잡이의 시뮬레이션 결과·아웃풋.
    """
    knob_name, lo, hi, tol = knob_range(policy)

    def run(knob: float) -> tuple[object, SimResult]:
        pol = fit_policy(policy, row, series, knob, S_order=S_order, h=h)
        return pol, simulate(pol, series, sampler, row["unit_cost"], h, S_order)

    n = 1
    pol, res = run(hi)
    if res.fill_rate < target:
        best, met = (hi, pol, res), False                 # 상한에서도 미달
    else:
        n += 1
        pol_lo, res_lo = run(lo)
        if res_lo.fill_rate >= target:
            best, met = (lo, pol_lo, res_lo), True         # 하한에서 이미 만족
        else:
            best, met = (hi, pol, res), True
            while hi - lo > tol:
                mid = (lo + hi) / 2
                n += 1
                pol_m, res_m = run(mid)
                if res_m.fill_rate >= target:
                    hi, best = mid, (mid, pol_m, res_m)
                else:
                    lo = mid
    knob, pol, res = best
    return {"policy": policy, "knob_name": knob_name, "knob": knob, "met": met, "n_sims": n,
            "s": pol.s, "S": pol.S, "Q": pol.Q, "R": pol.R, **asdict(res),
            **{f"out_{k}": v for k, v in policy_outputs(pol, res).items()}}


def tune_series(row: dict, series: np.ndarray, index: int, policies: Sequence[str],
                lt_samples: Optional[Sequence[int]] = None, S_order: float = config.INV_S_ORDER,
                h: float = config.INV_HOLDING_RATE) -> list[dict]:
    """한 시리즈의 모든 정책 손잡이를 같은 수요·같은 리드타임 샘플로 튜닝한다."""
    sampler = make_lead_time_sampler(int(row["L_weeks"]), len(series), lt_samples, series_seed(index))
    head = {k: row[k] for k in (*KEYS, TYPE, "criticality_class", "target_fill")}
    return [{**head, **tune_knob(p, row, series, sampler, row["target_fill"], S_order, h)} for p in policies]


def _tune_chunk(args: tuple) -> list[dict]:
    rows, matrix, idx, policies, lt_by_part, S_order, h = args
    out = []
    for row, series, i in zip(rows, matrix, idx):
        lt = lt_by_part.get(row["part_id"]) if lt_by_part is not None else None
        out.extend(tune_series(row, series, i, policies, lt, S_order, h))
    return out


def tune_all(params: pd.DataFrame, demand_weeks: pd.DataFrame,
             policies: Sequence[str] = config.INV_ALL_POLICIES,
             lt_samples: Optional[dict[str, list[int]]] = None, workers: int = 1,
             S_order: float = config.INV_S_ORDER, h: float = config.INV_HOLDING_RATE) -> pd.DataFrame:
    """전체 시리즈 × 정책 튜닝. 시리즈 순번(seed)은 params를 (part_id, site_id)로 정렬한 순서."""
    keyed = params.sort_values(KEYS).set_index(KEYS)
    matrix = demand_weeks.loc[keyed.index].to_numpy(int)
    rows = keyed.reset_index().to_dict("records")
    chunks = np.array_split(np.arange(len(rows)), max(1, workers) * 4)
    jobs = [([rows[i] for i in c], matrix[c], c.tolist(), tuple(policies), lt_samples, S_order, h) for c in chunks]
    if workers <= 1:
        parts = [_tune_chunk(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            parts = list(ex.map(_tune_chunk, jobs))
    return pd.DataFrame([r for p in parts for r in p])


def pick_winners(tuned: pd.DataFrame, candidates: Sequence[str] = config.INV_CANDIDATE_POLICIES) -> pd.DataFrame:
    """시리즈별 승자: 목표를 만족한 후보 정책 중 총비용 최소. 없으면 winner = NaN."""
    cand = tuned[tuned["policy"].isin(candidates)]
    cost = cand.pivot_table(index=[*KEYS, TYPE], columns="policy", values="total_cost")
    met = cand.pivot_table(index=[*KEYS, TYPE], columns="policy", values="met").astype(bool)
    masked = cost.where(met)
    out = pd.DataFrame(index=cost.index)
    any_met = masked.notna().any(axis=1)                  # 모두 미달인 행은 idxmin이 정의되지 않음
    out["winner"] = pd.Series(np.nan, index=cost.index, dtype=object)
    out.loc[any_met, "winner"] = masked[any_met].idxmin(axis=1)
    out["winner_cost"] = masked.min(axis=1)
    out["n_met"] = met.sum(axis=1)
    out["all_met"] = out["n_met"] == len(candidates)
    out = out.join(cost.add_prefix("cost_")).join(met.add_prefix("met_"))
    out = out.reset_index()
    out["hypothesis"] = out[TYPE].map(config.INV_HYPOTHESIS_POLICY)
    return out


def type_summary(tuned: pd.DataFrame, winners: pd.DataFrame,
                 policies: Sequence[str] = config.INV_ALL_POLICIES) -> pd.DataFrame:
    """타입 × 정책별 지표: 목표 만족 비율, 공통 집합 평균 비용, 정책별 만족 집합 평균 비용, 승리 비율."""
    t = tuned.merge(winners[[*KEYS, "all_met"]], on=KEYS)
    rows = []
    for (typ, pol), g in t[t["policy"].isin(policies)].groupby([TYPE, "policy"]):
        w = winners[(winners[TYPE] == typ) & winners["winner"].notna()]
        rows.append({
            TYPE: typ, "policy": pol, "n_series": len(g),
            "met_share": g["met"].mean(),
            "mean_cost_common": g.loc[g["all_met"], "total_cost"].mean(),
            "n_common": int(g["all_met"].sum()),
            "mean_cost_own_met": g.loc[g["met"], "total_cost"].mean(),
            "mean_fill": g["fill_rate"].mean(),
            "win_share": (w["winner"] == pol).mean() if pol in config.INV_CANDIDATE_POLICIES else np.nan,
        })
    return pd.DataFrame(rows)


def type_model_map(summary: pd.DataFrame, candidates: Sequence[str] = config.INV_CANDIDATE_POLICIES) -> dict:
    """타입별 최종 모델 = 공통 집합 평균 총비용 최소 후보. 가설 매핑과의 일치 여부와 대안 기준 결과도 기록."""
    out = {}
    for typ, g in summary[summary["policy"].isin(candidates)].groupby(TYPE):
        g = g.set_index("policy")
        model = g["mean_cost_common"].idxmin()
        alt = g["mean_cost_own_met"].idxmin()
        out[typ] = {
            "model": model,
            "hypothesis": config.INV_HYPOTHESIS_POLICY.get(typ),
            "matches_hypothesis": model == config.INV_HYPOTHESIS_POLICY.get(typ),
            "n_series": int(g["n_series"].iloc[0]),
            "n_common": int(g["n_common"].iloc[0]),
            "mean_cost_common": g["mean_cost_common"].round(2).to_dict(),
            "win_share": g["win_share"].round(4).to_dict(),
            "met_share": g["met_share"].round(4).to_dict(),
            "model_by_own_met_mean": alt,
        }
    return out


def save_selection(out_dir: Path, tuned: pd.DataFrame, winners: pd.DataFrame, summary: pd.DataFrame,
                   mapping: dict, meta: dict, overwrite: bool = False) -> None:
    """4단계 결과를 저장한다. 실수로 덮어쓰지 않도록 이미 있으면 overwrite=True일 때만 덮어쓴다."""
    out_dir = Path(out_dir)
    if (out_dir / "type_model_map.json").exists() and not overwrite:
        raise FileExistsError(f"4단계 결과가 이미 있습니다: {out_dir}\n다시 만들려면 --overwrite를 명시하세요.")
    out_dir.mkdir(parents=True, exist_ok=True)
    tuned.to_csv(out_dir / "tuned_knobs.csv", index=False, encoding="utf-8-sig")
    winners.to_csv(out_dir / "winners.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(out_dir / "type_policy_summary.csv", index=False, encoding="utf-8-sig")
    doc = {"created_at": datetime.now().isoformat(timespec="seconds"), **meta, "types": mapping}
    (out_dir / "type_model_map.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
