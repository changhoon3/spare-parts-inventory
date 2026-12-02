"""5단계: 2024년(시험기간) 시뮬레이션으로 방식별 비용·서비스를 비교한다. 4단계 결과는 그대로 쓰고 재튜닝하지 않는다.

방식 (모두 같은 수요·같은 리드타임 샘플·같은 S·h)
- single:   전 시리즈 EOQ_ROP (4단계 튜닝 손잡이)
- current:  CurrentRule (4단계 튜닝 손잡이)
- proposed: 학습기간 타입 → 4단계 확정 모델 (4단계 튜닝 손잡이)
- oracle:   시험 결과를 보고 시리즈별로 후보 4종 중 목표 만족 + 최저비용 정책 (상한선, 참고용).
            목표를 만족한 정책이 없으면 fill rate가 가장 높은 정책.
"""

import json
from dataclasses import asdict
from pathlib import Path
from typing import Mapping, Optional, Union

import numpy as np
import pandas as pd
from scipy import stats

import config
from inventory.params import inflate_for_fit
from inventory.policies import fit_policy, policy_outputs
from inventory.simulate import make_lead_time_sampler, series_seed, simulate

KEYS = config.INV_SERIES_KEYS
TYPE = config.INV_DEMAND_TYPE_COL
METHODS = ("single", "current", "proposed", "oracle")


def load_selection(select_dir: Path) -> tuple[dict, pd.DataFrame]:
    """4단계 산출물: type_model_map.json 전체 문서와 tuned_knobs.csv."""
    doc = json.loads((Path(select_dir) / "type_model_map.json").read_text(encoding="utf-8"))
    tuned = pd.read_csv(Path(select_dir) / "tuned_knobs.csv", encoding="utf-8-sig")
    return doc, tuned


def simulate_test(params: pd.DataFrame, train_weeks: pd.DataFrame, test_weeks: pd.DataFrame,
                  tuned: pd.DataFrame, lt_samples: Optional[dict[str, list[int]]] = None,
                  S_order: Union[float, Mapping[str, float]] = config.INV_S_ORDER,
                  h: float = config.INV_HOLDING_RATE, demand_margin: float = 0.0) -> pd.DataFrame:
    """시리즈 × 정책(튜닝된 정책 전부)을 시험기간 수요로 시뮬레이션한다.

    정책 fit에는 학습기간 params·학습 주간 수요·4단계 손잡이만 쓰고, 시험 수요는 시뮬레이션 입력으로만 쓴다.
    시리즈 seed는 4단계와 같은 순번(params를 KEYS로 정렬한 순서)을 쓴다.
    웹 검증용 확장 (5단계 결과는 그대로): test_weeks에 없는 시리즈와 tuned에 없는 (시리즈, 정책)은 건너뛰고,
    S_order는 공통 상수 또는 {part_id: 발주비용} (8단계 부품별 FOC).
    demand_margin > 0이면 정책 fit만 학습 수요 × (1 + 여유)로 한다 (params.inflate_for_fit, 8단계 --demand-margin).
    """
    keyed = params.sort_values(KEYS).reset_index(drop=True)
    knobs = tuned.set_index([*KEYS, "policy"])["knob"]
    policies = sorted(tuned["policy"].unique())
    rows = []
    for i, row in enumerate(keyed.to_dict("records")):
        key = (row["part_id"], row["site_id"])
        train = train_weeks.loc[key].to_numpy(int)
        if key not in test_weeks.index:
            continue
        test = test_weeks.loc[key].to_numpy(int)
        lt = lt_samples.get(row["part_id"]) if lt_samples is not None else None
        sampler = make_lead_time_sampler(int(row["L_weeks"]), len(test), lt, series_seed(i))
        S_o = float(S_order[row["part_id"]]) if isinstance(S_order, Mapping) else S_order
        for name in policies:
            if (*key, name) not in knobs.index:
                continue
            knob = float(knobs.loc[(*key, name)])
            fit_row, fit_train = inflate_for_fit(row, train, demand_margin)
            pol = fit_policy(name, fit_row, fit_train, knob, S_order=S_o, h=h)
            res = simulate(pol, test, sampler, row["unit_cost"], h, S_o)
            rows.append({**{k: row[k] for k in (*KEYS, TYPE, "criticality_class", "target_fill", "unit_cost")},
                         "policy": name, "knob": knob, "s": pol.s, "S": pol.S, "Q": pol.Q, "R": pol.R,
                         **asdict(res), **{f"out_{k}": v for k, v in policy_outputs(pol, res).items()}})
    out = pd.DataFrame(rows)
    out["test_met"] = out["fill_rate"] >= out["target_fill"]
    return out


def assemble_methods(test_sims: pd.DataFrame, type_model: dict[str, str],
                     candidates=config.INV_CANDIDATE_POLICIES) -> pd.DataFrame:
    """정책별 시험 결과에서 방식 4개(single/current/proposed/oracle)의 시리즈별 행을 고른다."""
    sims = test_sims.copy()
    sims["proposed_policy"] = sims[TYPE].map(type_model)
    parts = [
        sims[sims["policy"] == "EOQ_ROP"].assign(method="single"),
        sims[sims["policy"] == "CurrentRule"].assign(method="current"),
        sims[sims["policy"] == sims["proposed_policy"]].assign(method="proposed"),
    ]
    cand = sims[sims["policy"].isin(candidates)].copy()
    # 목표 만족 우선 → 비용 오름차순 (만족 정책이 없으면 fill rate 내림차순 → 비용)
    cand["_rank_met"] = ~cand["test_met"]
    cand["_rank_fill"] = np.where(cand["test_met"], 0.0, -cand["fill_rate"])
    oracle = (cand.sort_values([*KEYS, "_rank_met", "_rank_fill", "total_cost"])
              .groupby(KEYS, as_index=False).head(1).drop(columns=["_rank_met", "_rank_fill"]))
    parts.append(oracle.assign(method="oracle"))
    out = pd.concat(parts, ignore_index=True).drop(columns=["proposed_policy"])
    out["method"] = pd.Categorical(out["method"], METHODS, ordered=True)
    return out.sort_values([*KEYS, "method"]).reset_index(drop=True)


def summarize(items: pd.DataFrame) -> pd.DataFrame:
    """방식별 총비용 합, 평균 fill rate, 중요도별 평균 fill rate, 목표 달성 비율."""
    g = items.groupby("method", observed=True)
    out = pd.DataFrame({
        "total_cost": g["total_cost"].sum(),
        "holding_cost": g["holding_cost"].sum(),
        "ordering_cost": g["ordering_cost"].sum(),
        "n_orders": g["n_orders"].sum(),
        "mean_fill_rate": g["fill_rate"].mean(),
        "target_met_share": g["test_met"].mean(),
        "stockout_weeks": g["stockout_weeks"].sum(),
    })
    by_class = items.pivot_table(index="method", columns="criticality_class", values="fill_rate",
                                 aggfunc="mean", observed=True)
    out = out.join(by_class.add_prefix("fill_rate_"))
    met_class = items.pivot_table(index="method", columns="criticality_class", values="test_met",
                                  aggfunc="mean", observed=True)
    out = out.join(met_class.add_prefix("target_met_"))
    return out.reset_index()


def paired_test(items: pd.DataFrame, a: str, b: str, only_both_met: bool = False) -> dict:
    """시리즈 짝으로 a vs b 총비용 Wilcoxon 부호순위 검정 (양측). 차이 = a − b."""
    wide = items.pivot_table(index=KEYS, columns="method", values="total_cost", observed=True)
    met = items.pivot_table(index=KEYS, columns="method", values="test_met", observed=True).astype(bool)
    sel = (met[a] & met[b]) if only_both_met else pd.Series(True, index=wide.index)
    d = (wide.loc[sel, a] - wide.loc[sel, b]).to_numpy()
    res = stats.wilcoxon(wide.loc[sel, a], wide.loc[sel, b], zero_method="wilcox", alternative="two-sided")
    return {"comparison": f"{a} vs {b}", "subset": "both met target" if only_both_met else "all series",
            "n_pairs": int(sel.sum()), "n_nonzero": int((d != 0).sum()),
            "median_diff": float(np.median(d)), "mean_diff": float(d.mean()),
            "median_pct_diff": float(np.median(d / wide.loc[sel, b].to_numpy()) * 100),
            "share_a_cheaper": float((d < 0).mean()),
            "total_a": float(wide.loc[sel, a].sum()), "total_b": float(wide.loc[sel, b].sum()),
            "wilcoxon_stat": float(res.statistic), "p_value": float(res.pvalue)}


def final_policy(params: pd.DataFrame, tuned: pd.DataFrame, type_model: dict[str, str]) -> pd.DataFrame:
    """확정 정책표. 학습기간 값만 쓴다(정책 파라미터 = 4단계 fit, 시뮬레이션 평균 = 4단계 학습 시뮬레이션)."""
    p = params[[*KEYS, TYPE]].copy()
    p["model"] = p[TYPE].map(type_model)
    t = tuned.rename(columns={"policy": "model"})
    out = p.merge(t, on=[*KEYS, "model"], how="left", suffixes=("", "_t"), validate="one_to_one")
    return pd.DataFrame({
        "part_id": out["part_id"], "site_id": out["site_id"], "demand_type": out[TYPE], "model": out["model"],
        "주문주기_주": out["out_order_cycle_weeks"], "주문량": out["out_order_qty"],
        "재주문점_s": out["out_s"], "목표재고_S": out["out_S"], "안전재고": out["out_safety_stock"],
        "knob": out["knob"], "train_met": out["met"],
    }).sort_values(KEYS).reset_index(drop=True)
