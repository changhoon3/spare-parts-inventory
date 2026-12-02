"""실행 진입점 (수리부속 재고관리). 모드: split-data / data / classify-demand / build-params / select-models /
plan-inventory / retrain.  웹 화면은 web_app.py.
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Callable, Optional

import pandas as pd

import config


def parse_args(argv: list[str]) -> argparse.Namespace:
    """커맨드라인 인자를 파싱한다."""
    parser = argparse.ArgumentParser(description="수리부속 재고관리 파이프라인")
    sub = parser.add_subparsers(dest="mode", required=True)

    p = sub.add_parser("classify-demand", help="[재고 1단계] (part_id, site_id)별 고정주문비용 × CV² 수요 분류")
    p.add_argument("--parts", type=Path, default=config.INV_PARTS_PATH,
                   help="부품 CSV (parts_master 컬럼 + fixed_ordering_cost)")
    p.add_argument("--out-dir", type=Path, default=config.INV_RESULTS_DIR / config.INV_STAGE_DIRS["classify"])
    p.add_argument("--no-show", action="store_true", help="화면에 띄우지 않음 (PNG는 항상 저장)")

    p = sub.add_parser("build-params", help="[재고 2단계] 학습기간 파라미터 추정 + 발주비용 S 보정")
    p.add_argument("--parts", type=Path, default=config.INV_PARTS_PATH, help="부품 CSV (parts_master_ordering_cost)")
    p.add_argument("--out-dir", type=Path, default=config.INV_RESULTS_DIR / config.INV_STAGE_DIRS["params"])

    p = sub.add_parser("select-models", help="[재고 4단계·비교용] 손잡이 이분탐색 튜닝 + 타입별 모델 확정 (학습기간)")
    p.add_argument("--params-dir", type=Path, default=config.INV_RESULTS_DIR / config.INV_STAGE_DIRS["params"], help="2단계 결과 폴더")
    p.add_argument("--out-dir", type=Path, default=config.INV_RESULTS_DIR / config.INV_STAGE_DIRS["baseline"])
    p.add_argument("--lt-mode", choices=["fixed", "sampled"], default=config.INV_LT_MODE,
                   help="fixed = ceil(lead_time_days/7), sampled = 학습기간 PO 실측 샘플")
    p.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1), help="병렬 프로세스 수")
    p.add_argument("--overwrite", action="store_true", help="기존 4단계 결과 덮어쓰기")
    p.add_argument("--no-show", action="store_true", help="화면에 띄우지 않음 (PNG는 항상 저장)")

    p = sub.add_parser("sensitivity", help="[민감도] 연 보관비율 × 목표 서비스수준 조합별 그룹 비용·서비스수준 (CSV)")
    p.add_argument("--parts", type=Path, default=config.INV_PARTS_PATH, help="부품 CSV (parts_master_ordering_cost)")
    p.add_argument("--classes-dir", type=Path, default=config.INV_RESULTS_DIR / config.INV_STAGE_DIRS["classify"])
    p.add_argument("--params-dir", type=Path, default=config.INV_RESULTS_DIR / config.INV_STAGE_DIRS["params"])
    p.add_argument("--out-dir", type=Path, default=config.INV_RESULTS_DIR / config.INV_STAGE_DIRS["sensitivity"])
    p.add_argument("--order-cost", choices=["foc", "calibrated"], default=config.INV_ORDER_COST_MODE)
    p.add_argument("--lt-mode", choices=["fixed", "sampled"], default=config.INV_LT_MODE)
    p.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1), help="병렬 프로세스 수")

    p = sub.add_parser("split-data", help="[데이터] data/raw를 기준일로 학습/시험 base 파일로 분리 + manifest 생성")
    p.add_argument("--split-date", default=config.INV_SPLIT_DATE, help="학습 = date < 이 날짜 (PO는 order_date 기준)")
    p.add_argument("--overwrite", action="store_true", help="base 파일이 있어도 다시 만들기")

    p = sub.add_parser("data", help="[데이터] 학습/시험 파일 목록·추가·삭제·활성화")
    dsub = p.add_subparsers(dest="data_cmd", required=True)
    dsub.add_parser("list", help="파일 목록과 상태")
    q = dsub.add_parser("add", help="파일 추가 (점검 후 data/train 또는 data/test에 저장)")
    q.add_argument("--role", choices=["train", "test"], required=True)
    q.add_argument("path", type=Path)
    q = dsub.add_parser("remove", help="파일 삭제 (data/trash로 이동)")
    q.add_argument("file_id")
    q = dsub.add_parser("activate", help="시험 파일 활성화")
    q.add_argument("file_id")

    p = sub.add_parser("retrain", help="[데이터] 재학습: classify-demand → build-params → plan-inventory")
    p.add_argument("--full", action="store_true", help="그 뒤에 select-models(4단계, 지금 운영 방식 손잡이)까지")

    p = sub.add_parser("plan-inventory", help="[재고 3단계] 사분면 → 그룹 → 그룹별 고정 모델로 최종 재고 계획")
    p.add_argument("--parts", type=Path, default=config.INV_PARTS_PATH, help="부품 CSV (parts_master_ordering_cost)")
    p.add_argument("--classes-dir", type=Path, default=config.INV_RESULTS_DIR / config.INV_STAGE_DIRS["classify"], help="1단계 결과 폴더")
    p.add_argument("--params-dir", type=Path, default=config.INV_RESULTS_DIR / config.INV_STAGE_DIRS["params"], help="2단계 결과 폴더")
    p.add_argument("--out-dir", type=Path, default=config.INV_RESULTS_DIR / config.INV_STAGE_DIRS["plan"])
    p.add_argument("--order-cost", choices=["foc", "calibrated"], default=config.INV_ORDER_COST_MODE,
                   help="foc = 부품별 fixed_ordering_cost, calibrated = INV_S_ORDER")
    p.add_argument("--lt-mode", choices=["fixed", "sampled"], default=config.INV_LT_MODE)
    p.add_argument("--demand-margin", type=float, default=config.INV_DEMAND_MARGIN,
                   help="수요 여유 (예: 0.1 = 학습 수요의 110%%로 정책 fit, 손잡이는 실제 수요로 튜닝)")
    p.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1), help="병렬 프로세스 수")
    p.add_argument("--overwrite", action="store_true", help="기존 3단계 결과 덮어쓰기")
    p.add_argument("--compare-single", action="store_true",
                   help="그룹별 모델 vs 전 부품 단일 모델 비용–가용률 비교만 실행 (compare_single.csv/png, 계획은 그대로)")
    p.add_argument("--relabel-only", action="store_true",
                   help="시뮬레이션 없이 기존 결과의 그룹 이름 컬럼·JSON·그림만 현재 INV_GROUPS로 다시 만든다")
    p.add_argument("--no-show", action="store_true", help="화면에 띄우지 않음 (PNG는 항상 저장)")

    return parser.parse_args(argv)


# ---------------- 공통 ----------------
def save_csv(df: pd.DataFrame, path: Path, tag: str) -> None:
    """UTF-8(BOM) CSV로 저장한다 (Excel 호환)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"[{tag}] saved -> {path}")


def run_classify_demand(args: argparse.Namespace) -> None:
    """[재고 1단계] 학습/시험 기간별 고정주문비용 × CV² 수요 타입을 분류하고 결과 CSV와 그림을 저장한다."""
    import json

    from inventory import demand
    from inventory.plots import plot_foc_cv2_raw, plot_foc_cv2_separated

    t = config.INV_DEMAND_TYPE_COL
    f = config.INV_FOC_COL
    from inventory import datasets

    train = datasets.load_training_history()                   # 학습 = 학습 파일 전체
    test = datasets.load_test_history()                        # 시험 = 활성 시험 파일
    hist = pd.concat([train, test], ignore_index=True)
    info = datasets.training_info()
    print(f"[demand] {train.groupby(config.INV_SERIES_KEYS).ngroups} series, "
          f"train {train[config.INV_DATE_COL].nunique()} weeks ({info['train_period'][0]} ~ {info['train_period'][1]}), "
          f"test {test[config.INV_DATE_COL].nunique()} weeks ({info['test_file']}), parts = {args.parts.name}")
    parts = demand.load_parts(args.parts)
    missing = demand.missing_foc_parts(hist, parts)
    if missing:
        print(f"[demand] {args.parts.name}에 없거나 {f}가 결측인 part_id {len(missing)}개:")
        print("  " + ", ".join(missing))
        raise SystemExit(f"[demand] 중단: 이력의 모든 part_id에 {f}가 있어야 합니다.")
    train_cls = demand.classify(train, parts=parts)
    meta = train_cls.attrs["classify_meta"]
    test_cls = demand.classify(test, parts=parts, meta=meta)   # 학습기간 ε·s_a·s_b를 그대로 적용
    dc = demand.build_demand_classes(train_cls, test_cls, parts)

    by_part = dc.drop_duplicates("part_id")
    low_max = by_part.loc[~by_part["foc_high"], f].max()
    high_min = by_part.loc[by_part["foc_high"], f].min()
    print(f"[demand] ε = {meta['eps_basis']['ratio']} × {meta['eps_basis']['positive_foc_median']:.4f} "
          f"(FOC > 0 부품 {meta['eps_basis']['n_positive_parts']}개 중앙값) = {meta['eps']:.4f}")
    print(f"[demand] 낮음 그룹 최대 FOC = {low_max:.4f}, 높음 그룹 최소 FOC = {high_min:.4f} "
          f"(부품 낮음 {int((~by_part['foc_high']).sum())}개 / 높음 {int(by_part['foc_high'].sum())}개)")
    print(f"[demand] 분리 변환: m = {meta['margin_m']}, s_a = {meta['s_a']:.4f}, s_b = {meta['s_b']:.4f} (학습기간)")
    print("[demand] criticality_class × foc_high (부품 수)")
    print(pd.crosstab(by_part["criticality_class"], by_part["foc_high"], margins=True).to_string())

    counts = demand.type_counts(dc)
    ct = demand.stability_crosstab(dc)
    stable = dc["type_stable"].mean()
    low = dc[["low_data", "low_data_test"]].sum()
    print(counts.to_string(index=False))
    print(f"[demand] 학습 ↔ 시험 같은 타입 유지: {int(dc['type_stable'].sum())}/{len(dc)} = {stable:.4f}")
    print(f"[demand] 수요 주 <= {config.INV_LOW_DATA_MAX}개(low_data): train {int(low['low_data'])}, "
          f"test {int(low['low_data_test'])}")
    print("[demand] 안정성 교차표 (행=학습, 열=시험)")
    print(ct.to_string())

    out = args.out_dir
    save_csv(dc, out / "demand_classes.csv", "demand")
    save_csv(counts, out / "type_counts.csv", "demand")
    ct.to_csv(out / "stability_crosstab.csv", encoding="utf-8-sig")
    print(f"[demand] saved -> {out / 'stability_crosstab.csv'}")
    (out / "classify_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[demand] saved -> {out / 'classify_meta.json'}")

    show = not args.no_show
    order = list(config.INV_DEMAND_TYPES.values())
    finite = train_cls[train_cls[t] != config.INV_NO_DEMAND]
    plot_foc_cv2_raw(finite, meta["eps"], meta["cv2_threshold"], order, label_col=t,
                     title=f"Fixed ordering cost × CV², training period (n={len(finite)} series)",
                     save_path=out / "foc_cv2_raw.png", show=show)
    quadrant_of = {lb: config.INV_FOC_QUADRANTS[k] for k, lb in config.INV_DEMAND_TYPES.items()}
    plot_foc_cv2_separated(finite, meta["margin_m"], order, quadrant_of, label_col=t,
                           jitter_seed=config.INV_SEED,
                           title="Separated quadrant space, training period\n"
                                 "(x jitter ≤ m/4 away from axis for display only; CSV has exact values)",
                           save_path=out / "foc_cv2_separated.png", show=show)


def run_build_params(args: argparse.Namespace) -> None:
    """[재고 2단계] 학습기간만으로 시리즈별 파라미터, 실측 LT 샘플, 주간 수요 행렬을 저장하고 S를 보정한다."""
    import json

    from inventory import demand, params

    from inventory import datasets

    train = datasets.load_training_history()   # 시험 파일은 쓰지 않는다
    parts = demand.load_parts(args.parts)
    po = datasets.load_training_po()
    # 학습기간 끝 = 마지막 주 마지막 날. PO 규칙 'receipt_date ≤ train_end'를 '< train_end + 1일'로 적용
    cut = (datasets.train_end() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    lt = params.lead_time_samples(po, cut)
    p = params.build_params(train, parts, lt)
    years = params.train_years(train)
    n_cur = params.annual_po_count(po, cut, years)
    s_cal = params.calibrate_s_order(p["D_annual"], p["unit_cost"], n_cur)

    print(f"[params] {len(p)} series, 학습 {train[config.INV_DATE_COL].nunique()}주 ({years:g}년)")
    print("[params] 주간 수요 요약 (시리즈 단위)")
    print(p[["mu_week", "sigma_week", "D_annual", "sigma_LTD"]].describe().round(3).to_string())

    # 실측 LT(주) vs 마스터 LT(주): 품목 단위
    lt_all = params.lead_time_stats(params.lead_time_samples(po, cut, receipt_in_train=False))
    by_part = p.drop_duplicates("part_id")[["part_id", "L_weeks", "L_obs_mean", "sigma_L", "n_lt_obs"]]
    diff = by_part["L_obs_mean"] - by_part["L_weeks"]
    print(f"[params] 실측 LT 샘플: 품목 {len(lt)}개, PO {sum(map(len, lt.values()))}건 "
          f"(입고가 학습기간 안인 PO만, 품목당 {by_part['n_lt_obs'].min()}~{by_part['n_lt_obs'].max()}건)")
    print(f"[params] 실측 평균 LT − 마스터 L_weeks (주): mean {diff.mean():+.3f}, median {diff.median():+.3f}, "
          f"min {diff.min():+.3f}, max {diff.max():+.3f}; |차이| >= 1주 품목 {int((diff.abs() >= 1).sum())}개")
    print(f"[params] sigma_L (주): mean {by_part['sigma_L'].mean():.3f}, max {by_part['sigma_L'].max():.3f}")
    print(f"[params] corr(실측 평균 LT, L_weeks) = {by_part['L_obs_mean'].corr(by_part['L_weeks']):.4f}")
    print(f"[params] 참고: 입고가 2024년인 PO까지 넣으면 실측 평균 LT "
          f"{lt_all['L_obs_mean'].mean():.3f}주 (현재 {by_part['L_obs_mean'].mean():.3f}주)")

    print(f"[params] N_cur = {n_cur:,.1f} 건/년, h = {config.INV_HOLDING_RATE}")
    print(f"[params] S 보정값 = {s_cal:.4f} | config.INV_S_ORDER = {config.INV_S_ORDER}")
    if abs(s_cal - config.INV_S_ORDER) > 0.005 * config.INV_S_ORDER:
        print("[warn] 보정값이 config.INV_S_ORDER와 0.5% 넘게 다릅니다. 입력 데이터나 기간을 확인하세요.")

    out = args.out_dir
    save_csv(p, out / "params.csv", "params")
    (out / "lt_samples.json").write_text(json.dumps(lt, ensure_ascii=False), encoding="utf-8")
    print(f"[params] saved -> {out / 'lt_samples.json'}")
    params.weekly_demand_matrix(train).to_csv(out / "demand_weeks.csv", encoding="utf-8-sig")
    print(f"[params] saved -> {out / 'demand_weeks.csv'}")


def run_select_models(args: argparse.Namespace) -> None:
    """[재고 4단계·비교용] 학습기간 104주 시뮬레이션으로 손잡이를 튜닝하고 타입별 모델을 확정·저장한다."""
    import json
    import time

    from inventory import demand, select
    from inventory.plots import plot_type_policy_costs

    out = args.out_dir
    if (out / "type_model_map.json").exists() and not args.overwrite:
        raise SystemExit(f"[select] 4단계 결과가 이미 있습니다: {out}\n다시 만들려면 --overwrite를 명시하세요.")
    pdir = args.params_dir
    params = pd.read_csv(pdir / "params.csv", encoding="utf-8-sig")
    weeks = pd.read_csv(pdir / "demand_weeks.csv", encoding="utf-8-sig", index_col=[0, 1])
    lt = json.loads((pdir / "lt_samples.json").read_text(encoding="utf-8")) if args.lt_mode == "sampled" else None
    print(f"[select] {len(params)} series × {len(config.INV_ALL_POLICIES)} policies, {weeks.shape[1]} training weeks, "
          f"lead time = {args.lt_mode}, S = {config.INV_S_ORDER}, h = {config.INV_HOLDING_RATE}, workers = {args.workers}")

    t0 = time.perf_counter()
    tuned = select.tune_all(params, weeks, lt_samples=lt, workers=args.workers)
    elapsed = time.perf_counter() - t0
    print(f"[select] tuning done in {elapsed:.1f}s ({int(tuned['n_sims'].sum()):,} simulations, "
          f"{tuned['n_sims'].mean():.1f} per series·policy)")

    winners = select.pick_winners(tuned)
    summary = select.type_summary(tuned, winners)
    mapping = select.type_model_map(summary)

    t = config.INV_DEMAND_TYPE_COL
    order = list(config.INV_DEMAND_TYPES.values())
    print("[select] unmet (상한 손잡이로도 목표 미달) 시리즈 수")
    print(tuned.pivot_table(index="policy", columns=t, values="met", aggfunc=lambda m: int((~m.astype(bool)).sum()))
          .reindex(columns=order).to_string())
    print(f"[select] 후보 4종 모두 미달(승자 없음): {int(winners['winner'].isna().sum())} 시리즈, "
          f"공통 집합(4종 모두 만족): {int(winners['all_met'].sum())} 시리즈")
    view = summary.pivot_table(index="policy", columns=t, values=["mean_cost_common", "win_share"]).reindex(
        columns=order, level=1)
    print("[select] 타입별 공통 집합 평균 총비용 / 승리 비율")
    print(view.round(3).to_string())
    print("[select] 타입 → 모델")
    for typ in order:
        m = mapping[typ]
        note = "가설과 같음" if m["matches_hypothesis"] else f"가설 {m['hypothesis']}와 다름"
        alt = "" if m["model_by_own_met_mean"] == m["model"] else f" (정책별 만족 집합 평균 기준이면 {m['model_by_own_met_mean']})"
        print(f"  {typ:13s} → {m['model']:14s} 승리 {m['win_share'][m['model']]:.1%}  [{note}]{alt}")

    meta = {"lt_mode": args.lt_mode, "S_order": config.INV_S_ORDER, "h": config.INV_HOLDING_RATE,
            "knob_tol": config.INV_KNOB_TOL, "k_range": config.INV_K_RANGE, "p_range": config.INV_P_RANGE,
            "train_weeks": int(weeks.shape[1]), "seed": config.INV_SEED,
            "selection_rule": "후보 4종이 모두 목표를 만족한 시리즈에서 평균 총비용 최소",
            "elapsed_sec": round(elapsed, 1)}
    select.save_selection(out, tuned, winners, summary, mapping, meta, overwrite=args.overwrite)
    print(f"[select] saved -> {out} (tuned_knobs.csv, winners.csv, type_policy_summary.csv, type_model_map.json)")
    plot_type_policy_costs(summary, {k: v["model"] for k, v in mapping.items()}, order,
                           list(config.INV_ALL_POLICIES), config.INV_POLICY_COLORS,
                           title=f"Mean total cost by demand type and policy\n(training 104 weeks, lead time = "
                                 f"{args.lt_mode}; series where all 4 candidates meet target)",
                           save_path=out / "type_policy_costs.png", show=not args.no_show)


def _save_plan_outputs(out: Path, meta: dict, items: pd.DataFrame, summary: list[dict],
                       classes: pd.DataFrame, show: bool) -> Optional[str]:
    """3단계 산출물 저장 (CSV = utf-8-sig, JSON = ensure_ascii=False). 사용한 한글 폰트 이름을 돌려준다."""
    import json

    from inventory.models import list_models
    from inventory.models.base import json_safe
    from inventory.plots import plot_group_cost_fill, plot_group_scatter

    out.mkdir(parents=True, exist_ok=True)
    records = json_safe(items.to_dict("records"))
    save_csv(items, out / "plan.csv", "plan")
    (out / "plan.json").write_text(json.dumps({"meta": meta, "items": records}, ensure_ascii=False, indent=1),
                                   encoding="utf-8")
    save_csv(pd.DataFrame(summary), out / "group_summary.csv", "plan")
    (out / "group_summary.json").write_text(json.dumps({"meta": meta, "groups": summary}, ensure_ascii=False,
                                                       indent=1), encoding="utf-8")
    (out / "models.json").write_text(json.dumps(json_safe(list_models()), ensure_ascii=False, indent=1),
                                     encoding="utf-8")
    print(f"[plan] saved -> {out} (plan.csv/json, group_summary.csv/json, models.json)")
    font = plot_group_scatter(classes, config.INV_SEP_MARGIN, save_path=out / "group_scatter.png", show=show)
    plot_group_cost_fill(pd.DataFrame(summary),
                         title=f"Total cost and test fill rate by policy group "
                               f"(order cost = {meta.get('order_cost_mode')}, demand margin = {meta.get('demand_margin')})",
                         save_path=out / "group_cost_fill.png", show=show)
    return font


def _print_plan_report(items: pd.DataFrame, summary: list[dict]) -> None:
    """그룹별 요약과 점검용 숫자를 출력한다."""
    pd.set_option("display.width", 250)
    s = pd.DataFrame(summary)
    cols = ["quadrant", "policy_group", "policy_group_code", "policy_group_name", "model", "n_series",
            "mean_total_cost", "sum_total_cost", "mean_fill_rate_train", "mean_fill_rate_test",
            "met_train_share", "met_test_share", "unmet_train", "q_floor_hit"]
    print("[plan] 그룹별 요약 (비용 = 2024년 시험 시뮬레이션, 연 단위)")
    print(s[cols].round(4).to_string(index=False))
    live = items[items["excluded_reason"].isna()]
    print(f"[plan] 계획 대상 {len(live)} 시리즈, 제외 {int(items['excluded_reason'].notna().sum())} (NoDemand)")


def run_plan_inventory(args: argparse.Namespace) -> None:
    """[재고 3단계] 사분면 → 그룹 → 그룹별 고정 모델로 시리즈별 최종 재고 계획을 계산·저장한다."""
    import json
    import time
    from datetime import datetime

    from inventory import demand, groups, planner, params as prm

    groups.validate_groups()
    out = args.out_dir
    classes = pd.read_csv(args.classes_dir / "demand_classes.csv", encoding="utf-8-sig")
    if "quadrant" not in classes.columns:
        raise SystemExit("[plan] demand_classes.csv에 quadrant 컬럼이 없습니다. classify-demand를 먼저 실행하세요.")
    show = not args.no_show

    if args.relabel_only:
        src = out / "plan.json"
        if not src.exists():
            raise SystemExit(f"[plan] {src}가 없습니다. 먼저 plan-inventory를 실행하세요.")
        doc = json.loads(src.read_text(encoding="utf-8"))
        before = pd.DataFrame(doc["items"], columns=planner.PLAN_COLUMNS)
        after, meta, summary = planner.relabel(before, doc["meta"])
        num = planner.numeric_columns(before)
        if not before[num].equals(after[num]):
            raise SystemExit("[plan] relabel 전후 숫자 컬럼이 달라 중단합니다.")
        print(f"[plan] relabel-only: 숫자 컬럼 {len(num)}개 전후 동일, 그룹 이름만 현재 INV_GROUPS로 갱신")
        font = _save_plan_outputs(out, meta, after, summary, classes, show)
        print(f"[plan] 그림 한글 폰트: {font or '없음 (code로 표시)'}")
        _print_plan_report(after, summary)
        return

    if args.compare_single:
        _run_compare_single(args, classes)
        return

    if (out / "plan.json").exists() and not args.overwrite:
        raise SystemExit(f"[plan] 3단계 결과가 이미 있습니다: {out}\n다시 만들려면 --overwrite, "
                         "이름만 바꾸려면 --relabel-only를 쓰세요.")
    params = pd.read_csv(args.params_dir / "params.csv", encoding="utf-8-sig")
    train_weeks = pd.read_csv(args.params_dir / "demand_weeks.csv", encoding="utf-8-sig", index_col=[0, 1])
    lt = (json.loads((args.params_dir / "lt_samples.json").read_text(encoding="utf-8"))
          if args.lt_mode == "sampled" else None)
    from inventory import datasets

    test_weeks = prm.weekly_demand_matrix(datasets.load_test_history())
    parts = demand.load_parts(args.parts)
    rows = planner.build_rows(params, classes, parts, train_weeks, test_weeks, args.order_cost, lt, args.demand_margin)
    print(f"[plan] {len(rows)} series, order cost = {args.order_cost}, lead time = {args.lt_mode}, "
          f"h = {config.INV_HOLDING_RATE}, demand margin = {args.demand_margin:.0%}, workers = {args.workers}")
    print("[plan] 그룹 → 모델:", {k: f"{groups.group_label(k)}({groups.group_code(k)}) → {groups.group_model(k)}"
                                 for k in groups.ordered_keys()})
    t0 = time.perf_counter()
    meta = {"order_cost_mode": args.order_cost, "lt_mode": args.lt_mode,
            "demand_margin": args.demand_margin,
            "h": config.INV_HOLDING_RATE,
            "calibrated_S_order": config.INV_S_ORDER, "q_min": config.INV_Q_MIN,
            "training": datasets.training_info(), "seed": config.INV_SEED,
            "cost_basis": "holding/ordering/total_cost = 2024 test simulation, annualized",
            "created_at": datetime.now().isoformat(timespec="seconds")}
    result = planner.plan_all(rows, workers=args.workers, meta=meta)
    # 비교 기준 ③ 표준 모델 통일: 같은 조건(수요 여유·튜닝 규칙)으로 전 시리즈를 INV_STANDARD_MODEL로 계획
    std = pd.DataFrame(planner.plan_all(rows, {"model": config.INV_STANDARD_MODEL}, workers=args.workers)["items"],
                       columns=planner.PLAN_COLUMNS)
    std = std[std["excluded_reason"].isna()][["part_id", "site_id", "knob"]].assign(policy=config.INV_STANDARD_MODEL)
    print(f"[plan] 계산 {time.perf_counter() - t0:.1f}s")
    items = pd.DataFrame(result["items"], columns=planner.PLAN_COLUMNS)
    font = _save_plan_outputs(out, result["meta"], items, result["group_summary"], classes, show)
    save_csv(std, out / "standard_model_knobs.csv", "plan")
    print(f"[plan] 그림 한글 폰트: {font or '없음 (code로 표시)'}")
    _print_plan_report(items, result["group_summary"])


def _plan_rows(args: argparse.Namespace, classes: pd.DataFrame) -> list[dict]:
    """1·2단계 결과 + 활성 시험 파일로 3단계 계획 입력 행을 만든다 (--compare-single, sensitivity 공용)."""
    import json

    from inventory import datasets, demand, planner, params as prm

    params = pd.read_csv(args.params_dir / "params.csv", encoding="utf-8-sig")
    train_weeks = pd.read_csv(args.params_dir / "demand_weeks.csv", encoding="utf-8-sig", index_col=[0, 1])
    lt = (json.loads((args.params_dir / "lt_samples.json").read_text(encoding="utf-8"))
          if args.lt_mode == "sampled" else None)
    test_weeks = prm.weekly_demand_matrix(datasets.load_test_history())
    return planner.build_rows(params, classes, demand.load_parts(args.parts), train_weeks, test_weeks,
                              args.order_cost, lt)


def _run_compare_single(args: argparse.Namespace, classes: pd.DataFrame) -> None:
    """그룹별 모델 vs 단일 모델: 수요 여유마다 같은 조건으로 계산해 곡선과 같은 가용률 비용을 저장한다."""
    from inventory import planner
    from inventory.plots import plot_compare_single

    rows = _plan_rows(args, classes)
    print(f"[compare] 그룹별 vs 단일 {list(config.INV_COMPARE_SINGLE_MODELS)}, 수요 여유 "
          f"{[f'{m:.0%}' for m in config.INV_COMPARE_MARGINS]}, {len(rows)} series, workers = {args.workers}")
    curves = planner.compare_single(rows, workers=args.workers)
    eq = pd.concat([planner.equal_service_cost(curves, s) for s in ("met_share", "mean_fill_rate")],
                   ignore_index=True)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    save_csv(curves, out / "compare_single.csv", "compare")
    save_csv(eq, out / "compare_equal_service.csv", "compare")
    plot_compare_single(curves, save_path=out / "compare_single.png", show=not args.no_show)
    pd.set_option("display.width", 200)
    show = curves.assign(total_cost=curves["total_cost"].round(0), met_share=(curves["met_share"] * 100).round(1),
                         mean_fill_rate=(curves["mean_fill_rate"] * 100).round(2))
    print(show.to_string(index=False))
    print("[compare] 같은 가용률에서 단일 모델 비용 대비 그룹별 절감률 (%, 곡선 범위 밖은 빈칸)")
    print(eq.pivot_table(index=["service", "group_margin"], columns="single", values="saving_pct").round(2)
          .to_string())


def run_sensitivity(args: argparse.Namespace) -> None:
    """[민감도] 연 보관비율 × 목표 서비스수준 조합별로 3단계 계획을 다시 계산해 그룹 비용·서비스수준을 저장한다."""
    import time

    from inventory import sensitivity

    classes = pd.read_csv(args.classes_dir / "demand_classes.csv", encoding="utf-8-sig")
    rows = _plan_rows(args, classes)
    print(f"[sensitivity] 보관비율 {list(config.INV_SENS_HOLDING_RATES)} × 목표 서비스수준 "
          f"{list(config.INV_SENS_SERVICE_LEVELS)} (전 등급 공통), {len(rows)} series, workers = {args.workers}")
    t0 = time.perf_counter()
    grid = sensitivity.run_grid(rows, workers=args.workers)
    print(f"[sensitivity] {time.perf_counter() - t0:.0f}s")
    save_csv(grid, args.out_dir / "sensitivity.csv", "sensitivity")
    total = grid[grid["group"] == "전체"]
    pd.set_option("display.width", 220)
    print(total.assign(**{c: total[c].round(0) for c in sensitivity.COST_COLS})
          .drop(columns=["group", "model"]).round(3).to_string(index=False))


STAGE_MODES = ("classify-demand", "build-params", "select-models", "plan-inventory", "sensitivity")


def _stamp_training(args: argparse.Namespace) -> None:
    """재고 단계 결과 폴더에 training_info.json(학습 버전·학습 파일·학습/시험 기간)을 남긴다."""
    import json

    from inventory import datasets

    out = getattr(args, "out_dir", None)
    if args.mode not in STAGE_MODES or out is None or getattr(args, "relabel_only", False) or not Path(out).exists():
        return
    try:
        info = datasets.training_info()
    except datasets.DataError:
        return
    Path(out, "training_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    meta = Path(out, "classify_meta.json")
    if meta.exists():
        doc = json.loads(meta.read_text(encoding="utf-8"))
        doc["training"] = info
        meta.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")


def run_split_data(args: argparse.Namespace) -> None:
    """[데이터] data/raw → data/train·data/test base 파일 + data/master + manifest."""
    from inventory import datasets

    try:
        r = datasets.split_data(args.split_date, overwrite=args.overwrite)
    except datasets.DataError as e:
        raise SystemExit(f"[split-data] {e}")
    cols = ["id", "role", "kind", "rows", "date_min", "date_max", "n_parts", "n_sites", "filename"]
    print(f"[split-data] 기준일 {args.split_date} (history = date, PO = order_date 기준)")
    print(pd.DataFrame(r["files"])[cols].to_string(index=False))
    for kind, c in r["checks"].items():
        print(f"[split-data] {kind}: 원본 {c['raw']:,}행 = 분리 합계 {c['split']:,}행 → {'일치' if c['ok'] else '불일치!'}")
    print(f"[split-data] 부품 표 → {r['parts_master']}, training_version = {r['training_version']} "
          "(재학습 필요: python main.py retrain)")
    if not all(c["ok"] for c in r["checks"].values()):
        raise SystemExit("[split-data] 행 수가 원본과 다릅니다.")


def run_data(args: argparse.Namespace) -> None:
    """[데이터] list / add / remove / activate."""
    from inventory import datasets

    pd.set_option("display.width", 220)
    try:
        if args.data_cmd == "list":
            files = datasets.list_files()
            cols = ["id", "role", "kind", "protected", "active", "rows", "date_min", "date_max", "n_parts",
                    "n_sites", "added_at"]
            print(files[[c for c in cols if c in files]].to_string(index=False))
            st = datasets.status()
            print(f"[data] training_version = {st['training_version']}, last_trained = {st['last_trained_version']}, "
                  f"needs_retrain = {st['needs_retrain']}, active_test = {st['active_test']}, "
                  f"학습기간 = {st['train_period'][0]} ~ {st['train_period'][1]}, 잠금 = {st['locked']}")
        elif args.data_cmd == "add":
            r = datasets.add_file(args.path, args.role)
            print(f"[data add] {r['file']} ({r['role']}, {r['kind']}, 인코딩 {r.get('encoding')}): "
                  f"읽은 행 {r['rows_in']:,} → 저장 {r['rows_saved']:,}")
            for reason, n in r["dropped"].items():
                print(f"  제외: {reason} {n:,}행")
            for w in r["warnings"]:
                print(f"  경고: {w}")
            for e in r["errors"]:
                print(f"  거부: {e}")
            if not r["ok"]:
                raise SystemExit("[data add] 추가하지 않았습니다.")
            print(f"[data add] 저장 → data/{r['saved_as']} (id = {r['id']}), needs_retrain = {r['needs_retrain']}")
        elif args.data_cmd == "remove":
            r = datasets.remove_file(args.file_id)
            print(f"[data remove] {r['id']} → {r['trash']} (복구: 이 파일을 원래 폴더로 옮긴 뒤 data add)")
            if r["active_reverted"]:
                print(f"[data remove] 활성 시험 파일을 {r['active_test']}로 되돌렸습니다.")
            print(f"[data remove] needs_retrain = {r['needs_retrain']}")
        elif args.data_cmd == "activate":
            r = datasets.set_active_test(args.file_id)
            print(f"[data activate] 시험 파일 = {r['active_test']} ({r['period'][0]} ~ {r['period'][1]}). "
                  "시험 평가를 다시 하려면 plan-inventory --overwrite (재학습은 필요 없음)")
    except datasets.DataError as e:
        raise SystemExit(f"[data] {e}")


def retrain_steps(full: bool = False) -> list[tuple[str, Callable[[], None]]]:
    """재학습 단계 목록 [(단계 이름, 실행 함수)]. CLI retrain과 웹 화면이 같이 쓴다."""
    from inventory import retrain

    flags = {"classify-demand": ["--no-show"], "build-params": [], "plan-inventory": ["--overwrite", "--no-show"],
             "select-models": ["--overwrite", "--no-show"]}
    names = retrain.FULL_STEPS if full else retrain.BASE_STEPS
    return [(n, (lambda n=n: main([n, *flags[n]]))) for n in names]


def run_retrain(args: argparse.Namespace) -> None:
    """[데이터] 재학습. 단계는 이 프로세스에서 main([...])으로 차례로 실행한다."""
    from inventory import datasets, retrain

    steps = retrain_steps(args.full)

    def progress(stage: str, frac: float, msg: str) -> None:
        print(f"[retrain {frac:4.0%}] {msg}")

    try:
        st = datasets.status()
        print(f"[retrain] training_version = {st['training_version']} (마지막 학습 {st['last_trained_version']}), "
              f"needs_retrain = {st['needs_retrain']}")
        r = retrain.retrain(steps, progress=progress)
    except datasets.DataError as e:
        raise SystemExit(f"[retrain] {e}")
    print(f"[retrain] 완료: {r['training_version']} (이전 결과 보관: {r['archived']})")


def main(argv: Optional[list[str]] = None) -> None:
    """모드에 맞는 함수를 실행한다."""
    args = parse_args(sys.argv[1:] if argv is None else argv)
    {"classify-demand": run_classify_demand, "build-params": run_build_params, "select-models": run_select_models,
     "sensitivity": run_sensitivity,
     "plan-inventory": run_plan_inventory, "split-data": run_split_data, "data": run_data,
     "retrain": run_retrain}[args.mode](args)
    _stamp_training(args)


if __name__ == "__main__":
    main()
