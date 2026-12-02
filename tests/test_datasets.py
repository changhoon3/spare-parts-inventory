"""데이터 관리 테스트: split-data, add/remove/activate 규칙, needs_retrain, 잠금, 재학습 오케스트레이션, 실제 데이터 회귀."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import config
from inventory import datasets as ds
from inventory import retrain as rt

PARTS = ["P1", "P2", "P3"]
SITES = ["S1", "S2"]
WEEKS = pd.date_range("2023-09-04", periods=30, freq="7D")       # 17주 < 2024-01-01 ≤ 13주
CUT = "2024-01-01"


def history(weeks, parts=PARTS, sites=SITES, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = [{"date": w.strftime("%Y-%m-%d"), "site_id": s, "part_id": p, "consumption_qty": int(rng.poisson(3)),
             "on_hand_qty": 5} for w in weeks for p in parts for s in sites]
    return pd.DataFrame(rows)


@pytest.fixture
def store(tmp_path) -> ds.DataStore:
    s = ds.DataStore(tmp_path / "data")
    s.raw.mkdir(parents=True)
    history(WEEKS).to_csv(s.raw / config.INV_HISTORY_PATH.name, index=False)
    po = pd.DataFrame({"po_id": [f"PO{i}" for i in range(8)], "site_id": "S1", "part_id": ["P1", "P2"] * 4,
                       "order_date": [w.strftime("%Y-%m-%d") for w in WEEKS[::4][:8]],
                       "receipt_date": [(w + pd.Timedelta(days=20)).strftime("%Y-%m-%d") for w in WEEKS[::4][:8]]})
    po.to_csv(s.raw / config.INV_PO_PATH.name, index=False)
    parts_src = tmp_path / "parts.csv"
    pd.DataFrame({"part_id": PARTS, "unit_cost": [10, 20, 30], "lead_time_days": [14, 21, 7],
                  "criticality_class": ["A", "B", "C"], "fixed_ordering_cost": [0, 200, 300]}).to_csv(parts_src, index=False)
    ds.split_data(CUT, parts_source=parts_src, store=s)
    return s


def write(df: pd.DataFrame, path: Path, encoding: str = "utf-8") -> Path:
    df.to_csv(path, index=False, encoding=encoding)
    return path


# ---------------- split-data ----------------
def test_split_preserves_rows_boundary_and_protection(store, tmp_path) -> None:
    m = ds.load_manifest(store)
    files = {f["id"]: f for f in m["files"]}
    assert files["base_history_train"]["rows"] + files["base_history_test"]["rows"] == 30 * 6
    assert files["base_history_train"]["date_max"] < CUT <= files["base_history_test"]["date_min"]
    assert files["base_po_train"]["date_max"] < CUT <= files["base_po_test"]["date_min"]
    assert all(f["protected"] for f in m["files"]) and m["active_test"] == "base_history_test"
    assert m["needs_retrain"] is True and (store.master / config.INV_PARTS_PATH.name).exists()
    assert ds.train_end(store) == pd.Timestamp(files["base_history_train"]["date_max"]) + pd.Timedelta(days=6)
    with pytest.raises(ds.DataError, match="overwrite"):
        ds.split_data(CUT, parts_source=tmp_path / "parts.csv", store=store)
    assert (store.raw / config.INV_HISTORY_PATH.name).exists()                  # 원본은 그대로


def test_loaders_return_split_parts(store) -> None:
    tr, te = ds.load_training_history(store), ds.load_test_history(store=store)
    assert tr["date"].max() < pd.Timestamp(CUT) <= te["date"].min()
    assert len(tr) + len(te) == 180 and list(tr.columns) == ["date", "part_id", "site_id", "consumption_qty"]
    assert len(ds.load_training_po(store)) == int((WEEKS[::4][:8] < pd.Timestamp(CUT)).sum())


# ---------------- add_file ----------------
NEW_WEEKS = pd.date_range("2024-04-01", periods=8, freq="7D")       # 시험기간(~2024-03-25) 뒤


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "cp949"])
def test_add_train_file_encodings_and_needs_retrain(store, tmp_path, encoding) -> None:
    df = history(NEW_WEEKS).assign(memo="한글 메모")
    r = ds.add_file(write(df, tmp_path / "extra_train.csv", encoding), "train", store)
    assert r["ok"] and r["kind"] == "history" and r["rows_saved"] == len(df) and r["encoding"] in config.INV_ADD_ENCODINGS
    assert r["needs_retrain"] is True
    saved = pd.read_csv(store.root / r["saved_as"], encoding="utf-8-sig")
    assert saved["memo"].iloc[0] == "한글 메모"                                    # utf-8-sig로 다시 저장
    assert len(ds.load_training_history(store)) == 17 * 6 + len(df)


def test_add_rejects_missing_columns_and_bad_extension(store, tmp_path) -> None:
    r = ds.add_file(write(pd.DataFrame({"date": ["2024-04-01"], "part_id": ["P1"]}), tmp_path / "x.csv"), "train", store)
    assert not r["ok"] and "site_id" in r["errors"][0] and "consumption_qty" in r["errors"][0]
    (tmp_path / "x.txt").write_text("a,b\n1,2\n", encoding="utf-8")
    assert not ds.add_file(tmp_path / "x.txt", "train", store)["ok"]


def test_add_train_rejects_key_overlap(store, tmp_path) -> None:
    dup = history(WEEKS[10:12])                                         # 이미 base_history_train에 있는 주
    r = ds.add_file(write(dup, tmp_path / "dup.csv"), "train", store)
    assert not r["ok"] and "겹칩니다" in r["errors"][0] and WEEKS[10].strftime("%Y-%m-%d") in r["errors"][0]


def test_add_drops_bad_rows_and_unknown_parts(store, tmp_path) -> None:
    df = history(NEW_WEEKS, parts=["P1", "P9"])
    df["consumption_qty"] = df["consumption_qty"].astype(object)
    df.loc[0, "consumption_qty"] = -1
    df.loc[1, "consumption_qty"] = "abc"
    df.loc[2, "date"] = "not-a-date"
    r = ds.add_file(write(df, tmp_path / "mixed.csv"), "train", store)
    assert r["ok"] and r["unknown_parts"] == ["P9"]
    assert r["dropped"]["수요량 음수"] == 1 and r["dropped"]["수요량 비수치"] == 1 and r["dropped"]["날짜 오류"] == 1
    assert any("data/master" in w for w in r["warnings"])
    saved = pd.read_csv(store.root / r["saved_as"], encoding="utf-8-sig")
    assert set(saved["part_id"]) == {"P1"}


def test_add_test_file_rules(store, tmp_path) -> None:
    short = ds.add_file(write(history(NEW_WEEKS[:3]), tmp_path / "short.csv"), "test", store)
    assert not short["ok"] and "최소" in short["errors"][0]
    ok = ds.add_file(write(history(NEW_WEEKS[:6]), tmp_path / "t6.csv"), "test", store)
    assert ok["ok"] and any("짧아" in w for w in ok["warnings"])
    assert ds.load_manifest(store)["active_test"] == "base_history_test"         # 자동 활성화 안 함
    overlap = ds.add_file(write(history(WEEKS[12:18]), tmp_path / "ov.csv"), "test", store)
    assert overlap["ok"] and any("학습기간" in w for w in overlap["warnings"])
    po_like = pd.DataFrame({"part_id": ["P1"], "order_date": ["2024-04-01"], "receipt_date": ["2024-04-20"]})
    assert not ds.add_file(write(po_like, tmp_path / "po.csv"), "test", store)["ok"]
    assert ds.add_file(write(history(NEW_WEEKS[:6]), tmp_path / "t6.csv"), "test", store)["id"] == "t6_2"


def test_add_test_file_reports_missing_and_extra_series(store, tmp_path) -> None:
    df = history(NEW_WEEKS[:6], parts=["P1"], sites=["S1", "S9"])
    r = ds.add_file(write(df, tmp_path / "partial.csv"), "test", store)
    assert r["ok"]
    assert any("학습에 없는" in w for w in r["warnings"]) and any("시험 지표가 비게" in w for w in r["warnings"])


# ---------------- remove / activate ----------------
def test_remove_rules_and_trash(store, tmp_path) -> None:
    with pytest.raises(ds.DataError, match="보호"):
        ds.remove_file("base_history_train", store)
    r = ds.add_file(write(history(NEW_WEEKS[:6]), tmp_path / "t6.csv"), "test", store)
    ds.set_active_test(r["id"], store)
    out = ds.remove_file(r["id"], store)
    assert Path(out["trash"]).exists() and out["active_reverted"] and out["active_test"] == "base_history_test"
    assert not (store.test / "t6.csv").exists()
    with pytest.raises(ds.DataError, match="파일이 아닙니다"):
        ds.set_active_test("base_history_train", store)
    if any(f["id"] == "base_po_test" for f in ds.load_manifest(store)["files"]):
        with pytest.raises(ds.DataError, match="history"):            # 시험 PO는 활성화할 수 없음
            ds.set_active_test("base_po_test", store)


def test_needs_retrain_cycle(store, tmp_path) -> None:
    ds.mark_trained(ds.load_manifest(store)["training_version"], store)
    assert ds.status(store)["needs_retrain"] is False
    r = ds.add_file(write(history(NEW_WEEKS), tmp_path / "more.csv"), "train", store)
    assert ds.status(store)["needs_retrain"] is True
    ds.mark_trained(ds.load_manifest(store)["training_version"], store)
    assert ds.status(store)["needs_retrain"] is False
    ds.remove_file(r["id"], store)
    assert ds.status(store)["needs_retrain"] is True
    t = ds.add_file(write(history(NEW_WEEKS[:6]), tmp_path / "t.csv"), "test", store)  # 시험 파일은 학습 버전 무관
    before = ds.status(store)["training_version"]
    ds.set_active_test(t["id"], store)
    assert ds.status(store)["training_version"] == before


def test_lock_blocks_changes(store, tmp_path) -> None:
    ds.acquire_lock(store)
    try:
        with pytest.raises(ds.DataError, match="재학습 중"):
            ds.add_file(write(history(NEW_WEEKS), tmp_path / "x.csv"), "train", store)
        with pytest.raises(ds.DataError, match="재학습 중"):
            ds.set_active_test("base_history_test", store)
        with pytest.raises(ds.DataError, match="이미 재학습 중"):
            ds.acquire_lock(store)
    finally:
        ds.release_lock(store)
    assert not ds.is_locked(store)


# ---------------- retrain ----------------
def test_retrain_archives_marks_and_releases_lock(store, tmp_path) -> None:
    results, archive = tmp_path / "results", tmp_path / "archive"
    (results / config.INV_STAGE_DIRS["classify"]).mkdir(parents=True)
    (results / config.INV_STAGE_DIRS["classify"] / "x.csv").write_text("a\n1\n", encoding="utf-8")
    calls, seen_lock = [], []
    steps = [(n, (lambda n=n: (calls.append(n), seen_lock.append(ds.is_locked(store))))) for n in rt.BASE_STEPS]
    events = []
    r = rt.retrain(steps, progress=lambda s, f, m: events.append((s, f)), store=store,
                   results_dir=results, archive_dir=archive)
    assert calls == list(rt.BASE_STEPS) and all(seen_lock) and not ds.is_locked(store)
    assert (archive / "initial" / config.INV_STAGE_DIRS["classify"] / "x.csv").exists()
    assert events[-1] == ("done", 1.0) and ds.status(store)["needs_retrain"] is False
    assert r["training_version"] == ds.load_manifest(store)["last_trained_version"]


def test_retrain_failure_keeps_needs_retrain_and_unlocks(store, tmp_path) -> None:
    def boom() -> None:
        raise RuntimeError("stage failed")
    with pytest.raises(RuntimeError):
        rt.retrain([("classify-demand", boom)], store=store, results_dir=tmp_path / "r", archive_dir=tmp_path / "a")
    assert not ds.is_locked(store) and ds.status(store)["needs_retrain"] is True


def test_archive_keeps_latest_three(tmp_path) -> None:
    results, archive = tmp_path / "results", tmp_path / "archive"
    (results / config.INV_STAGE_DIRS["plan"]).mkdir(parents=True)
    for i in range(5):
        rt.archive_results(f"v{i}", results, archive, keep=3)
    assert len([p for p in archive.iterdir() if p.is_dir()]) == 3


# ---------------- 실제 데이터 회귀 (split-data를 실행한 경우만) ----------------
REAL = ds.DataStore()
needs_real = pytest.mark.skipif(not REAL.manifest_path.exists() or not (REAL.raw / config.INV_HISTORY_PATH.name).exists(),
                                reason="실제 데이터가 split-data로 분리되지 않음")


@needs_real
def test_real_split_loaders_equal_raw_date_split() -> None:
    from inventory import demand, params

    raw = demand.load_history(REAL.raw / config.INV_HISTORY_PATH.name)
    tr, te = demand.split_by_date(raw, config.INV_SPLIT_DATE)
    pd.testing.assert_frame_equal(ds.load_training_history(REAL), tr.reset_index(drop=True))
    pd.testing.assert_frame_equal(ds.load_test_history(store=REAL).reset_index(drop=True), te.reset_index(drop=True))
    assert ds.train_end(REAL) == pd.Timestamp("2023-12-31")
    po_raw = params.load_po(REAL.raw / config.INV_PO_PATH.name)
    cut = (ds.train_end(REAL) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    assert params.lead_time_samples(ds.load_training_po(REAL), cut) == params.lead_time_samples(po_raw, config.INV_SPLIT_DATE)


@needs_real
def test_real_classify_test_matches_stage1() -> None:
    from inventory import demand

    classes_dir = config.INV_RESULTS_DIR / config.INV_STAGE_DIRS["classify"]
    if not (classes_dir / "classify_meta.json").exists():
        pytest.skip("1단계 결과 없음")
    out, ct = demand.classify_test(store=REAL)
    stage1 = pd.read_csv(classes_dir / "demand_classes.csv", encoding="utf-8-sig").set_index(["part_id", "site_id"])
    got = out.set_index(["part_id", "site_id"])
    assert (got["test_type"] == stage1.loc[got.index, "demand_type_test"]).all()
    assert (got["train_type"] == stage1.loc[got.index, "demand_type"]).all()
    assert int(ct.to_numpy().sum()) == len(out) and out["changed"].sum() == int((~stage1["type_stable"]).sum())
    json.dumps(out.head().to_dict("records"), default=str)
