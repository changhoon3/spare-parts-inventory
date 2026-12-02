"""웹 화면 API 테스트 (FastAPI TestClient). 데이터 폴더는 임시 복사본, 학습 결과(results/inventory)는 읽기만 한다."""

import io
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import config

ROOT = Path(__file__).resolve().parents[1]
PLAN = config.INV_RESULTS_DIR / config.INV_STAGE_DIRS["plan"] / "plan.csv"
pytestmark = pytest.mark.skipif(not PLAN.exists() or not config.INV_MANIFEST_PATH.exists(),
                                reason="학습 결과·manifest가 없음 (python main.py retrain 먼저)")

from fastapi.testclient import TestClient  # noqa: E402

import web_app  # noqa: E402
from inventory import datasets, retrain, web_validate  # noqa: E402


@pytest.fixture
def client(tmp_path, monkeypatch):
    data = tmp_path / "data"
    for d in ("train", "test", "master"):
        shutil.copytree(config.INV_DATA_DIR / d, data / d)
    shutil.copy(config.INV_MANIFEST_PATH, data / "manifest.json")
    monkeypatch.setattr(config, "INV_DATA_DIR", data)
    monkeypatch.setattr(config, "INV_WEB_RUNS_DIR", tmp_path / "runs")
    web_app.JOBS.clear()
    return TestClient(web_app.app)


def _csv(weeks, sites=("SITE01", "SITE02"), parts=("P00001", "P00002")) -> bytes:
    rows = [(d, s, p, (i % 3)) for i, d in enumerate(weeks) for s in sites for p in parts]
    buf = io.StringIO()
    pd.DataFrame(rows, columns=["date", "site_id", "part_id", "consumption_qty"]).to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


def _mondays(start: str, n: int) -> list[str]:
    return [d.strftime("%Y-%m-%d") for d in pd.date_range(start, periods=n, freq="7D")]


def _upload(client, role: str, name: str, body: bytes):
    return client.post(f"/api/datasets/{role}", files={"file": (name, body, "text/csv")})


def test_upload_activate_delete_and_retrain_flag(client) -> None:
    r = _upload(client, "test", "t2025.csv", _csv(_mondays("2025-01-06", 6)))
    assert r.status_code == 200 and r.json()["ok"], r.json()
    tid = r.json()["id"]
    assert client.post(f"/api/datasets/{tid}/activate").json()["active_test"] == tid
    ds = client.get("/api/datasets").json()
    assert ds["active_test"] == tid and not ds["needs_retrain"] and tid in [f["id"] for f in ds["files"]]

    d = client.delete(f"/api/datasets/{tid}")                         # 추가 파일 삭제 → trash, 활성은 기본으로
    assert d.status_code == 200 and Path(d.json()["trash"]).exists() and "trash" in d.json()["trash"]
    assert client.get("/api/datasets").json()["active_test"] == config.INV_BASE_TEST_ID

    r = _upload(client, "train", "extra_history.csv", _csv(_mondays("2021-11-01", 4)))
    assert r.status_code == 200 and r.json()["needs_retrain"]
    v = client.post("/api/validate")
    assert v.status_code == 409 and v.json()["error"] == web_validate.RETRAIN_MSG


def test_protected_delete_refused_in_korean(client) -> None:
    r = client.delete("/api/datasets/base_history_train")
    assert r.status_code == 400 and "보호된 기본 파일" in r.json()["error"]
    assert (config.INV_DATA_DIR / "train" / "base_history_train.csv").exists()


def test_bad_upload_returns_korean_error(client) -> None:
    r = _upload(client, "test", "bad.csv", b"a,b\n1,2\n")
    assert r.status_code == 400 and "필수 컬럼" in r.json()["error"] and r.json()["report"]["ok"] is False
    r = _upload(client, "test", "bad.txt", b"date\n")
    assert r.status_code == 400 and ".csv" in r.json()["error"]


def test_file_ops_refused_while_retraining(client) -> None:
    datasets.acquire_lock()
    try:
        for r in (_upload(client, "test", "t.csv", _csv(_mondays("2025-01-06", 6))),
                  client.delete("/api/datasets/whatever"),
                  client.post(f"/api/datasets/{config.INV_BASE_TEST_ID}/activate"),
                  client.post("/api/retrain"), client.post("/api/validate")):
            assert r.status_code == 409 and "학습" in r.json()["error"], r.json()
    finally:
        datasets.release_lock()


def test_retrain_job_runs_to_done(client, monkeypatch) -> None:
    import main

    monkeypatch.setattr(retrain, "archive_results", lambda *a, **k: None)   # 실제 results/를 건드리지 않음
    monkeypatch.setattr(main, "retrain_steps", lambda full=False: [
        (n, (lambda: time.sleep(0.15))) for n in retrain.BASE_STEPS])
    _upload(client, "train", "extra_history.csv", _csv(_mondays("2021-11-01", 4)))
    assert client.get("/api/datasets").json()["needs_retrain"]
    job = client.post("/api/retrain").json()["job_id"]
    seen = []
    for _ in range(100):
        j = client.get(f"/api/jobs/{job}").json()
        seen.append((j["status"], j["stage"]))
        if j["status"] != "running":
            break
        time.sleep(0.05)
    assert j["status"] == "done" and j["progress"] == 1.0, j
    assert ("running", "build-params") in seen or ("running", "plan-inventory") in seen
    assert not client.get("/api/datasets").json()["needs_retrain"]
    assert client.get("/api/jobs/nope").status_code == 404


def test_validate_base_matches_stage8(client) -> None:
    r = client.post("/api/validate")
    assert r.status_code == 200, r.json()
    s, items = r.json()["summary"], pd.DataFrame(r.json()["items"])
    plan = pd.read_csv(PLAN, encoding="utf-8-sig")
    plan = plan[plan["excluded_reason"].isna()].set_index(["part_id", "site_id"]).sort_index()
    items = items.set_index(["part_id", "site_id"]).sort_index()
    assert s["test_file"] == config.INV_BASE_TEST_ID and s["n_target"] == len(plan) == len(items)
    years = s["n_weeks"] / config.INV_WEEKS_PER_YEAR
    assert np.allclose(items["fill_rate"], plan["fill_rate_test"], atol=1e-12)
    assert np.allclose(items["total_cost"] / years, plan["total_cost"], rtol=1e-9)
    assert (items["met"] == plan["met_test"].astype(bool)).all()
    assert (items["model"] == plan["model"]).all()
    runs = client.get("/api/runs").json()
    assert runs[0]["run_id"] == s["run_id"]
    csv = client.get(f"/api/runs/{s['run_id']}/items.csv")
    assert csv.status_code == 200 and len(pd.read_csv(io.BytesIO(csv.content), encoding="utf-8-sig")) == len(plan)
    assert client.get("/api/runs/..%2F..%2Fx/items.csv").status_code in (404, 409)


def test_test_classification_crosstab_matches_target(client) -> None:
    tc = client.get("/api/test/classification").json()
    ov = client.get("/api/test/overview").json()
    assert sum(map(sum, tc["crosstab"]["values"])) == ov["n_target"] == tc["n"]
    assert tc["n_changed"] == sum(p["changed"] for p in tc["points"])


def test_overview_and_template(client, monkeypatch, tmp_path) -> None:
    o = client.get("/api/overview").json()
    assert (o["n_parts"], o["n_sites"], o["n_series"]) == (300, 6, 1800)
    assert [g["key"] for g in o["groups"]] == list(config.INV_GROUPS)
    assert all(g["color"] == config.INV_GROUPS[g["key"]]["color"] for g in o["groups"])
    t = client.get("/api/template")
    assert t.text.lstrip("﻿").splitlines()[0] == "date,site_id,part_id,consumption_qty"
    assert len(t.text.strip().splitlines()) == 4
    monkeypatch.setattr(config, "INV_RESULTS_DIR", tmp_path / "empty")
    r = client.get("/api/overview")
    assert r.status_code == 409 and r.json()["error"] == "먼저 python main.py retrain을 실행하세요"
    assert client.get("/").status_code == 200
