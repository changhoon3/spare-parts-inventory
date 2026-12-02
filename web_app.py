"""웹 화면 서버: API + 정적 파일. 계산은 전부 inventory/ 함수가 하고, 여기서는 호출해서 돌려주기만 한다.

실행: uvicorn web_app:app --host 127.0.0.1 --port 8000   (내 컴퓨터에서만 열림)
오류는 항상 {"error": "한국어 문장"}으로 돌려준다.
"""

import os

os.environ.setdefault("MPLBACKEND", "Agg")          # 재학습 단계의 그림 저장을 백그라운드 스레드에서 하므로

import tempfile
import threading
import uuid
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, File, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

import config
from inventory import datasets, retrain, web_validate, web_views
from inventory.models.base import json_safe

app = FastAPI(title="수리부속 재고관리")
JOBS: dict[str, dict] = {}
_JOB_LOCK = threading.Lock()


@app.middleware("http")
async def _no_cache(request: Request, call_next):
    """화면 파일(HTML·JS·CSS)을 브라우저가 옛 버전으로 들고 있지 않게 한다 (고친 뒤 흰 화면 방지)."""
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store"
    return response


def _err(msg: str, status: int = 400, **extra) -> JSONResponse:
    return JSONResponse({"error": msg, **extra}, status_code=status)


@app.exception_handler(datasets.DataError)
async def _data_error(_: Request, e: datasets.DataError) -> JSONResponse:
    return _err(str(e), 409 if datasets.is_locked() else 400)


@app.exception_handler(web_validate.ValidationError)
async def _validation_error(_: Request, e: web_validate.ValidationError) -> JSONResponse:
    return _err(str(e), 409)


@app.exception_handler(Exception)
async def _unexpected(_: Request, e: Exception) -> JSONResponse:
    return _err(f"처리 중 문제가 생겼어요: {type(e).__name__}: {e}", 500)


# ---------------- 화면 ----------------
@app.get("/")
def index() -> FileResponse:
    return FileResponse(config.INV_WEB_DIR / "index.html")


@app.get("/api/overview")
def overview() -> dict:
    return web_views.overview()


# ---------------- 데이터 관리 ----------------
def _running_job() -> dict | None:
    return next((j for j in JOBS.values() if j["status"] == "running"), None)


@app.get("/api/datasets")
def list_datasets() -> dict:
    files = datasets.list_files()
    job = _running_job()
    return json_safe({**datasets.status(), "files": files.to_dict("records"), "retraining": job is not None,
                      "job": {k: job[k] for k in ("job_id", "status")} if job else None})


async def _upload(file: UploadFile, role: str) -> JSONResponse:
    name = Path(file.filename or "upload.csv").name
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / name
        path.write_bytes(await file.read())
        report = datasets.add_file(path, role)
    if not report["ok"]:
        return _err(report["errors"][0] if report["errors"] else "파일을 추가하지 못했어요.", 400, report=report)
    return JSONResponse(report)


@app.post("/api/datasets/train")
async def upload_train(file: UploadFile = File(...)) -> JSONResponse:
    return await _upload(file, "train")


@app.post("/api/datasets/test")
async def upload_test(file: UploadFile = File(...)) -> JSONResponse:
    return await _upload(file, "test")


@app.delete("/api/datasets/{file_id}")
def delete_dataset(file_id: str) -> dict:
    return datasets.remove_file(file_id)


@app.post("/api/datasets/{file_id}/activate")
def activate_dataset(file_id: str) -> dict:
    return datasets.set_active_test(file_id)


@app.get("/api/template")
def template() -> PlainTextResponse:
    return PlainTextResponse("﻿" + web_views.template_csv(), media_type="text/csv; charset=utf-8",
                             headers={"Content-Disposition": f"attachment; filename={config.INV_WEB_TEMPLATE_NAME}"})


# ---------------- 재학습 (백그라운드 스레드, 한 번에 하나) ----------------
def _run_job(job: dict) -> None:
    import main                                     # CLI와 같은 단계 목록

    def progress(stage: str, frac: float, msg: str) -> None:
        job.update(stage=stage, progress=round(frac, 3), message=msg)

    try:
        job["result"] = retrain.retrain(main.retrain_steps(job["full"]), progress=progress)
        job.update(status="done", progress=1.0)
    except (Exception, SystemExit) as e:            # main의 단계는 오류를 SystemExit으로 알린다
        job.update(status="error", error=str(e) or type(e).__name__)
    job["finished_at"] = datetime.now().isoformat(timespec="seconds")


@app.post("/api/retrain")
def start_retrain(full: bool = False) -> JSONResponse:
    with _JOB_LOCK:
        if _running_job() or datasets.is_locked():
            return _err("이미 다시 학습하는 중이에요. 끝날 때까지 기다려 주세요.", 409)
        job = {"job_id": uuid.uuid4().hex[:12], "status": "running", "stage": "start", "progress": 0.0,
               "message": "", "error": None, "full": full,
               "started_at": datetime.now().isoformat(timespec="seconds")}
        JOBS[job["job_id"]] = job
        threading.Thread(target=_run_job, args=(job,), daemon=True).start()
    return JSONResponse({"job_id": job["job_id"]})


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str) -> JSONResponse:
    job = JOBS.get(job_id)
    if job is None:
        return _err("작업을 찾을 수 없어요. 서버를 다시 켰다면 처음부터 다시 시작해 주세요.", 404)
    return JSONResponse({k: v for k, v in job.items() if k != "full"})


# ---------------- 결과 보기 ----------------
@app.get("/api/classification")
def classification() -> dict:
    return web_views.classification()


@app.get("/api/test/overview")
def test_overview() -> dict:
    return web_views.test_overview()


@app.get("/api/test/classification")
def test_classification() -> dict:
    return web_views.test_classification()


@app.post("/api/validate")
def validate() -> dict:
    r = web_validate.validate()
    return {"run_id": r["run_id"], "summary": r["summary"], "items": json_safe(r["items"].to_dict("records"))}


@app.get("/api/runs")
def runs() -> list[dict]:
    return web_validate.recent_runs()


@app.get("/api/runs/{run_id}/items.csv")
def run_items(run_id: str) -> FileResponse:
    return FileResponse(web_validate.run_items_path(run_id), media_type="text/csv",
                        filename=f"validation_{run_id}.csv")


app.mount("/static", StaticFiles(directory=config.INV_WEB_DIR), name="static")
