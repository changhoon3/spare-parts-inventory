"""재학습 오케스트레이션: 잠금 → 이전 결과 보관 → 단계 실행 → last_trained_version 갱신.

단계 실행 함수는 호출하는 쪽(CLI·웹)이 넘긴다. 이 모듈은 print하지 않고 진행 콜백과 logging만 쓴다.
progress(stage: str, fraction: float, message: str) — 웹 진행 표시용.
"""

import logging
import shutil
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional, Sequence

import config
from inventory import datasets

log = logging.getLogger(__name__)

Progress = Callable[[str, float, str], None]
BASE_STEPS = ("classify-demand", "build-params", "plan-inventory")
FULL_STEPS = (*BASE_STEPS, "select-models")
ARCHIVED_DIRS = (config.INV_STAGE_DIRS["classify"], config.INV_STAGE_DIRS["params"], config.INV_STAGE_DIRS["plan"])


def archive_results(version: str, results_dir: Path = config.INV_RESULTS_DIR,
                    archive_dir: Path = config.INV_ARCHIVE_DIR, keep: int = config.INV_ARCHIVE_KEEP) -> Optional[Path]:
    """현재 결과(1_classify, 2_params, 3_plan)를 archive/<version>/로 복사하고 최근 keep개만 남긴다."""
    present = [d for d in ARCHIVED_DIRS if (results_dir / d).exists()]
    if not present:
        return None
    dest = archive_dir / version
    if dest.exists():
        shutil.rmtree(dest)
    for d in present:
        shutil.copytree(results_dir / d, dest / d)
    (dest / "archived_at.txt").write_text(datetime.now().isoformat(timespec="seconds"), encoding="utf-8")
    olds = sorted((p for p in archive_dir.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime, reverse=True)
    for p in olds[keep:]:
        shutil.rmtree(p)
    return dest


def retrain(steps: Sequence[tuple[str, Callable[[], None]]], progress: Optional[Progress] = None,
            store: Optional[datasets.DataStore] = None, results_dir: Path = config.INV_RESULTS_DIR,
            archive_dir: Path = config.INV_ARCHIVE_DIR) -> dict:
    """steps를 순서대로 실행한다. 실행 중에는 data/.lock으로 파일 추가·삭제·활성화를 막는다.

    성공하면 manifest의 last_trained_version을 현재 training_version으로 바꾼다.
    """
    report = progress or (lambda stage, frac, msg: None)
    datasets.acquire_lock(store)
    try:
        m = datasets.load_manifest(store)
        version, previous = m["training_version"], m.get("last_trained_version") or "initial"
        archived = archive_results(previous, results_dir, archive_dir)
        report("archive", 0.0, f"이전 결과 보관: {archived}" if archived else "보관할 이전 결과 없음")
        log.info("retrain %s (previous %s), archived=%s", version, previous, archived)
        n = len(steps)
        for i, (name, run) in enumerate(steps):
            report(name, i / n, f"[{i + 1}/{n}] {name} 시작")
            run()
            report(name, (i + 1) / n, f"[{i + 1}/{n}] {name} 완료")
        datasets.mark_trained(version, store)
        report("done", 1.0, f"학습 버전 {version} 완료")
        return {"training_version": version, "previous": previous,
                "archived": archived.as_posix() if archived else None, "steps": [s for s, _ in steps]}
    finally:
        datasets.release_lock(store)
