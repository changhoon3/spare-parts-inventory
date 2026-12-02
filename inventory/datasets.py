"""학습/시험 데이터 파일 관리. 파이프라인의 데이터 읽기는 전부 이 모듈을 거친다.

폴더 (config.INV_DATA_DIR 아래)
- raw/      원본. 읽기 전용 백업 (이 모듈은 수정·삭제하지 않음)
- master/   부품 속성 (parts_master_ordering_cost.csv). 시간과 무관한 기준 정보
- train/    학습 파일들 (history·PO). 학습기간 = 학습 파일 전체
- test/     시험 파일들 (history만). 시험기간 = 활성 시험 파일 하나
- trash/    삭제한 파일 보관 (복구용)
- manifest.json  파일 목록과 상태 (코드만 수정)
- .lock     재학습 중 잠금 (있으면 추가·삭제·활성화 거부)

manifest 상태값
- active_test: 지금 쓰는 시험 파일 id
- training_version: 학습 파일들의 (id, sha256)로 만든 짧은 해시
- last_trained_version: 마지막으로 학습을 끝낸 training_version
- needs_retrain: training_version != last_trained_version
"""

import hashlib
import json
import os
import shutil
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd

import config

DATE = config.INV_DATE_COL
KEYS = config.INV_SERIES_KEYS
HISTORY_COLS = [DATE, *KEYS, config.INV_DEMAND_COL]         # 기존 로더(demand.load_history)가 쓰는 열
PO_COLS = ["part_id", "order_date", "receipt_date"]         # 기존 로더(params)가 실제로 쓰는 열
KIND_DATE = {"history": DATE, "po": "order_date"}
ROLES = ("train", "test")


class DataError(Exception):
    """데이터 관리 규칙 위반 (사용자에게 그대로 보여줄 메시지)."""


@dataclass
class DataStore:
    """데이터 폴더 경로 묶음. 기본값은 config, 테스트에서는 임시 폴더를 쓴다."""
    root: Path = field(default_factory=lambda: config.INV_DATA_DIR)

    def __post_init__(self) -> None:
        self.root = Path(self.root)

    @property
    def raw(self) -> Path: return self.root / "raw"
    @property
    def master(self) -> Path: return self.root / "master"
    @property
    def train(self) -> Path: return self.root / "train"
    @property
    def test(self) -> Path: return self.root / "test"
    @property
    def trash(self) -> Path: return self.root / "trash"
    @property
    def manifest_path(self) -> Path: return self.root / "manifest.json"
    @property
    def lock_path(self) -> Path: return self.root / ".lock"
    @property
    def parts_path(self) -> Path: return self.master / config.INV_PARTS_PATH.name

    def role_dir(self, role: str) -> Path:
        return self.train if role == "train" else self.test


def _store(store: Optional[DataStore]) -> DataStore:
    return store if store is not None else DataStore()


# ---------------- 파일 읽기·요약 ----------------
def read_csv_any(path: Path) -> tuple[pd.DataFrame, str]:
    """utf-8 → utf-8-sig → cp949 순서로 읽는다. 첫 열 이름의 BOM은 제거한다."""
    last = None
    for enc in config.INV_ADD_ENCODINGS:
        try:
            df = pd.read_csv(path, encoding=enc, low_memory=False)
            df.columns = [str(c).lstrip("﻿").strip() for c in df.columns]
            return df, enc
        except (UnicodeDecodeError, UnicodeError) as e:
            last = e
    raise DataError(f"인코딩을 읽을 수 없습니다 ({', '.join(config.INV_ADD_ENCODINGS)} 시도): {last}")


def detect_kind(columns) -> Optional[str]:
    """컬럼으로 파일 종류 판별: history(주별 수요) / po(발주) / None."""
    cols = set(columns)
    if set(HISTORY_COLS) <= cols:
        return "history"
    if set(PO_COLS) <= cols:
        return "po"
    return None


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def describe(df: pd.DataFrame, kind: str) -> dict:
    """행 수, 날짜 범위, 부품·기지 수."""
    d = pd.to_datetime(df[KIND_DATE[kind]])
    return {"rows": int(len(df)), "date_min": d.min().strftime("%Y-%m-%d") if len(df) else None,
            "date_max": d.max().strftime("%Y-%m-%d") if len(df) else None,
            "n_parts": int(df["part_id"].nunique()),
            "n_sites": int(df["site_id"].nunique()) if "site_id" in df else None}


# ---------------- manifest ----------------
def load_manifest(store: Optional[DataStore] = None) -> dict:
    s = _store(store)
    if not s.manifest_path.exists():
        raise DataError(f"{s.manifest_path}가 없습니다. 먼저 `python main.py split-data`를 실행하세요.")
    return json.loads(s.manifest_path.read_text(encoding="utf-8"))


def _training_version(files: list[dict]) -> str:
    items = sorted((f["id"], f["sha256"]) for f in files if f["role"] == "train")
    return hashlib.sha256(json.dumps(items).encode()).hexdigest()[:10]


def save_manifest(m: dict, store: Optional[DataStore] = None) -> dict:
    """training_version·needs_retrain을 다시 계산해 원자적으로 저장한다."""
    s = _store(store)
    m["training_version"] = _training_version(m["files"])
    m["needs_retrain"] = m["training_version"] != m.get("last_trained_version")
    m["updated_at"] = datetime.now().isoformat(timespec="seconds")
    tmp = s.manifest_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, s.manifest_path)
    return m


def _entry(m: dict, file_id: str) -> dict:
    for f in m["files"]:
        if f["id"] == file_id:
            return f
    raise DataError(f"파일 id가 없습니다: {file_id} (data list로 확인)")


def _path(store: DataStore, entry: dict) -> Path:
    return store.root / entry["filename"]


def list_files(store: Optional[DataStore] = None) -> pd.DataFrame:
    """manifest의 파일 목록 (활성 시험 파일 표시 포함)."""
    m = load_manifest(store)
    df = pd.DataFrame(m["files"])
    if len(df):
        df["active"] = df["id"] == m.get("active_test")
    return df


def status(store: Optional[DataStore] = None) -> dict:
    """현재 상태: 학습 버전, 마지막 학습 버전, 재학습 필요 여부, 활성 시험 파일, 잠금."""
    s = _store(store)
    m = load_manifest(s)
    return {"training_version": m["training_version"], "last_trained_version": m.get("last_trained_version"),
            "needs_retrain": m["needs_retrain"], "active_test": m.get("active_test"),
            "locked": s.lock_path.exists(), "n_files": len(m["files"]),
            "train_period": list(train_period(s)), "updated_at": m.get("updated_at")}


# ---------------- 잠금 ----------------
def is_locked(store: Optional[DataStore] = None) -> bool:
    return _store(store).lock_path.exists()


def check_unlocked(store: Optional[DataStore] = None) -> None:
    s = _store(store)
    if s.lock_path.exists():
        raise DataError(f"재학습 중이라 파일을 바꿀 수 없습니다 (잠금: {s.lock_path}). "
                        "재학습이 비정상 종료됐다면 이 파일을 지운 뒤 다시 시도하세요.")


def acquire_lock(store: Optional[DataStore] = None) -> None:
    s = _store(store)
    try:
        fd = os.open(s.lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise DataError(f"이미 재학습 중입니다 (잠금: {s.lock_path}).") from None
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump({"pid": os.getpid(), "started_at": datetime.now().isoformat(timespec="seconds")}, f)


def release_lock(store: Optional[DataStore] = None) -> None:
    _store(store).lock_path.unlink(missing_ok=True)


def mark_trained(version: str, store: Optional[DataStore] = None) -> dict:
    """재학습 완료: last_trained_version 갱신."""
    s = _store(store)
    m = load_manifest(s)
    m["last_trained_version"] = version
    return save_manifest(m, s)


# ---------------- 로더 ----------------
def _read_history(path: Path) -> pd.DataFrame:
    from inventory.demand import load_history
    return load_history(path)


def _read_po(path: Path) -> pd.DataFrame:
    from inventory.params import load_po
    return load_po(path)


def _files(m: dict, role: str, kind: str) -> list[dict]:
    return [f for f in m["files"] if f["role"] == role and f["kind"] == kind]


def load_training_history(store: Optional[DataStore] = None) -> pd.DataFrame:
    """학습 history 파일 전부를 합친 주간 수요 (date, part_id, site_id, consumption_qty)."""
    s = _store(store)
    files = _files(load_manifest(s), "train", "history")
    if not files:
        raise DataError("학습 history 파일이 없습니다.")
    hist = pd.concat([_read_history(_path(s, f)) for f in files], ignore_index=True)
    return hist.sort_values([*KEYS, DATE]).reset_index(drop=True)


def load_training_po(store: Optional[DataStore] = None) -> pd.DataFrame:
    """학습 PO 파일 전부를 합친 발주 기록."""
    s = _store(store)
    files = _files(load_manifest(s), "train", "po")
    if not files:
        raise DataError("학습 PO 파일이 없습니다.")
    return pd.concat([_read_po(_path(s, f)) for f in files], ignore_index=True)


def load_test_history(file_id: Optional[str] = None, store: Optional[DataStore] = None) -> pd.DataFrame:
    """활성 시험 파일(또는 지정한 파일)의 주간 수요."""
    s = _store(store)
    m = load_manifest(s)
    e = _entry(m, file_id or m["active_test"])
    if e["role"] != "test":
        raise DataError(f"{e['id']}는 시험 파일이 아닙니다.")
    return _read_history(_path(s, e))


def train_period(store: Optional[DataStore] = None) -> tuple[Optional[str], Optional[str]]:
    """학습 history의 (첫 주 시작일, 마지막 주 마지막 날 = train_end)."""
    m = load_manifest(store)
    files = _files(m, "train", "history")
    if not files:
        return None, None
    start = min(f["date_min"] for f in files)
    return start, train_end(store).strftime("%Y-%m-%d")


def train_end(store: Optional[DataStore] = None) -> pd.Timestamp:
    """학습기간의 마지막 날 = 학습 history 마지막 주(월요일) + 6일.

    주 단위 버킷이므로 마지막 주는 일요일까지다. 기존 규칙 'receipt_date < 2024-01-01'과 같아지도록
    receipt_date ≤ train_end()로 쓴다.
    """
    files = _files(load_manifest(store), "train", "history")
    if not files:
        raise DataError("학습 history 파일이 없습니다.")
    return pd.Timestamp(max(f["date_max"] for f in files)) + pd.Timedelta(days=6)


def training_info(store: Optional[DataStore] = None) -> dict:
    """결과 meta에 기록할 학습 정보."""
    m = load_manifest(store)
    start, end = train_period(store)
    test = _entry(m, m["active_test"])
    return {"training_version": m["training_version"],
            "train_files": [f["id"] for f in m["files"] if f["role"] == "train"],
            "train_period": [start, end], "test_file": test["id"],
            "test_period": [test["date_min"], test["date_max"]]}


# ---------------- split-data ----------------
def _write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def _make_entry(s: DataStore, path: Path, role: str, kind: str, protected: bool, df: pd.DataFrame) -> dict:
    return {"id": path.stem, "role": role, "kind": kind, "filename": path.relative_to(s.root).as_posix(),
            "protected": protected, "added_at": datetime.now().isoformat(timespec="seconds"),
            **describe(df, kind), "sha256": sha256_of(path)}


def split_data(split_date: str = config.INV_SPLIT_DATE, overwrite: bool = False,
               parts_source: Path = config.INV_PARTS_SOURCE, store: Optional[DataStore] = None) -> dict:
    """data/raw의 history·PO를 기준일로 나눠 base_ 파일을 만들고 manifest를 만든다. 원본은 건드리지 않는다.

    반환: 파일별 행 수·기간과 원본 대비 행 수 검사 결과.
    """
    s = _store(store)
    check_unlocked(s)
    base = {"base_history_train": ("train", "history"), "base_history_test": ("test", "history"),
            "base_po_train": ("train", "po"), "base_po_test": ("test", "po")}
    existing = [s.role_dir(r) / f"{i}.csv" for i, (r, _) in base.items() if (s.role_dir(r) / f"{i}.csv").exists()]
    if existing and not overwrite:
        raise DataError(f"base 파일이 이미 있습니다: {[p.name for p in existing]}. 다시 만들려면 --overwrite.")
    cut = pd.Timestamp(split_date)
    hist, _ = read_csv_any(s.raw / config.INV_HISTORY_PATH.name)
    po, _ = read_csv_any(s.raw / config.INV_PO_PATH.name)
    hd = pd.to_datetime(hist[DATE])
    od = pd.to_datetime(po["order_date"])
    parts = {"base_history_train": hist[hd < cut], "base_history_test": hist[hd >= cut],
             "base_po_train": po[od < cut], "base_po_test": po[od >= cut]}

    for d in (s.master, s.train, s.test, s.trash):
        d.mkdir(parents=True, exist_ok=True)
    if Path(parts_source).exists():
        shutil.copy2(parts_source, s.parts_path)
    elif not s.parts_path.exists():
        raise DataError(f"부품 표가 없습니다: {parts_source}")

    try:
        m = load_manifest(s)
    except DataError:
        m = {"files": [], "last_trained_version": None}
    m["files"] = [f for f in m["files"] if f["id"] not in base]
    entries = []
    for fid, df in parts.items():
        role, kind = base[fid]
        path = s.role_dir(role) / f"{fid}.csv"
        _write_csv(df, path)
        entries.append(_make_entry(s, path, role, kind, True, df))
    m["files"] = entries + m["files"]
    m["active_test"] = config.INV_BASE_TEST_ID
    m["split_date"] = split_date
    m = save_manifest(m, s)
    checks = {"history": {"raw": len(hist), "split": len(parts["base_history_train"]) + len(parts["base_history_test"])},
              "po": {"raw": len(po), "split": len(parts["base_po_train"]) + len(parts["base_po_test"])}}
    for c in checks.values():
        c["ok"] = c["raw"] == c["split"]
    return {"files": entries, "checks": checks, "parts_master": s.parts_path.as_posix(),
            "training_version": m["training_version"]}


# ---------------- add / remove / activate ----------------
def _clean(df: pd.DataFrame, kind: str, master_parts: set) -> tuple[pd.DataFrame, dict, list[str]]:
    """규칙 위반 행을 빼고 (정리된 df, 제외 개수, 마스터에 없는 part_id 목록)."""
    dropped: dict[str, int] = {}
    out = df.copy()

    def drop(mask: pd.Series, reason: str) -> None:
        nonlocal out
        n = int(mask.sum())
        if n:
            dropped[reason] = dropped.get(reason, 0) + n
            out = out[~mask]

    if kind == "history":
        d = pd.to_datetime(out[DATE], errors="coerce")
        drop(d.isna(), "날짜 오류")
        d = pd.to_datetime(out[DATE])
        drop(d.dt.weekday != 0, "날짜 오류(월요일 아님)")
        out[DATE] = pd.to_datetime(out[DATE]).dt.strftime("%Y-%m-%d")
        q = pd.to_numeric(out[config.INV_DEMAND_COL], errors="coerce")
        drop(q.isna(), "수요량 비수치")
        q = pd.to_numeric(out[config.INV_DEMAND_COL])
        drop(q < 0, "수요량 음수")
        drop(out.duplicated([DATE, *KEYS]), "파일 안 중복 키")
    else:
        o = pd.to_datetime(out["order_date"], errors="coerce")
        r = pd.to_datetime(out["receipt_date"], errors="coerce")
        drop(o.isna() | r.isna(), "날짜 오류")
        o, r = pd.to_datetime(out["order_date"]), pd.to_datetime(out["receipt_date"])
        drop(r < o, "날짜 오류(입고 < 발주)")
        if "po_id" in out:
            drop(out.duplicated("po_id"), "파일 안 중복 po_id")
    unknown = sorted(set(out["part_id"].astype(str)) - master_parts)
    drop(out["part_id"].astype(str).isin(unknown), "마스터에 없는 부품")
    return out, dropped, unknown


def _overlap(a_min: str, a_max: str, b_min: str, b_max: str) -> bool:
    return not (a_max < b_min or b_max < a_min)


def add_file(path: Path, role: str, store: Optional[DataStore] = None) -> dict:
    """파일을 점검해 data/train 또는 data/test에 utf-8-sig로 저장하고 manifest에 등록한다.

    반환 점검표: ok, id, kind, rows_in, rows_saved, dropped(사유별 개수), unknown_parts, warnings, errors.
    거부(errors가 있음)면 아무것도 저장하지 않는다.
    """
    s = _store(store)
    check_unlocked(s)
    if role not in ROLES:
        raise DataError(f"role은 train 또는 test여야 합니다: {role}")
    path = Path(path)
    report = {"ok": False, "file": path.name, "role": role, "kind": None, "rows_in": 0, "rows_saved": 0,
              "dropped": {}, "unknown_parts": [], "warnings": [], "errors": []}
    if not path.exists():
        report["errors"].append(f"파일이 없습니다: {path}")
        return report
    if path.suffix.lower() != ".csv":
        report["errors"].append(".csv 파일만 추가할 수 있습니다.")
        return report
    size_mb = path.stat().st_size / 2 ** 20
    if size_mb > config.INV_ADD_MAX_MB:
        report["errors"].append(f"파일이 너무 큽니다: {size_mb:.1f}MB (최대 {config.INV_ADD_MAX_MB:g}MB)")
        return report
    try:
        df, enc = read_csv_any(path)
    except DataError as e:
        report["errors"].append(str(e))
        return report
    report["encoding"], report["rows_in"] = enc, len(df)
    kind = detect_kind(df.columns)
    if kind is None:
        miss_h = [c for c in HISTORY_COLS if c not in df.columns]
        miss_p = [c for c in PO_COLS if c not in df.columns]
        report["errors"].append(f"필수 컬럼이 없습니다 — history라면 {miss_h}, PO라면 {miss_p}")
        return report
    report["kind"] = kind
    if role == "test" and kind != "history":
        report["errors"].append("시험 파일은 주별 수요(history)만 추가할 수 있습니다.")
        return report

    m = load_manifest(s)
    master = pd.read_csv(s.parts_path, encoding="utf-8-sig")
    clean, dropped, unknown = _clean(df, kind, set(master["part_id"].astype(str)))
    report["dropped"], report["unknown_parts"] = dropped, unknown
    if unknown:
        report["warnings"].append(f"부품 정보가 없어요 — data/master에 먼저 추가하세요: {unknown[:20]}"
                                  + (" …" if len(unknown) > 20 else ""))
    if clean.empty:
        report["errors"].append("규칙에 맞는 행이 하나도 없습니다.")
        return report
    info = describe(clean, kind)
    active = _entry(m, m["active_test"]) if m.get("active_test") else None
    train_hist = _files(m, "train", "history")

    if role == "train":
        if kind == "history":
            existing = load_training_history(s)
            keys = clean[[DATE, *KEYS]].assign(**{DATE: pd.to_datetime(clean[DATE])})
            both = keys.merge(existing[[DATE, *KEYS]], on=[DATE, *KEYS])
            if len(both):
                report["errors"].append(
                    f"기존 학습 파일과 (날짜, part_id, site_id)가 {len(both)}행 겹칩니다 "
                    f"({both[DATE].min():%Y-%m-%d} ~ {both[DATE].max():%Y-%m-%d}). 같은 수요가 두 번 더해집니다.")
                return report
            weeks, series = clean[DATE].nunique(), clean.groupby(KEYS).ngroups
            all_series = existing.groupby(KEYS).ngroups
            if len(clean) < weeks * all_series:
                report["warnings"].append(
                    f"이 파일의 {weeks}주 중 일부 시리즈가 비어 있습니다 (시리즈 {series}/{all_series}). "
                    "빈 주는 수요 0으로 계산됩니다.")
        else:
            if "po_id" in clean:
                old = set(load_training_po(s).get("po_id", pd.Series(dtype=str)).astype(str))
                dup = sorted(set(clean["po_id"].astype(str)) & old)
                if dup:
                    report["errors"].append(f"기존 학습 PO와 po_id가 {len(dup)}건 겹칩니다: {dup[:10]}")
                    return report
        if active and _overlap(info["date_min"], info["date_max"], active["date_min"], active["date_max"]):
            report["warnings"].append(
                f"활성 시험 파일({active['id']}, {active['date_min']} ~ {active['date_max']})과 기간이 겹칩니다.")
    else:
        weeks = clean[DATE].nunique()
        if weeks < config.INV_TEST_MIN_WEEKS:
            report["errors"].append(f"시험 파일이 {weeks}주뿐입니다 (최소 {config.INV_TEST_MIN_WEEKS}주).")
            return report
        if weeks <= config.INV_TEST_WARN_WEEKS:
            report["warnings"].append(f"시험 파일이 {weeks}주로 짧아 결과가 불안정할 수 있습니다.")
        if train_hist:
            t0, t1 = min(f["date_min"] for f in train_hist), max(f["date_max"] for f in train_hist)
            if _overlap(info["date_min"], info["date_max"], t0, t1):
                report["warnings"].append(f"학습기간({t0} ~ {t1})과 겹칩니다 — 결과가 실제보다 좋게 나올 수 있습니다.")
            trained = set(map(tuple, load_training_history(s)[KEYS].drop_duplicates().to_numpy()))
            here = set(map(tuple, clean[KEYS].drop_duplicates().to_numpy()))
            extra, missing = here - trained, trained - here
            if extra:
                report["warnings"].append(f"학습에 없는 (part_id, site_id) {len(extra)}개는 시험 계산에서 빠집니다.")
            if missing:
                report["warnings"].append(f"학습 시리즈 {len(missing)}개는 이 시험 파일에 없어 시험 지표가 비게 됩니다.")
        report["warnings"].append("추가만 했습니다. 쓰려면 `data activate <id>`로 활성화하세요.")

    target = s.role_dir(role) / path.name
    n = 2
    while target.exists() or any(f["id"] == target.stem for f in m["files"]):
        target = s.role_dir(role) / f"{path.stem}_{n}{path.suffix}"
        n += 1
    _write_csv(clean, target)
    entry = _make_entry(s, target, role, kind, False, clean)
    m["files"].append(entry)
    m = save_manifest(m, s)
    report.update(ok=True, id=entry["id"], rows_saved=len(clean), saved_as=entry["filename"],
                  needs_retrain=m["needs_retrain"])
    return report


def remove_file(file_id: str, store: Optional[DataStore] = None) -> dict:
    """파일을 data/trash/<시각>_<파일명>으로 옮기고 manifest에서 뺀다. protected는 거부."""
    s = _store(store)
    check_unlocked(s)
    m = load_manifest(s)
    e = _entry(m, file_id)
    if e.get("protected"):
        raise DataError(f"{file_id}는 보호된 기본 파일이라 지울 수 없습니다.")
    s.trash.mkdir(parents=True, exist_ok=True)
    dest = s.trash / f"{datetime.now():%Y%m%d_%H%M%S}_{Path(e['filename']).name}"
    shutil.move(str(_path(s, e)), dest)
    m["files"] = [f for f in m["files"] if f["id"] != file_id]
    reverted = m.get("active_test") == file_id
    if reverted:
        m["active_test"] = config.INV_BASE_TEST_ID
    m = save_manifest(m, s)
    return {"id": file_id, "trash": dest.as_posix(), "active_test": m["active_test"],
            "active_reverted": reverted, "needs_retrain": m["needs_retrain"]}


def set_active_test(file_id: str, store: Optional[DataStore] = None) -> dict:
    """시험 파일 활성화 (재학습은 필요 없음 — 시험 평가만 다시 돌리면 된다)."""
    s = _store(store)
    check_unlocked(s)
    m = load_manifest(s)
    e = _entry(m, file_id)
    if e["role"] != "test" or e["kind"] != "history":
        raise DataError(f"{file_id}는 시험용 주별 수요(history) 파일이 아닙니다.")
    m["active_test"] = file_id
    save_manifest(m, s)
    return {"active_test": file_id, "period": [e["date_min"], e["date_max"]]}
