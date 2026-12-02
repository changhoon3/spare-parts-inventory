"""CSV 탐색, 로드, 전처리."""

from pathlib import Path
from typing import Iterable

import pandas as pd


def find_csv_files(folder: Path) -> list[Path]:
    """폴더 바로 아래의 .csv 파일 목록을 이름순으로 반환한다."""
    return sorted(p for p in Path(folder).glob("*.csv") if p.is_file())


def _is_excel(path: Path) -> bool:
    """확장자가 아니라 파일 내용(시그니처)으로 Excel 여부를 판단한다. xlsx는 ZIP(PK), xls는 OLE2."""
    with open(path, "rb") as f:
        head = f.read(8)
    return head.startswith(b"PK\x03\x04") or head.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1")


def read_table(path: Path) -> pd.DataFrame:
    """CSV 또는 Excel(첫 시트)을 읽는다. .csv로 저장된 Excel 파일도 처리한다."""
    path = Path(path)
    if _is_excel(path):
        if path.suffix.lower() not in (".xlsx", ".xls"):
            print(f"[load] {path.name}: 확장자는 {path.suffix}이지만 Excel 형식이라 Excel로 읽습니다.")
        return pd.read_excel(path, sheet_name=0)
    return pd.read_csv(path, encoding="utf-8-sig")  # BOM 유무 모두 처리


def load_data(paths: Iterable[Path]) -> pd.DataFrame:
    """CSV/Excel 파일(들)을 읽어 하나의 DataFrame으로 합친다. 파일이 여럿이면 source_file 컬럼을 붙인다."""
    paths = [Path(p) for p in paths]
    if not paths:
        raise FileNotFoundError("읽을 CSV 파일이 없습니다.")
    frames = []
    for p in paths:
        df = read_table(p)
        if len(paths) > 1:
            df["source_file"] = p.name
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def summarize(df: pd.DataFrame, cols: list[str]) -> None:
    """DataFrame 구조(행 수, 컬럼, 지정 컬럼 기본 통계)를 출력한다."""
    print(f"[data] {len(df)} rows x {df.shape[1]} cols")
    print(f"[data] columns: {list(df.columns)}")
    print(df[cols].describe().round(2).to_string())


def clean_numeric(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """지정 컬럼을 수치로 변환하고 결측/비수치 행을 제거한 뒤, 제거된 행 수를 출력한다."""
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"컬럼이 없습니다: {missing} (사용 가능: {list(df.columns)})")
    out = df.copy()
    for c in cols:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    before = len(out)
    out = out.dropna(subset=cols).reset_index(drop=True)
    print(f"[clean] {before - len(out)} rows dropped (NaN/non-numeric in {cols}); {len(out)} remain")
    return out
