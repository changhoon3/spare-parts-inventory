"""하나의 CSV를 label 비율을 유지하며 train/test로 나눈다."""

from pathlib import Path
from typing import Optional

import pandas as pd
from sklearn.model_selection import train_test_split

import config


def stratified_split(
    df: pd.DataFrame,
    strata: pd.Series,
    test_size: float = config.TEST_SIZE,
    random_state: int = config.RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """strata(그룹 label)의 비율을 유지하며 df를 train/test로 나눈다. 원래 행 순서를 유지한다."""
    train_idx, test_idx = train_test_split(df.index, test_size=test_size,
                                           random_state=random_state, stratify=strata)
    return df.loc[sorted(train_idx)], df.loc[sorted(test_idx)]


def save_split(
    train: pd.DataFrame,
    test: pd.DataFrame,
    stem: str,
    out_dir: Path = config.SPLIT_DIR,
    train_name: Optional[str] = None,
    test_name: Optional[str] = None,
) -> tuple[Path, Path]:
    """분리 결과를 저장한다. 파일명 기본값은 {stem}_train.csv / {stem}_test.csv."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / (train_name or f"{stem}{config.SPLIT_TRAIN_SUFFIX}.csv")
    test_path = out_dir / (test_name or f"{stem}{config.SPLIT_TEST_SUFFIX}.csv")
    train.to_csv(train_path, index=False, encoding="utf-8-sig")
    test.to_csv(test_path, index=False, encoding="utf-8-sig")
    return train_path, test_path
