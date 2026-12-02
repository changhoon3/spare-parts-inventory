"""프로젝트 루트(config.py가 있는 폴더)를 import 경로에 추가하고, 그림은 창 없이 그린다."""

import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
