"""공통 입출력·해시·직렬화 유틸리티."""
from __future__ import annotations

import hashlib
import json
import pathlib
from typing import Any

import numpy as np


def ensure_dirs(*paths: pathlib.Path) -> None:
    """디렉터리들이 존재하도록 생성한다."""
    for p in paths:
        p.mkdir(parents=True, exist_ok=True)


def fmt_sci(val: float, digits: int = 3) -> str:
    """지수 표기 문자열 포맷터."""
    return f"{float(val):.{digits}e}"


def to_builtin(obj: Any) -> Any:
    """NumPy 스칼라·배열을 JSON 직렬화 가능한 기본 파이썬 타입으로 변환한다."""
    if isinstance(obj, dict):
        return {str(k): to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_builtin(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_builtin(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    if isinstance(obj, (np.integer, int)) and not isinstance(obj, bool):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def write_json(path: pathlib.Path, payload: Any) -> None:
    """결정론적(deterministic) 포맷으로 JSON 파일을 기록한다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(to_builtin(payload), ensure_ascii=False, indent=2) + "\n"
    path.write_text(text, encoding="utf-8")


dump_json = write_json


def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
