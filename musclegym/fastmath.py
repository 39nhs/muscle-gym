"""작은 스칼라 연산용 빠른 함수.  np.clip 은 스칼라 하나에도 ~3 µs 가 들어서 생리 모델 한 단계(0.01 s)마다 100번 넘게 부르면
순환 미리 돌리기(8 s)만 0.7 s 가 됨.  배열이 하나라도 들어오면 그대로 np.clip."""
from __future__ import annotations

import numpy as np

_SCALAR = (float, int, np.floating, np.integer)


def clip(x, lo, hi, **kw):
    if not kw and isinstance(x, _SCALAR) and isinstance(lo, _SCALAR) and isinstance(hi, _SCALAR):
        v = lo if x < lo else x                      # np.clip 과 같은 순서 (min(max(x, lo), hi))
        return hi if v > hi else v
    return np.clip(x, lo, hi, **kw)
