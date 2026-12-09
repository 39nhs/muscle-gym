"""근육 손실: 근육 하나 단위, 좌우 따로 — 파열 · 마비 · 부분 손실.

  파열 (rupture)   힘줄이 떨어져 나감 → 능동 힘도 수동 장력도 0 (늘어나도 뼈를 당기지 못함).
  마비 (paralysis) 신경 손상 → 켤 수 없음 (능동 0), 수동 장력은 남음.
  부분 (partial)   근섬유 일부만 남음 (frac = 남은 비율) → 능동·수동 힘과 질량이 그 비율로.

파열·마비 근육은 쓰지 못하니 시간이 지나며 위축 (physiology.rest 의 LES_* 상수: 바닥 0.5, τ 10 주 →
6 주 −20 %, 24 주 −45 %; 완전 척수손상 뒤 근육 크기 ~50 % 작음 — Castro 1999 인용 수치, 조정값).
제어기는 손실된 근육을 쓸 수 없으므로 같은 일을 하는 다른 근육(협력근)이 알아서 대신함.

사양(spec) 예:
  {"preset": "distal_biceps", "side": "r"}
  {"muscles": ["soleus"], "side": "l", "kind": "partial", "frac": 0.5}
  {"group": "quads", "side": "r", "kind": "paralysis"}
side: "r" | "l" | "both". 팔 근육은 오른쪽이 접미사 없음(BIClong), 왼쪽이 _l. 다리·몸통은 _r/_l.
"""
from __future__ import annotations

import json

import numpy as np

NONE, PARTIAL, PARALYSIS, RUPTURE = 0, 1, 2, 3
KIND = {"partial": PARTIAL, "paralysis": PARALYSIS, "rupture": RUPTURE}
KIND_KO = {PARTIAL: "부분 손실", PARALYSIS: "마비", RUPTURE: "파열"}

# 흔한 파열·신경 마비 (근육 이름은 오른쪽 기준 바탕 이름)
PRESETS = {
    "distal_biceps": ("위팔 이두 원위 힘줄 파열", ["BIClong", "BICshort"], "rupture"),
    "achilles": ("아킬레스건 파열", ["soleus", "gasmed", "gaslat"], "rupture"),
    "supraspinatus": ("극상근 파열 (회전근개)", ["SUPSP"], "rupture"),
    "pec_major": ("대흉근 파열", ["PECM1", "PECM2", "PECM3"], "rupture"),
    "quad_tendon": ("대퇴사두 힘줄 파열", ["recfem", "vasint", "vaslat", "vasmed"], "rupture"),
    "prox_hamstring": ("햄스트링 근위 파열 (장두·반막·반건)", ["bflh", "semimem", "semiten"], "rupture"),
    "axillary_nerve": ("액와신경 마비 (삼각근·소원근)", ["DELT1", "DELT2", "DELT3", "TMIN"], "paralysis"),
    "peroneal_nerve": ("온종아리신경 마비 (발 처짐)", ["tibant", "edl", "ehl", "perlong", "perbrev"], "paralysis"),
}


def _names_for(base: str, side: str, names: list[str]) -> list[str]:
    out = []
    sides = ("r", "l") if side == "both" else (side,)
    have = set(names)
    for s in sides:
        if base + "_" + s in have:
            out.append(base + "_" + s)
        elif s == "r" and base in have:          # 오른팔 근육은 접미사 없음
            out.append(base)
    return out


def resolve(spec: dict, anat) -> tuple[np.ndarray, int, float, str]:
    """사양 → (근육 인덱스 배열, 종류 코드, 남은 비율, 설명)."""
    names = list(anat.names)
    side = spec.get("side", "r")
    if side not in ("r", "l", "both"):
        raise ValueError(f"side 는 r/l/both: {side}")
    label = ""
    if "preset" in spec:
        if spec["preset"] not in PRESETS:
            raise ValueError(f"모르는 preset '{spec['preset']}' — {', '.join(PRESETS)}")
        label, bases, kind = PRESETS[spec["preset"]]
        kind = spec.get("kind", kind)
        sel = [n for b in bases for n in _names_for(b, side, names)]
    elif "group" in spec:
        gi = anat.keys.index(spec["group"])
        mem = list(anat.members[gi])
        want = {"r": [0], "l": [1], "both": [0, 1]}[side]
        sel = [names[i] for i in mem if int(anat.side[i]) in want]
        kind = spec.get("kind", "rupture")
        label = f"근육군 {spec['group']}"
    else:
        sel = [n for b in spec.get("muscles", []) for n in (_names_for(b, side, names) or ([b] if b in names else []))]
        kind = spec.get("kind", "rupture")
        label = "근육 " + ", ".join(spec.get("muscles", []))
    if not sel:
        raise ValueError(f"해당하는 근육이 없음: {spec}")
    if kind not in KIND:
        raise ValueError(f"kind 는 rupture/paralysis/partial: {kind}")
    frac = float(np.clip(spec.get("frac", 0.5), 0.0, 1.0)) if kind == "partial" else 1.0
    side_ko = {"r": "오른쪽", "l": "왼쪽", "both": "양쪽"}[side]
    desc = f"{label} ({side_ko}, {KIND_KO[KIND[kind]]}{f' {frac * 100:.0f} % 남음' if kind == 'partial' else ''}): {', '.join(sel)}"
    return np.array([names.index(n) for n in sel], int), KIND[kind], frac, desc


def apply(phys, specs) -> list[str]:
    """사양 목록을 몸에 적용 (기존 손실에 더함). 설명 목록 반환."""
    if isinstance(specs, dict):
        specs = [specs]
    out = []
    for sp in specs:
        idx, kind, frac, desc = resolve(sp, phys.anat)
        phys.lesion_kind[idx] = kind
        phys.lesion_fib[idx] = frac if kind == PARTIAL else 1.0
        phys.lesion_desc.append(desc)
        out.append(desc)
    phys.apply()
    return out


def clear(phys):
    phys.lesion_kind[:] = NONE
    phys.lesion_fib[:] = 1.0
    phys.lesion_desc.clear()
    phys.apply()


def parse(text: str | None):
    """CLI/JSON 문자열 → 사양 목록 (None → [])."""
    if not text:
        return []
    v = json.loads(text)
    return v if isinstance(v, list) else [v]
