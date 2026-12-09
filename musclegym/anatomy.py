"""MyoFullBody 근육 416개 + 추가한 견갑흉곽 근육 6개(승모근 상·하부, 전거근 하부 ×좌우)를 게임용 근육군으로 묶는다 (좌우 합산)."""
from __future__ import annotations

import re

import mujoco
import numpy as np

# (키, 한글 이름, 정규식) — 위에서부터 먼저 맞는 그룹에 배정
GROUPS = [
    ("chest", "가슴 (대흉근)", r"^PECM"),
    ("lats", "광배근·대원근", r"^(LAT|TMAJ)"),
    ("delt_f", "전면 삼각근", r"^DELT1"),
    ("delt_s", "측면 삼각근", r"^DELT2"),
    ("delt_r", "후면 삼각근", r"^DELT3"),
    ("cuff", "회전근개", r"^(SUPSP|INFSP|SUBSC|TMIN)"),
    ("biceps", "이두·상완근", r"^(BIC|BRA|BRD|CORB)"),
    ("triceps", "삼두", r"^(TRI|ANC)"),
    ("grip", "전완 굴근 (악력)", r"^(FDS|FDP|FCR|FCU|PL|FPL)"),
    ("forearm", "전완 신근·회내외", r"^(ECR|ECU|EDC|EDM|EIP|EPL|EPB|APL|PT|PQ|SUP)"),
    ("hand", "손 내재근", r"^(OP|RI\d|LU_|UI_)"),
    ("abs", "복직근", r"^rect_abd"),
    ("oblique", "복사근", r"^(EO\d|IO\d)"),
    ("erector", "척추기립근·다열근", r"^(IL_|LTp|MF_)"),
    ("ql", "요방형근", r"^QL_"),
    ("hipflex", "장요근·고관절 굴곡", r"^(Ps_|psoas|iliacus|sart|tfl)"),
    ("glutes", "둔근", r"^(glmax|glmed|glmin|piri)"),
    ("quads", "대퇴사두", r"^(recfem|vas)"),
    ("hams", "햄스트링", r"^(bf|semi)"),
    ("adductor", "내전근", r"^(add|grac)"),
    ("calves", "종아리", r"^(gas|soleus|tibpost|per|fdl|fhl)"),
    ("shin", "정강이", r"^(tibant|edl|ehl)"),
    ("scap", "승모근·전거근 (어깨뼈)", r"^(TRAP|SERR)"),
]


class Anatomy:
    def __init__(self, m: mujoco.MjModel, mus_idx: np.ndarray):
        self.names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, int(i)) for i in mus_idx]
        self.group_of = np.full(len(mus_idx), -1)
        for k, nm in enumerate(self.names):
            for g, (_, _, rx) in enumerate(GROUPS):
                if re.search(rx, nm):
                    self.group_of[k] = g
                    break
        self.keys = [g[0] for g in GROUPS]
        self.labels = [g[1] for g in GROUPS]
        self.members = [np.where(self.group_of == g)[0] for g in range(len(GROUPS))]
        self.unassigned = [self.names[k] for k in np.where(self.group_of < 0)[0]]
        self.side = np.array([1 if (nm.endswith("_l")) else 0 for nm in self.names])  # 0=오른쪽, 1=왼쪽
        # 각 근육의 tendon id (시각화)
        self.tendon = m.actuator_trnid[mus_idx, 0].copy()

    def group_index(self, key: str) -> int:
        return self.keys.index(key)

    def group_mean(self, values: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
        out = np.zeros(len(GROUPS))
        for g, mem in enumerate(self.members):
            if len(mem) == 0:
                continue
            if weights is None:
                out[g] = values[mem].mean()
            else:
                w = weights[mem]
                out[g] = (values[mem] * w).sum() / max(w.sum(), 1e-9)
        return out
