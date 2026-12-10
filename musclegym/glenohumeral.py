"""어깨(관절와상완) 안정성과 앞아래 탈구 — 각도로 막지 않고 '구조'로.

상완골두는 얕은 접시(관절와 + 관절순 테두리)에 근육이 눌러 붙여(압박) 안정됨 = 오목면 압박 (Lippitt & Matsen 1993).
미끄럼 자유도 s (model.add_gh_translation: 앞 0.85 · 아래 0.45 · 안쪽 0.25 방향, m)에 걸리는 힘:

  1) 오목면 압박:  상완골두 중심이 테두리를 넘으려면 높이 h(s) 를 올라가야 함 → 힘 = −C · dh/ds
       h(s) = H·(1 − cos(π s / s_r))/2            (0 ≤ s ≤ s_r : 접시 안, 테두리 s_r 10 mm, 높이 H 3.5 mm)
       h(s) = H − H₂·(1 − cos(π (s−s_r)/(s_d−s_r)))/2  (s_r ≤ s ≤ s_d : 테두리 너머 견갑골 목으로 내려앉음, H₂ 6 mm, s_d 22 mm)
     → 최대 안정비(밀어내는 힘 ÷ 압박력) H·π/(2 s_r) = 0.55 (H 3.5 mm; 사체 실험 앞쪽 ~0.3–0.6).
       테두리를 넘으면 같은 압박이 거꾸로 바깥으로 붙잡음: 다시 들어가려면 근육이 풀리고(압박↓) 당겨야 함 → 이력(히스테리시스).
     C = 150 N (관절낭·관절 내 음압·주변 조직) + 0.6 × 어깨를 지나는 근육 힘 합
  2) 앞 관절낭(하관절와상완 인대): −A·(e^{s/λ} − 1), A 10 N, λ 6 mm (10 mm 43 · 20 mm 270 N). 600 N 넘게 당겨지면 찢어짐.
  3) 지렛대: 외회전·수평 외전을 해부학적 끝 넘어 억지로 밀면, 그 인대 토크(ligament.py)가 대결절을 지렛목으로 상완골두를
     앞으로 밀어냄 (토크 ÷ 3 cm). 실제 앞 탈구의 전형 기전 (팔을 벌린 채 뒤로 꺾임).
  4) 뒤쪽: 뒤 관절와 벽 (2×10⁵ N/m).

탈구(테두리 넘음) → 관절순 높이 ×0.6 (Bankart 병변), 관절낭 ×0.5, 염좌·부종·통증, 세트 중단. 다음 탈구가 쉬워짐
(첫 외상성 탈구 뒤 젊은 사람 재발률 높음). 빠진 채로는 제어기가 상완골두를 넣으려 하지 않음 (사람도 스스로 못 넣음).
정복(`reduce`): 근육을 풀고 팔 축 방향으로 당김(견인 400 N, 최대 4 초) → 테두리를 넘어 들어가면 '들어감'."""
from __future__ import annotations

import mujoco
import numpy as np

from .joints import JKEYS

S_RIM, H_RIM = 0.010, 0.0035     # 관절순 포함 깊이 → 최대 안정비 0.55 (관절순이 깊이를 ~50 % 더함, Howell & Galinat 1989)
S_DIS, H_DROP = 0.022, 0.006
C0, C_MUS = 150.0, 0.6            # 기본 압박: 관절낭·관절 내 음압·주변 조직 (근육이 풀려도 팔 무게로는 안 빠짐)
CAP_A, CAP_L, CAP_TEAR = 10.0, 0.006, 600.0
K_POST = 2e5
LEVER = 0.03
TRACTION = 400.0


class GlenoHumeral:
    def __init__(self, world):
        self.w = world
        m = world.m
        self.jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"gh_trans_{s}") for s in "rl"]
        self.adr = np.array([m.jnt_qposadr[j] for j in self.jid])
        self.dof = np.array([m.jnt_dofadr[j] for j in self.jid])
        d = mujoco.MjData(m)
        d.qpos[:] = m.key_qpos[0] if m.nkey else m.qpos0
        mujoco.mj_forward(m, d)
        R = np.zeros((m.nu, m.nv))
        mujoco.mju_sparse2dense(R, d.actuator_moment, d.moment_rownnz, d.moment_rowadr, d.moment_colind)
        self.mus = []
        for s in "rl":
            dofs = [m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{n}_{s}")]
                    for n in ("elv_angle", "shoulder_elv", "shoulder_rot")]
            cross = np.where(np.abs(R[:, dofs]).max(axis=1) > 2e-3)[0]
            self.mus.append(cross)
        # 지렛대: 외회전(−)·수평 외전(elv_angle −) 끝을 넘은 인대 토크
        lig = world.lig
        self.lev = []
        for s in "rl":
            idx = []
            if lig is not None:
                for n in (f"shoulder_rot_{s}", f"elv_angle_{s}"):
                    if n in lig.names:
                        idx.append(lig.names.index(n))
            self.lev.append(idx)
        self.val = np.zeros(2)
        self.C = np.zeros(2)
        self.F_cap = np.zeros(2)
        self.traction = np.zeros(2)
        self._trac_t = np.zeros(2)
        self.enabled = True

    @property
    def jh(self):
        return self.w.h.joints

    def reset(self):
        self.val = np.zeros(2)
        self.traction = np.zeros(2)
        self._restore = True                 # 빠진 채 저장된 어깨는 다음 동작에서도 빠져 있음 (첫 물리 스텝에 위치 복원)
        for i in range(2):
            self._track(i, not self.jh.gh_disloc[i])

    def s(self, d=None):
        d = d if d is not None else self.w.d
        return d.qpos[self.adr]

    # ------------------------------------------------------------------ 힘 (물리 스텝마다)
    def apply(self, d):
        if getattr(self, "_restore", False):
            self._restore = False
            for i in range(2):
                if self.jh.gh_disloc[i]:
                    d.qpos[self.adr[i]] = 0.8 * S_DIS + 0.2 * S_RIM
        val = np.zeros(2)
        pas = np.zeros(2)                 # 근육과 무관한 수동 몫 (기본 압박 C0 · 관절낭 · 뒤 벽): 계획도 앎
        if self.enabled:
            jh = self.jh
            F = np.abs(d.actuator_force)
            for i in range(2):
                s = float(d.qpos[self.adr[i]])
                C = C0 + C_MUS * float(F[self.mus[i]].sum())
                self.C[i] = C
                H = H_RIM * float(jh.gh_labrum[i])
                if s < 0:
                    slope = 0.0
                elif s < S_RIM:
                    slope = -H * np.pi / (2 * S_RIM) * np.sin(np.pi * s / S_RIM)
                elif s < S_DIS:
                    slope = H_DROP * np.pi / (2 * (S_DIS - S_RIM)) * np.sin(np.pi * (s - S_RIM) / (S_DIS - S_RIM))
                else:
                    slope = 0.0
                cap = CAP_A * float(jh.gh_capsule[i]) * np.expm1(min(max(s, 0.0) / CAP_L, 12.0))
                self.F_cap[i] = cap
                post = -K_POST * s if s < 0 else 0.0
                f = C * slope - cap + post
                pas[i] = C0 * slope - cap + post
                lig = self.w.lig
                if lig is not None:
                    for k in self.lev[i]:
                        f += max(0.0, float(lig.torque[k])) / LEVER      # 끝범위 넘은 외회전·수평 외전 → 상완골두를 앞으로
                f -= self.traction[i] * TRACTION
                val[i] = f
        d.qfrc_applied[self.dof] += val - self.val
        self.val = val
        # 제어기는 근육 압박에 기대는 몫을 모름: 관절 반력이 관절와 안을 향하도록(근육이 상완골두를 가운데 두도록) 스스로
        # 계획해야 함 (Delft 어깨 모델의 '관절와 안정 구속'과 같은 생각). 수동 몫(C0·관절낭·뒤 벽)은 계획도 앎 — 다 숨기면
        # 서 있기만 해도 회전근개로 상완골두를 붙잡느라 대사 +1.9 W
        c = self.w.ctrl
        if c.hidden_applied is None or len(c.hidden_applied) != len(d.qfrc_applied):
            c.hidden_applied = np.zeros(len(d.qfrc_applied))
        c.hidden_applied[self.dof] = val - pas

    # ------------------------------------------------------------------ 상태 (제어 주기)
    def update(self, dt):
        w, jh = self.w, self.jh
        s = self.s()
        for i, side in enumerate(("오른", "왼")):
            if self.F_cap[i] > CAP_TEAR and jh.gh_capsule[i] > 0.4 and not w.phys.no_injury:
                jh.gh_capsule[i] *= 0.5
                w.log(f"{side} 어깨 앞 관절낭 찢어짐 ({self.F_cap[i]:.0f} N)")
            if not jh.gh_disloc[i] and s[i] > S_RIM * 1.05:
                jh.gh_disloc[i] = 1.0
                jh.gh_count[i] += 1
                if not w.phys.no_injury:
                    jh.gh_labrum[i] *= 0.6          # 관절순 찢어짐 (Bankart)
                    jh.gh_capsule[i] *= 0.5
                gi = JKEYS.index(f"shoulder_{'rl'[i]}")
                jh.sprain[gi] = max(jh.sprain[gi], 0.7)
                jh.effusion[gi] += 30.0
                self._track(i, False)
                w.log(f"{side} 어깨 탈구! 상완골두가 관절와 앞 테두리를 넘음 (s {s[i]*1000:.0f} mm, 압박 {self.C[i]:.0f} N, {int(jh.gh_count[i])}번째)")
                w.result = w.result or f"부상 ({side} 어깨 탈구)"
                w.gave_up = True
            elif jh.gh_disloc[i] and s[i] < S_RIM * 0.5:
                jh.gh_disloc[i] = 0.0
                self.traction[i] = 0.0
                self._track(i, True)
                w.log(f"{side} 어깨 들어감 (정복)")
            if self.traction[i] > 0:
                self._trac_t[i] += dt
                if self._trac_t[i] > 4.0:
                    self.traction[i] = 0.0
                    w.log(f"{side} 어깨 정복 실패 — 근육이 버팀")

    def _track(self, i, on):
        """빠진 채로는 제어기가 상완골두 위치를 추종하지 않음 (스스로 못 넣음)."""
        c = self.w.ctrl
        cols = list(c.ind)
        if int(self.dof[i]) in cols and hasattr(c, "track_w") and len(c.track_w) > self.dof[i]:
            c.track_w[self.dof[i]] = 1.0 if on else 0.01      # 0 이면 계획 행렬이 특이해짐 (NaN)

    def reduce(self, side: int):
        """정복 시도: 근육을 풀게 하고(세트 중단) 팔을 당김."""
        if not self.jh.gh_disloc[side]:
            return False
        self.traction[side] = 1.0
        self._trac_t[side] = 0.0
        self.w.gave_up = True
        return True

    def status(self) -> str:
        jh = self.jh
        s = self.s()
        out = []
        for i, side in enumerate(("오른", "왼")):
            st = "빠짐" if jh.gh_disloc[i] else "정상"
            out.append(f"{side} {st} {s[i]*1000:+.1f} mm (압박 {self.C[i]:.0f} N, 관절순 {jh.gh_labrum[i]:.2f}, 탈구 {int(jh.gh_count[i])}회)")
        return " · ".join(out)
