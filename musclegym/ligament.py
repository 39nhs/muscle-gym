"""인대·관절낭 끝범위 저항: 각도로 '딱 막는' 한계 대신, 해부학적 가동범위를 넘으면 버티는 힘이 지수로 커짐.

  τ(e) = −K·(e^{B·e} − 1)/B,   e = 해부학적 가동범위 끝을 넘은 각도 (rad),  처음 기울기 K (Nm/rad)
  K = 0.3 × 그 자유도를 지나는 근육의 최대 토크 합(τ_cap),  B = 25 /rad
  → 무릎(τ_cap ~600 Nm 양방향 합, K 178): 끝 넘어 3° 22 · 5° 56 · 10° 545 Nm. 사람 관절도 정상 가동범위를 넘으면 인대·관절낭이
    급격히 뻣뻣해짐 — 무릎 과신전은 보통 5° 안 (단단한 끝느낌; 수동 모멘트의 이중 지수 모델: Riener & Edrich 1999, Silder 2007).
    B 12 로 하면 무거운 스쿼트 잠금에서 무릎이 ~10° 과신전·고관절 인대 ~250 Nm 로 출렁여 백스쿼트 50 kg 2 → 1 회.
  MuJoCo 의 딱딱한 한계(뼈끼리 닿음)는 해부학적 끝에서 25° 바깥으로 옮김 (`body.BONE_MARGIN`).
  인대 토크가 τ_cap 을 넘으면 그 관절 인대 손상(염좌) 판정 — joints.py 의 각도 기준 대신 '실제로 걸린 힘' 기준.
  인대가 느슨해지면(joints.lax) 저항이 시작하는 각도가 바깥으로 밀림 (최대 +8°).
  팔꿈치 신전 끝만은 뼈 막힘이라 파열 기준을 사체 과신전 손상 모멘트(56 Nm)로 따로 둠 (ELBOW_EXT_INJ).

관절과 손가락 모두 같은 식. 종속(결합) 관절, 살 출렁임, 요추(굴곡-이완 모델이 따로 있음)는 뺌.
제어기는 qfrc_applied 를 외력 항으로 계획에 넣으므로 근육 계획도 이 저항을 앎 (기대면 근육을 덜 씀)."""
from __future__ import annotations

import os

import mujoco
import numpy as np

LIG_K_FRAC = 0.3      # 처음 기울기 = 근육 최대 토크 합 × 0.3 / rad
LIG_B = float(os.environ.get("MG_LIGB", "25"))          # 지수 /rad (12 면 무릎이 50 kg 스쿼트 잠금에서 ~10° 과신전 → 백스쿼트 50 kg 2 → 1 회)
LIG_RUPTURE = 0.4              # 인대 토크가 근육 최대 토크 합의 40 % 를 0.1 초 넘으면 파열 (조정값 — 무릎 237 · 팔꿈치 33 Nm; 보통 운동 최대 0.28)
# 팔꿈치 신전 끝은 뼈 막힘 (주두가 주두와에 걸림, 단단한 끝느낌) — 인대가 아니라 뼈가 받음.
# 파열(손상) 기준은 근육 용량 비율 대신 사체 동적 과신전 시험의 손상 모멘트: 50 % 위험 56 Nm (어떤 손상이든), 탈구 93 Nm
# (Duma 등, 여성 팔꿈치 24 개 — 남성은 더 셀 것이므로 보수적). 근육 용량 비율(33 Nm)로는 물구나무 잠근 팔이 0.7–1.0 s 에 '인대 파열'.
ELBOW_EXT_INJ = float(os.environ.get("MG_ELBEXT_INJ", "56"))
ELBOW_EXT_KX = float(os.environ.get("MG_ELBEXT_KX", "1"))   # 뼈 막힘 기울기 배율 (시험용, 문헌 값 없음 — ×4 면 물구나무 ×1 이 부상 없이 2.1 s 에 넘어짐)
LAX_SHIFT = np.radians(8.0)   # 인대 느슨함 1 일 때 저항 시작이 밀리는 각도


BONE_MARGIN = np.radians(25.0)   # 딱딱한 한계(뼈끼리 닿음) = 해부학적 끝 + 25°


def ligament_joints(m, gm) -> np.ndarray:
    """인대 저항을 거는 관절: 한계가 있는 독립 경첩 관절 (결합 종속·살 출렁임·요추 제외)."""
    skip = set(int(x) for x in m.eq_obj1id[m.eq_type == mujoco.mjtEq.mjEQ_JOINT])
    for _, (_, _, jids) in gm.wobble.items():
        skip.update(int(j) for j in jids)
    js = []
    for j in range(1, m.njnt):
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
        if (m.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE or not m.jnt_limited[j] or j in skip
                or nm.startswith(("L1_", "L2_", "L3_", "L4_", "flex_extension", "lat_bending", "axial_rotation"))):
            continue
        js.append(j)
    return np.array(js, int)


class Ligaments:
    def __init__(self, world):
        self.w = world
        m = world.m
        anat = world.body.anat_range
        self.jids = ligament_joints(m, world.gm)
        self.adr = m.jnt_qposadr[self.jids]
        self.dof = m.jnt_dofadr[self.jids]
        self.names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, int(j)) for j in self.jids]
        self.lo = anat[self.jids, 0].copy()
        self.hi = anat[self.jids, 1].copy()
        # 근육 최대 토크 합 (양방향, 기본 자세의 모멘트암 × 최대 힘) — 관절 크기 척도
        d = mujoco.MjData(m)
        d.qpos[:] = m.key_qpos[0] if m.nkey else m.qpos0
        mujoco.mj_forward(m, d)
        R = np.zeros((m.nu, m.nv))
        mujoco.mju_sparse2dense(R, d.actuator_moment, d.moment_rownnz, d.moment_rowadr, d.moment_colind)
        F0 = m.actuator_gainprm[:, 2]
        cap = np.abs(R[:, self.dof]).T @ np.abs(F0)
        self.cap = np.maximum(cap, 0.5)
        self.K = LIG_K_FRAC * self.cap
        self.K_lo = self.K.copy()                    # 아래 끝(굽힘 반대쪽) 기울기
        self.rupt_hi = LIG_RUPTURE * self.cap        # 끝별 파열 토크 (Nm)
        self.rupt_lo = LIG_RUPTURE * self.cap
        for i, nm in enumerate(self.names):
            if nm.startswith("elbow_flexion"):       # 아래 끝 = 신전 끝 = 뼈 막힘
                self.K_lo[i] *= ELBOW_EXT_KX
                self.rupt_lo[i] = ELBOW_EXT_INJ
        self.val = np.zeros(len(self.jids))
        self.torque = np.zeros(len(self.jids))
        self.enabled = True
        self.joint_key = self._joint_keys()

    def _joint_keys(self):
        """인대 자유도 → joints.JOINTS 키 (염좌·느슨함 기록용)."""
        from .joints import JOINTS
        out = []
        for nm in self.names:
            k = next((k for k, (names, _, _) in JOINTS.items() if nm in names), None)
            out.append(k)
        return out

    def refresh_range(self):
        anat = self.w.body.anat_range
        self.lo = anat[self.jids, 0].copy()
        self.hi = anat[self.jids, 1].copy()

    def apply(self, d):
        """물리 스텝마다: 끝범위를 넘은 만큼 지수 저항 (qfrc_applied, 직전 값만 바꿈)."""
        if not self.enabled:
            val = np.zeros_like(self.val)
        else:
            q = d.qpos[self.adr]
            shift = self._lax_shift()
            e_hi = q - (self.hi + shift)
            e_lo = (self.lo - shift - self._tear_shift()) - q
            B = LIG_B
            t_hi = np.where(e_hi > 0, -self.K * np.expm1(np.minimum(B * e_hi, 30.0)) / B, 0.0)
            t_lo = np.where(e_lo > 0, self.K_lo * np.expm1(np.minimum(B * e_lo, 30.0)) / B, 0.0)
            val = t_hi + t_lo
            # 끝범위 안에서는 약한 점성 (튕김 방지): 저항 기울기의 1 %
            inz = (e_hi > 0) | (e_lo > 0)
            val = val - np.where(inz, 0.01 * self.K * d.qvel[self.dof], 0.0)
        d.qfrc_applied[self.dof] += val - self.val
        self.val = val
        self.torque = val

    def _lax_shift(self):
        jh = getattr(self.w, "joints", None) or getattr(getattr(self.w, "h", None), "joints", None)
        if jh is None or not hasattr(jh, "lax"):
            return 0.0
        from .joints import JKEYS
        lax = np.array([jh.lax[JKEYS.index(k)] if k in JKEYS else 0.0 for k in self.joint_key])
        return LAX_SHIFT * np.clip(lax, 0.0, 1.0)

    def _tear_shift(self):
        """앞 관절낭이 찢어진 어깨: 외회전·수평 외전(아래 끝) 저항이 바깥으로 (glenohumeral.ER_TEAR_SHIFT)."""
        jh = getattr(getattr(self.w, "h", None), "joints", None)
        if jh is None or not hasattr(jh, "gh_er_tear") or not jh.gh_er_tear.any():
            return 0.0
        if not hasattr(self, "_er_idx"):
            self._er_idx = [[self.names.index(f"{n}_{s}") for n in ("shoulder_rot", "elv_angle") if f"{n}_{s}" in self.names] for s in "rl"]
        from .glenohumeral import ER_TEAR_SHIFT
        out = np.zeros(len(self.jids))
        for i in range(2):
            out[self._er_idx[i]] = ER_TEAR_SHIFT * float(jh.gh_er_tear[i])
        return out

    def check(self, dt):
        """파열: 끝범위 인대 토크가 그 자유도 근육 최대 토크 합의 LIG_RUPTURE 배를 0.1 초 넘게 넘으면 (손·손가락 제외) 그 관절 인대 파열
        → 염좌 0.9 · 부종 · 느슨함 +1 (저항 시작이 LAX_SHIFT 만큼 바깥으로; 어깨 앞 관절낭은 glenohumeral.py 가 따로 713 N 로)."""
        w = self.w
        jh = getattr(getattr(w, "h", None), "joints", None)
        if jh is None or w.phys.no_injury or w.phys.god_mode:
            return
        from .joints import JKEYS, JOINTS
        if not hasattr(self, "_rupt_ok"):
            light = set(getattr(w, "light_dofs", []))       # 손가락·손목: 근육 용량이 작아 비율이 불안정, 봉을 쥘 때 끝에 닿음
            self._rupt_ok = np.array([int(d_) not in light for d_ in self.dof])
        lim = np.where(self.torque > 0, self.rupt_lo, self.rupt_hi)    # 양(+) 토크 = 아래 끝에서 밀어냄
        over = (np.abs(self.torque) > lim) & self._rupt_ok
        self._over_t = np.where(over, getattr(self, "_over_t", np.zeros(len(self.jids))) + dt, 0.0)
        for i in np.nonzero(self._over_t > 0.1)[0]:
            k = self.joint_key[i]
            if k is None or k not in JKEYS:
                continue
            gi = JKEYS.index(k)
            if jh.sprain[gi] >= 0.85:
                continue
            jh.sprain[gi] = 0.9
            jh.lax[gi] = min(1.0, jh.lax[gi] + 1.0)
            jh.effusion[gi] += 25.0
            w.log(f"{JOINTS[k][2]} 인대 파열! ({self.names[i]} 끝범위 저항 {abs(self.torque[i]):.0f} Nm > 파열 기준 {lim[i]:.0f} Nm)")
            w.result = w.result or "부상"
            self._over_t[i] = 0.0

    def reset(self):
        self.val = np.zeros(len(self.jids))
        self.torque = np.zeros(len(self.jids))

    def worst(self, exempt=()):
        """체중을 인대에 싣고 버티는 정도: 가장 큰 인대 토크 (Nm)와 관절 이름, 근육 용량 대비 비율."""
        t = np.abs(self.torque)
        if len(exempt):
            t = np.where(np.isin(self.jids, list(exempt)), 0.0, t)
        i = int(np.argmax(t)) if len(t) else 0
        return float(t[i]) if len(t) else 0.0, (self.names[i] if len(t) else ""), float(t[i] / self.cap[i]) if len(t) else 0.0
