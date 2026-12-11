"""균형 반응 (실험, 기본 끔 — world.stepping, world.balance_acts): 발 내딛기(보상 걸음), 포착점 무게중심 과제, 걷기.

사람은 밀려서 무게중심이 발 밖으로 '갈 것 같으면' 발을 내딛는다. 판단 신호는 위치만이 아니라 속도까지 본 외삽 무게중심
XCoM = x + v/ω₀ (ω₀ = √(g/l), Hof et al. 2005): XCoM 이 발바닥 영역 밖이면 압력중심을 발 끝까지 옮겨도 선 채로는 못 멈춤.
  1) 결정: 감각 지연 SENSE_DELAY 전 XCoM 이 지지 다각형 밖 XCOM_MARGIN 넘음 → 덜 실린 발
  2) 체중 이동(shift): 계획에서 그 발 수직 하중 상한을 T_SHIFT 동안 0 으로 (controller.support_fmax) + 무게중심 과제의 압력중심 영역도
     디딤발 쪽으로 줄임. 실제 하중이 UNLOAD 아래 → 발 구속(용접) 풂
  3) 스윙: 착지 목표 = 착지 때 XCoM 위치 (포착점 ξ(t) = p + (ξ₀ − p)e^{ω₀t}, 옆 방향은 LAT_MARGIN 바깥). 들 때 착지 자세를 골반·두 다리
     역기구학으로 풀고 두 다리 관절을 최소 저크 보간 + 발 들기 굽힘 + 발 위치 되먹임. 아직 닿은 스윙발 접촉력은 계획 외력 (controller.extra_ext)
  4) 착지: 발이 떴다가 바닥을 누르면 평평한 자세로 다시 고정 → 두 발 가운데 무게중심 선 자세로. XCoM 이 또 밖이면 다시 걸음.
상태 전환은 물리 신호만 (감각 지연된 XCoM, 발 하중, 발 접촉). 근력·보조는 건드리지 않음. 넘어짐 판정(world._tip_check)은 그대로.
결과와 한계: README '균형 반응 (12-11)'.
"""
from __future__ import annotations

from collections import deque

import mujoco
import numpy as np

SENSE_DELAY = 0.10     # 무게중심 상태 감각 지연 s (전정·고유감각 → 걸음 결정; 긴 잠복 반응 50–100 ms)
T_SWING = 0.35         # 내딛는 발 이동 시간 s (보상 걸음 한 발 ~0.3–0.4 s)
LIFT = 0.05            # 발 들기 높이 m
FOOT_FB = 1.0          # 스윙발 위치 오차 → 관절 목표 보정 배율
LIFT_DEG = (15.0, 35.0, 10.0)   # 스윙 중간 발 들기 굽힘: 고관절·무릎·발목 (도) — 발이 ~5 cm 뜸
STEP_MAX = 0.55        # 한 걸음 최대 이동 m (다리 길이 ~0.9 m)
LAT_MARGIN = 0.06      # 옆 방향: 착지 때 XCoM 에서 발 중심까지 바깥 여유 m
LAT_MIN = 0.12         # 두 발 중심 최소 좌우 간격 m (발이 서로 겹치지 않게)
T_SETTLE = 0.8         # 착지 뒤 새 선 자세로 목표를 옮기는 시간 s
MAX_STEPS = 6          # 한 번 밀림에 연속 걸음 상한
XCOM_MARGIN = 0.04     # XCoM 이 지지 다각형 밖으로 이만큼 나가면 걸음 (m) — 그 안은 발목·고관절 전략으로 버팀 (예전 제자리 한계 80 N)
SWING_KP = 400.0       # 공중 다리 관절 추종 이득 (선 자세 150): 가벼운 다리를 0.3 s 에 옮기려면 신경 명령이 빨라야 함 (근력 아님)
UNLOAD = 0.10         # 내딛을 발 하중이 체중의 이만큼 아래로 빠지면 들어 올림
T_SHIFT = 0.20         # 체중 이동 최대 시간 s (보상 걸음의 예측 자세 조정 ~100–250 ms)
LAND_U = 0.8           # 계획 스윙의 이 비율이 지나야 발 접촉을 착지로 봄 (발을 들기 전 끌림을 착지로 오인하지 않게)
CP_K = 1.0             # 포착점 제어 이득: 압력중심 p = ξ + CP_K (ξ − ξ_ref) → ξ 가 ξ_ref 로 시간상수 1/(ω·CP_K) ~0.3 s 에 돌아옴
COP_MARGIN = 0.01      # 압력중심 목표를 발바닥 모서리에서 이만큼 안쪽까지만
COM_DOFS = ("ankle_angle", "subtalar_angle", "hip_flexion", "hip_adduction")   # 무게중심 가속에 쓰는 관절 (양쪽)
COM_TRUNK = ("flex_extension", "lat_bending")
HAND_HALF = (0.04, 0.06)   # 손바닥 반폭 (x 옆, y 앞뒤) m — 평행봉 손잡이를 쥔 손
SKILL_DOFS_FOOT = ("ankle_angle_", "subtalar_angle_", "hip_flexion_", "hip_adduction_", "flex_extension", "lat_bending")
SKILL_DOFS_HAND = ("flexion_", "deviation_", "shoulder_elv_", "elv_angle_", "elbow_flexion_", "hip_flexion_", "flex_extension", "lat_bending")
WALK = {"march": (0.0, 0.45), "walk": (0.25, 0.45)}   # 걷기 동작: (보폭 m, 스윙 시간 s) — 제자리 걷기는 같은 자리에 다시 디딤
WALK_DS = 0.15         # 걷기: 착지 뒤 다음 발을 들기 전 두 발 지지 최소 시간 s
LEG = ("hip_flexion", "hip_adduction", "hip_rotation", "knee_angle", "ankle_angle", "subtalar_angle")


def _hull(pts):
    P = sorted(map(tuple, pts))

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, up = [], []
    for q in P:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], q) <= 0:
            lo.pop()
        lo.append(q)
    for q in reversed(P):
        while len(up) >= 2 and cross(up[-2], up[-1], q) <= 0:
            up.pop()
        up.append(q)
    return [np.array(x) for x in lo[:-1] + up[:-1]]


def nearest_in_hull(p, pts):
    """점 p 에 가장 가까운 볼록 껍질 위(또는 안)의 점, 바깥 거리 (안이면 p, 0)."""
    h = _hull(pts)
    n = len(h)
    if n >= 3:
        def cross(o, a, b):
            return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
        if all(cross(h[i], h[(i + 1) % n], p) >= 0 for i in range(n)):
            return p.copy(), 0.0
    best, bd = None, 1e9
    for i in range(max(n, 1)):
        a, b = h[i], h[(i + 1) % n]
        ab = b - a
        t = np.clip((p - a) @ ab / max(ab @ ab, 1e-12), 0, 1)
        c = a + t * ab
        dd = float(np.linalg.norm(p - c))
        if dd < bd:
            best, bd = c, dd
    return best, bd


class Stepper:
    def __init__(self, w):
        self.w = w
        m = w.m
        self.leg_q = {}
        self.leg_j = {}
        for s in ("_r", "_l"):
            js = [w.jid[n + s] for n in LEG if n + s in w.jid]
            self.leg_j[s] = js
            self.leg_q[s] = np.array([m.jnt_qposadr[j] for j in js], int)
        self.leg_v = {s: np.array([m.jnt_dofadr[j] for j in self.leg_j[s]], int) for s in self.leg_j}
        self.reset()

    # ------------------------------------------------------------------
    def reset(self):
        self._gains = None             # start() 가 이득을 새로 정함 — 되돌리지 않음
        self.w.ctrl.support_fmax = {}
        self.state = "idle"
        self.ts = 0.0
        self.nsteps = 0
        self.hist = deque(maxlen=64)
        self.swing = None              # 내딛는 발 이름
        self.stance_q = None           # 착지 뒤 새 선 자세 (다리 관절)
        self.blend = None
        self.q_leg = None
        self.v_swing = None
        self.c_ref = None              # 조용히 설 때 무게중심 기준 (두 발 중심 기준 상대 위치)
        self.last_swing = "foot_l"
        self.walk_steps = 0
        self.lat0 = -0.168             # 오른발 중심 − 왼발 중심 (x) — 처음 선 자세 발 간격
        self.cop_des = None
        self.shift_dur = 0.0
        self.shift_load = 0.0
        self.xcom = None
        self.xcom_out = 0.0
        self.log = []                  # (t, 사건) — 시험·문서용
        self.cheat_t = 0.0             # 한 발 지지 중 실제 압력중심이 디딤발 바닥 밖이던 시간
        self.cheat_max = 0.0
        self.foot_off_t = None
        self.fixed_target = None       # 걸음 목표를 바깥(걷기)에서 정했으면 고정
        self.T = T_SWING
        self._gains = None

    def enabled(self) -> bool:
        w = self.w
        return ((getattr(w, "stepping", False) or w.act.key in WALK) and w.act.key in w.step_acts and w.bike is None and not w.gave_up
                and not w.result and w.pose_override is None and not w.phys.god_mode)

    # ------------------------------------------------------------------ 기하
    def corners(self, s, d=None):
        """발바닥 네 모서리 (월드) — 제어기가 압력중심을 제한하는 점과 같음 (world.foot_corners_local)."""
        w = self.w
        d = d or w.d
        b = w.gm.support_body[s]
        R = d.xmat[b].reshape(3, 3)
        return np.array([d.xpos[b] + R @ off for off in w.foot_corners_local(s)])

    def bos(self, feet):
        return np.vstack([self.corners(s)[:, :2] for s in feet])

    def _omega(self, com_z, ground):
        g = 9.81 * self.w.gravity_scale
        return float(np.sqrt(g / max(com_z - ground, 0.3)))

    # ------------------------------------------------------------------ 역기구학
    def _ik(self, q, qadrs, resid, iters=4, reg=1e-4, eps=1e-4):
        w, m = self.w, self.w.m
        sd = w.scratch
        rng = []
        for qa in qadrs:
            j = int(np.nonzero(m.jnt_qposadr == qa)[0][0]) if qa >= 7 else -1
            rng.append(w.body.anat_range[j] if j >= 0 and m.jnt_limited[j] else (-np.inf, np.inf))
        rng = np.array(rng, float)
        for _ in range(iters):
            r0 = resid(q, sd)
            J = np.zeros((len(r0), len(qadrs)))
            for k, qa in enumerate(qadrs):
                qq = q.copy()
                qq[qa] += eps
                qq = w.ctrl.consistent(qq)
                J[:, k] = (resid(qq, sd) - r0) / eps
            dq = -np.linalg.solve(J.T @ J + reg * np.eye(len(qadrs)), J.T @ r0)
            dq = np.clip(dq, -0.3, 0.3)
            q = q.copy()
            q[qadrs] = np.clip(q[qadrs] + dq, rng[:, 0] + 0.01, rng[:, 1] - 0.01)
            q = w.ctrl.consistent(q)
        return q

    def _foot_resid(self, sd, s, pos, quat, wq=0.3, W=None):
        w = self.w
        c = w.support_center(s, sd)
        e = np.zeros(3)
        mujoco.mju_subQuat(e, sd.xquat[w.gm.support_body[s]], quat)
        dp = c - pos
        return np.concatenate([dp if W is None else W @ dp, wq * e])

    def _swing_W(self):
        """스윙발 위치 잔차 가중: 옆(걸음 방향에 수직) 3, 높이 2, 걸음 방향 1 — 닿지 못하면 거리를 덜 가고 옆으로 새지 않게
        (발이 다른 발 뒤로 엇갈리면 디딤발 바깥으로 넘어져 발목을 접질림)."""
        dn = np.array([self.dn[0], self.dn[1], 0.0])
        pp = np.array([-self.dn[1], self.dn[0], 0.0])
        return np.vstack([dn, 3.0 * pp, [0.0, 0.0, 2.0]])

    def leg_ik(self, q, fixed, swing=None, com_axis=None, com_val=0.0, iters=3, reg=1e-4, cols=None):
        """다리·골반 역기구학: fixed = {발: (중심, 자세)} 는 그 자리 그대로 (용접된 발), swing = (발, 중심, 자세) 는 목표로,
        com_axis 가 있으면 무게중심의 그 수평 방향 성분을 com_val 로 (체중 이동). 골반 위치(루트 xyz)와 두 다리를 같이 풂 —
        골반 높이를 고정하면 평평한 발을 20 cm 넘게 뒤로 놓을 수 없음 (고관절 신전 한계 −30°, 다리 길이): 사람도 뒤로 내딛을 때
        디딤 무릎을 굽혀 골반을 낮춤. 루트 회전은 q 그대로."""
        w, m = self.w, self.w.m
        if cols is None:
            cols = np.concatenate([[0, 1, 2], self.leg_q["_r"], self.leg_q["_l"]]).astype(int)

        def resid(qq, sd):
            sd.qpos[:] = qq
            mujoco.mj_kinematics(m, sd)
            r = [3.0 * self._foot_resid(sd, f, *fixed[f]) for f in fixed]
            if swing is not None:
                r.append(self._foot_resid(sd, *swing, W=self._swing_W()))
            if com_axis is not None:
                mujoco.mj_comPos(m, sd)
                cm = sd.subtree_com[w.gm.root_body][:2]
                r.append(2.0 * (com_axis @ cm - com_val).ravel())
            return np.concatenate(r)
        return self._ik(q, cols, resid, iters=iters, reg=reg)

    def _fixed(self, feet):
        w, d = self.w, self.w.d
        return {f: (w.support_center(f).copy(), d.xquat[w.gm.support_body[f]].copy()) for f in feet}

    def stance_pose(self, q, feet):
        """두 발이 지금 자리·자세에 있고 무게중심이 두 발 중심 가운데 오는 선 자세 (골반 위치 + 두 다리)."""
        w, m, d = self.w, self.w.m, self.w.d
        tgt = self._fixed(feet)
        mid = np.mean([tgt[s][0][:2] for s in feet], axis=0)
        cols = np.concatenate([[0, 1, 2]] + [self.leg_q[s[-2:]] for s in feet]).astype(int)

        def resid(qq, sd):
            sd.qpos[:] = qq
            mujoco.mj_kinematics(m, sd)
            mujoco.mj_comPos(m, sd)
            r = [self._foot_resid(sd, s, *tgt[s]) for s in feet]
            r.append(2.0 * (sd.subtree_com[w.gm.root_body][:2] - mid))
            return np.concatenate(r)
        q = q.copy()
        q[0:3] = d.qpos[0:3]
        return self._ik(q, cols, resid, iters=12, reg=1e-3)

    # ------------------------------------------------------------------ 목표 수정 (world._run_steps)
    def modify(self, tgt):
        """다리 관절 목표를 걸음 단계에 맞게 바꿈 (상체는 원래 동작 목표 그대로)."""
        idx = np.concatenate([self.leg_q["_r"], self.leg_q["_l"]])
        tgt = tgt.copy()
        if self.state in ("shift", "swing") and self.q_leg is not None:
            tgt[idx] = self.q_leg[idx]
        elif self.state in ("settle", "stand2") and self.stance_q is not None:
            if self.state == "settle":
                u = min(self.ts / T_SETTLE, 1.0)
                sm = 10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5
                tgt[idx] = self.blend[idx] + (self.stance_q[idx] - self.blend[idx]) * sm
            else:
                tgt[idx] = self.stance_q[idx]
        return self.w.ctrl.consistent(tgt)

    def foot_contact_qfrc(self, s):
        """풀린 발(s)과 바닥의 실제 접촉력 → 일반화 힘 (계획 외력). 발바닥 감각: 들려는 발이 아직 체중을 받으면 계획이 앎."""
        w, m, d = self.w, self.w.m, self.w.d
        side = s[-2:]
        feet = {w.gm.body(n + side) for n in ("calcn", "toes", "talus") if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n + side) >= 0}
        q = np.zeros(m.nv)
        f6 = np.zeros(6)
        for i in range(d.ncon):
            con = d.contact[i]
            b1, b2 = m.geom_bodyid[con.geom1], m.geom_bodyid[con.geom2]
            if b1 in feet and b2 == 0:
                b, sgn = b1, -1.0                       # 접촉력은 geom1 이 geom2 에 주는 힘 → 발이 받는 힘은 반대
            elif b2 in feet and b1 == 0:
                b, sgn = b2, 1.0
            else:
                continue
            mujoco.mj_contactForce(m, d, i, f6)
            fw = con.frame.reshape(3, 3).T @ f6[:3] * sgn
            mujoco.mj_applyFT(m, d, fw, np.zeros(3), con.pos, b, q)
        return q

    def ref(self, c):
        """내딛는 다리: 추종 이득을 올리고 발 목표 속도·가속도 → 관절 기준 속도·가속도 (피드포워드).
        아직 바닥에 닿은 스윙발 접촉력은 계획 외력으로 (계획이 '발이 공중'이라고 믿으면 무릎 앞을 지나는 반력이 무릎을 펴 잠금)."""
        c.extra_ext = self.foot_contact_qfrc(self.swing) if self.state == "swing" else None
        if self.state == "swing" and self.v_swing is not None:
            v = self.leg_v[self.swing[-2:]]
            c.kp[v] = SWING_KP                       # world 의 10 Hz 이득 갱신이 덮어쓰므로 매 주기
            c.kd[v] = 2 * self.w.damping * np.sqrt(SWING_KP)
            c.qvel_ref[v] = self.v_swing
            c.qacc_ref[v] = self.a_swing

    # ------------------------------------------------------------------ 무게중심 균형 과제 (제어기 task_h, 가속 직접 지정)
    def _shrink(self, pts, margin):
        c = pts.mean(axis=0)
        return c + (pts - c) * np.maximum(0.0, 1.0 - margin / np.maximum(np.linalg.norm(pts - c, axis=1), 1e-9))[:, None]

    def _sup_pts(self, sup):
        """지지면 점 (월드 xy): 발 = 발바닥 네 모서리, 손 = 손바닥 사각형 (평행봉 손잡이를 쥔 손 ±HAND_HALF)."""
        w = self.w
        out = []
        for s_ in sup:
            if s_.startswith("foot"):
                out.append(self.corners(s_)[:, :2])
            else:
                c_ = w.support_center(s_)[:2]
                hx, hy = HAND_HALF
                out.append(c_ + np.array([[hx, hy], [hx, -hy], [-hx, hy], [-hx, -hy]]))
        return np.vstack(out)

    def balance_skill(self, c):
        """한 발·물구나무 균형 (world.balance_acts): 같은 포착점 제어로 무게중심을 지지면(발바닥/손바닥) 가운데 위에.
        자세 추종은 그 영공간에서 — 수평 무게중심은 발목·고관절·몸통(피스톨), 손목·어깨·고관절·몸통(물구나무)이 같이 맡음."""
        w, m, d = self.w, self.w.m, self.w.d
        sup = [s_ for s_ in w.active_supports if w.sup_kind.get(s_) == "weld"]
        if not sup or w.gave_up or w.result or w.phys.god_mode:
            return
        com, v = self._state()
        base = float(np.mean([w.support_center(s_)[2] for s_ in sup]))
        om = self._omega(abs(com[2] - base), 0.0)
        xi = com[:2] + v[:2] / om
        ref = np.mean([w.support_center(s_)[:2] for s_ in sup], axis=0)
        pts = self._shrink(self._sup_pts(sup), COP_MARGIN)
        p, _ = nearest_in_hull(xi + CP_K * (xi - ref), pts)
        self.cop_des = p
        self.xcom = xi
        a = om * om * (com[:2] - p)
        hands = any(s_.startswith("hand") for s_ in sup)
        names = list(SKILL_DOFS_HAND if hands else SKILL_DOFS_FOOT)
        free = {"_r", "_l"} - {s_[-2:] for s_ in sup} if not hands else set()
        nm = []
        for n in names:
            if n.endswith("_"):
                nm += [n[:-1] + sd for sd in ("_r", "_l") if sd not in free]
            else:
                nm.append(n)
        col = {int(v_): i for i, v_ in enumerate(c.ind)}
        dofs = [int(m.jnt_dofadr[w.jid[n]]) for n in nm if n in w.jid]
        c.task_h_dofs = np.array([col[d_] for d_ in dofs if d_ in col], int)
        c.task_h = (None, None, a)

    def com_task(self, c):
        """포착점 균형 (Englsberger 2015 / Hof 2008): ξ = c + v/ω, 원하는 압력중심 p = ξ + K(ξ − ξ_ref) 를 지지면 안으로 자르고
        수평 무게중심 가속 a = ω²(c − p) 를 제어기에 줌 (지지면이 낼 수 있는 가속만 — 발목 전략이 모자라면 고관절·몸통이 같이 씀).
        p 가 잘리면(ξ 가 지지면 밖) 선 채로는 못 멈춤 → 걸음."""
        w, m, d = self.w, self.w.m, self.w.d
        if w.act.key in getattr(w, "balance_acts", ()) and getattr(w, "balance_com", True):
            self.balance_skill(c)
            return
        if not self.enabled() or not getattr(w, "balance_com", True) or self.state == "idle":
            return                     # 조용히 설 때는 원래 자세 추종(발목 강성) 그대로 — 걸음 단계에서만
        feet = [s for s in w.active_supports if s.startswith("foot")]
        if not feet:
            return
        com, v = self._state()
        ground = float(np.mean([w.support_center(s)[2] for s in feet]))
        om = self._omega(com[2], ground)
        xi = com[:2] + v[:2] / om
        mid = np.mean([w.support_center(s)[:2] for s in feet], axis=0)
        if self.c_ref is None and len(feet) == 2:
            self.c_ref = com[:2] - mid                         # 처음 선 자세의 무게중심 (발 중심 기준)
        pts = self.bos(feet)
        if self.state == "swing":
            ref = w.support_center(self.stance)[:2]
        elif self.state == "shift":
            ref = mid + self.perp * (self.perp_val - float(mid @ self.perp))
            # 체중 이동: 스윙발이 낼 수 있는 압력중심 영역을 디딤발 쪽으로 줄임 (계획 하중 상한과 같은 비율)
            sc = w.support_center(self.stance)[:2]
            k = 1.0 - self._shift_s()
            pts = np.vstack([self.corners(self.stance)[:, :2], sc + (self.corners(self.swing)[:, :2] - sc) * k])
        elif self.state in ("settle", "stand2"):
            ref = mid
        else:
            ref = mid + (self.c_ref if self.c_ref is not None else 0.0)
        pts = self._shrink(pts, COP_MARGIN)
        # 스윙 중: 되돌리려 하지 않고 압력중심을 XCoM 쪽 디딤발 끝에 (넘어지는 몸을 최대한 늦춤 — 착지 자세 목표와 같은 예측)
        p_des = xi if self.state == "swing" else xi + CP_K * (xi - ref)
        p, _ = nearest_in_hull(p_des, pts)
        self.cop_des = p
        a = om * om * (com[:2] - p)
        names = [n + sd for n in COM_DOFS for sd in ("_r", "_l")
                 if not (self.state == "swing" and sd == self.swing[-2:])] + list(COM_TRUNK)
        col = {int(v_): i for i, v_ in enumerate(c.ind)}
        dofs = [int(m.jnt_dofadr[w.jid[n]]) for n in names if n in w.jid]
        c.task_h_dofs = np.array([col[d_] for d_ in dofs if d_ in col], int)
        c.task_h = (None, None, a)

    # ------------------------------------------------------------------ 상태 기계
    def _state(self):
        w, d = self.w, self.w.d
        rb = w.gm.root_body
        mujoco.mj_subtreeVel(w.m, d)
        return d.subtree_com[rb].copy(), d.subtree_linvel[rb].copy()

    def update(self, dt):
        w, d = self.w, self.w.d
        if not self.enabled():
            if self.state != "idle" and (w.gave_up or w.result):
                self._restore_gains()
                w.ctrl.support_fmax = {}
                self.state = "idle"
            return
        self.ts += dt
        com, v = self._state()
        self.hist.append((w.t_act, com, v))
        # 감각 지연: SENSE_DELAY 전 상태로 판단 (지금보다 늦게 앎)
        old = [h for h in self.hist if h[0] <= w.t_act - SENSE_DELAY]
        _, comd, vd = old[-1] if old else self.hist[0]
        feet = [s for s in w.active_supports if s.startswith("foot")]
        if not feet:
            return
        ground = float(np.mean([w.support_center(s)[2] for s in feet]))
        om = self._omega(comd[2], ground)
        xi = comd[:2] + vd[:2] / om
        self.xcom, self.om = xi, om
        self.comd, self.vd = comd, vd
        p, out = nearest_in_hull(xi, self.bos(feet))
        self.xcom_out = out

        if self.state == "shift":
            self._shift_update(dt)
        elif self.state == "swing":
            self._swing_update(dt, xi, om)
        else:
            if self.state == "settle" and self.ts >= T_SETTLE:
                self.state, self.ts = "stand2", 0.0
            if w.act.key in WALK:
                # 걷기: 발을 번갈아 — 다음 발 목표 = 디딤발 옆 (처음 간격) + 앞으로 보폭 (−y 가 앞). 같은 걸음 기계(체중 이동 → 스윙 → 착지)
                if len(feet) == 2 and (self.state in ("idle", "stand2") or (self.state == "settle" and self.ts >= WALK_DS)):
                    stride, T = WALK[w.act.key]
                    nxt = "foot_l" if self.last_swing == "foot_r" else "foot_r"
                    st_ = "foot_r" if nxt == "foot_l" else "foot_l"
                    sc = w.support_center(st_)
                    lat = self.lat0 if nxt == "foot_r" else -self.lat0
                    tgt = np.array([sc[0] + lat, sc[1] - stride, w.support_center(nxt)[2]])
                    if stride == 0.0:
                        tgt = w.support_center(nxt).copy()
                    self.last_swing = nxt
                    self.nsteps = 0                      # 걷기는 걸음 수 상한 없음
                    self.begin_step(nxt, tgt, T)
                    w.reps = self.walk_steps
                    self.walk_steps += 1
                return
            if len(feet) == 2 and out > XCOM_MARGIN and self.nsteps < MAX_STEPS:
                self._start_step(feet, xi, p, om)

    def _load(self, s):
        w = self.w
        if w.sup_kind.get(s) == "contact":
            return w._foot_contact_up(s)             # 접촉 발 (world.foot_contact): 지지력 = 접촉력 — 두 번 세지 않음
        f = getattr(w, "sup_force_vec", {}).get(s)
        return (float(f[2]) if f is not None else 0.0) + w._foot_contact_up(s)

    def _start_step(self, feet, xi, p, om):
        w = self.w
        dirv = xi - p
        dn = dirv / max(np.linalg.norm(dirv), 1e-9)
        loads = {s: self._load(s) for s in feet}
        if abs(dn[0]) > 0.7:
            # 옆으로 넘어짐: 넘어지는 쪽 발로 옆걸음 (다른 발이 그 발을 가로질러 엇걸음하지 않게)
            s = min(feet, key=lambda s_: -np.sign(dn[0]) * w.support_center(s_)[0])
        else:
            s = min(feet, key=lambda s_: loads[s_])
        self.dn = dn
        self.log.append((w.t_act, f"걸음 결정: {s} (XCoM 발 밖 {self.xcom_out*100:.0f} cm)"))
        w.log(f"발 내딛기 {self.nsteps + 1}: {s} (외삽 무게중심이 발 밖 {self.xcom_out*100:.0f} cm)")
        self.begin_step(s, None, T_SWING)

    def begin_step(self, s, target=None, T=T_SWING):
        """발 s 를 옮기기 시작: 먼저 체중을 디딤발로 옮기고(shift) 발 하중이 빠지면 들어 올림.
        target (월드 발 중심 xyz) 이 None 이면 포착점으로 (반응 걸음), 아니면 그 자리로 (걷기)."""
        w = self.w
        feet = [f for f in w.active_supports if f.startswith("foot")]
        self.swing = s
        self.stance = [f for f in feet if f != s][0]
        self.T = T
        self.fixed_target = None if target is None else np.asarray(target, float).copy()
        if target is not None:
            dv = self.fixed_target[:2] - w.support_center(s)[:2]
            self.dn = dv / max(np.linalg.norm(dv), 1e-9)
        # 체중 이동: 무게중심 과제가 디딤발 쪽으로 (걸음 방향에 수직인 성분만), 계획의 스윙발 하중 상한을 T_SHIFT 동안 0 으로
        perp = np.array([-self.dn[1], self.dn[0]])
        self.perp = perp
        self.perp_val = float(w.support_center(self.stance)[:2] @ perp)
        self.q_leg = None
        self.load0 = max(self._load(s), 0.0)
        self.state, self.ts = "shift", 0.0
        self.nsteps += 1

    def _shift_update(self, dt):
        """체중 이동 (예측 자세 조정): 계획 하중 상한을 줄여 가다가 내딛을 발의 실제 하중이 UNLOAD 아래로 빠지거나
        T_SHIFT + 0.1 s 가 지나면 발을 들어 올림."""
        w = self.w
        BW = w.gm.total_mass * 9.81
        w.ctrl.support_fmax = {w.gm.support_body[self.swing]: self.load0 * (1.0 - self._shift_s())}
        if self._load(self.swing) < UNLOAD * BW or self.ts >= T_SHIFT + 0.1:
            self.shift_dur = self.ts
            self.shift_load = self._load(self.swing) / BW
            self._lift()

    def _shift_s(self):
        u = min(self.ts / T_SHIFT, 1.0)
        return 10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5

    def _lift(self):
        w, d = self.w, self.w.d
        w.ctrl.support_fmax = {}
        s = self.swing
        self.p0 = w.support_center(s).copy()
        self.quat0 = d.xquat[w.gm.support_body[s]].copy()
        if self.fixed_target is None:
            self._plan_target(self.xcom, self.om, self.T)
        else:
            self.target = self.fixed_target.copy()
        w.release(s)
        self.state, self.ts = "swing", 0.0
        self.foot_off_t = w.t_act
        self.airborne = False
        self.q_lift = d.qpos.copy()
        self.q_leg = self.q_lift.copy()          # 첫 주기부터 목표가 있어야 함 (비면 선 자세로 튐)
        self.q_land = None
        self._land_pose(self.T)
        # 발 들기 굽힘 (스윙 다리 관절 순서 LEG): 고관절 굽힘·무릎 굽힘·발목 배측굴곡 → 발이 바닥에서 ~5 cm 뜸
        nl = len(self.leg_q[s[-2:]])
        self.lift_q = np.array([np.radians(dict(zip(("hip_flexion", "knee_angle", "ankle_angle"), LIFT_DEG)).get(n, 0.0)) for n in LEG[:nl]])
        self.down_q = np.array([np.radians({"knee_angle": -40.0, "ankle_angle": -20.0}.get(n, 0.0)) for n in LEG[:nl]])
        self.log.append((w.t_act, f"{s} 들기 (체중 이동 {self.shift_dur*1000:.0f} ms, 남은 하중 {self.shift_load*100:.0f} % BW)"))
        c = w.ctrl
        v = self.leg_v[s[-2:]]
        self._gains = (v, c.kp[v].copy(), c.kd[v].copy(), None if c.ff_dof is None else c.ff_dof.copy())
        ff = np.full(w.m.nv, c.ff_gain) if c.ff_dof is None else c.ff_dof.copy()
        ff[v] = 1.0
        c.ff_dof = ff

    def _land_pose(self, t_rem):
        """착지 자세: 디딤발 그대로, 스윙발은 목표에, 무게중심은 착지 때 있을 곳 (선형 역진자: 압력중심 = 디딤발 끝).
        넘어지는 몸을 버티는 목표(지금 자세)를 주면 지지면이 낼 수 없는 힘을 계획해 계획이 무너짐 → 몸이 갈 곳을 목표로."""
        w, d = self.w, self.w.d
        s = self.swing
        p, _ = nearest_in_hull(self.xcom, self.corners(self.stance)[:, :2])
        om, T = self.om, max(t_rem, 0.0)
        c0, v0 = self.comd[:2], self.vd[:2]
        c_land = p + (c0 - p) * np.cosh(om * T) + v0 / om * np.sinh(om * T)
        q0 = self.q_land if self.q_land is not None else self.q_lift
        self.c_land = c_land
        self.q_land = self.leg_ik(q0.copy(), self._fixed([self.stance]), swing=(s, self.target, self.quat0),
                                  com_axis=np.eye(2), com_val=c_land, iters=6 if self.q_land is None else 2, reg=1e-3)

    def _restore_gains(self):
        if self._gains is None:
            return
        c = self.w.ctrl
        v, kp, kd, ff = self._gains
        c.kp[v] = kp
        c.kd[v] = kd
        c.ff_dof = ff
        self._gains = None

    def _plan_target(self, xi, om, t_rem):
        """착지 목표: 남은 시간 뒤 XCoM 위치(포착점)로 발 중심을 — 넘어지는 방향 성분만 옮기고 옆 간격은 유지."""
        w = self.w
        stance_c = w.support_center(self.stance)[:2]
        p, _ = nearest_in_hull(xi, self.corners(self.stance)[:, :2])   # 한 발로 선 동안 압력중심이 갈 수 있는 끝
        xl = p + (xi - p) * np.exp(om * max(t_rem, 0.0))
        tgt = self.p0[:2].copy()
        tgt = tgt + self.dn * max(float((xl - tgt) @ self.dn), 0.0)
        # 옆 방향도 포착점: 한 발로 서는 동안 무게중심은 스윙발 쪽으로 흐름 → 발을 착지 때 XCoM 보다 LAT_MARGIN 바깥에
        perp = np.array([-self.dn[1], self.dn[0]])
        side = np.sign(float((self.p0[:2] - stance_c) @ perp)) or 1.0
        need = float((xl - stance_c) @ perp) * side + LAT_MARGIN
        have = float((tgt - stance_c) @ perp) * side
        tgt = tgt + perp * side * max(need - have, LAT_MIN - have, 0.0)
        dv = tgt - self.p0[:2]
        if np.linalg.norm(dv) > STEP_MAX:
            tgt = self.p0[:2] + dv / np.linalg.norm(dv) * STEP_MAX
        self.target = np.array([tgt[0], tgt[1], self.p0[2]])

    def _swing_update(self, dt, xi, om):
        w, d = self.w, self.w.d
        s = self.swing
        T = self.T
        u = self.ts / T
        if u < 0.5 and self.fixed_target is None:
            self._plan_target(xi, om, T - self.ts)          # 착지점은 스윙 전반부에 계속 고침 (방향은 처음 결정 그대로)
            self._land_pose(T - self.ts)
        uc = min(u, 1.0)
        sm = 10 * uc ** 3 - 15 * uc ** 4 + 6 * uc ** 5
        dsm = (30 * uc ** 2 - 60 * uc ** 3 + 30 * uc ** 4) / T if u < 1 else 0.0
        ddsm = (60 * uc - 180 * uc ** 2 + 120 * uc ** 3) / T ** 2 if u < 1 else 0.0
        # 관절 공간 궤적: 두 다리 모두 들 때 자세 → 착지 자세 (최소 저크), 스윙 다리에는 발 들기 굽힘 '혹' (sin πu) —
        # 매 주기 역기구학은 골반이 흔들릴 때 목표가 튀고, 닿지 못하면 엉뚱한 해(다른 발 뒤로 엇갈린 발)로 감
        qa_l = self.leg_q[s[-2:]]
        both = np.concatenate([self.leg_q["_r"], self.leg_q["_l"]])
        q = self.q_lift.copy()
        q[both] = self.q_lift[both] + (self.q_land[both] - self.q_lift[both]) * sm
        bump = np.sin(np.pi * uc) if u < 1 else 0.0
        dbump = np.pi * np.cos(np.pi * uc) / T if u < 1 else 0.0
        ddbump = -np.pi ** 2 * np.sin(np.pi * uc) / T ** 2 if u < 1 else 0.0
        q[qa_l] += self.lift_q * bump
        if u > 1:                                         # 늦으면 무릎을 펴고 발을 더 내림
            q[qa_l] += self.down_q * min(self.ts - T, 0.3)
        # 발 위치 되먹임: 골반이 뒤로 기울고 비틀리면 관절 궤적만으로는 발이 안쪽(다른 발 뒤)으로 감 →
        # 실제 발 중심과 계획 발 위치(수평)의 오차를 스윙 다리 야코비안으로 관절 목표에 더함 (옆 방향 위주)
        p_des = self.p0[:2] + (self.target[:2] - self.p0[:2]) * sm
        e = np.zeros(3)
        e[:2] = p_des - w.support_center(s)[:2]
        W = self._swing_W()
        W[2] = 0.0
        jp = np.zeros((3, w.m.nv))
        mujoco.mj_jac(w.m, d, jp, None, w.support_center(s), w.gm.support_body[s])
        Jl = W @ jp[:, self.leg_v[s[-2:]]]
        corr = Jl.T @ np.linalg.solve(Jl @ Jl.T + 1e-3 * np.eye(3), W @ e) * FOOT_FB
        self.q_corr = np.clip(corr, -0.35, 0.35)
        q[qa_l] += self.q_corr
        self.q_leg = q
        self.v_swing = (self.q_land[qa_l] - self.q_lift[qa_l]) * dsm + self.lift_q * dbump
        self.a_swing = (self.q_land[qa_l] - self.q_lift[qa_l]) * ddsm + self.lift_q * ddbump
        # 한 발 지지 중 실제 압력중심이 디딤발 바닥 밖인지 (용접이 바닥을 '붙잡는' 몫 — 정직성 지표)
        cop = getattr(w, "cop", None)
        if cop is not None:
            _, o = nearest_in_hull(cop[:2], self.corners(self.stance)[:, :2])
            if o > 0.005:
                self.cheat_t += dt
            self.cheat_max = max(self.cheat_max, o)
        # 착지: 발이 한 번 바닥을 떠난 뒤, 스윙 후반에 바닥 가까이서 바닥을 누르면 그 자리·자세 그대로 고정
        if self._contact(s) < 0.01 * w.gm.total_mass * 9.81:
            self.airborne = True
        if (self.airborne and u > LAND_U and self._contact(s) > 0.03 * w.gm.total_mass * 9.81
                and w.support_center(s)[2] - self.p0[2] < 0.025):
            self._restore_gains()
            # 바닥에 닿은 발은 바닥이 평평하게 눕힘: 들기 전 발 자세(평평)로, 발 중심 높이는 바닥으로 고정
            # (닿은 순간 자세 그대로 고정하면 기울어진 발목(거골하 −22°)으로 체중을 받아 인대가 끊어짐)
            R0 = np.zeros(9)
            mujoco.mju_quat2Mat(R0, self.quat0)
            toe = w.m.body_pos[w.gm.body("toes" + s[-2:])]
            sc = np.array([*w.support_center(s)[:2], self.p0[2]])
            w.weld(s, pos=sc - 0.5 * R0.reshape(3, 3) @ toe, quat=self.quat0)
            dist = np.linalg.norm(w.support_center(s)[:2] - self.p0[:2])
            self.log.append((w.t_act, f"{s} 착지 ({dist*100:.0f} cm, 스윙 {self.ts*1000:.0f} ms)"))
            w.log(f"{s} 착지: {dist*100:.0f} cm 옮김")
            feet = [f for f in w.active_supports if f.startswith("foot")]
            self.blend = w.ctrl.q_target.copy()
            self.stance_q = self.stance_pose(w.ctrl.q_target.copy(), feet)
            self.state, self.ts = "settle", 0.0
            self.q_leg = None
            self.v_swing = None

    def _contact(self, s):
        return self.w._foot_contact_up(s)
