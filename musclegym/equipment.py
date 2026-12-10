"""헬스장 기구와 훈련 세션 — 바벨·원판·덤벨·케틀벨, 세트·반복·휴식, 속도 기반 훈련(VBT), RIR/RPE, 1RM 추정, 점진적 과부하.

[기구 무게]  바벨·덤벨·케틀벨 질량을 실제 위치(승모근 위 / 양손)의 몸통 질량으로 넣음 → 무게중심·관절 토크·근육 부하·
  악력(손에 쥔 무게 > 악력 한계면 떨어뜨림)이 모두 물리로 반영.  (봉 자체의 회전 관성은 근사하지 않음)
[속도 기반 훈련]  반복마다 무게(바벨·손)의 위로 움직이는 평균 속도(MCV, 평균 단축성 속도)를 잼.
  첫 반복 대비 속도 손실(%)은 피로 지표 — 속도 손실이 클수록 남은 반복(RIR)이 적음 (Sánchez-Medina & González-Badillo 2011).
  RIR ≈ 지금 속도가 최소 속도 역치(MVT: 스쿼트 ~0.3, 벤치 ~0.17, 데드리프트 ~0.15 m/s)까지 떨어지는 데 남은 반복 수
  (반복당 속도 감소 추세로 외삽).  RPE ≈ 10 − RIR (Zourdos 2016 RIR 기반 RPE).
[1RM 추정]  Epley: 1RM = 무게 × (1 + (반복 + RIR)/30).
  부하-속도 프로파일: 여러 무게의 첫 반복 속도를 직선으로 맞춰 MVT 에서의 무게 (Jidovtseff 2011, Banyard 2017 — 개인차 큼).
[세션]  워밍업 세트(작업 무게의 40·60·80 %) → 작업 세트 → 세트 사이 휴식(PCr 재합성 반감 ~30 s, 젖산·심박 회복이
  생리 모델에서 그대로 진행).  실패(반복이 안 올라감), 부상, 악력 실패, 블랙아웃이면 세트 종료.
[점진적 과부하]  모든 작업 세트를 RPE ≤ 8 로 끝내면 다음 세션 +2.5 kg(바벨)/+1 kg(덤벨), 실패하면 −5 %.
"""
from __future__ import annotations

import numpy as np

HOOK_GRIP = ("deadlift", "deadlift_floor", "bb_row", "db_curl", "farmer_hold")   # 봉·손잡이를 손가락 고리에 거는 당기기 동작
PLATES = [25.0, 20.0, 15.0, 10.0, 5.0, 2.5, 1.25]          # 한쪽 원판 (kg)
PLATE_R = {25.0: 0.225, 20.0: 0.225, 15.0: 0.2, 10.0: 0.165, 5.0: 0.115, 2.5: 0.095, 1.25: 0.08}
PLATE_COL = {25.0: (0.8, 0.1, 0.1), 20.0: (0.1, 0.3, 0.8), 15.0: (0.9, 0.8, 0.1), 10.0: (0.1, 0.6, 0.2), 5.0: (0.9, 0.9, 0.9),
             2.5: (0.2, 0.2, 0.2), 1.25: (0.6, 0.6, 0.6)}


def mujoco_obj_vel(m, d, b, out):
    """몸 b 의 월드 좌표 속도 [각속도 3, 선속도 3] (질량 중심)."""
    import mujoco
    mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, b, out, 0)


def plates_for(load_kg, bar_kg=20.0):
    """총 무게 → 한쪽 원판 조합 (가장 큰 것부터)."""
    side = max(0.0, (load_kg - bar_kg) / 2)
    out = []
    for p in PLATES:
        while side >= p - 1e-6:
            out.append(p)
            side -= p
    return out


class Equipment:
    def __init__(self):
        self.bar_kg = 20.0
        self.load_kg = 40.0         # 바벨 총 무게 (봉 포함)
        self.db_kg = 10.0           # 덤벨 한 개
        self.kb_kg = 16.0           # 케틀벨
        self.cable_kg = 20.0        # 케이블 머신 스택 무게
        self.cable_friction = 0.06  # 도르래·가이드 마찰 (스택 무게 비율, 움직임 반대 방향) — 기계마다 대략 5–10 %
        self.cable = None           # 케이블 상태 (도르래 위치, 줄 길이, 스택 높이·속도)
        self.cable_T = 0.0          # 현재 케이블 장력 N
        self.dropped = False
        self.floor_z = None         # 바닥 데드리프트: 원판이 닿는 봉 높이 (None = 바닥 지지 없음)
        self.floor_F = 0.0          # 현재 바닥 반력 N

    def apply(self, w, act):
        """동작에 맞게 기구 질량을 몸에 배치."""
        eq = w.body.equip
        for k in eq:
            eq[k] = 0.0
        self.dropped = False
        kind = getattr(act, "equip", "")
        if kind == "back":
            eq["eq_back"] = self.load_kg
        elif kind == "front":
            eq["eq_front"] = self.load_kg
        elif kind == "hands":
            tot = self.kb_kg if act.key == "goblet_squat" else self.load_kg
            eq["eq_hand_r"] = eq["eq_hand_l"] = tot / 2
        elif kind == "db":
            eq["eq_hand_r"] = eq["eq_hand_l"] = self.db_kg
        self.place_grip(w, act.key in HOOK_GRIP)
        self.cable = None
        self.cable_T = 0.0

    def place_grip(self, w, hook: bool):
        """손에 쥔 기구의 위치 (att_eq_hand 의 셋째 손허리뼈 로컬 좌표).
        당기기(데드리프트·로우·컬·파머) = 주먹 안 손가락 고리: 셋째 손가락 MCP·PIP·DIP 관절 중심의 평균 (주먹 자세에서
        봉이 손바닥·첫마디·중간마디로 둘러싸인 자리, 지름 ~2.5 cm 고리 ↔ 바벨 봉 2.8 cm). 서 있을 때 손뼈 원점보다 ~3.5 cm 아래.
        밀기(프레스·벤치·고블릿) = 손바닥 (손뼈 원점, 봉이 손목 위 손바닥 아래쪽에 얹힘)."""
        import mujoco
        from .poses import FIST
        m, g = w.m, w.gm
        sd = w.scratch
        if hook:
            sd.qpos[:] = m.qpos0
            for j, v in FIST.items():
                for s in ("_r", "_l"):
                    jid = w.jid.get(j + s)
                    if jid is not None:
                        sd.qpos[m.jnt_qposadr[jid]] = np.radians(v)
            mujoco.mj_kinematics(m, sd)
        for s in ("_r", "_l"):
            b = g.body("att_eq_hand" + s)
            if not hook:
                m.body_pos[b] = 0.0
                continue
            mc = g.body("thirdmc" + s)
            R = sd.xmat[mc].reshape(3, 3)
            c = np.mean([sd.xpos[g.body(n + s)] for n in ("3proxph", "midph3", "distph3")], axis=0)
            m.body_pos[b] = R.T @ (c - sd.xpos[mc])

    # ------------------------------------------------------------------ 케이블 머신
    def _hands(self, w):
        d, g = w.d, w.gm
        return d.xipos[g.body("thirdmc_r")].copy(), d.xipos[g.body("thirdmc_l")].copy()

    def setup_cable(self, w, act):
        """시작 자세에서 손 위치 + 동작별 도르래 오프셋으로 도르래 고정. 스택은 2 cm 떠 있고 줄은 스택 무게만큼 늘어난 상태로 시작."""
        self._cab_applied = np.zeros((2, 3))
        if getattr(act, "equip", "") != "cable":
            self.cable = None
            return
        pr, pl = self._hands(w)
        mid = 0.5 * (pr + pl)
        anchor = mid + np.asarray(act.cable, float)
        L = float(np.linalg.norm(mid - anchor))
        k = 5.0e3                                       # 유효 줄 강성 N/m (케이블 + 손잡이·그립·도르래 유격; 20 kg 에서 ~4 cm 늘어남)
                                                        # 강철 케이블 그대로(3e4)면 손 질량과 20 Hz 로 진동해 제어(10 ms)가 못 따라감
        m = max(self.cable_kg, 0.5)
        e0 = m * 9.81 / k
        self.cable = dict(anchor=anchor, L0=L - 0.02 - e0, s=0.02, sv=0.0, L=L, k=k, x=0.02, v=0.0)
        self.cable_T = m * 9.81

    def cable_physics(self, w, dt):
        """스택(질량 m, 1차원, 바닥 멈춤·정지/운동 마찰) + 늘어나는 줄(당기기만, 밀지 못함). 물리 스텝마다 적분.
        줄 늘어남 e = (손-도르래 거리 − 기준 길이) − 스택 높이,  장력 T = max(0, k·e + c·ė)."""
        c = self.cable
        if c is None or self.dropped:
            self.cable_T = 0.0
            self.cable_apply(w)
            return
        pr, pl = self._hands(w)
        mid = 0.5 * (pr + pl)
        L = float(np.linalg.norm(c["anchor"] - mid))
        Ld = (L - c["L"]) / dt if dt > 0 else 0.0
        c["L"] = L
        m = max(self.cable_kg, 0.5)
        g = 9.81 * w.gravity_scale
        k = c["k"]
        cd = 2.0 * np.sqrt(k * m) * 1.0                # 임계 감쇠
        e = (L - c["L0"]) - c["s"]
        T = max(0.0, k * e + cd * (Ld - c["sv"])) if e > 0 else 0.0
        if dt > 0:
            fmax = self.cable_friction * m * g
            net = T - m * g
            if abs(c["sv"]) < 0.005 and abs(net) <= fmax:
                acc = -c["sv"] / dt                     # 정지 마찰로 멈춤
            else:
                fr = fmax * np.sign(c["sv"]) if abs(c["sv"]) >= 0.005 else fmax * np.sign(net)
                acc = (net - fr) / m
            c["sv"] += acc * dt
            c["s"] += c["sv"] * dt
            if c["s"] <= 0.0:                           # 스택이 바닥(멈춤)에 닿음
                c["s"] = 0.0
                c["sv"] = max(0.0, c["sv"])
        c["x"], c["v"] = c["s"], c["sv"]
        self.cable_T = T
        self.cable_apply(w)

    def plan_view(self, w):
        """제어기 계획용: 손에 정적 장력(스택 무게)만 외력으로 두고, 스택 관성은 줄 방향 질량으로 넘김.
        반환: added_mass 목록. (계획 뒤 cable_apply 로 실제 장력 복원)"""
        c = self.cable
        d = w.d
        bs = (w.gm.body("thirdmc_r"), w.gm.body("thirdmc_l"))
        for i, b in enumerate(bs):
            d.xfrc_applied[b, :3] -= self._cab_applied[i]
        self._cab_applied[:] = 0.0
        if c is None or self.dropped or self.cable_T <= 0:
            return []
        m = max(self.cable_kg, 0.5)
        g = 9.81 * w.gravity_scale
        u = self._cable_dir(w)
        out = []
        for i, b in enumerate(bs):
            f = 0.5 * m * g * u
            d.xfrc_applied[b, :3] += f
            self._cab_applied[i] = f
            out.append((b, 0.5 * m * np.outer(u, u)))
        return out

    def _cable_dir(self, w):
        """줄 방향 (바 가운데 → 도르래). 바·손잡이는 단단한 막대라 줄이 가운데를 당기고 두 손에는 같은 방향의 힘이 반씩 걸린다.
        (손마다 도르래를 향하게 하면 V 자 줄 두 개를 따로 잡은 셈 — 넓게 잡은 랫 풀다운에서 양손이 안쪽으로 끌려 팔꿈치를 굽히는
        가짜 토크가 생겨 30 kg 에서 삼두 한계의 1.6 배가 필요했다)"""
        pr, pl = self._hands(w)
        vec = self.cable["anchor"] - 0.5 * (pr + pl)
        return vec / max(np.linalg.norm(vec), 1e-6)

    def cable_apply(self, w):
        """손 두 개에 장력 반씩 (줄 방향 = 바 가운데 → 도르래). 직전에 넣은 힘을 빼고 새 힘을 넣음 (다른 외력 보존)."""
        d = w.d
        bs = (w.gm.body("thirdmc_r"), w.gm.body("thirdmc_l"))
        if not hasattr(self, "_cab_applied"):
            self._cab_applied = np.zeros((2, 3))
        for i, b in enumerate(bs):
            d.xfrc_applied[b, :3] -= self._cab_applied[i]
        self._cab_applied[:] = 0.0
        c = self.cable
        if c is None or self.dropped or self.cable_T <= 0:
            return
        u = self._cable_dir(w)
        for i, b in enumerate(bs):
            f = 0.5 * self.cable_T * u
            d.xfrc_applied[b, :3] += f
            self._cab_applied[i] = f

    # ------------------------------------------------------------------ 바닥 데드리프트: 원판-바닥 접촉
    FLOOR_K = 2.0e5             # 원판-바닥 접촉 강성 N/m (봉 20 kg 이 ~1 mm 눌림)

    def setup_floor(self, w, act):
        """바닥에서 시작하는 데드리프트: 시작 순간 봉은 바닥(원판)에 놓여 있음 → 그 높이를 바닥으로 두고 봉 무게만큼 미리 눌린 상태.
        들어 올리면서 1 mm 안에 하중이 손으로 넘어감 ('슬랙 제거'), 내려놓으면 바닥이 다시 받음. 당기지 않음 (단방향)."""
        self._floor_applied = np.zeros((2, 3))
        self.floor_F = 0.0
        self.floor_z = None
        if act.key != "deadlift_floor" or self.held(w) <= 0:
            return
        z0 = float(np.mean(self._bar_z(w)[0]))
        self.floor_z = z0 + self.held(w) * 9.81 * w.gravity_scale / self.FLOOR_K
        self.floor_apply(w)

    def _bar_z(self, w):
        d, g = w.d, w.gm
        bs = (g.body("att_eq_hand_r"), g.body("att_eq_hand_l"))
        v = np.zeros(6)
        vz = []
        for b in bs:
            mujoco_obj_vel(w.m, d, b, v)
            vz.append(v[5])
        return np.array([d.xipos[b][2] for b in bs]), np.array(vz), bs

    def floor_apply(self, w):
        """바닥 반력 (스프링·임계 감쇠, ≥ 0) 을 두 손의 봉 질량점에 반씩. 직전 힘을 빼고 새로 넣음 (다른 외력 보존).
        물리 스텝마다 + 제어 주기마다 외력을 지운 뒤 (제어기는 이 외력을 계획에 넣음)."""
        d = w.d
        if not hasattr(self, "_floor_applied"):
            self._floor_applied = np.zeros((2, 3))
        z, vz, bs = self._bar_z(w)
        for i, b in enumerate(bs):
            d.xfrc_applied[b, 2] -= self._floor_applied[i, 2]
        self._floor_applied[:] = 0.0
        self.floor_F = 0.0
        if getattr(self, "floor_z", None) is None or self.dropped:
            return
        m = max(self.held(w), 1.0)
        c = 2.0 * np.sqrt(self.FLOOR_K * m)
        pen = self.floor_z - float(np.mean(z))
        if pen <= 0:
            return
        F = max(0.0, self.FLOOR_K * pen - c * float(np.mean(vz)))
        self.floor_F = F
        for i, b in enumerate(bs):
            d.xfrc_applied[b, 2] += 0.5 * F
            self._floor_applied[i, 2] = 0.5 * F

    def held(self, w):
        eq = w.body.equip
        return eq["eq_hand_r"] + eq["eq_hand_l"]

    def total(self, w):
        return sum(w.body.equip.values())

    def drop(self, w, why):
        for k in w.body.equip:
            w.body.equip[k] = 0.0
        self.dropped = True
        w.body.apply_mass(w.phys.growth)
        w.log(f"기구를 떨어뜨림: {why}")

    def load_point(self, w):
        """무게가 있는 곳 (속도 측정점)."""
        bid = w.body.bid
        eq = w.body.equip
        if self.cable is not None:
            return np.array([0.0, 0.0, self.cable["x"]])     # 케이블: 스택 높이 (속도 = 스택 속도)
        if eq["eq_back"] > 0:
            return w.d.xipos[bid["att_eq_back"]].copy()
        if eq.get("eq_front", 0) > 0:
            return w.d.xipos[bid["att_eq_front"]].copy()
        return 0.5 * (w.d.xipos[bid["att_eq_hand_r"]] + w.d.xipos[bid["att_eq_hand_l"]])

    # ------------------------------------------------------------------ 3D
    def draw(self, scn, w):
        from . import scene
        eq = w.body.equip
        d, bid = w.d, w.body.bid
        act = w.act
        kind = getattr(act, "equip", "")
        if kind == "cable" and self.cable is not None:
            c = self.cable
            pr, pl = self._hands(w)
            an = c["anchor"]
            # 물리와 같게 (_cable_dir): 두 손을 잇는 손잡이(바) + 바 가운데에서 도르래까지 줄 하나
            scene.capsule(scn, pr, pl, 0.014, (0.75, 0.75, 0.8, 1))
            scene.capsule(scn, 0.5 * (pr + pl), an, 0.004, (0.1, 0.1, 0.1, 1))
            scene.sphere(scn, an, 0.04, (0.6, 0.6, 0.65, 1))
            col = an.copy(); col[2] = 0.0
            top = an.copy(); top[2] = max(an[2], 2.1)
            scene.capsule(scn, col, top, 0.035, (0.35, 0.35, 0.4, 1))       # 기둥
            h = 0.1 + max(0.0, c["x"])
            n = max(1, int(round(self.cable_kg / 5)))
            sp = col + np.array([0.0, 0.12, 0.0])
            scene.capsule(scn, sp + [0, 0, h], sp + [0, 0, h + 0.012 * n + 0.01], 0.09, (0.15, 0.15, 0.17, 1))   # 스택
            return
        if not kind or self.total(w) <= 0:
            return
        if kind in ("back", "front", "hands") and act.key != "goblet_squat":
            if kind in ("back", "front"):
                c = d.xipos[bid["att_eq_" + kind]]
                axis = d.xpos[bid["humerus_r"]] - d.xpos[bid["humerus_l"]]
            else:
                pr, pl = d.xipos[bid["att_eq_hand_r"]], d.xipos[bid["att_eq_hand_l"]]
                c = 0.5 * (pr + pl)
                axis = pr - pl
            u = axis / max(np.linalg.norm(axis), 1e-6)
            scene.capsule(scn, c - 1.1 * u, c + 1.1 * u, 0.014, (0.75, 0.75, 0.78, 1))
            pl = plates_for(self.load_kg, self.bar_kg)
            for sgn in (-1, 1):
                off = 0.62
                for p in pl:
                    th = 0.012 + 0.0025 * p
                    a = c + sgn * u * off
                    scene.capsule(scn, a, a + sgn * u * th, PLATE_R[p], (*PLATE_COL[p], 1))
                    off += th + 0.004
        elif kind == "db":
            for side in ("r", "l"):
                p = d.xipos[bid[f"att_eq_hand_{side}"]]
                R = d.xmat[bid[f"att_eq_hand_{side}"]].reshape(3, 3)
                u = R[:, 0]
                r = 0.035 + 0.0035 * eq[f"eq_hand_{side}"] ** 0.7
                scene.capsule(scn, p - 0.07 * u, p + 0.07 * u, 0.016, (0.3, 0.3, 0.3, 1))
                for sgn in (-1, 1):
                    scene.capsule(scn, p + sgn * u * 0.08, p + sgn * u * 0.11, r, (0.15, 0.15, 0.15, 1))
        else:   # 케틀벨 (고블릿)
            c = 0.5 * (d.xipos[bid["att_eq_hand_r"]] + d.xipos[bid["att_eq_hand_l"]])
            r = 0.06 + 0.004 * self.kb_kg ** 0.8
            scene.sphere(scn, c - np.array([0, 0, r + 0.03]), r, (0.15, 0.15, 0.17, 1))


class TrainingSession:
    """세트·반복·휴식 상태 기계 + 속도 기반 측정."""

    def __init__(self, key, load, sets=3, reps=5, rest_s=180, warmup=True, lv_test=False):
        self.key, self.load, self.sets_n, self.reps_n, self.rest_s = key, load, sets, reps, rest_s
        self.plan = []
        if lv_test:                                   # 부하-속도 1RM 테스트: 점증 무게 2회씩
            for f in (0.4, 0.55, 0.7, 0.85):
                self.plan.append(dict(load=round(load * f / 2.5) * 2.5 if load > 30 else round(load * f, 1), reps=2, warm=False, lv=True))
        else:
            if warmup:
                for f, r in ((0.4, 8), (0.6, 5), (0.8, 3)):
                    self.plan.append(dict(load=max(round(load * f / 2.5) * 2.5, 0.0) if load > 30 else round(load * f, 1), reps=r, warm=True, lv=False))
            for _ in range(sets):
                self.plan.append(dict(load=load, reps=reps, warm=False, lv=False))
        self.i = -1
        self.results = []
        self.state = "idle"
        self.done = False
        self.summary = {}

    # ------------------------------------------------------------------
    def _start_set(self, w):
        self.i += 1
        if self.i >= len(self.plan):
            self._finish(w)
            return
        p = self.plan[self.i]
        eqp = w.equipment
        act = w.act_by_key(self.key)
        if act.equip == "db":
            eqp.db_kg = p["load"]
        elif act.equip == "cable":
            eqp.cable_kg = p["load"]
        elif self.key == "goblet_squat":
            eqp.kb_kg = p["load"]
        else:
            eqp.load_kg = max(p["load"], eqp.bar_kg)
            p["load"] = eqp.load_kg                  # 빈 봉보다 가벼운 워밍업은 실제로 봉 무게 (기록·e1RM 이 실제 무게를 쓰게)
        w.start(self.key)
        self.state = "set"
        self.t = 0.0
        self.last_rep_t = 0.0
        self.reps0 = w.reps
        self.mcv = []
        self._cur = []
        self._prev_p = None
        w.log(f"세트 {self.i + 1}/{len(self.plan)} {'(워밍업) ' if p['warm'] else ''}{p['load']:.1f} kg × {p['reps']}")

    def start(self, w):
        self._start_set(w)

    def tick(self, w, dt):
        if self.state != "set":
            return
        self.t += dt
        p = w.equipment.load_point(w)
        if self._prev_p is not None:
            vz = (p[2] - self._prev_p[2]) / dt
            if vz > 0.03:
                self._cur.append(vz)
        self._prev_p = p
        reps = w.reps - self.reps0
        if reps > len(self.mcv):                         # 반복 하나 완료
            self.mcv.append(float(np.mean(self._cur)) if self._cur else 0.0)
            self._cur = []
            self.last_rep_t = self.t
        plan = self.plan[self.i]
        stall = self.t - self.last_rep_t > 2.5 * w.act.period + 1.0
        bad = w.result in ("부상", "악력 실패") or w.result.startswith(("블랙아웃", "실패")) or w.equipment.dropped
        if reps >= plan["reps"] or stall or bad or self.t > plan["reps"] * w.act.period * 3 + 5:
            self._end_set(w, failed=(reps < plan["reps"]), why=w.result or ("실패 (반복이 안 올라감)" if stall else ""))

    def _end_set(self, w, failed, why):
        plan = self.plan[self.i]
        act = w.act
        mcv = [v for v in self.mcv if v > 0]
        reps = len(self.mcv)
        v1 = mcv[0] if mcv else 0.0
        vl = 1 - (mcv[-1] / v1) if len(mcv) >= 2 and v1 > 0 else 0.0
        if failed:
            rir = 0.0
        elif len(mcv) >= 2:
            slope = (mcv[-1] - mcv[0]) / (len(mcv) - 1)          # 반복당 속도 변화 (음수)
            rir = float(np.clip((act.mvt - mcv[-1]) / slope, 0, 10)) if slope < -1e-4 else 6.0
        elif mcv:
            rir = float(np.clip((mcv[-1] - act.mvt) / 0.06, 0, 10))
        else:
            rir = 0.0
        rpe = float(np.clip(10 - rir, 5, 10))
        e1rm = plan["load"] * (1 + (reps + rir) / 30) if reps > 0 else 0.0
        h = w.h
        rec = dict(set=self.i + 1, warm=plan["warm"], load=plan["load"], target=plan["reps"], reps=reps, mcv=mcv, v1=v1, vloss=vl,
                   rir=rir, rpe=rpe, e1rm=e1rm, failed=failed, why=why, hr=h.hr, lac=h.blood.lactate, pcr=h.energy.pcr,
                   sys=h.circ.beat["sys"], dia=h.circ.beat["dia"], glyco=float(w.phys.glyco.mean()), lv=plan["lv"])
        self.results.append(rec)
        w.log(f"  → {reps}/{plan['reps']}회, 첫 속도 {v1:.2f} m/s, 속도 손실 {vl:.0%}, RIR ~{rir:.0f}, RPE ~{rpe:.0f}, 추정 1RM {e1rm:.1f} kg"
              + (f" ({why})" if why else ""))
        if self.i + 1 >= len(self.plan) or (failed and plan["warm"]):
            self._finish(w)
            return
        self.state = "rest"
        w.phys.set_rest(self.rest_s / 60)              # 휴식: PCr·젖산·심박이 생리 모델로 회복
        self._start_set(w)

    def lv_profile(self):
        """부하-속도 직선 → MVT 에서의 무게 (1RM)."""
        pts = [(r["load"], r["v1"]) for r in self.results if r["v1"] > 0]
        if len({p[0] for p in pts}) < 2:
            return None
        L = np.array([p[0] for p in pts]); V = np.array([p[1] for p in pts])
        a, b = np.polyfit(L, V, 1)
        if a >= -1e-6:
            return None
        return float((self._mvt - b) / a)

    def _finish(self, w):
        self.state = "done"
        self.done = True
        self._mvt = w.act_by_key(self.key).mvt
        work = [r for r in self.results if not r["warm"] and not r["lv"]]
        e1 = max([r["e1rm"] for r in self.results] + [0.0])
        lv = self.lv_profile()
        allok = work and all(not r["failed"] and r["rpe"] <= 8 for r in work)
        anyfail = any(r["failed"] for r in work)
        act = w.act_by_key(self.key)
        step = 1.0 if act.equip == "db" else 2.5
        nxt = self.load + step if allok else (round(self.load * 0.95 / step) * step if anyfail else self.load)
        self.summary = dict(e1rm_epley=e1, e1rm_lv=lv, next_load=nxt, volume=sum(r["load"] * r["reps"] for r in work))
        log = w.phys.train_log.setdefault(self.key, [])
        log.append(dict(day=w.phys.day, load=self.load, sets=len(work), reps=[r["reps"] for r in work], e1rm=e1, e1rm_lv=lv, next=nxt))
        w.log(f"세션 끝: 추정 1RM {e1:.1f} kg (Epley)" + (f", {lv:.1f} kg (부하-속도)" if lv else "") +
              f", 볼륨 {self.summary['volume']:.0f} kg, 다음 세션 권장 {nxt:.1f} kg")
