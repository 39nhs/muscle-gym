"""게임 월드: 물리 스텝, 활동(운동/기술) 진행, 지지/소품 배치, 판정, 균형 반사."""
from __future__ import annotations

import os
import time
from collections import deque

import mujoco
import numpy as np

from .anatomy import Anatomy
from .controller import MuscleController
from .model import build
from .body import Body, Genome
from .physiology import Physiology
from .poses import ACT_BY_KEY, ACTIVITIES, Activity, expand, root_quat
from . import technique as _technique
from .stepping import Stepper
TIP_ZMP, TIP_T = float(os.environ.get("MG_TIPZ", "1.5")), float(os.environ.get("MG_TIPT", "0.2"))   # 발이 바닥을 당길 수 없음: 실제 압력중심이 발 밖 1.5 배로 0.2 초 → 발 구속 풀림
FOOT_SETTLE = 0.5        # 접촉 발: 시작 뒤 이 시간 동안만 용접 (몸·기구 무게가 처음 실리는 충격 — 초기화), 그다음 접촉만
REACT_DELAY = 0.15       # 예상 못 한 밀림에 대한 반응 지연 s (긴 잠복 반사 ~50–100 ms, 의도적 ~150 ms)
GH_RS = 0.01          # 상완골두 미끄럼 행 가중 배율: 작은 전단은 수동 구조(관절낭·음압)가 받음 — 30 이면 서 있기만 해도 극상근·대원근이 전단을 0 으로 맞추느라 +2 W (37 W)
GH_KP = 40.0          # 상완골두 위치 추종 이득 (팔다리 150 의 약 1/4)

GRIP_GROUP = "grip"


def _dist_to_hull(p: np.ndarray, pts: np.ndarray) -> float:
    """점 p 에서 점집합 pts 의 볼록 껍질까지 거리 (안이면 0)."""
    if len(pts) == 1:
        return float(np.linalg.norm(p - pts[0]))

    def seg(a, b):
        ab = b - a
        t = np.clip((p - a) @ ab / max(ab @ ab, 1e-12), 0, 1)
        return float(np.linalg.norm(p - (a + t * ab)))
    if len(pts) == 2:
        return seg(pts[0], pts[1])
    P = sorted(map(tuple, pts))

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for q in P:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], q) <= 0:
            lower.pop()
        lower.append(q)
    for q in reversed(P):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], q) <= 0:
            upper.pop()
        upper.append(q)
    hull = [np.array(x) for x in lower[:-1] + upper[:-1]]
    if len(hull) < 3:
        return min(seg(hull[i], hull[(i + 1) % len(hull)]) for i in range(len(hull)))
    inside = all(cross(hull[i], hull[(i + 1) % len(hull)], p) >= 0 for i in range(len(hull)))
    if inside:
        return 0.0
    return min(seg(hull[i], hull[(i + 1) % len(hull)]) for i in range(len(hull)))


HIP_PASSIVE_A, HIP_PASSIVE_B = 13.5, 2.0   # 고관절 깊은 굴곡 끝범위 수동 모멘트 (_apply_hip_passive)
GRIP_LOCK_K = 100.0   # 봉이 전완 회전을 붙잡는 회전 강성 Nm/rad (근육 회전 모멘트 ~5 Nm → ~3°)
# 계획 시계 (버티며 느려지기): 몸이 계획보다 반복 진행도 GRIND_LAG[0] 이상 뒤처지면 계획을 늦추고 GRIND_LAG[1] 에서 최저 GRIND_RMIN 배속.
# 사람은 무거우면 동작이 느려지며 끝까지 밀어 올림(속도 기반 1RM 의 근거) — 시계가 고정이면 뒤처진 만큼 목표가 앞서가 가속 요구가 폭주해 무너짐
# (백스쿼트 50 kg: 바닥 정적 요구는 무릎 근력의 81 % 인데 전환에서 요구가 근력을 넘어 0 회). STALL_T 초 넘게 거의 멈춰 있으면 실패.
GRIND_LAG = (0.10, 0.25)
GRIND_RMIN = 0.2
GRIND_DEF = (10.0, 50.0)    # 움직이는 관절 토크 결손 Nm: 이 범위에서 계획을 늦춤
STALL_T = 3.0
GRIP_I0 = 0.003    # 전완+손의 회내·회외 축 회전 관성 kg·m² (대략; 회전 반력 임계 감쇠 계산용)


class World:
    def __init__(self):
        self.gm = build()
        self.m, self.d = self.gm.m, self.gm.d
        self.ctrl = MuscleController(self.gm)
        self.anat = Anatomy(self.m, self.ctrl.mus)
        self.body = Body(self.gm, self.ctrl.mus, self.anat)
        self.body.set_genome(Genome())
        self.phys = Physiology(self.gm, self.ctrl.mus, self.anat, self.body)
        self.phys.world = self
        self.h = self.phys.h
        self.phys.load()
        # 출렁임 부위별 아래 근육 (긴장하면 살이 단단해짐)
        self.wob_muscles = {}
        for name, (b, dofs, jids) in self.gm.wobble.items():
            parent = self.m.body_parentid[b]
            self.wob_muscles[name] = np.nonzero((self.body.origin_body == parent) | (self.body.insert_body == parent))[0]
        self.brain_ctrl = True       # 뇌 상태(체온·탈수·피로)가 자세 제어 정밀도에 영향
        self._kp_start = None
        m = self.m
        self.stand_qpos = m.key_qpos[0].copy()
        self.jid = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j): j for j in range(m.njnt)}
        self.ctrl_every = 5            # 제어 주기 = 5 × 2ms = 100 Hz
        self.sup_kind: dict = {}
        self.cop_limit_hand = 0.20    # 손잡이(평행봉)를 쥐면 손목·악력으로 모멘트를 어느 정도 버팀
        self.cop_limit_foot = 0.13    # 발바닥 압력중심 허용 반경
        self.limit_check = True
        self.support_torque: dict = {}
        self.zmp = None
        self._prev_comvel = None
        self._com_acc = np.zeros(3)
        self.prebalance = True
        self.root_target = []
        self.body_err = 0.0
        self.limit_max = 40.0         # 관절 한계 반력 허용치 (Nm)
        self.limit_load = 0.0
        self.limit_joint = ""
        self.sup_eq: dict = {}
        self.scratch = mujoco.MjData(m)
        import re
        hand_rx = re.compile(r"^(mcp|pm\d|md\d|cmc|mp_|ip_|deviation|flexion_[rl]$|pro_sup)")
        self.light_dofs = [int(m.jnt_dofadr[j]) for j in range(1, m.njnt)
                           if hand_rx.search(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or "")]
        self.limit_exempt = set(int(x) for x in m.eq_obj1id[m.eq_type == mujoco.mjtEq.mjEQ_JOINT])
        for _, (_, _, jids) in self.gm.wobble.items():   # 살 출렁임 한계는 반칙 아님
            self.limit_exempt.update(int(j) for j in jids)
        # 팔꿈치·무릎 완전 신전(락아웃), 깊은 발목 배측굴곡은 체조에서 정상 → 반칙 아님
        for j in range(1, m.njnt):
            nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
            if nm.startswith(("elbow_flexion", "knee_angle", "ankle_angle", "mtp", "subtalar")):
                self.limit_exempt.add(j)
        from .ligament import Ligaments
        from .glenohumeral import GlenoHumeral
        from .body import LIGAMENTS
        self.lig = Ligaments(self) if LIGAMENTS else None
        self.gh = (GlenoHumeral(self) if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "gh_trans_r") >= 0
                   and os.environ.get("MG_GH", "1") == "1" else None)
        self.kp_body = 150.0
        self.lam_a_default = 2e-5      # 근육 활성도 정규화 (동작별로 바꿀 수 있음)
        # 대사 비용 최소화 가중치 (제어기 선형 비용). 동작별: 서기 1e-5 (173 → 125 W), 자전거 1e-4 (bike.py).
        # 기구 운동은 0 — 1e-5 만 줘도 푸시업 반복이 느려지고 3e-5 이상이면 스쿼트·데드리프트 추종이 무너짐
        self.met_w_default = 0.0
        self.met_w_by_act = {"stand": 1e-5}
        self.foot_tan_reg = 100.0     # 발 수평 반력 정규화 배율 (마찰 대리)
        self.kp_hand = 30.0
        self.damping = 1.0

        # 사용자 설정
        self.assist = 0.0              # 보조 밴드 (체중 대비 0~1)
        self.effort = 1.0              # 최대 노력 (활성도 상한)
        self.policy = None             # 학습된 근육 정책 (None 이면 정적 최적화 제어기)
        from .equipment import Equipment
        self.equipment = Equipment()
        self.session = None            # 세트·반복·휴식 훈련 세션
        from .bike import Bike
        self.bike_dev = Bike()         # 자전거 에르고미터 설정 (케이던스·파워)
        self.bike = None               # 지금 자전거 동작 중이면 bike_dev
        self.stand_solve = True        # 두 발 동작 키프레임 보정 (발바닥 평평 + 무게중심 발 중앙)
        self.reserve_bottom = True        # 무게를 든 스쿼트의 바닥 자세 = 정지해 버틸 하중 여유가 가장 큰 정강이 기울기 (technique.reserve_bottom)
        self.bottom_info = {}
        self.unphys_pull = 0.0         # 용접 지지가 바닥을 '당긴' 시간 (실제로는 불가능 — 제어기 반칙 지표)
        self.gave_up = False           # 자세가 무너져 포기함 (힘을 빼고 버둥거리지 않음)
        self._collapse_t = 0.0
        self.collapse_detect = True
        self.record_teacher = False
        self.tremor_on = True          # 생리적 떨림 (아드레날린·피로·카페인·저혈당 → 근육 명령 노이즈)
        self.breath_on = True          # 호흡: 횡격막이 장기를 밀어 무게중심 미세 이동
        self._trem_rng = np.random.default_rng(7)
        self.tempo = 1.0
        self.grind = True              # 계획 시계 (GRIND_*)
        # 검증한 스쿼트 계열만. 오버헤드 프레스는 맨 위(어깨 들어올림 끝 범위 — 어깨뼈가 팔 올림에 고정 비율로 묶인 모델 한계)에서
        # 느려지면 목표가 잠금 자세에 머무는 동안 팔이 내려와 1회 뒤 멈춤 (시계 고정이면 3회)
        self.grind_acts = ("squat", "back_squat", "front_squat", "goblet_squat", "pushup")   # 푸시업: 연순응 관절이 늦어 바닥 78 % 에서 되돌아 0 회였음 → 계획 시계로 3 회 / 12 s
        self.t_plan = 0.0
        self.plan_rate = 1.0
        self._stall_t = 0.0
        # 동작 키 → 기법 손잡이 값 (technique.py: 스탠스·발 각도·정강이·템포·안장). 기본값과 이유는 technique.DEFAULT_TECH
        self.technique = {k: dict(v) for k, v in _technique.DEFAULT_TECH.items()}
        self.period_scale = 1.0        # 기법 템포: 1회 시간 배율
        self.lam_da_default = 1e-3     # 근육 활성 매끄러움 (채터링 억제)
        self.effort_adapt = False      # 노력 적응 (실험, 기본 끔): 오차가 커진 뒤 강도를 올리면 이미 늦음 (45 kg 바닥 전환은 0.3 초 안에 무너짐)
        self.effort_e0, self.effort_max = 8.0, 2.5
        self.effort_mult = 1.0
        self._err_ema = 0.0
        self.task_space = True         # 무게중심 높이 과제 공간 추종 (두 발 반복 운동)
        self.foot_cop = True           # 발 반력을 발바닥 모서리 점 힘으로 (압력중심이 발바닥 안)
        self.seat_cop = False          # 안장·의자도 좌골 네 점 힘으로 (실험)
        self.cable_seat_cop = True     # 케이블 의자(로우·랫 풀다운)는 좌골 네 점이 밀기만 — 6 축 용접이면 계획이 의자를 당기고 비틈
                                       # (로우 30·50 kg, 랫 풀다운 30·40 kg 반복 수 그대로, 랫 45 kg 1 → 0 회)
        self.bench_cop = True          # 벤치(등·엉덩이) 지지를 밀기만 하는 네 점 힘으로
        self.task_joints = ("knee_angle",)
        # 스쿼트 계열만: 데드리프트(힙힌지)는 무릎으로 높이를 맞추면 오히려 1RM 80 → 70 kg
        self.task_acts = ("squat", "back_squat", "front_squat", "goblet_squat")
        self.task_ff = 0.0
        # 수평 무게중심 과제: 무게중심(몸)을 목표 자세의 '발 중앙 기준 위치'에 붙잡음 → 바가 발 중앙 위로 수직에 가깝게.
        # 관절만 따로 추종하면 0.1 초 늦게 따라오는 동안 무게중심이 앞뒤로 흔들리고, 그 가속을 발 마찰(수평 반력)이 내야 해서
        # 무릎·고관절에 정적 요구보다 큰 토크가 걸렸음 (12-11 조사: 백스쿼트 50 kg 발 수평 반력 ~140 N → 무릎 +30 Nm)
        # 실험 결과 기본 끔: 백스쿼트 35 kg 4 → 1–3 회 (관절 추종과 싸워 자세 오차 6–8°). 50 kg 은 그대로 2 회
        # 수평 무게중심 과제: 발이 용접일 땐 용접이 넘어지는 몸을 붙잡아 줘서 필요 없었고 반복 수만 줄였음. 발이 접촉이면
        # 무게중심을 발 위에 두는 건 제어가 해야 함 (없으면 고블릿 16 kg · 백스쿼트 30 kg 이 바닥에서 뒤로 넘어짐)
        self.task_h = os.environ.get("MG_TASKH", "1" if os.environ.get("MG_FOOTCONTACT") == "1" else "0") == "1"
        self.task_h_joints = ("ankle_angle", "hip_flexion")
        self._task_z = None
        self._task_v = self._task_vf = self._task_af = 0.0
        # 굴곡-이완: 허리를 깊이 굽히면 인대·흉요근막·디스크가 수동 신전 모멘트를 냄 (지수형, 최대 굴곡 근처 50–80 Nm —
        # McGill & Kippers 1994, Adams & Dolan 1996). 몸통 굴곡 자유도(flex_extension, L1–L5 를 구속으로 같이 움직임)에 매 물리 스텝.
        # 제어기는 외력 항(qfrc_applied)을 계획에 넣으므로 근육 계획도 이 수동 모멘트를 앎
        self.spine_passive = True
        self._sp_val = 0.0
        self._gl_val = np.zeros(2)
        self._hp_val = np.zeros(2)
        self.grip_lock = None
        # 탄성 힘줄 (tendon.py): 근섬유 길이를 상태로 적분. 4단계 실험
        self.tendon_elastic = False
        self.tendon = None
        self.sp_A, self.sp_B, self.sp_th0 = 1.5, 4.6, np.radians(-20.0)
        _j = self.jid.get("flex_extension")
        self._sp_adr = int(self.m.jnt_qposadr[_j]) if _j is not None else -1
        self._sp_dof = int(self.m.jnt_dofadr[_j]) if _j is not None else -1
        self.tech_fit_err = 0.0
        self.balance_reflex = True
        self.balance_gain = 0.5
        self.gravity_scale = 1.0
        self.paused = False
        self.slowmo = 1.0
        self.freeze_root = False
        self.grip_failure = True

        # 진행 상태
        self.act: Activity = ACT_BY_KEY["stand"]
        self.t_act = 0.0
        self.reps = 0
        self.rep_state = 0
        self.progress = 0.0
        self.hold_time = 0.0
        self.best_hold = 0.0
        self.fail_time = 0.0
        self.status = ""
        self.perturbs: list = []
        self._pert_prev = np.zeros(m.nv)
        # 바닥 발 = 접촉·마찰 (1단계, 실험): 아직 기본 끔 — 한 스텝 제어기가 용접 없이는 무거운 스쿼트 바닥에서 균형을 못 잡음
        # (백스쿼트 50 kg 1 회 뒤 넘어짐, 30 kg · 바닥 데드리프트 느려져 2 회, 선 자세 35.5 W). 앞을 내다보는 제어(4단계) 뒤 기본으로.
        self.foot_contact = os.environ.get("MG_FOOTCONTACT") == "1"
        self.fall_physics = True        # 붕괴 판정 뒤 바닥 지지 구속을 풀어 실제로 넘어짐 (False = 예전처럼 손발 고정)
        self.result = ""
        self.pose_err = 0.0
        self.hand_err = 0.0
        self.hand_q = np.zeros(0, int)
        self.balance_ratio = {}
        self.grip_load = {}
        self.grip_cap = {}
        self.active_supports: list[str] = []
        self.frames_q: list[np.ndarray] = []
        self.driven_q = np.array([], dtype=int)
        self.driven_v = np.array([], dtype=int)
        self.balance_offset = np.zeros(3)
        self.bal_dq = np.zeros(m.nq)
        self.bal_int = np.zeros(2)
        self.props: list[dict] = []
        self.events = deque(maxlen=60)
        self.history = deque(maxlen=600)
        self.step_ms = 0.0
        self.rt_factor = 0.0
        self.session_work = 0.0  # 근육 일 (J)
        self.target_qpos = self.stand_qpos.copy()
        self.pose_override = None
        self._pose_move = None
        # 발 내딛기 반응 (stepping.py): 외삽 무게중심이 발 밖이면 한 발을 풀어 옮기고 다시 고정.
        # 실험 기능, 기본 끔: 밀기 90–250 N 에서 1–3 걸음(25–59 cm)은 나오지만 넘어지는 한계는 그대로(80–90 N)이고,
        # 끝이 '넘어짐' 대신 디딘 발 거골하 인대 파열인 경우가 많음 (용접 발이 기울기 모멘트를 발목 인대로 보냄) — docs/FEATURES.md
        self.stepping = False
        self.step_acts = ("stand", "march", "walk")
        self.balance_com = True        # 포착점 무게중심 균형 (stepping.Stepper.com_task)
        # 한 발·물구나무에 같은 포착점 균형을 처음부터 쓸 동작 (stepping.Stepper.balance_skill). 실험 기능, 기본 끔:
        # 근력 ×1·×3 모두 0.3–0.9 s 에 팔꿈치(물구나무)·무릎/발목(피스톨) 끝범위 인대 파열로 끝나 균형 차이를 잴 수 없었음
        self.balance_acts = ()
        self.stepper = Stepper(self)
        self.start("stand")

    # ------------------------------------------------------------------
    def log(self, msg: str):
        self.events.append(f"[{self.d.time:6.1f}s] {msg}")

    def pose_qpos(self, frame: dict) -> np.ndarray:
        q = self.stand_qpos.copy()
        m = self.m
        for name, deg in expand(frame).items():
            j = self.jid.get(name)
            if j is None and name.endswith("_r"):
                j = self.jid.get(name[:-2])
            if j is None:
                continue
            lo, hi = self.body.anat_range[j]            # 해부학적 가동범위 (딱딱한 한계는 +25° 바깥)
            v = np.radians(deg)
            if m.jnt_limited[j]:
                v = np.clip(v, lo, hi)
            q[m.jnt_qposadr[j]] = v
        q[3:7] = root_quat(frame)
        return self.ctrl.consistent(q)

    def act_by_key(self, key):
        return ACT_BY_KEY[key]

    def start(self, key: str):
        act = ACT_BY_KEY[key]
        self.act = act
        m, d = self.m, self.d
        self.equipment.apply(self, act)                 # 바벨·덤벨·케틀벨 질량을 몸에 배치
        self.body.apply_mass(self.phys.growth)
        self._grip_eq_t = 0.0
        self._grip_bar_t = {}
        tech = self.technique.get(act.key) if self.technique else None
        self.period_scale = 1.0
        self.tech_fit_err = 0.0
        self.bike_dev.offset = self.bike_dev.offset0.copy()
        _technique.reset(self)
        if tech:
            _technique.apply_pre(self, act, tech)
        self.frames_q = [self.pose_qpos(f) for f in act.frames]
        # 자세에서 지정된(구동) 관절 → 판정용
        driven = set()
        driven_v = set()
        for f in act.frames:
            for name in expand(f):
                j = self.jid.get(name) or (self.jid.get(name[:-2]) if name.endswith("_r") else None)
                if j is not None and int(m.jnt_dofadr[j]) not in self.light_dofs:  # 손·손가락은 판정 제외
                    driven.add(int(m.jnt_qposadr[j]))
                    driven_v.add(int(m.jnt_dofadr[j]))
        self.driven_q = np.array(sorted(driven), dtype=int)
        # 손·손가락 자세 오차 (판정과 따로): 지지에 쓰지 않는 손만. 몸 판정에 섞으면 관절 수 46 개가 RMS 를 희석해 붕괴 판정이 둔해짐
        sup_sides = {s[-2:] for s in act.supports if s.startswith("hand")}
        hq = []
        for j in range(1, m.njnt):
            if int(m.jnt_dofadr[j]) in self.light_dofs:
                nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
                if ("_l" if nm.endswith("_l") else "_r") not in sup_sides:
                    hq.append(int(m.jnt_qposadr[j]))
        self.hand_q = np.array(hq, dtype=int)
        self.hand_err = 0.0
        self.driven_v = np.array(sorted(driven_v), dtype=int)
        # 지지점이 한 종류(손만/발만)인 동작은 키프레임을 미리 균형 잡는다:
        #   바닥 = 무게중심을 손/발 위로, 매달리기 = 무게중심을 봉 바로 아래로 (설계된 몸 방향 그대로)
        kinds = {s[:4] for s in act.supports}
        if self.stand_solve and set(act.supports) == {"foot_r", "foot_l"} and (len(act.frames) >= 2 or self.foot_contact):
            self._stand_solve(act)                         # 두 발 동작: 발바닥 평행 + 무게중심 발 중앙 (실험적, 기본 끔)
            if self.reserve_bottom and act.key in _technique.SQUATS and sum(self.body.equip.values()) > 0:
                # 무게를 든 스쿼트: 바닥 자세 정강이 기울기 = 정지해 버틸 수 있는 하중 여유가 가장 큰 값 (깊이·균형 유지, 무게·근력·피로에 따라).
                # 맨몸(여유 ×2.2 이상)은 근력이 자세를 정하지 않음 — 이 기준을 쓰면 정강이를 4.5° 더 숙여 무릎 접촉력만 3.7 → 4.1 BW
                dsh, info = _technique.reserve_bottom(self, act)
                self.bottom_info = info
                self.log(f"바닥 자세 (최대 여유): 정강이 {dsh:+.1f}°, 정지해 버틸 수 있는 하중 ×{info.get('reserve', 0):.2f}")
        elif self.prebalance and act.prebalance and len(kinds) == 1 and act.prop not in ("rings",):
            self._prebalance(act)
        if tech:
            _technique.apply_frames(self, act, tech)        # 스탠스·발 각도·정강이 (깊이·균형은 고정)
        if self.bike is not None:
            self.bike.shutdown(self)
            self.bike = None
        if act.prop == "bike":
            self.bike = self.bike_dev
            self.frames_q[0] = self.bike.setup_pre(self, self.frames_q[0])   # 크랭크 위치·다리 역기구학 표
        self.root_target = [q[3:7].copy() for q in self.frames_q]
        self.body_err = 0.0

        mujoco.mj_resetData(m, d)
        self._sp_val = 0.0                                  # qfrc_applied 가 0 으로 지워짐 → 누적 외력 기록도 0
        self.perturbs = []
        self._pert_prev = np.zeros(m.nv)
        self._hp_val = np.zeros(2)
        if self.lig is not None:
            self.lig.refresh_range()
            self.lig.reset()
        if self.gh is not None:
            self.gh.reset()
        if self.tendon is not None:
            if self.tendon.qcorr is not None:
                self.tendon.qcorr[:] = 0.0
            self.tendon.reset()                             # 자세가 바뀌었으니 근섬유 상태를 새 자세 평형에서 다시
        d.qpos[:] = self.frames_q[0]
        mujoco.mj_kinematics(m, d)
        # 배치: 발 지지 → 발바닥을 바닥에, 아니면 최저점을 clearance 높이에
        feet = [s for s in act.supports if s.startswith("foot")]
        rid = m.body_rootid[self.gm.root_body]
        human = np.array([b for b in range(1, m.nbody) if m.body_mocapid[b] < 0 and m.body_rootid[b] == rid])   # 손잡이·자전거 제외
        zs = d.xpos[human, 2]
        if feet:
            dz = 0.022 - min(d.xpos[self.gm.support_body[s]][2] for s in feet)
            # 들린 다른 발이 바닥에 박히지 않게
            dz = max(dz, 0.02 - zs.min())
        else:
            dz = act.clearance - zs.min() + 0.03
        d.qpos[2] += dz
        d.qpos[0:2] = [0.0, 0.0]
        mujoco.mj_forward(m, d)
        # 지지 활성화: 봉/링/폴을 잡는 손 = 볼 구속(회전 자유), 바닥/평행봉 = weld(손바닥·발바닥 모멘트)
        for s in self.gm.support_eq:
            d.eq_active[self.gm.support_eq[s]] = 0
            d.eq_active[self.gm.ball_eq[s]] = 0
        self.active_supports = []
        self.sup_kind = {}
        self.sup_eq = {}
        for s in act.supports:
            b = self.gm.support_body[s]
            mid = self.gm.support_mocap[s]
            d.mocap_pos[mid] = d.xpos[b]
            d.mocap_quat[mid] = d.xquat[b]
            if s.startswith("hand") and act.prop == "rings":
                kind = "rope"      # 줄에 매달린 링: 수평으로 당기거나 밀 수 없음 (손잡이가 손을 따라 흔들림)
            elif s.startswith("hand") and act.prop in ("bar", "pole", "bike"):
                kind = "ball"
            elif s.startswith("foot") and self.foot_contact and act.prop != "bike" and all(x.startswith("foot") for x in act.supports):
                # 두 발로만 서는 동작만 (푸시업처럼 발끝으로 짚는 동작은 접촉 모양이 발바닥이 아님 — 손과 함께 2단계)
                kind = "contact"   # 바닥을 디딘 발: 용접 없이 발바닥-바닥 접촉·마찰만 (미끄러짐·들림·넘어짐이 물리로)
            else:
                kind = "weld"
            self.sup_kind[s] = kind
            self.sup_eq[s] = self.gm.ball_eq[s] if kind in ("ball", "rope") else self.gm.support_eq[s]
            e = self.sup_eq[s]
            if kind in ("ball", "rope"):
                m.eq_data[e, 0:6] = 0.0          # 손 원점 = 손잡이 원점 (컴파일러 자동 앵커 덮어쓰기)
            else:
                m.eq_data[e, 0:6] = 0.0
                m.eq_data[e, 6:10] = [1, 0, 0, 0]
                m.eq_data[e, 10] = 1.0
            d.eq_active[e] = 1      # 접촉 발도 처음 FOOT_SETTLE 초는 용접 (시작 자세에 몸·기구 무게가 실리는 동안 — 초기화)
            self.active_supports.append(s)
        for s in self.gm.support_eq:
            if s not in act.supports:
                d.mocap_pos[self.gm.support_mocap[s]] = [0, 0, -5]
        if self.bike is not None:
            self.bike.setup_post(self)            # 크랭크 배치, 발-페달 구속
        self._sync_supports()
        # 순응 관절
        self.ctrl.track_w[:] = 1.0
        self.ctrl.kp[:] = self.kp_body
        for dof in self.light_dofs:      # 손가락·손목: 가볍고 활성화 지연에 민감 → 부드럽게
            self.ctrl.kp[dof] = self.kp_hand
        # 고정된 손 바로 위 관절(손목·손가락)은 가볍고 닫힌 고리 안 → 순응
        for s in act.supports:
            side = s[-2:]
            for j in range(1, m.njnt):
                nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
                is_side = nm.endswith(side) or (side == "_r" and not nm.endswith("_l"))
                if s.startswith("hand") and int(m.jnt_dofadr[j]) in self.light_dofs and is_side:
                    # 바닥/평행봉(weld)을 짚은 손목은 체중을 받는 관절 → 손가락만 순응
                    if self.sup_kind.get(s) == "weld" and nm.startswith(("flexion", "deviation", "pro_sup")):
                        self.ctrl.kp[m.jnt_dofadr[j]] = self.kp_body
                        continue
                    self.ctrl.track_w[m.jnt_dofadr[j]] = 0.02
        for alias in act.soft:
            for name in expand({alias: 0}):
                j = self.jid.get(name)
                if j is not None:
                    self.ctrl.track_w[m.jnt_dofadr[j]] = 0.05
                    self.ctrl.kp[m.jnt_dofadr[j]] = 40.0
        self.ctrl.lam_a = self.lam_a_default
        self.ctrl.lam_da = self.lam_da_default
        self.ctrl.ff_dof = None
        self.ctrl.met_w = self.met_w_by_act.get(act.key, self.met_w_default)
        self.ctrl.two_stage = True
        self.ctrl.free_dir = None
        self.ctrl.free_dir_price = 0.0
        self.ctrl.ecc_cost = 0.3
        self.ctrl.mus_mass = self.body.muscle_mass0 * self.phys.growth
        from .physiology import heat_rate
        self.ctrl.mus_heat = self.ctrl.mus_mass * heat_rate(self.body.fast)
        if self.bike is not None:
            self.ctrl.kp[self.gm.bike_dof] = self.bike.kp     # 크랭크 각도 추종은 부드럽게 (근육이 아니라 발로 밀어야 함)
            for s in ("r", "l"):
                # 발목은 세게 둠: 페달 위 다리의 남는 자유도가 발목이라, 발목까지 약하면 발목이 한계로 꺾이고 무릎이 펴진 채 잠겨 사점에서 멈춤
                for n in ("hip_flexion", "knee_angle", "hip_adduction", "hip_rotation", "subtalar_angle"):
                    dof = m.jnt_dofadr[self.jid[n + "_" + s]]
                    self.ctrl.kp[dof] = self.bike.leg_kp
                    self.ctrl.track_w[dof] = self.bike.leg_w
                dof = m.jnt_dofadr[self.jid["ankle_angle_" + s]]
                self.ctrl.kp[dof] = self.bike.ankle_kp
                self.ctrl.track_w[dof] = self.bike.leg_w     # 닫힌 고리 안에서는 추종 가중치(상대 순응)가 게인보다 중요
            self.ctrl.lam_a = self.bike.lam_a
            self.ctrl.lam_da = 1e-2              # 자전거: 효율 9.7 → 10.0 %
            self.ctrl.met_w = self.bike.met_w
            self.ctrl.ecc_cost = self.bike.ecc_cost
            ff = np.full(m.nv, self.ctrl.ff_gain)
            ff[self.gm.bike_dof] = 1.0
            for s in ("r", "l"):
                for n in ("hip_flexion", "knee_angle", "ankle_angle", "hip_adduction", "hip_rotation", "subtalar_angle"):
                    ff[m.jnt_dofadr[self.jid[n + "_" + s]]] = 1.0
            self.ctrl.ff_dof = ff
            self.ctrl.two_stage = False      # 자전거 (예전 방식): 다리 추종은 중요하지 않음 → 1단계에 대사 비용을 섞어 '덜 추종하고 덜 힘쓰는' 해 허용
            if self.bike.cycle_ctrl:
                # 한 바퀴 단위 제어: 1단계 = 결손 없는 정직한 계획 (+ 크랭크 미는 값), 2단계 = 같은 힘을 대사 최소로.
                # 크랭크 각도·속도 추종 없음 (고리 방향 가속은 자유 변수)
                self.ctrl.two_stage = True
                self.ctrl.kp[self.gm.bike_dof] = 0.0
                ff[self.gm.bike_dof] = 0.0
        # 두 손이 같은 봉·손잡이를 쥐면 전완 회전은 봉이 붙잡음 (봉을 휘거나 손에서 미끄러져야 돎) → 회전 반력 (외력 항, 계획도 앎).
        # 기구는 손에 붙은 점 질량이라 이게 없으면 손목 굽힘근·이두의 회전 모멘트(1–5 Nm)에 전완이 수십 도 돌아감
        # (오버핸드 벤치 −64..59°, 오버헤드 프레스 −94..77°). 봉의 회전 관성(armature)만 더하는 방식은 버티지 못하고 계속 흘러갔고,
        # 관성 × 추종 게인 때문에 회내근이 80 % 로 켜졌음. 덤벨은 한 손 기구라 붙잡지 않음
        self._gl_val = np.zeros(2)
        kind = getattr(act, "equip", "")
        self.grip_lock = None
        if kind in ("back", "front", "hands", "cable"):
            dofs = np.array([m.jnt_dofadr[self.jid[n]] for n in ("pro_sup_r", "pro_sup_l")])
            adrs = np.array([m.jnt_qposadr[self.jid[n]] for n in ("pro_sup_r", "pro_sup_l")])
            k = GRIP_LOCK_K
            self.grip_lock = dict(dof=dofs, adr=adrs, k=k, c=2 * np.sqrt(k * GRIP_I0))
        if self.gh is not None:
            # 상완골두 위치는 '대충 가운데'면 됨: 팔다리와 같은 이득(150)으로 추종하면 미끄럼 자유도의 작은 관성에 맞서
            # 제어 주기마다 ±2000 N 로 흔들림 → 약하게
            self.ctrl.kp[self.gh.dof] = GH_KP
            self.ctrl.row_scale = {int(x): GH_RS for x in self.gh.dof}   # 병진 힘 오차 600 N 이 '3 %' 로 보이던 것을 엄격하게
        self.ctrl.kd[:] = 2 * self.damping * np.sqrt(self.ctrl.kp)
        self._kp_start = self.ctrl.kp.copy()
        self.ctrl.a[:] = 0
        self.ctrl._cold = True
        self.ctrl.support_wrench = np.zeros(0)
        self.ctrl.lam_prev = np.zeros(0)
        self.ctrl.set_target(self.frames_q[0])
        self.target_qpos = self.ctrl.q_target.copy()
        mujoco.mj_forward(m, d)
        self._build_props()
        self.t_act = 0.0
        self.t_plan = 0.0
        self.plan_rate = 1.0
        self._stall_t = 0.0
        self.reps = 0
        self.rep_state = 0
        self.hold_time = 0.0
        self.best_hold = 0.0
        self.fail_time = 0.0
        self.result = ""
        self.gave_up = False
        self._collapse_t = 0.0
        self._err_ema = 0.0
        self.effort_mult = 1.0
        self._task_z = None
        self._task_v = self._task_vf = self._task_af = 0.0
        self.ctrl.task = None
        self.ctrl.task_h = None
        self.ctrl.task_h_dofs = np.zeros(0, int)       # 동작마다 보정 관절이 다름
        self.bal_dq[:] = 0
        self.bal_int[:] = 0
        if getattr(self, "stepper", None) is not None:
            self.stepper.reset()
        self._prev_comvel = None
        self._com_acc[:] = 0
        self.history.clear()
        self.session_work = 0.0
        if not self.h.joints.ready:
            self.h.joints.setup(m, d, self.ctrl.mus, self.anat)
        # 새 자세에서 순환을 몇 초 돌려 혈액 분포·혈압을 맞춤 (처음 서 있는 자세 = 혈액 질량 기준)
        self.h.settle(d, 8.0, baseline=self.h.circ_ref is None)
        self.body.apply_mass(self.phys.growth)
        mujoco.mj_forward(m, d)
        self.equipment.setup_cable(self, act)
        self.equipment.cable_physics(self, 0.0)
        self.equipment.setup_floor(self, act)               # 바닥 데드리프트: 봉이 바닥(원판)에 놓인 채 시작
        # 미리 버티기: 실제 사람은 무게를 들기 전에 이미 근육에 힘을 주고 있음(브레이싱).
        # 활성도 0 에서 시작하면 숙인 자세에 무게를 든 첫 순간(데드리프트·로우 시작) 활성화 지연 동안 몸이 무너짐
        if self.policy is None and self.ctrl.enabled:
            self.ctrl.amax = self.phys.amax() * self.effort
            self._apply_spine_passive(d)                  # 첫 계획부터 수동 요추 모멘트 포함
            self._apply_grip_lock(d)
            self._apply_hip_passive(d)
            self._apply_joint_passive(d)
            cab = self.equipment.cable is not None
            for _ in range(3):
                if cab:
                    self.ctrl.added_mass = self.equipment.plan_view(self)   # 케이블: 정적 장력 + 스택 관성도 계획에
                self.ctrl.compute(d)
                if cab:
                    self.ctrl.added_mass = []
                    self.equipment.cable_apply(self)
            d.act[self.ctrl.actadr] = np.minimum(self.ctrl.a, self.ctrl.amax)
            mujoco.mj_forward(m, d)
        self.log(f"시작: {act.name}")

    def _apply_spine_passive(self, d):
        """굴곡-이완 수동 신전 모멘트 (qfrc_applied). 물리 스텝마다 + 사전 버티기 계획 전에 (제어기가 외력 항으로 앎)."""
        if self._sp_dof < 0:
            return
        ex = self.sp_th0 - d.qpos[self._sp_adr]                    # 문턱(−20°)을 넘은 굴곡 rad
        val = self.sp_A * (np.exp(self.sp_B * ex) - 1.0) if (self.spine_passive and ex > 0) else 0.0
        d.qfrc_applied[self._sp_dof] += val - self._sp_val          # 다른 외력(탄성 힘줄 보정)과 같이 쓰므로 직전 값만 바꿈
        self._sp_val = val

    def _apply_hip_passive(self, d):
        """고관절 깊은 굴곡 끝범위 수동 신전 모멘트 (관절낭·둔근 결합조직; qfrc_applied, 제어기도 앎).
        근육 수동 장력만으로는 무릎을 굽힌 고관절 굴곡 90 → 120° 에서 10.8 → 2.8 Nm 로 오히려 줄었음.
        Silder 2007 (J Biomech, 20명 평균 수동 모멘트 모델: 고관절 신전 구조 e^{2.0(θ−27.3°)} + 햄스트링 항) 은
        무릎 90° 에서 110° ~20 Nm, 120° ~31 Nm → 90° 넘는 굴곡에 A·(e^{B(θ−90°)} − 1), A 13.5 Nm, B 2.0 /rad (110° 13.6, 120° 25 Nm 추가)"""
        if not hasattr(self, "_hp"):
            self._hp = (np.array([self.m.jnt_qposadr[self.jid[n]] for n in ("hip_flexion_r", "hip_flexion_l")]),
                        np.array([self.m.jnt_dofadr[self.jid[n]] for n in ("hip_flexion_r", "hip_flexion_l")]))
            self._hp_val = np.zeros(2)
        adr, dof = self._hp
        ex = d.qpos[adr] - np.radians(90.0)
        val = np.where(ex > 0, -HIP_PASSIVE_A * (np.exp(HIP_PASSIVE_B * ex) - 1.0), 0.0) if self.spine_passive else np.zeros(2)
        d.qfrc_applied[dof] += val - self._hp_val
        self._hp_val = val

    def _apply_joint_passive(self, d):
        """인대·관절낭 끝범위 저항 + 어깨 관절와상완 미끄럼(탈구) 힘 (ligament.py, glenohumeral.py). 물리 스텝마다."""
        c = self.ctrl
        if c.hidden_applied is None or len(c.hidden_applied) != self.m.nv:
            c.hidden_applied = np.zeros(self.m.nv)
        c.hidden_applied[:] = 0.0
        if self.lig is not None:
            self.lig.apply(d)
        if self.gh is not None:
            self.gh.apply(d)
        self._apply_perturb(d)

    def perturb(self, body: str, force, duration: float = 0.3, unexpected: bool = True):
        """바깥에서 미는 힘 (월드 N, 몸 질량중심에). unexpected 면 처음 REACT_DELAY 초 동안 제어기 계획이 모름 —
        사람은 예상 못 한 밀림에 긴 잠복 반사 ~50–100 ms, 의도적 반응 ~150 ms 뒤에야 맞섬. 예전 시험처럼 qfrc_applied 에 바로 넣으면
        계획이 처음부터 정확히 알고 맞서서 실제보다 잘 버팀."""
        b = self.gm.body(body) if isinstance(body, str) else int(body)
        self.perturbs.append(dict(b=b, F=np.asarray(force, float), t0=self.t_act, dur=float(duration),
                                  hide=REACT_DELAY if unexpected else 0.0))

    def _apply_perturb(self, d):
        m = self.m
        qf = np.zeros(m.nv)
        hid = np.zeros(m.nv)
        keep = []
        for p_ in self.perturbs:
            age = self.t_act - p_["t0"]
            if age > p_["dur"]:
                continue
            keep.append(p_)
            f = np.zeros(m.nv)
            mujoco.mj_applyFT(m, d, p_["F"], np.zeros(3), d.xipos[p_["b"]], p_["b"], f)
            qf += f
            if age < p_["hide"]:
                hid += f
        self.perturbs = keep
        d.qfrc_applied[:] += qf - self._pert_prev
        self._pert_prev = qf
        self.ctrl.hidden_applied += hid

    def _apply_grip_lock(self, d):
        """두 손으로 쥔 봉이 전완 회전을 붙잡는 반력 (qfrc_applied, 회전 스프링·감쇠). 기준 각도 = 키프레임 목표 (그 그립으로 봉을 쥠).
        기구를 놓치면 사라짐."""
        gl = getattr(self, "grip_lock", None)
        val = np.zeros(2)
        if gl is not None and not self.equipment.dropped:
            err = d.qpos[gl["adr"]] - self.ctrl.q_target[gl["adr"]]
            val = -gl["k"] * err - gl["c"] * d.qvel[gl["dof"]]
        if gl is not None or self._gl_val.any():
            dof = gl["dof"] if gl is not None else self._gl_dof
            d.qfrc_applied[dof] += val - self._gl_val
            self._gl_dof = dof
        self._gl_val = val

    # ------------------------------------------------------------------
    def _build_props(self):
        """user_scn 에 그릴 소품 목록 (debug/view 에서 그림)."""
        d = self.d
        P = []
        hands = [d.mocap_pos[self.gm.support_mocap[s]].copy() for s in self.active_supports if s.startswith("hand")]
        prop = self.act.prop
        if prop == "bar" and hands:
            c = np.mean(hands, axis=0)
            z = max(h[2] for h in hands) + 0.02
            a = c.copy(); a[0] -= 0.75; a[2] = z
            b = c.copy(); b[0] += 0.75; b[2] = z
            P.append(dict(kind="capsule", a=a, b=b, r=0.016, rgba=(0.75, 0.75, 0.8, 1)))
            for x in (a, b):
                P.append(dict(kind="capsule", a=np.array([x[0], x[1], 0]), b=x, r=0.03, rgba=(0.3, 0.3, 0.35, 1)))
        elif prop == "parallettes":
            for h in hands:
                top = h.copy(); top[2] -= 0.02
                a = top + [0, 0.15, 0]; b = top - [0, 0.15, 0]
                P.append(dict(kind="capsule", a=a, b=b, r=0.017, rgba=(0.9, 0.55, 0.15, 1)))
                for x in (a, b):
                    P.append(dict(kind="capsule", a=np.array([x[0], x[1], 0.0]), b=x, r=0.012, rgba=(0.25, 0.25, 0.25, 1)))
        elif prop == "pole" and hands:
            c = np.mean(hands, axis=0)
            P.append(dict(kind="capsule", a=np.array([c[0], c[1], 0]), b=np.array([c[0], c[1], max(3.0, c[2] + 1)]), r=0.022, rgba=(0.8, 0.8, 0.85, 1)))
        elif prop == "bench":
            # 패드: 골반~머리 아래, 몸통 등 쪽으로 12 cm 아래. 다리 2개
            tb, pb, hb = self.gm.body("torso"), self.gm.pelvis, self.gm.body("head")
            zt = d.xpos[tb][2] - 0.13
            a = d.xpos[pb].copy(); a[2] = zt
            b = d.xpos[hb].copy(); b[2] = zt
            v = b - a; v /= max(np.linalg.norm(v), 1e-6)
            a -= 0.10 * v; b -= 0.05 * v
            P.append(dict(kind="capsule", a=a, b=b, r=0.07, rgba=(0.12, 0.12, 0.14, 1)))
            for x in (a + 0.12 * v, b - 0.12 * v):
                P.append(dict(kind="capsule", a=np.array([x[0], x[1], 0.0]), b=x - [0, 0, 0.05], r=0.025, rgba=(0.35, 0.35, 0.38, 1)))
        elif prop == "seat":
            pb = self.gm.pelvis
            c = d.xpos[pb].copy(); c[2] -= 0.12
            P.append(dict(kind="capsule", a=c + [-0.18, 0, 0], b=c + [0.18, 0, 0], r=0.07, rgba=(0.12, 0.12, 0.14, 1)))
            P.append(dict(kind="capsule", a=np.array([c[0], c[1], 0.0]), b=c - [0, 0, 0.05], r=0.03, rgba=(0.35, 0.35, 0.38, 1)))
        elif prop == "rings":
            for h in hands:
                top = np.array([h[0], h[1], h[2] + 1.6])
                P.append(dict(kind="capsule", a=h + [0, 0, 0.09], b=top, r=0.006, rgba=(0.9, 0.85, 0.6, 1)))
                P.append(dict(kind="ring", c=h, r=0.09, rgba=(0.55, 0.35, 0.2, 1)))
        self.props = P

    # ------------------------------------------------------------------
    def _target(self) -> np.ndarray:
        if self.pose_override is not None:
            return self._pose_at(self.t_act)
        fq = self.frames_q
        if self.bike is not None:
            return self.bike.target(self, self.t_act)
        if self.act.kind == "skill" or len(fq) == 1:
            return fq[0]
        ph = self._plan_phase()
        n = len(fq)
        # 0→n-1→0 왕복: 전체 동작에 코사인 가감속 1번 + 키프레임 사이 선형 (중간 키프레임에서 멈칫하지 않게)
        u = 1 - abs(1 - 2 * ph)       # 0..1..0
        if self.act.ease == "quintic":
            # 최소 저크 (5차): 양 끝 속도·가속도 0 — 바닥에서 멈춘 봉을 드는 동작은 시작 가속도가 0 (코사인은 가장 숙인 순간이 가속도 최대)
            x = (10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5) * (n - 1)
        else:
            x = (0.5 - 0.5 * np.cos(np.pi * u)) * (n - 1)
        i = min(int(x), n - 2)
        s = x - i
        if n == 2:
            return (1 - s) * fq[0] + s * fq[1]
        # 키프레임 3장 이상: Catmull-Rom 3차 (구간 선형이면 중간 키프레임에서 속도가 꺾여 가속도 피드포워드에 충격)
        p0, p1, p2 = fq[max(i - 1, 0)], fq[i], fq[i + 1]
        p3 = fq[min(i + 2, n - 1)]
        m1 = 0.5 * (p2 - p0) if i > 0 else (p2 - p1)
        m2 = 0.5 * (p3 - p1) if i + 2 < n else (p2 - p1)
        s2, s3 = s * s, s * s * s
        q = (2 * s3 - 3 * s2 + 1) * p1 + (s3 - 2 * s2 + s) * m1 + (-2 * s3 + 3 * s2) * p2 + (s3 - s2) * m2
        q[3:7] /= np.linalg.norm(q[3:7])
        return q

    def set_pose_override(self, q):
        """포즈 에디터·시연용 목표 자세. 슬라이더 각도만 넣으면 (1) 결합 관절(어깨뼈·쇄골·무릎뼈…)이 안 맞고 (2) 두 발이 바닥에
        고정된 채 고관절·무릎만 굽힌 목표는 골반이 서 있는 그대로라 도달할 수 없음 → 제어기가 못 따라가 '자세 붕괴'로 힘을 빼고
        넘어짐. 동작 키프레임과 같은 보정(결합 관절 → 발바닥 평평 + 무게중심 발 중앙)을 거침."""
        if q is None:
            self.pose_override = None
            self._pose_move = None
            return
        q = self.ctrl.consistent(np.asarray(q, float).copy())
        act = getattr(self, "act", None)
        if act is not None and self.stand_solve and set(act.supports) == {"foot_r", "foot_l"} and self.bike is None:
            saved = self.frames_q
            try:
                self.frames_q = [q]
                self._stand_solve(act, quiet=True)
                q = self.frames_q[0]
            finally:
                self.frames_q = saved
        # 바뀐 목표로 한 번에 뛰지 않고 최소 저크로 옮겨 감 (가장 많이 바뀌는 관절 기준 ~70°/s, 최소 1.2 s) —
        # 서 있다가 목표가 갑자기 반 스쿼트가 되면 0.5 초 만에 무게중심이 발 밖으로 나가 뒤로 넘어짐
        start = self.ctrl.q_target.copy() if self.pose_override is not None or self.t_act > 0 else self.d.qpos.copy()
        dq = np.abs(q[7:] - start[7:]).max() if len(q) > 7 else 0.0
        self._pose_move = (start, q.copy(), self.t_act, max(1.2, float(dq) / np.radians(70.0)))
        self.pose_override = q

    def _pose_at(self, t):
        """포즈 시연 목표: 이전 목표 → 새 목표 최소 저크 보간."""
        mv = getattr(self, "_pose_move", None)
        if mv is None:
            return self.pose_override
        a, b, t0, T = mv
        u = min(max((t - t0) / T, 0.0), 1.0)
        sm = 10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5
        q = a + (b - a) * sm
        q[3:7] /= np.linalg.norm(q[3:7])
        return q

    def _plan_phase(self) -> float:
        return (self.t_plan * self.tempo / (self.act.period * self.period_scale)) % 1.0

    def _ref_derivs(self):
        """기준 궤적의 관절 속도·가속도 (중심 차분) → 제어기 피드포워드."""
        c = self.ctrl
        if self.pose_override is not None and getattr(self, "_pose_move", None) is not None:
            h = 0.02
            q0, qp, qm = self._pose_at(self.t_act), self._pose_at(self.t_act + h), self._pose_at(self.t_act - h)
            c.qvel_ref[:] = 0.0
            c.qacc_ref[:] = 0.0
            c.qvel_ref[c.hs_v] = (qp[c.hs_q] - qm[c.hs_q]) / (2 * h)
            c.qacc_ref[c.hs_v] = (qp[c.hs_q] - 2 * q0[c.hs_q] + qm[c.hs_q]) / (h * h)
            return
        if self.pose_override is not None or (self.bike is None and (self.act.kind == "skill" or len(self.frames_q) < 2)):
            c.qvel_ref[:] = 0.0
            c.qacc_ref[:] = 0.0
            return
        if self.bike is not None:
            vq, aq = self.bike.ref_derivs(self)
            c.qvel_ref[:] = 0.0
            c.qacc_ref[:] = 0.0
            c.qvel_ref[c.hs_v] = vq[c.hs_q]
            c.qacc_ref[c.hs_v] = aq[c.hs_q]
            if self.bike.cycle_ctrl:
                c.free_dir, c.free_dir_adj = self.bike.free_dir(self)
                c.free_dir_price = self.bike.price * self.bike.pedal_reg      # 값 단위 = 페달 반력 정규화 기준 (민감도가 pedal_reg 와 무관)
            return
        h = 0.02
        t0 = self.t_plan
        q0 = self._target()
        self.t_plan = t0 + h
        qp = self._target()
        self.t_plan = t0 - h                # 위상은 주기 (0→끝→0 왕복이 t=0 에서 대칭) → 음수도 그대로. 0 에서 자르면 t=0 의 속도·가속도가 틀림
        qm = self._target()
        self.t_plan = t0
        r = self.plan_rate                  # 계획 시계가 느려지면 실제 시간 기준 속도·가속도도 그만큼 작음
        c.qvel_ref[:] = 0.0
        c.qacc_ref[:] = 0.0
        c.qvel_ref[c.hs_v] = (qp[c.hs_q] - qm[c.hs_q]) / (2 * h) * r
        c.qacc_ref[c.hs_v] = (qp[c.hs_q] - 2 * q0[c.hs_q] + qm[c.hs_q]) / (h * h) * r * r

    def _stand_solve(self, act, quiet=False):
        """두 발로 선 동작의 키프레임 보정 (자세 정의는 골반을 세운 채 관절각만 적으므로 그대로 쓰면
        발이 기울거나 공중에 뜬 채 고정된다):
          (1) 몸 전체를 앞뒤로 기울여(루트 피치) 발바닥을 선 자세와 같은 각도로 — 바닥에 평평하게
          (2) 무게중심(기구 포함)이 발 중앙 위에 오도록 발목(정강이 기울기)·고관절(상체 숙임)을 양쪽 같이 조정
        실제 사람도 스쿼트·데드리프트에서 정강이를 앞으로, 상체를 숙여 무게중심을 발 중앙에 둔다."""
        m = self.m
        sd = self.scratch
        sides = ("_r", "_l")
        calc = [self.gm.body("calcn" + s) for s in sides]
        toes = [self.gm.body("toes" + s) for s in sides]
        ank = [m.jnt_qposadr[self.jid["ankle_angle" + s]] for s in sides]
        hip = [m.jnt_qposadr[self.jid["hip_flexion" + s]] for s in sides]
        jr_a = self.body.anat_range[self.jid["ankle_angle_r"]]
        jr_h = self.body.anat_range[self.jid["hip_flexion_r"]]

        def kin(q):
            sd.qpos[:] = q
            mujoco.mj_kinematics(m, sd)
            mujoco.mj_comPos(m, sd)

        def foot_pitch(q):
            kin(q)
            v = np.mean([sd.xpos[t] - sd.xpos[c] for c, t in zip(calc, toes)], axis=0)
            return float(np.arctan2(v[2], np.hypot(v[0], v[1])))

        pitch0 = foot_pitch(m.key_qpos[0]) - getattr(self, "heel_pitch", 0.0)   # 선 자세의 발 각도 = '평평' (뒤꿈치 받침이면 그만큼 앞으로)

        def rot_root(q, ang):
            qr = np.array([np.cos(ang / 2), np.sin(ang / 2), 0.0, 0.0])   # 월드 x(좌우) 축 회전 = 앞뒤 기울기
            out = q.copy()
            nq = np.zeros(4)
            mujoco.mju_mulQuat(nq, qr, q[3:7])
            out[3:7] = nq / np.linalg.norm(nq)
            return out

        def flatten(q):
            for _ in range(20):
                e = foot_pitch(q) - pitch0
                if abs(e) < 1e-4:
                    break
                g = (foot_pitch(rot_root(q, 1e-3)) - foot_pitch(q)) / 1e-3
                q = rot_root(q, -e / (g if abs(g) > 1e-6 else 1.0))
            return q

        def com_off(q):
            kin(q)
            sp = np.mean([self.support_center(s, sd) for s in act.supports], axis=0)
            return float((sd.subtree_com[self.gm.root_body] - sp)[1]) - getattr(self, "com_shift", 0.0)   # 앞뒤 (+ = 뒤꿈치 쪽), 기법의 균형점

        def apply(q, da, dh):
            q = q.copy()
            q[ank] = np.clip(q[ank] + da, jr_a[0] + 0.02, jr_a[1] - 0.02)
            q[hip] = np.clip(q[hip] + dh, jr_h[0] + 0.02, jr_h[1] - 0.02)
            return flatten(self.ctrl.consistent(q))

        new_frames, worst, tilt = [], 0.0, 0.0
        for q0 in self.frames_q:
            x = np.zeros(2)                               # (발목, 고관절) 보정량 rad
            q = apply(q0, 0, 0)
            for _ in range(15):
                e = com_off(q)
                if abs(e) < 0.004:
                    break
                J = np.array([(com_off(apply(q0, x[0] + 0.01, x[1])) - e) / 0.01,
                              (com_off(apply(q0, x[0], x[1] + 0.01)) - e) / 0.01])
                step = -J * e / max(J @ J, 1e-6)
                x = x + np.clip(0.8 * step, -0.15, 0.15)
                x = np.clip(x, -0.6, 0.6)
                q = apply(q0, x[0], x[1])
            worst = max(worst, abs(com_off(q)))
            kin(q)
            new_frames.append(q)
        self.frames_q = new_frames
        self.stand_fix = worst
        if not quiet:
            self.log(f"선 자세 보정 (발바닥 평평 + 무게중심 발 중앙): 최대 오프셋 {worst*100:.1f} cm")

    def _prebalance(self, act):
        """키프레임마다 균형 관절을 가우스-뉴턴으로 조정해, 설계된 몸 방향(루트 쿼터니언)에서
        무게중심의 수평 위치가 지지 중심과 일치하게 만든다."""
        m = self.m
        sd = self.scratch
        sups = list(act.supports)
        hang = act.prop in ("bar", "pole")
        if sups[0].startswith("foot"):
            cand = [f"ankle_angle{s[-2:]}" for s in sups] + ["hip_flexion_r", "hip_flexion_l", "flex_extension",
                                                            "shoulder_elv_r", "shoulder_elv_l"]
        elif hang:
            cand = ["shoulder_elv_r", "shoulder_elv_l", "hip_flexion_r", "hip_flexion_l"]
        else:
            cand = ["shoulder_elv_r", "shoulder_elv_l", "hip_flexion_r", "hip_flexion_l", "flex_extension"]
        idx = [m.jnt_qposadr[self.jid[n]] for n in cand if n in self.jid]
        jids = [self.jid[n] for n in cand if n in self.jid]

        def offset(q):
            sd.qpos[:] = q
            mujoco.mj_kinematics(m, sd)
            mujoco.mj_comPos(m, sd)
            sp = np.mean([self.support_center(s, sd) for s in sups], axis=0)
            return (sd.subtree_com[self.gm.root_body] - sp)[:2]

        new_frames = []
        worst = 0.0
        for q in self.frames_q:
            q = q.copy()
            q_orig = q.copy()
            for _ in range(30):
                e = offset(q)
                if np.linalg.norm(e) < 0.004:
                    break
                Jc = np.zeros((2, len(idx)))
                for k, qa in enumerate(idx):
                    qq = q.copy(); qq[qa] += 0.01
                    Jc[:, k] = (offset(qq) - e) / 0.01
                dq = -Jc.T @ np.linalg.solve(Jc @ Jc.T + 1e-4 * np.eye(2), e)
                for k, (qa, j) in enumerate(zip(idx, jids)):
                    v = np.clip(q[qa] + 0.7 * dq[k], q_orig[qa] - np.radians(45), q_orig[qa] + np.radians(45))
                    if m.jnt_limited[j]:
                        v = np.clip(v, self.body.anat_range[j, 0] + 0.02, self.body.anat_range[j, 1] - 0.02)
                    q[qa] = v
                q = self.ctrl.consistent(q)
            worst = max(worst, float(np.linalg.norm(offset(q))))
            new_frames.append(q)
        self.frames_q = new_frames
        self.log(f"사전 균형: 무게중심-지지점 수평 오프셋 최대 {worst*100:.1f} cm")

    def _balance(self):
        """균형 반사: 지지점(손/발) 기준 무게중심 수평 오차를 지정 관절로 보정 (가우스-뉴턴)."""
        if (not self.balance_reflex or not self.active_supports or not self.act.reflex
                or "back" in self.active_supports or "seat" in self.active_supports):
            self.bal_dq[:] = 0
            self.balance_offset[:] = 0
            return
        m, d = self.m, self.d
        sup_pos = np.mean([self.support_center(s) for s in self.active_supports], axis=0)
        com = d.subtree_com[self.gm.root_body]
        off = (com - sup_pos)[:2]
        self.balance_offset[:2] = off
        # 바닥 지지(발/평행봉)만 균형이 필요. 매달리기는 진자처럼 자연 안정
        if self.act.prop in ("bar", "rings", "pole"):
            self.bal_dq[:] = 0
            return
        cand = [n for n in ("ankle_angle_r", "ankle_angle_l", "hip_flexion_r", "hip_flexion_l", "flex_extension",
                             "shoulder_elv_r", "shoulder_elv_l", "flexion_r", "flexion_l")]
        # 지지 body 기준 COM 의 관절 미분 (유한차분, 지지 body 좌표계)
        sd = self.scratch
        b0 = self.gm.support_body[self.active_supports[0]]

        def rel_com(q):
            sd.qpos[:] = q
            mujoco.mj_kinematics(m, sd)
            mujoco.mj_comPos(m, sd)
            Rb = sd.xmat[b0].reshape(3, 3)
            sp = np.mean([self.support_center(s, sd) for s in self.active_supports], axis=0)
            # 지지 body 의 실제 월드 자세로 되돌린 상대 COM (수평)
            rel = Rb.T @ (sd.subtree_com[self.gm.root_body] - sp)
            return d.xmat[b0].reshape(3, 3) @ rel

        base = rel_com(d.qpos)
        cols, qadrs = [], []
        eps = 0.02
        for n in cand:
            j = self.jid.get(n)
            if j is None:
                continue
            qa = m.jnt_qposadr[j]
            if qa not in self.driven_q and n not in ("ankle_angle_r", "ankle_angle_l"):
                continue
            q = d.qpos.copy(); q[qa] += eps
            cols.append((rel_com(q) - base)[:2] / eps)
            qadrs.append(qa)
        if not cols:
            return
        Jc = np.array(cols).T  # 2 x k
        self.bal_int = np.clip(self.bal_int + off * 0.01, -0.1, 0.1)
        err = off + 0.5 * self.bal_int
        dq = -Jc.T @ np.linalg.solve(Jc @ Jc.T + 1e-3 * np.eye(2), err) * self.balance_gain
        self.bal_dq[:] = 0
        self.bal_dq[qadrs] = np.clip(dq, -0.26, 0.26)

    def support_center(self, s: str, d=None) -> np.ndarray:
        """지지 압력 중심 기준점: 발 = 뒤꿈치~발가락 중간, 손 = 손바닥."""
        d = d or self.d
        p = d.xpos[self.gm.support_body[s]]
        if s.startswith("foot"):
            toes = self.gm.body("toes" + s[-2:])
            return 0.5 * (p + d.xpos[toes])
        return p.copy()

    def _sync_supports(self):
        self.ctrl.supports = [(self.gm.support_body[s], "weld" if self.sup_kind[s] == "contact" else self.sup_kind[s])
                              for s in self.active_supports]
        # 한쪽 방향 지지: 발은 바닥을 밀기만 (수직 반력 ≥ 0) — 용접 구속이라 계획이 '바닥을 당기는' 힘을 고를 수 있었음
        self.ctrl.unilateral = {self.gm.support_body[s] for s in self.active_supports if s.startswith("foot")}
        # 발바닥 네 모서리 (종골 좌표): 뒤꿈치 안·밖, 발볼(발가락 관절) 안·밖 — 압력중심이 이 안에만
        self.ctrl.foot_corners = {}
        if self.foot_cop:
            for s in self.active_supports:
                if s.startswith("foot"):
                    # 접촉 발 = 실제 충돌 형상 기준, 용접 발 = 예전 값 (foot_corners_local)
                    self.ctrl.foot_corners[self.gm.support_body[s]] = self.foot_corners_local(s)
            if self.bench_cop and getattr(self, "act", None) is not None and self.act.prop == "bench":
                # 벤치에 누움: 등(몸통)·엉덩이(골반 뒷면)가 벤치를 밀기만 (몸통·골반 좌표: x 앞, y 위, z 옆).
                # 6 축 용접이면 계획이 벤치를 '당겨' 몸을 붙들고 비트는 힘을 씀 (실제로는 마찰 안에서 미는 힘뿐)
                for s, pts in (("back", [np.array([-0.09, y_, z_]) for y_ in (0.05, 0.30) for z_ in (-0.08, 0.08)]),
                               ("seat", [np.array([-0.10, y_, z_]) for y_ in (-0.10, 0.0) for z_ in (-0.08, 0.08)])):
                    if s in self.active_supports:
                        b = self.gm.support_body[s]
                        self.ctrl.unilateral.add(b)
                        self.ctrl.foot_corners[b] = pts
            elif (self.seat_cop or (self.cable_seat_cop and getattr(self, "bike", None) is None)) and "seat" in self.active_supports:
                # 안장·의자: 좌골결절 근처 네 점이 밀기만 (골반 좌표: x 앞, y 위, z 옆) — 6 축 용접이면 계획이 안장을 당기고 비트는 힘을 씀
                b = self.gm.support_body["seat"]
                self.ctrl.unilateral.add(b)
                self.ctrl.foot_corners[b] = [np.array([x_, -0.15, z_]) for x_ in (-0.12, -0.02) for z_ in (-0.07, 0.07)]
        self.ctrl.support_reg = {}
        if getattr(self, "bike", None) is not None:
            if "seat" in self.active_supports:
                self.ctrl.support_reg[self.gm.support_body["seat"]] = self.bike_dev.seat_reg
            for s_ in ("r", "l"):
                self.ctrl.support_reg[self.gm.body("calcn_" + s_)] = self.bike_dev.pedal_reg
        self.ctrl.support_tan = [self.foot_tan_reg if s.startswith("foot") else
                                 (self.bike_dev.hand_reg if s.startswith("hand") and getattr(self, "bike", None) is not None else 1.0)
                                 for s in self.active_supports]
        if getattr(self, "bike", None) is not None:
            for s in ("r", "l"):
                pts = self.bike_dev.pedal_points(self, s)
                for p1, _ in (pts if self.bike_dev.pedal_axle else pts[:1]):      # 발볼 안·밖 두 점 (페달 축) 또는 발볼 한 점
                    self.ctrl.supports.append((self.gm.body("calcn_" + s), "pedal", self.gm.bike_pedal[s], p1.copy()))
                    self.ctrl.support_tan.append(1.0)

    def foot_corners_local(self, s: str) -> list:
        """발바닥 네 모서리 (종골 좌표): 뒤꿈치 안·밖, 발볼(발가락 관절) 안·밖. 접촉 발은 실제 충돌 형상(_sole_corners).
        용접 발은 예전 값 (뒤꿈치가 실제 접촉보다 뒤 — 용접이 받쳐 주니 계획 여유로 남겨 둠, 바꾸면 백스쿼트 50 kg 2 → 1 회)."""
        if self.sup_kind.get(s) == "contact":
            return self._sole_corners(self.gm.support_body[s])
        toe = self.m.body_pos[self.gm.body("toes" + s[-2:])]
        lat = np.array([0.0, 0.0, 0.04])
        heel = np.array([-0.02, -0.03, 0.0])
        return [heel + lat, heel - lat, toe + lat * 1.2, toe - lat * 1.2]

    def weld(self, s: str, pos=None, quat=None):
        """풀었던 발(손)을 다시 바닥에 고정 (용접). pos·quat 를 주면 그 자리·자세로 (구속이 발을 그쪽으로 당김), 아니면 지금 그대로."""
        if s in self.active_supports:
            return
        m, d = self.m, self.d
        b = self.gm.support_body[s]
        mid = self.gm.support_mocap[s]
        d.mocap_pos[mid] = d.xpos[b] if pos is None else pos
        d.mocap_quat[mid] = d.xquat[b] if quat is None else quat
        e = self.gm.support_eq[s]
        m.eq_data[e, 0:6] = 0.0
        m.eq_data[e, 6:10] = [1, 0, 0, 0]
        m.eq_data[e, 10] = 1.0
        self.sup_kind[s] = "weld"
        self.sup_eq[s] = e
        d.eq_active[e] = 1
        self.active_supports.append(s)
        self._sync_supports()

    def release(self, s: str):
        if s in self.active_supports:
            self.d.eq_active[self.sup_eq[s]] = 0
            self.active_supports.remove(s)
            self._sync_supports()
            self.log(f"{s} 놓음")

    def _support_forces(self):
        m, d = self.m, self.d
        self.balance_ratio = {}
        self.grip_load = {}
        self.sup_force_vec = {}
        self.pedal_force_vec = {}
        if d.nefc == 0:
            return
        eqmask = d.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY
        amax = self.phys.amax()
        gi = self.anat.group_index(GRIP_GROUP)
        for s in self.active_supports:
            if self.sup_kind.get(s) == "contact":
                self.sup_force_vec[s] = self._foot_contact_force(s)
                continue
            e = self.sup_eq[s]
            rows = np.where(eqmask & (d.efc_id == e))[0]
            if len(rows) < 3:
                continue
            f = d.efc_force[rows[:3]]
            self.sup_force_vec[s] = f.copy()
            # 발이 바닥을 '당기는지'는 용접 힘 + 같은 발의 바닥 접촉 힘(항상 미는 방향) 합으로 판정
            # (발바닥 접촉이 체중 일부를 받으면 용접 힘만 보면 음수로 보여도 실제로는 밀고 있음)
            if s in ("back", "seat") and self.bench_cop and self.act.prop == "bench" and f[2] < -0.05 * self.gm.total_mass * 9.81:
                self.unphys_pull += self.m.opt.timestep * self.ctrl_every   # 몸이 벤치를 끌어당김 (불가능)
            if s.startswith("foot") and f[2] + self._foot_contact_up(s) < -0.05 * self.gm.total_mass * 9.81:
                self.unphys_pull += self.m.opt.timestep * self.ctrl_every   # 발이 바닥을 끌어당김 (불가능)
            tq = d.efc_force[rows[3:6]] if len(rows) >= 6 else np.zeros(3)
            # 압력중심 기준점으로 모멘트 이동: τc = τo − (c − o) × f
            off = self.support_center(s) - d.xpos[self.gm.support_body[s]]
            tq = tq - np.cross(off, f)
            fn = abs(f[2]) + 1.0
            if s.startswith("hand"):
                side = 0 if s.endswith("_r") else 1
                mem = self.anat.members[gi]
                mem = mem[self.anat.side[mem] == side]
                F0 = self.m.actuator_gainprm[self.ctrl.mus[mem], 2]
                cap = 0.45 * float((F0 * amax[mem]).sum()) * self.effort
                self.grip_cap[s] = cap
                self.grip_load[s] = float(np.linalg.norm(f))
            self.support_torque[s] = float(np.linalg.norm(tq[:2]))
        # 자전거 페달-발 구속 힘 (지지 목록에는 없음): 관절 부하 추정(joints.py)이 다리 관절 아래 외력으로 씀.
        # 빠뜨리면 무릎·고관절 외력 성분이 '다리 무게뿐'으로 계산됨
        self.pedal_force_vec = {}
        if getattr(self, "bike", None) is not None:
            for sd_ in ("r", "l"):
                fsum = None
                for e in (self.gm.pedal_eq.get(sd_, -1), self.gm.pedal_eq2.get(sd_, -1)):     # 발볼 두 점 힘의 합
                    rows = np.where(eqmask & (d.efc_id == e))[0] if e >= 0 else []
                    if len(rows) >= 3:
                        fsum = d.efc_force[rows[:3]].copy() if fsum is None else fsum + d.efc_force[rows[:3]]
                if fsum is not None:
                    self.pedal_force_vec[self.gm.body("calcn_" + sd_)] = fsum
        self._zmp()

    def _sole_corners(self, b: int) -> list:
        """발바닥 네 모서리 (종골 좌표): 종골의 실제 충돌 형상에서 바닥 쪽(−y) 가장 낮은 표면 점들의 앞뒤·좌우 끝, 4 mm 안쪽.
        예전 손으로 넣은 값은 뒤꿈치가 실제 접촉보다 2.8 cm 뒤, 1 cm 아래라 계획이 '발이 없는 곳'에 압력중심을 둘 수 있었음."""
        cache = getattr(self, "_sole_cache", {})
        if b in cache:
            return cache[b]
        m = self.m
        pts = []
        for g in range(m.ngeom):
            if m.geom_bodyid[g] != b or not (m.geom_contype[g] or m.geom_conaffinity[g]):
                continue
            Rg = np.zeros(9); mujoco.mju_quat2Mat(Rg, m.geom_quat[g]); Rg = Rg.reshape(3, 3)
            gp, sz, ty = m.geom_pos[g], m.geom_size[g], m.geom_type[g]
            if ty == mujoco.mjtGeom.mjGEOM_CAPSULE:
                for u in np.linspace(-1, 1, 41):
                    c = gp + Rg[:, 2] * sz[1] * u
                    for a in np.linspace(0, 2 * np.pi, 24, endpoint=False):
                        pts.append(c + sz[0] * (np.cos(a) * Rg[:, 0] + np.sin(a) * Rg[:, 1]))
            elif ty in (mujoco.mjtGeom.mjGEOM_ELLIPSOID, mujoco.mjtGeom.mjGEOM_SPHERE):
                r3 = sz[:3] if ty == mujoco.mjtGeom.mjGEOM_ELLIPSOID else np.full(3, sz[0])
                for a in np.linspace(0, 2 * np.pi, 36, endpoint=False):
                    for e in np.linspace(-np.pi / 2, np.pi / 2, 19):
                        pts.append(gp + Rg @ (r3 * np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])))
        pts = np.array(pts)
        if not len(pts):
            out = [np.array([0.0, -0.02, 0.03]), np.array([0.0, -0.02, -0.03]), np.array([0.17, -0.02, 0.03]), np.array([0.17, -0.02, -0.03])]
        else:
            ymin = pts[:, 1].min()
            sole = pts[pts[:, 1] < ymin + 0.004]
            inset = float(os.environ.get("MG_SOLE_INSET", "0.02"))   # 2 cm 안쪽: 끝(4 mm)에 압력중심을 두면 작은 오차에도 발이 들려 넘어짐 (기능적 지지면 ≈ 발의 60–70 %)
            x0, x1 = sole[:, 0].min() + inset, sole[:, 0].max() - inset
            z0, z1 = sole[:, 2].min() + inset, sole[:, 2].max() - inset
            y = float(ymin)
            out = [np.array([x0, y, z1]), np.array([x0, y, z0]), np.array([x1, y, z1]), np.array([x1, y, z0])]
        cache[b] = out
        self._sole_cache = cache
        return out

    def _foot_contact_force(self, s: str) -> np.ndarray:
        """발(종골·발가락·거골)이 바닥에서 받는 접촉 힘 합 (월드 N, 몸이 받는 방향)."""
        m, d = self.m, self.d
        side = s[-2:]
        feet = {self.gm.body(n + side) for n in ("calcn", "toes", "talus") if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n + side) >= 0}
        F = np.zeros(3)
        f6 = np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if b2 in feet and b1 == 0:
                sgn = 1.0                                    # geom1(바닥) 이 geom2(발) 에 주는 힘
            elif b1 in feet and b2 == 0:
                sgn = -1.0
            else:
                continue
            mujoco.mj_contactForce(m, d, i, f6)
            F += sgn * (c.frame.reshape(3, 3).T @ f6[:3])
        return F

    def _foot_contact_up(self, s: str) -> float:
        """지지 발(뒤꿈치·발가락 하위 트리)의 바닥 접촉 수직 반력 합 (N, 위 방향)."""
        m, d = self.m, self.d
        side = s[-2:]
        feet = {self.gm.body(n + side) for n in ("calcn", "toes", "talus") if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n + side) >= 0}
        up = 0.0
        f6 = np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if (b1 in feet and b2 == 0) or (b2 in feet and b1 == 0):
                mujoco.mj_contactForce(m, d, i, f6)
                up += abs(f6[0] * c.frame[2])          # 법선 힘(항상 밀어냄)의 수직 성분
        return up

    def _zmp(self):
        """ZMP(영모멘트점)가 지지 다각형(손/발 영역의 볼록 껍질) 안에 있는지로 균형 판정."""
        d = self.d
        welds = [s for s in self.active_supports if self.sup_kind.get(s) in ("weld", "contact")]
        if not welds or "back" in self.active_supports or "seat" in self.active_supports:   # 벤치·의자에 앉거나 누우면 넘어질 일이 없음
            self.zmp = None
            return
        com = d.subtree_com[self.gm.root_body]
        v = d.subtree_linvel[self.gm.root_body].copy()
        dt = self.m.opt.timestep * self.ctrl_every
        acc = (v - self._prev_comvel) / dt if self._prev_comvel is not None else np.zeros(3)
        self._prev_comvel = v
        self._com_acc = 0.8 * self._com_acc + 0.2 * acc          # 저역 통과
        g = 9.81 * self.gravity_scale
        pts = np.array([self.support_center(s)[:2] for s in welds])
        zground = float(np.mean([self.support_center(s)[2] for s in welds]))
        h = max(0.05, com[2] - zground)
        zmp = com[:2] - h / max(g + self._com_acc[2], 1.0) * self._com_acc[:2]
        self.zmp_est = np.array([zmp[0], zmp[1], zground])          # 예전 추정 (무게중심 가속도만 — 다른 외력 모름)
        cop = self._root_cop(welds)
        if cop is not None and os.environ.get("MG_ZMPEST") != "1":
            zmp = cop                                                # 실제 압력중심 (지지 구속·접촉이 몸에 준 힘의 합)
        self.zmp = np.array([zmp[0], zmp[1], zground])
        lim = np.mean([self.cop_limit_hand if s.startswith("hand") else self.cop_limit_foot for s in welds])
        dist = _dist_to_hull(zmp, pts)
        self.balance_ratio = {"ZMP": float(dist / lim)}

    def _evaluate(self, dt):
        q = self.d.qpos
        tgt = self.ctrl.q_target
        if len(self.driven_q):
            e = np.degrees(np.abs(q[self.driven_q] - tgt[self.driven_q]))
            if self.act.kind == "skill" and self.root_target:
                # 기술은 몸 전체 방향도 중요 (예: 프론트 레버는 몸이 수평이어야 함) → 관절 3개 분 가중
                v = np.zeros(3)
                mujoco.mju_subQuat(v, self.root_target[0], q[3:7])
                self.body_err = float(np.degrees(np.linalg.norm(v[:2]) if self.act.prop != "pole" else np.linalg.norm(v)))
                e = np.concatenate([e, np.full(3, self.body_err)])
            self.pose_err = float(np.sqrt(np.mean(e**2)))
        if len(getattr(self, "hand_q", ())):
            self.hand_err = float(np.sqrt(np.mean(np.degrees(q[self.hand_q] - tgt[self.hand_q]) ** 2)))
        balance_ok = all(r < 1.0 for r in self.balance_ratio.values()) if self.balance_ratio else True
        # 관절 가동범위 끝(인대)에 체중을 싣고 버티는 것은 반칙
        self.limit_load = 0.0
        self.limit_joint = ""
        d = self.d
        if self.limit_check and self.lig is not None:
            # 인대에 기대 버팀 = 해부학적 끝을 넘어 걸린 인대 토크 (예전: 각도 한계 구속 반력)
            t, nm, _ = self.lig.worst(exempt=[j for j in self.lig.jids if j in self.limit_exempt or int(self.m.jnt_dofadr[j]) in self.light_dofs])
            self.limit_load, self.limit_joint = t, nm
        if self.limit_check and d.nefc:
            lm = np.where(d.efc_type == mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT)[0]
            for r in lm:
                j = int(d.efc_id[r])
                if int(self.m.jnt_dofadr[j]) in self.light_dofs or j in self.limit_exempt:
                    continue
                if abs(d.efc_force[r]) > self.limit_load:
                    self.limit_load = float(abs(d.efc_force[r]))
                    self.limit_joint = mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
        limit_ok = self.limit_load < self.limit_max
        good = self.pose_err < self.act.tol_deg and balance_ok and limit_ok
        if self.act.kind == "skill":
            if good:
                self.hold_time += dt
                self.fail_time = 0.0
            else:
                self.fail_time += dt
                if self.fail_time > 0.4:
                    self.hold_time = 0.0
            self.best_hold = max(self.best_hold, self.hold_time)
            self.status = "버티는 중" if good else ("균형 상실" if not balance_ok else ("관절 한계에 기댐" if not limit_ok else "자세 무너짐"))
            if self.hold_time >= self.act.hold and not self.result:
                if self.assist <= 0.001 and not self.phys.god_mode:
                    self.result = "성공"
                    prev = self.phys.cleared.get(self.act.key, 0)
                    self.phys.cleared[self.act.key] = max(prev, self.hold_time)
                    self.log(f"★ {self.act.name} 성공! ({self.hold_time:.1f}s)")
                else:
                    self.result = "보조 성공"
                    self.log(f"{self.act.name}: 보조/치트 사용 → 기록 안 됨")
        else:
            # 반복 진행도: 첫 키프레임 → 가장 먼 키프레임 투영
            if len(self.frames_q) >= 2 and len(self.driven_q):
                a = self.frames_q[0][self.driven_q]
                b = self.frames_q[len(self.frames_q) // 2 if len(self.frames_q) > 2 else 1][self.driven_q]
                if len(self.frames_q) > 2:
                    b = self.frames_q[-1][self.driven_q]
                v = b - a
                self.progress = float(np.clip((q[self.driven_q] - a) @ v / max(v @ v, 1e-9), -0.2, 1.2))
                self._grind(tgt[self.driven_q] - a, v, dt)
                if self.rep_state == 0 and self.progress > 0.8 and balance_ok:
                    self.rep_state = 1
                elif self.rep_state == 1 and self.progress < 0.2:
                    self.rep_state = 0
                    self.reps += 1
                    best = self.phys.best_reps.get(self.act.key, 0)
                    if self.assist <= 0.001 and not self.phys.god_mode and self.reps > best:
                        self.phys.best_reps[self.act.key] = self.reps
                    self.log(f"{self.act.name} {self.reps}회")
            self.status = "좋음" if good else ("균형 상실" if not balance_ok else ("관절 한계에 기댐" if not limit_ok else "힘 부족/자세 오차"))

    def _task_ref(self, tgt, dt):
        """과제 공간 목표: 목표 자세의 무게중심 높이(발 기준), 그 속도·가속(제어 틱 차분, 평활). 두 발로 서는 반복 운동만."""
        c = self.ctrl
        if (not self.task_space or self.act.key not in self.task_acts or self.act.kind == "skill"
                or set(self.act.supports) != {"foot_r", "foot_l"} or self.bike is not None):
            c.task = None
            c.task_h = None
            return
        sd = self.scratch
        sd.qpos[:] = tgt
        mujoco.mj_kinematics(self.m, sd)
        mujoco.mj_comPos(self.m, sd)
        feet = [self.gm.support_body[s] for s in ("foot_r", "foot_l")]
        # 목표 자세는 루트(골반) 자세를 추종하지 않아 발이 기울어 있을 수 있음 → 목표 자세의 양발 네 점(뒤꿈치·발가락)을
        # 지금 실제 발 네 점에 강체 정합(Kabsch)해서 목표 무게중심을 옮김 (월드 좌표로 바로 빼면 발 기울기 5° 가 수평 7 cm 오차로 보임)
        pts = feet + [self.gm.body("toes_r"), self.gm.body("toes_l")]
        P = np.array([sd.xpos[b] for b in pts]); Q = np.array([self.d.xpos[b] for b in pts])
        pc, qc = P.mean(0), Q.mean(0)
        U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
        Dm = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
        Ra = Vt.T @ Dm @ U.T                       # 목표 자세 발 → 실제 발 회전
        sup_t = np.mean([self.support_center(s, sd) for s in ("foot_r", "foot_l")], axis=0)
        com_t = sd.subtree_com[self.gm.root_body]
        rel = Ra @ (com_t - sup_t)
        z = float((Ra @ (com_t - np.mean([sd.xpos[b] for b in feet], axis=0)))[2])   # 제어기와 같은 기준 (발 body 원점)
        if self._task_z is None:
            self._task_z, self._task_v = z, 0.0
        v = (z - self._task_z) / max(dt, 1e-6)
        a = (v - self._task_v) / max(dt, 1e-6)
        self._task_vf += (v - self._task_vf) * 0.5
        self._task_af += (a - self._task_af) * 0.2
        self._task_z, self._task_v = z, v
        if not len(c.task_dofs):
            names = [n + s for n in self.task_joints for s in ("_r", "_l")]
            dofs = [int(self.m.jnt_dofadr[self.jid[n]]) for n in names if n in self.jid]
            col = {int(v_): i for i, v_ in enumerate(c.ind)}
            c.task_dofs = np.array([col[d_] for d_ in dofs if d_ in col], int)
        c.task = (z, self._task_vf, self._task_af * self.task_ff, feet)
        if self.task_h:
            ref = rel[:2].copy()
            sup = np.mean([self.support_center(s) for s in ("foot_r", "foot_l")], axis=0)[:2]
            if not len(c.task_h_dofs):
                names = [n + s_ for n in self.task_h_joints for s_ in ("_r", "_l")]
                dofs = [int(self.m.jnt_dofadr[self.jid[n]]) for n in names if n in self.jid]
                col = {int(v_): i for i, v_ in enumerate(c.ind)}
                c.task_h_dofs = np.array([col[d_] for d_ in dofs if d_ in col], int)
            c.task_h = (ref, sup)
        else:
            c.task_h = None

    def _grind(self, dtgt, v, dt):
        """계획 시계 속도: 움직이는 방향으로 몸이 계획보다 뒤처진 만큼 늦춤 (GRIND_*). 오래 거의 멈추면 실패."""
        if (not self.grind or self.act.key not in self.grind_acts or self.bike is not None
                or self.pose_override is not None or self.gave_up):
            self.plan_rate = 1.0
            return
        p_plan = float(dtgt @ v / max(v @ v, 1e-9))
        out = self._plan_phase() < 0.5                       # 앞 절반: 진행도 증가 (0 → 끝), 뒤 절반: 감소
        lag = (p_plan - self.progress) if out else (self.progress - p_plan)
        x = float(np.clip((lag - GRIND_LAG[0]) / (GRIND_LAG[1] - GRIND_LAG[0]), 0.0, 1.0))
        # 근력 부족: 움직이는 관절에서 제어기가 필요한 토크를 다 못 냄 (결손) → 사람처럼 느려짐 (힘-속도)
        if len(self.driven_v):
            dd = float(np.max(np.abs(self.ctrl.deficit[self.driven_v])))
            x = max(x, float(np.clip((dd - GRIND_DEF[0]) / (GRIND_DEF[1] - GRIND_DEF[0]), 0.0, 1.0)))
        r = 1.0 - (1.0 - GRIND_RMIN) * x
        self.plan_rate += (r - self.plan_rate) * min(1.0, dt / 0.1)
        if self.plan_rate < 0.35 and self.t_act > 1.0 and not self.phys.god_mode:
            self._stall_t += dt
            if self._stall_t > STALL_T and not self.result:
                self.gave_up = True
                self.result = "실패 (끝까지 못 올림)"
                self.log("버티다 멈춤 — 끝까지 올리지 못해 세트 실패")
        else:
            self._stall_t = max(0.0, self._stall_t - dt)

    def _tip_check(self, dt):
        """발은 바닥을 당길 수 없음: 두 발로만 선 몸의 실제 압력중심(_true_cop_ratio)이 발 밖으로 크게(1.5 배) 0.2 초 넘게 나가 있으면
        발 용접이 바닥을 '당겨' 몸을 붙잡고 있는 것 → 실제처럼 발 구속을 풀어 넘어지게 둠 (판정이 아니라 물리; 포즈 시연 중에도).
        예전에는 이 경우에도 발이 붙어 있어, 손을 옆에서 200 N 으로 밀면 ZMP 26 배에도 몸이 서 있고 힘이 전부 어깨로 갔음."""
        if not self.fall_physics or self.phys.god_mode or self.t_act < 0.5:
            return
        sup = self.active_supports
        if not sup or not all(s_.startswith("foot") for s_ in sup) or self.bike is not None \
                or any(self.sup_kind.get(s_) == "contact" for s_ in sup):     # 접촉 발: 넘어짐은 물리가 (규칙 불필요)
            self._tip_t = 0.0
            return
        zr = self._true_cop_ratio(sup)
        self.cop_ratio = zr
        self._tip_t = getattr(self, "_tip_t", 0.0) + dt if zr > TIP_ZMP else 0.0
        if self._tip_t > TIP_T:
            self.log("균형을 잃고 넘어짐 (" + (f"실제 압력중심이 발 밖 {zr:.1f} 배" if zr < 90 else "발이 바닥에서 들림") + ") — 발이 바닥을 붙잡을 수 없음")
            for s_ in list(sup):
                self.release(s_)
            # 힘을 빼지 않음(gave_up 아님): 넘어지는 사람은 반사적으로 몸을 굳혀 버팀 (보호 동시수축). 힘을 빼면 어깨 압박이
            # 줄어(906 N → 테두리 저항 ~320 N) 바닥을 짚는 순간 빠졌음
            self.result = self.result or "실패 (균형 잃고 넘어짐)"
            self._tip_t = 0.0

    def _root_cop(self, sup):
        """실제 압력중심 (월드 xy) — 바깥 지지 합력·합모멘트(qfrc_constraint[0:6])가 지지면 높이와 만나는 점. 지지가 거의 안 눌리면 None."""
        d = self.d
        root = self.gm.root_body
        qc = d.qfrc_constraint[:6]
        F = qc[:3]
        M = d.xmat[root].reshape(3, 3) @ qc[3:6]
        pts = np.array([self.support_center(s_) for s_ in sup])
        if np.ptp(pts[:, 2]) > 0.05:
            return None                                  # 지지 높이가 다르면(푸시업: 평행봉 손 + 바닥 발) 한 평면 교점이 안 맞음 → 추정 사용
        o = pts.mean(axis=0)
        Mo = M + np.cross(d.xpos[root] - o, F)
        if F[2] < 0.05 * self.gm.total_mass * 9.81 * max(self.gravity_scale, 0.1):
            return None
        return np.array([o[0] - Mo[1] / F[2], o[1] + Mo[0] / F[2]])

    def _true_cop_ratio(self, sup):
        """실제 압력중심: 바깥 지지(바닥 접촉 + 발 구속 용접)가 몸에 준 힘을 루트(골반 자유 관절)에서 본 합력·합모멘트
        (qfrc_constraint[0:6] — 관절 한계·결합 같은 몸 안 구속은 루트에 0) → 그 합력이 바닥면과 만나는 점.
        ZMP 추정(무게중심 가속도만)과 달리 손을 미는 힘 같은 다른 외력이 있을 때도 맞고, 용접이 바닥을 '당기는' 몫도 들어감
        (cfrc_ext 는 접촉만 있어 늘 발 안으로 나왔음). 비율 = 지지 다각형 밖 거리 ÷ 발 허용 반경."""
        m, d = self.m, self.d
        root = self.gm.root_body
        qc = d.qfrc_constraint[:6]
        F = qc[:3].copy()                                       # 월드 좌표 힘
        R = d.xmat[root].reshape(3, 3)
        M = R @ qc[3:6]                                         # 자유 관절 회전 자유도 = 루트 몸 좌표 토크 → 월드
        pr = d.xpos[root]
        pts = np.array([self.support_center(s_) for s_ in sup])
        o = pts.mean(axis=0)
        Mo = M + np.cross(pr - o, F)
        if F[2] < 0.05 * self.gm.total_mass * 9.81:
            return 99.0
        cop = np.array([o[0] - Mo[1] / F[2], o[1] + Mo[0] / F[2]])
        self.cop = np.array([cop[0], cop[1], o[2]])
        return float(_dist_to_hull(cop, pts[:, :2]) / self.cop_limit_foot)

    def _collapse_check(self, dt):
        """넘어짐·자세 붕괴 감지: 균형(ZMP)이 지지면 밖으로 크게(2.5배) 나가거나 자세 오차가 60° 넘는 상태가 1초 이상이면
        세트 실패로 보고 힘을 뺌 (자세 오차 기준 60°). 실제 사람은 실패하면 버티기를 멈춤 — 안 그러면 넘어진 채 최대 힘으로 버둥거려
        대사 ~5 kW·머리 아래로 블랙아웃까지 감."""
        if not self.collapse_detect or self.gave_up or self.phys.god_mode or self.t_act < 1.0 or self.pose_override is not None:
            return                       # 포즈 시연 중에는 세트가 아니라 판정·넘어짐 없음
        zr = self.balance_ratio.get("ZMP", 0.0) if self.balance_ratio else 0.0
        bad = zr > 2.5 or self.pose_err > 60.0      # 자세 오차 기준은 넉넉히 (컬처럼 빠른 동작의 지연을 붕괴로 오인하지 않게)
        self._collapse_t = self._collapse_t + dt if bad else max(0.0, self._collapse_t - 2 * dt)
        if self._collapse_t > 1.0:
            self.gave_up = True
            self.result = self.result or "실패 (자세 붕괴·넘어짐)"
            self.log("자세가 무너져 세트 실패 — 힘을 뺌")
            if self.fall_physics:
                # 실제로 넘어짐: 바닥(·평행봉 받침)을 짚은 손발 구속을 풀어 마찰·접촉만 남김. 매달리기(봉·링·기둥)는 손을 쥔 채 둠
                hang = self.act.prop in ("bar", "rings", "pole")
                for s_ in list(self.active_supports):
                    if s_.startswith("foot") or (s_.startswith("hand") and not hang):
                        self.release(s_)

    def _grip_check(self, dt):
        if not self.grip_failure or self.phys.god_mode or self.t_act < 0.3:
            return
        # 손에 든 기구: 필요한 악력(무게 × 손 가속도 포함) > 악력 한계가 0.3초 이상이면 떨어뜨림
        eq = self.body.equip
        held = eq["eq_hand_r"] + eq["eq_hand_l"]
        if self.equipment.cable is not None and not self.equipment.dropped:
            # 케이블 손잡이: 장력 반씩 > 악력 한계가 0.3초 이상이면 놓침
            amax = self.phys.amax()
            gi = self.anat.group_index(GRIP_GROUP)
            mem = self.anat.members[gi]
            need = 0.5 * self.equipment.cable_T
            over = False
            for side in (0, 1):
                ms = mem[self.anat.side[mem] == side]
                cap = 0.45 * float((self.m.actuator_gainprm[self.ctrl.mus[ms], 2] * amax[ms]).sum()) * self.effort
                self.grip_cap["eq_" + "rl"[side]] = cap
                self.grip_load["eq_" + "rl"[side]] = need
                over |= need > cap
            self._grip_eq_t = self._grip_eq_t + dt if over else 0.0
            if self._grip_eq_t > 0.3:
                self.equipment.drop(self, "악력 한계 (케이블)")
                self.result = self.result or "악력 실패"
        if held > 0 and not self.equipment.dropped:
            amax = self.phys.amax()
            gi = self.anat.group_index(GRIP_GROUP)
            over = False
            for side, sk in ((0, "eq_hand_r"), (1, "eq_hand_l")):
                mem = self.anat.members[gi]
                mem = mem[self.anat.side[mem] == side]
                cap = 0.45 * float((self.m.actuator_gainprm[self.ctrl.mus[mem], 2] * amax[mem]).sum()) * self.effort
                b = self.body.bid["att_" + sk]
                v = np.zeros(6)
                mujoco.mj_objectVelocity(self.m, self.d, mujoco.mjtObj.mjOBJ_BODY, b, v, 0)
                need = max(0.0, eq[sk] * (9.81 + abs(v[5]) * 3) - 0.5 * self.equipment.floor_F)   # 바닥이 받는 몫은 쥘 필요 없음
                self.grip_cap["eq_" + sk[-1]] = cap
                self.grip_load["eq_" + sk[-1]] = need
                over |= need > cap
            self._grip_eq_t = self._grip_eq_t + dt if over else 0.0
            if self._grip_eq_t > 0.3:
                self.equipment.drop(self, "악력 한계")
                self.result = self.result or "악력 실패"
        for s in list(self.active_supports):
            if not s.startswith("hand") or s not in self.grip_load:
                continue
            if self.act.prop not in ("bar", "rings", "pole"):
                continue
            # 봉·링: 한계를 0.3 초 넘게 넘어야 놓침 (손이 미끄러지는 데 시간이 걸림; 덤벨·케이블과 같은 기준).
            # 예전엔 순간값으로 판정해, 당기기 시작할 때 구속 반력이 한 틱 튀는 것(평균 ~500 N, 한계 ~1000 N)만으로 '악력 실패'가 났음
            over = self.grip_load[s] > self.grip_cap.get(s, 1e9)
            self._grip_bar_t[s] = self._grip_bar_t.get(s, 0.0) + dt if over else 0.0
            if self._grip_bar_t[s] > 0.3:
                self.d.eq_active[self.sup_eq[s]] = 0
                self.active_supports.remove(s)
                self._sync_supports()
                self.log(f"악력 한계! {s} 놓침 ({self.grip_load[s]:.0f}N > {self.grip_cap.get(s, 0):.0f}N)")
                self.result = self.result or "악력 실패"

    # ------------------------------------------------------------------
    def step_frame(self, wall_dt: float):
        """화면 한 프레임 동안 물리를 진행."""
        if self.paused:
            return
        m, d = self.m, self.d
        t0 = time.perf_counter()
        sim_dt = min(wall_dt, 1 / 30) * self.slowmo
        n = max(1, int(round(sim_dt / m.opt.timestep)))
        self._run_steps(n)
        el = time.perf_counter() - t0
        self.step_ms = el * 1000
        self.rt_factor = (n * m.opt.timestep) / max(el, 1e-6)

    def single_step(self, n=1):
        self._run_steps(n)

    def _run_steps(self, n):
        m, d = self.m, self.d
        m.opt.gravity[2] = -9.81 * self.gravity_scale
        for _ in range(n):
            k = int(round(d.time / m.opt.timestep))
            if k % self.ctrl_every == 0:
                dtc = m.opt.timestep * self.ctrl_every
                if k % (self.ctrl_every * 5) == 0:
                    self._balance()
                tgt = self._target() + self.bal_dq
                if self.stepper.state != "idle":
                    tgt = self.stepper.modify(tgt)
                self.ctrl.set_target(tgt)
                self._ref_derivs()
                self.stepper.ref(self.ctrl)
                self._task_ref(tgt, dtc)
                self.stepper.com_task(self.ctrl)
                self.target_qpos = self.ctrl.q_target.copy()
                self.ctrl.amax = self.phys.amax() * self.effort * (0.25 if self.gave_up else 1.0)
                # 보조 밴드: 몸통에 위로 당기는 힘
                d.xfrc_applied[:] = 0
                if self.assist > 0:
                    tb = self.gm.body("torso")
                    d.xfrc_applied[tb, 2] = self.assist * self.gm.total_mass * 9.81 * self.gravity_scale
                if self.bike is not None:
                    self.bike.brake(self)                  # 에르고미터 브레이크 토크 (제어기 계획에도 들어감)
                self.equipment._cab_applied = np.zeros((2, 3))   # 위에서 외력을 0 으로 지웠으니 다시 넣음
                self.equipment.cable_apply(self)          # 케이블 머신 장력 (손에 외력, 물리 스텝마다 갱신)
                self.equipment._floor_applied = np.zeros((2, 3))
                self.equipment.floor_apply(self)          # 원판-바닥 반력 (계획에 외력으로 들어감)
                if self.policy is not None:
                    # 학습된 신경망이 운동 신경(근육 흥분도)을 직접 출력 — 피로·부상 상한(amax)은 몸이 정함
                    u = np.asarray(self.policy(self), float)
                    d.ctrl[:] = 0
                    d.ctrl[self.ctrl.mus] = np.minimum(np.clip(u, 0, 1), self.ctrl.amax)
                else:
                    if self.equipment.cable is not None:
                        self.ctrl.added_mass = self.equipment.plan_view(self)   # 계획: 정적 장력 + 스택 관성
                        d.ctrl[:] = self.ctrl.compute(d)
                        self.ctrl.added_mass = []
                        self.equipment.cable_apply(self)                         # 물리: 실제 장력
                    else:
                        d.ctrl[:] = self.ctrl.compute(d)
                    if self.record_teacher:
                        from .learn import observe
                        X, Y, net, beta, rng = self._teacher_log
                        ob = observe(self)
                        X.append(ob)
                        Y.append(d.ctrl[self.ctrl.mus].copy())
                        if net is not None and rng.random() < beta:
                            d.ctrl[self.ctrl.mus] = np.minimum(net.forward(ob[None])[0], self.ctrl.amax)
                ans = self.h.ans
                if self.tremor_on and ans.tremor > 0:
                    mu = self.ctrl.mus
                    d.ctrl[mu] = np.clip(d.ctrl[mu] * (1 + self._trem_rng.normal(0, ans.tremor, len(mu))), 0, 1)
                # 긴장도: 자세 오차 + 어려운 기술 (교감신경 입력)
                ans.stress_in = float(np.clip(self.pose_err / 40.0, 0, 1)) * 0.7 + (0.3 if self.act.prebalance else 0.0)   # 자세 오차(도)
                if self.breath_on:
                    self.body.apply_breath(ans.diaphragm)
                inv = self.h.joints.involuntary(len(self.ctrl.mus))       # 쥐·담 경직 = 비자발 근수축
                if inv.any():
                    mu = self.ctrl.mus
                    d.ctrl[mu] = np.maximum(d.ctrl[mu], inv)
                les = self.phys.lesion_kind >= 2                         # 마비·파열 근육: 신경 신호가 닿지 않음 (쥐도 안 남)
                if les.any():
                    d.ctrl[self.ctrl.mus[les]] = 0.0
                a = d.act[self.ctrl.actadr]
                for msg in self.phys.update(a, dtc, d, self):
                    self.log(msg)
                    self.result = self.result or "부상"
                self.h.joints.update(dtc, d, a, self)
                while self.h.joints.events:
                    self.log(self.h.joints.events.pop(0))
                while self.h.events:
                    self.log(self.h.events.pop(0))
                if not self.h.blood.conscious and not self.result:
                    self.result = "블랙아웃 (" + self.h.blood.cause + ")"
                # 근육 온도 → 수축 속도 (Q10)
                m.actuator_gainprm[self.ctrl.mus, 6] = self.body.vmax_gen * self.h.vmax_factor()
                if k % (self.ctrl_every * 10) == 0:
                    # 10 Hz: 살 긴장도, 혈류·장기·수분 질량 반영, 뇌 상태 → 제어 정밀도
                    for name, idx in self.wob_muscles.items():
                        self.body.tone[name] = float(a[idx].mean()) if len(idx) else 0.0
                    self.body.apply_mass(self.phys.growth)
                    # 노력 적응: 무게에 밀려 자세 오차가 평소(~8°)보다 커지면 그만큼 더 세게 추종 (사람도 밀릴 때만 힘을 더 줌).
                    # 추종을 항상 세게(kp 300) 하면 30 kg 대사가 2.5 배(동시수축), 약하게(150) 두면 45 kg 바닥 전환에서 가라앉아 무너짐
                    self._err_ema += (self.pose_err - self._err_ema) * 0.3
                    if self._kp_start is not None:
                        f = (0.6 + 0.4 * self.h.brain_index()) if self.brain_ctrl else 1.0
                        mult = 1.0
                        if self.effort_adapt and self.bike is None and not self.gave_up:
                            mult = float(np.clip(1.0 + (self._err_ema - self.effort_e0) / self.effort_e0, 1.0, self.effort_max))
                        self.effort_mult = mult
                        self.ctrl.kp[:] = self._kp_start * f * mult
                        self.ctrl.kd[:] = 2 * self.damping * np.sqrt(self.ctrl.kp)
                self._support_forces()
                self._grip_check(dtc)
                if self.gh is not None:
                    self.gh.update(dtc)
                if self.lig is not None:
                    self.lig.check(dtc)
                if self.t_act > FOOT_SETTLE:
                    for s_ in self.active_supports:
                        if self.sup_kind.get(s_) == "contact" and d.eq_active[self.sup_eq[s_]]:
                            d.eq_active[self.sup_eq[s_]] = 0      # 이제부터 발은 접촉·마찰만
                self.stepper.update(dtc)
                self._evaluate(dtc)
                self._tip_check(dtc)
                self._collapse_check(dtc)
                if self.bike is not None:
                    self.bike.update(self, dtc)
                    self.reps = int(max(0.0, self.bike.rev))
                if self.session is not None and not self.session.done:
                    self.session.tick(self, dtc)
                self.session_work += self.phys.last_work_W * dtc    # 근섬유 양의 일만 (수동 되튐·신장성 제외 — 대사 모델과 같은 정의)
                self.history.append(dict(t=d.time, err=self.pose_err, act=float(a.mean()), maxact=float(a.max()),
                                         fat=float(self.phys.fatigue.mean()), solve=self.ctrl.solve_ms,
                                         prog=self.progress, hold=self.hold_time, hr=self.h.hr, tcore=self.h.T_core,
                                         tmus=self.h.T_muscle, S=self.h.ans.S, P=self.h.ans.P, adr=self.h.ans.adr,
                                         glu=self.h.ans.G, map=self.h.ans.map, sao2=self.h.blood.SaO2,
                                         brain=self.h.blood.brain_o2, lac=self.h.blood.lactate, gz=self.h.Gz,
                                         vision=self.h.blood.vision))
            if self.freeze_root:
                d.qvel[:6] = 0
            if self.equipment.cable is not None:
                self.equipment.cable_physics(self, m.opt.timestep)
            if self.equipment.floor_z is not None:
                self.equipment.floor_apply(self)
            self._apply_spine_passive(d)
            self._apply_grip_lock(d)
            self._apply_hip_passive(d)
            self._apply_joint_passive(d)
            if self.tendon_elastic:
                if self.tendon is None:
                    from .tendon import ElasticTendon
                    self.tendon = ElasticTendon(m, self.ctrl.mus, self.ctrl.actadr)
                self.tendon.step(d, m.opt.timestep)
            elif self.tendon is not None and self.tendon.qcorr is not None and self.tendon.qcorr.any():
                self.tendon.remove(d)
            mujoco.mj_step(m, d)
            for s in self.active_supports:   # 링 손잡이는 손의 수평 위치를 따라감 (줄 진자 근사)
                if self.sup_kind[s] == "rope":
                    mid = self.gm.support_mocap[s]
                    d.mocap_pos[mid][:2] = d.xpos[self.gm.support_body[s]][:2]
            self.t_act += m.opt.timestep
            self.t_plan += m.opt.timestep * self.plan_rate
        if not np.all(np.isfinite(d.qpos)):
            self.log("수치 발산! 리셋")
            self.start(self.act.key)

    # ------------------------------------------------------------------
    def rest(self):
        dg, dfat = self.phys.rest()
        top = np.argsort(-self.anat.group_mean(dg))[:3]
        self.log(f"{self.phys.clock_str()}: 하루 마무리. 많이 성장: " + ", ".join(self.anat.labels[i] for i in top)
                 + f" | 체지방 {dfat*1000:+.0f} g")
        self.phys.save()
        self.start(self.act.key)
        return dg, dfat

    def pass_time(self, hours: float, asleep: bool = False):
        r = self.phys.pass_time(hours, asleep=asleep)
        self.log(f"{hours:g}시간 경과 → {self.phys.clock_str()}  체지방 {r['dfat']*1000:+.0f} g")
        self.start(self.act.key)
        return r

    def unlocked(self, act: Activity) -> bool:
        return (not act.unlock) or (act.unlock in self.phys.cleared)
