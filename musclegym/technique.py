"""운동 기법 최적화 — 같은 과제(무게·깊이·반복 수·출력)를 가장 적은 근육 대사 에너지로 해내는 기법을 찾는 바깥 루프.

안쪽 루프는 근육 제어기(2단계 정적 최적화: 추종 → 같은 관절 토크를 가장 싼 근육 조합으로)가 '주어진 동작을 어떤 근육으로 할지'를,
이 바깥 루프는 '어떤 동작(기법)으로 할지'를 정한다. 근육 배분만 바꿔서는 절감이 작았음(스쿼트 −6 %) — 비용 대부분이
동작이 요구하는 관절 토크 자체라서, 기법(자세·경로·템포·장비 설정)을 바꿔야 요구 토크가 줄어든다.

손잡이(knob)는 사람이 실제로 고르는 해석 가능한 변수만 둔다:
  스쿼트·데드리프트  스탠스(뒤꿈치 간격 cm) · 발끝 벌림(°) · 바닥 자세 정강이 기울기(°) · (선택) 1회 시간 배율
  자전거            안장 높이 · 안장 앞뒤 · 케이던스 (브레이크 설정 출력 고정)
과제는 고정한다:
  - 바닥 자세 깊이(스쿼트 = 허벅지 기울기, 데드리프트 = 바 높이)·무게중심-발 중앙 정렬은 역기구학으로 유지,
    데드리프트는 팔 수직(바가 어깨 바로 아래)이고 바가 정강이를 뚫지 않아야 함
  - 발은 모든 키프레임(+ 사이 키프레임 3개)에서 같은 자리·같은 각도로 바닥에 평평 (관절 공간 보간으로 발이 끌리지 않게)
  - 실제 시뮬레이션에서 도달한 깊이도 검사 (얕게 앉아 에너지를 아끼는 '반칙' 벌점)
  - 발이 바닥을 당기는 반칙(용접 지지), 관절 가동 끝에 기대는 반칙, 균형(ZMP) 이탈은 실패·벌점
평가 = 새 World 에서 한 세트 시뮬레이션 (이전 평가의 피로 영향 없음, 결정적 — 같은 저장 몸 상태에서 시작).
  비용 = 측정 구간(첫 회 이후 정확히 N 회 시간) 근육 대사 J ÷ N (자전거: 정수 회전 구간 대사 W ÷ 출력 W).
  안전 조건: 요추·무릎·고관절 부하가 기준 기법보다 10 % 넘게 늘면 벌점 (에너지를 위해 관절을 팔지 않음).
탐색 = 기준 → 손잡이별 1차원 훑기(민감도 곡선, 그 자체가 연구 결과) + 앞 두 손잡이 2차원 격자(스탠스 × 발 각도처럼
  서로 묶인 골짜기) → Hooke-Jeeves 패턴 탐색 (축 방향 ± 보폭 + 개선 방향으로 한 번 더 뛰기, 못 나아지면 보폭 절반).

  python -m musclegym.technique back_squat --kg 20
  python -m musclegym.technique deadlift --kg 40
  python -m musclegym.technique bike --power 100
결과: ~/.muscle_gym/learn/tech_<동작>.json  (GUI 실험 탭 '기법 최적화' → '학습한 폼 적용')
"""
from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import asdict, dataclass

import numpy as np

OUT_DIR = os.path.join(os.path.expanduser("~"), ".muscle_gym", "learn")
SQUATS = ("squat", "back_squat", "goblet_squat", "front_squat")
LIFTS = SQUATS + ("deadlift", "deadlift_floor")
FLOOR_BAR = 0.205          # 바닥 데드리프트 과제: 손(바 중심) − 뒤꿈치 높이 m (원판 반지름 22.5 cm − 뒤꿈치 ~2 cm)
SIDES = ("_r", "_l")
N_MID = 3                 # 위·아래 키프레임 사이에 넣는 '발 고정' 중간 키프레임 수
SHIN_HALF = 0.030         # 정강이 앞면까지 (발목·무릎 관절 중심선 기준 정강뼈 앞 모서리 ~2.5–3 cm, 피부 포함) m — 예전 4.5 cm 는 과함
BAR_R = 0.0145            # 바벨 봉 반지름 m


@dataclass
class Knob:
    key: str
    label: str
    lo: float
    hi: float
    base: float
    unit: str
    step: float


# 동작별 기본 기법 (World.technique 의 시작값). 기법 최적화의 기준(손잡이 기본값)도 이 값에서 출발 — 예전엔 손잡이 기본값
# (견갑 하강 0, 스탠스 = 선 자세 등)이 기준이라 바닥 데드리프트 기준 기법이 20 kg 에서도 무너졌음 (실제 시뮬레이션 기본 기법과 다름)
# 바닥 데드리프트 (Neon 3단계 + 판별 실험): 발끝 18°·스탠스 28 cm(무릎을 바깥으로 → 고관절 외전 여유), 견갑 하강 6 cm,
# 요추 10° 더 굽힘(시작 굴곡 25° = 가동범위 32 %), 정강이 3° 세움. 이게 없으면 시작 자세가 고관절 115°·무릎 111° 로 너무 깊어 20 kg 도 무너짐.
# 프론트 스쿼트는 기본값 그대로라도 기법 경로(발 고정 + 사이 키프레임)를 씀 — 두 장 키프레임 보간으로는 발이 끌려 2회 뒤 균형을 잃음
DEFAULT_TECH = {"front_squat": {"heel": 0.0},
                "deadlift_floor": {"girdle_dep": 6.0, "stance": 28.0, "toe": 18.0, "spine": -10.0, "shin": -3.0}}


def knobs_for(key: str, geom=(17.0, 5.0), tempo=False, extra=True) -> list:
    """geom = 기본 선 자세의 (뒤꿈치 간격 cm, 발 각도 °) — 기준값.
    tempo = 템포도 손잡이로 (기본 끔): 유지열이 시간에 비례해 '빠를수록 1회당 싸다'가 다른 효과를 덮고, 템포는 보통
    기법이 아니라 훈련 선택(긴장 시간)이라서. 백스쿼트 30 kg 훑기: 0.7× 1919 J · 1× 2357 · 1.5× 3092 J/회."""
    W0, T0 = geom
    if key in LIFTS:
        ks = [Knob("stance", "스탠스 (뒤꿈치 사이)", round(W0, 1), 45.0 if key in SQUATS else 40.0, round(W0, 1), "cm", 7.0),
              Knob("toe", "발끝 벌림 (발 각도)", 0.0, 30.0, round(T0, 1), "°", 8.0),
              Knob("shin", "바닥 자세 정강이 기울기 변화 (+ = 무릎 앞으로)", -12.0, 6.0, 0.0, "°", 4.0),
              Knob("tempo", "1회 시간 배율", 0.7, 1.5, 1.0, "×", 0.2)]
        out = ks[:3]
        if extra:
            out.append(Knob("spine", "바닥 자세 상체 (척추 신전 +, 굴곡 −)", -10.0, 10.0, 0.0, "°", 4.0))
            out.append(Knob("balance", "균형점·바 경로 (무게중심: + 뒤꿈치 쪽, − 발볼 쪽)", -3.0, 3.0, 0.0, "cm", 1.5))
            if key in SQUATS:
                out.append(Knob("heel", "뒤꿈치 높이 (역도화·원판 받침)", 0.0, 3.0, 0.0, "cm", 1.0))
            if key == "back_squat":
                out.append(Knob("bar", "바 위치 (0 하이바 → 로우바, 등에서 아래로)", 0.0, 7.0, 0.0, "cm", 2.5))
            if key.startswith("deadlift"):
                out.append(Knob("girdle_dep", "견갑 하강 (어깨를 내림)", 0.0, 6.0, 0.0, "cm", 2.0))
                out.append(Knob("girdle_pro", "견갑 전인 (어깨를 앞으로)", 0.0, 6.0, 0.0, "cm", 2.0))
                out.append(Knob("arm_lead", "어깨 앞뒤 (+ 어깨가 바보다 앞, − 뒤)", -6.0, 8.0, 0.0, "cm", 3.0))
        for kb in out:
            if kb.key in DEFAULT_TECH.get(key, {}):
                kb.base = float(np.clip(DEFAULT_TECH[key][kb.key], kb.lo, kb.hi))
        return out + ([ks[3]] if tempo else [])
    if key == "bike":
        ks = [Knob("saddle", "안장 높이 변화", -4.0, 4.0, 0.0, "cm", 1.5),
              Knob("setback", "안장 뒤로 (크랭크 대비)", -4.0, 4.0, 0.0, "cm", 1.5),
              Knob("cadence", "케이던스", 45.0, 90.0, 60.0, "rpm", 10.0)]
        if extra:      # 발목 궤적 (앵클링) — 매개변수 궤적의 직접 슈팅 최적화
            ks += [Knob("ankle_mean", "발목 평균 각 (+ 배측굴곡)", -20.0, 10.0, -5.0, "°", 5.0),
                   Knob("ankle_amp", "발목 진폭 (앵클링)", 0.0, 20.0, 0.0, "°", 5.0),
                   Knob("ankle_phase", "발목 위상 (최대 배측굴곡 크랭크 각)", 0.0, 330.0, 0.0, "°", 60.0)]
        return ks
    return []


# ------------------------------------------------------------------ 기구학 도우미 (World.scratch 사용)
def _kin(w, q):
    import mujoco
    sd = w.scratch
    sd.qpos[:] = q
    mujoco.mj_kinematics(w.m, sd)
    mujoco.mj_comPos(w.m, sd)
    return sd


def _out(s):
    return -1.0 if s == "_r" else 1.0          # 바깥쪽 방향 (월드 +x = 왼쪽)


def _foot(w, sd, s):
    """(뒤꿈치의 고관절 중앙 대비 바깥 거리 m, 발 각도 ° (바깥 +), 발 회전행렬)"""
    g = w.gm
    c = sd.xpos[g.body("calcn" + s)]
    t = sd.xpos[g.body("toes" + s)]
    hip = 0.5 * (sd.xpos[g.body("femur_r")] + sd.xpos[g.body("femur_l")])
    v = t - c
    ang = float(np.degrees(np.arctan2(_out(s) * v[0], -v[1])))
    return float(_out(s) * (c[0] - hip[0])), ang, sd.xmat[g.body("calcn" + s)].reshape(3, 3).copy()


def stand_geom(w):
    """기본 선 자세(키프레임 0)의 뒤꿈치 간격 cm, 평균 발 각도 °."""
    sd = _kin(w, w.m.key_qpos[0])
    o = [_foot(w, sd, s) for s in SIDES]
    return 100 * (o[0][0] + o[1][0]), 0.5 * (o[0][1] + o[1][1])


class _Ref:
    """선 자세 기준: 발의 '평평함' (가로축 기울기, 앞뒤 기울기)."""

    def __init__(self, w):
        sd = _kin(w, w.m.key_qpos[0])
        self.lat_axis = {}
        self.roll0 = {}
        for s in SIDES:
            R = sd.xmat[w.gm.body("calcn" + s)].reshape(3, 3)
            k = int(np.argmax(np.abs(R[0])))           # 선 자세에서 좌우(x)를 가장 많이 가리키는 발 축
            self.lat_axis[s] = k
            self.roll0[s] = float(np.arcsin(np.clip(R[2, k] * np.sign(R[0, k]), -1, 1)))
        self.pitch0 = self.pitch(w, sd) - float(getattr(w, "heel_pitch", 0.0))   # 뒤꿈치를 올리면 그만큼 발이 앞으로 기운 게 '평평'

    def roll(self, s, R):
        k = self.lat_axis[s]
        return float(np.arcsin(np.clip(R[2, k] * np.sign(R[0, k]), -1, 1))) - self.roll0[s]

    def pitch(self, w, sd):
        """발마다 따로 앞뒤 기울기를 재서 평균 (발끝을 벌려도 기울기가 부풀지 않게)."""
        ps = []
        for s in SIDES:
            v = sd.xpos[w.gm.body("toes" + s)] - sd.xpos[w.gm.body("calcn" + s)]
            ps.append(np.arctan2(v[2], np.hypot(v[0], v[1])))
        return float(np.mean(ps))


def _rot_root(q, ang):
    import mujoco
    qr = np.array([np.cos(ang / 2), np.sin(ang / 2), 0.0, 0.0])
    out = q.copy()
    nq = np.zeros(4)
    mujoco.mju_mulQuat(nq, qr, q[3:7] / np.linalg.norm(q[3:7]))
    out[3:7] = nq / np.linalg.norm(nq)
    return out


def _flatten(w, ref, q):
    for _ in range(15):
        e = ref.pitch(w, _kin(w, q)) - ref.pitch0
        if abs(e) < 1e-4:
            break
        g = (ref.pitch(w, _kin(w, _rot_root(q, 1e-3))) - ref.pitch(w, _kin(w, q))) / 1e-3
        q = _rot_root(q, -e / (g if abs(g) > 1e-6 else 1.0))
    return q


def _adr(w, names, s):
    m = w.m
    j = [w.jid[n + s] for n in names]
    return np.array([m.jnt_qposadr[i] for i in j]), w.body.anat_range[j, 0] + 0.01, w.body.anat_range[j, 1] - 0.01


def _plant_res(w, ref, sd, s, W, psi):
    off, ang, R = _foot(w, sd, s)
    return np.array([5.0 * (off - W / 2), np.radians(ang - psi), ref.roll(s, R)])


def _plant(w, ref, q, W, psi):
    """발 고정: 고관절 외전·회전 + 거골하(발 뒤집힘)로 뒤꿈치 간격 W(m)·발 각도 psi(°)·발바닥 좌우 평평."""
    q = q.copy()
    for s in SIDES:
        adr, lo, hi = _adr(w, ("hip_adduction", "hip_rotation", "subtalar_angle"), s)

        def res(qq):
            return _plant_res(w, ref, _kin(w, qq), s, W, psi)
        for _ in range(15):
            r = res(q)
            if np.abs(r).max() < 2e-3:
                break
            J = np.zeros((3, 3))
            for i in range(3):
                qq = q.copy()
                qq[adr[i]] += 1e-3
                J[:, i] = (res(qq) - r) / 1e-3
            dx = np.linalg.solve(J.T @ J + 1e-4 * np.eye(3), -J.T @ r)
            q[adr] = np.clip(q[adr] + np.clip(dx, -0.2, 0.2), lo, hi)
    return w.ctrl.consistent(q)


def _plant_err(w, ref, q, W, psi):
    """발 고정 잔차: (뒤꿈치 위치 cm, 발 각도 °, 발바닥 기울기 °) 중 최대 — 관절 한계에 걸려 못 맞추면 큼."""
    sd = _kin(w, q)
    e = np.zeros(3)
    for s in SIDES:
        r = _plant_res(w, ref, sd, s, W, psi)
        e = np.maximum(e, np.abs([r[0] / 5 * 100, np.degrees(r[1]), np.degrees(r[2])]))
    return e


def _bottom_index(w):
    kn = [w.m.jnt_qposadr[w.jid["knee_angle" + s]] for s in SIDES]
    return int(np.argmax([np.mean(q[kn]) for q in w.frames_q]))


def _bar(w, sd, s):
    """손에 쥔 봉 중심 (att_eq_hand: 당기기 = 손가락 고리, equipment.place_grip)."""
    return sd.xpos[w.gm.body("att_eq_hand" + s)]


def _depth(w, act, sd):
    g = w.gm
    if act.key.startswith("deadlift"):     # 바 높이 (손 − 뒤꿈치)
        return float(np.mean([_bar(w, sd, s)[2] - sd.xpos[g.body("calcn" + s)][2] for s in SIDES]))
    # 스쿼트 깊이 = 허벅지 기울기 (고관절 중심 − 무릎 높이) — 스탠스가 넓어져도 같은 기준
    return float(np.mean([sd.xpos[g.body("femur" + s)][2] - sd.xpos[g.body("tibia" + s)][2] for s in SIDES]))


def _com_off(w, act, sd):
    sp = np.mean([w.support_center(s, sd) for s in act.supports], axis=0)
    return float((sd.subtree_com[w.gm.root_body] - sp)[1]) - getattr(w, "com_shift", 0.0)


def _arm_off(w, sd):
    g = w.gm
    return float(np.mean([_bar(w, sd, s)[1] - sd.xpos[g.body("humerus" + s)][1] for s in SIDES]))


def bar_shin_clearance(w, sd):
    """데드리프트: 바가 정강이 앞면보다 앞에 있는 거리 m (음수 = 바가 정강이를 뚫음). 바 높이가 발목~무릎 사이일 때만."""
    g = w.gm
    out = []
    for s in SIDES:
        bar = _bar(w, sd, s)
        a = sd.xpos[g.body("talus" + s)]
        k = sd.xpos[g.body("tibia" + s)]
        if not (min(a[2], k[2]) <= bar[2] <= max(a[2], k[2])):
            continue
        u = (bar[2] - a[2]) / max(k[2] - a[2], 1e-6)
        y_shin = a[1] + u * (k[1] - a[1])
        out.append((y_shin - SHIN_HALF) - (bar[1] + BAR_R))     # 앞쪽 = −y
    return float(min(out)) if out else 1.0


def _shin_solve(w, act, ref, q, dshin, depth0, arms):
    """발목(정강이)을 정해 두고 무릎·고관절(·어깨)로 깊이·무게중심(·팔 수직)을 맞춤."""
    m = w.m
    qa = lambda n: np.array([m.jnt_qposadr[w.jid[n + s]] for s in SIDES])
    ank, knee, hip, sh = qa("ankle_angle"), qa("knee_angle"), qa("hip_flexion"), qa("shoulder_elv")
    rng = lambda n: w.body.anat_range[w.jid[n + "_r"]]
    q = q.copy()
    q[ank] = np.clip(q[ank] + dshin, rng("ankle_angle")[0] + 0.02, rng("ankle_angle")[1] - 0.02)
    n = 3 if arms else 2

    def build(x):
        qq = q.copy()
        qq[knee] = np.clip(qq[knee] + x[0], rng("knee_angle")[0] + 0.02, rng("knee_angle")[1] - 0.02)
        qq[hip] = np.clip(qq[hip] + x[1], rng("hip_flexion")[0] + 0.02, rng("hip_flexion")[1] - 0.02)
        if arms:
            qq[sh] = np.clip(qq[sh] + x[2], rng("shoulder_elv")[0] + 0.02, rng("shoulder_elv")[1] - 0.02)
        return _flatten(w, ref, w.ctrl.consistent(qq))

    def res(x):
        sd = _kin(w, build(x))
        r = [_depth(w, act, sd) - depth0, _com_off(w, act, sd)]
        if arms:
            r.append(_arm_off(w, sd) - getattr(w, "arm_target", 0.0))     # 어깨가 바보다 arm_target 만큼 앞
        return np.array(r)
    x = np.zeros(n)
    for _ in range(20):
        r = res(x)
        if np.abs(r).max() < 2e-3:
            break
        J = np.zeros((n, n))
        for i in range(n):
            e = np.zeros(n)
            e[i] = 0.01
            J[:, i] = (res(x + e) - r) / 0.01
        dx = np.linalg.solve(J.T @ J + 1e-4 * np.eye(n), -J.T @ r)
        x = np.clip(x + np.clip(0.8 * dx, -0.15, 0.15), -1.0, 1.0)
    return build(x)


def _frame_res(w, act, q, depth0, arms):
    sd = _kin(w, q)
    r = [_depth(w, act, sd) - depth0, _com_off(w, act, sd)]
    if arms:
        r.append(_arm_off(w, sd) - getattr(w, "arm_target", 0.0))
    return float(np.abs(r).max())


EFFORT_GROUPS = ("glutes", "hams", "quads", "calves", "shin", "adductor", "hipflex", "erector", "ql", "oblique", "abs")
_CTRL_STATE = ("a", "lam_prev", "_cold", "q_target", "qvel_ref", "qacc_ref", "task", "task_h", "amax", "supports", "unilateral",
               "foot_corners", "support_tan", "support_wrench", "deficit", "met_w", "two_stage", "added_mass", "hidden_applied", "manual",
               "enabled", "h", "tau_mus", "qacc_des", "root_residual", "fit_rel", "solve_ms", "stage2_ms", "gain", "FL", "FV", "passive",
               "lin_cost", "task_err", "task_h_err", "as_iters_used", "delta", "lam_da")


def static_effort(w, act, q, gscale=1.0):
    """정지 자세 q 를 두 발로 버틸 때 제어기 QP 의 해 (속도 0, 목표 = q, 과제 공간 끔, 중력 × gscale).
    반환: {근육군: 질량 가중 활성 ÷ 활성 상한, "_deficit_Nm": 다리·허리 최대 토크 결손}. 제어기 상태는 원래대로 돌려놓음."""
    import copy
    import mujoco
    m, c, g = w.m, w.ctrl, w.gm
    keep = {k: copy.copy(getattr(c, k)) for k in _CTRL_STATE}
    sd = w.scratch
    try:
        feet = [s for s in act.supports if s.startswith("foot")]
        c.supports = [(g.support_body[s], "weld") for s in feet]
        c.unilateral = {g.support_body[s] for s in feet}
        c.foot_corners = {}
        for s in feet:
            b = g.support_body[s]
            toe = m.body_pos[g.body("toes" + s[-2:])]
            lat = np.array([0.0, 0.0, 0.04]); heel = np.array([-0.02, -0.03, 0.0])
            c.foot_corners[b] = [heel + lat, heel - lat, toe + lat * 1.2, toe - lat * 1.2]      # World._sync_supports 와 같음
        c.support_tan = [getattr(w, "foot_tan_reg", 100.0)] * len(feet)
        c.added_mass, c.hidden_applied, c.manual, c.enabled = [], None, None, True
        c.amax = w.phys.amax() * getattr(w, "effort", 1.0)
        c.met_w = 0.0
        c.lam_da = 0.0                              # 정지 자세 한 번 풀이: 이전 활성 매끄러움 항 없이
        c.set_target(q)
        c.qvel_ref[:] = 0.0
        c.qacc_ref[:] = 0.0
        c.task = None
        c.task_h = None
        c.a = np.zeros(c.nmus)
        c.lam_prev = np.zeros(0)
        sd.qpos[:] = c.q_target
        sd.qvel[:] = 0.0
        sd.act[:] = 0.0
        sd.qfrc_applied[:] = 0.0
        sd.xfrc_applied[:] = 0.0
        g0 = m.opt.gravity.copy()
        m.opt.gravity[:] = g0 * gscale              # 하중 배율 (몸 + 기구 무게를 함께 키움)
        try:
            mujoco.mj_forward(m, sd)
        finally:
            m.opt.gravity[:] = g0
        for _ in range(2):
            c._cold = True
            c.compute(sd)
        a = c.a.copy()
        amax = c.amax.copy()
        mm = w.body.muscle_mass0 * w.phys.growth
        an = w.anat
        out = {}
        for gk in EFFORT_GROUPS:
            mem = an.members[an.group_index(gk)]
            if len(mem):
                out[gk] = float((mm[mem] * a[mem]).sum() / max(float((mm[mem] * amax[mem]).sum()), 1e-9))
        ds = [int(m.jnt_dofadr[w.jid[n]]) for jn in ("ankle_angle", "knee_angle", "hip_flexion", "hip_adduction", "flex_extension", "lat_bending")
              for n in ([jn] if jn in w.jid else [jn + s_ for s_ in SIDES])]
        d_max = float(np.abs(c.deficit[ds]).max())        # 다리·허리 (어깨 미끄럼 자유도는 세계가 따로 붙잡는 힘이 있어 제외)
        out["_deficit_Nm"] = d_max
        return out
    finally:
        for k, v in keep.items():
            setattr(c, k, v)


def static_reserve(w, act, q, hi=3.0, iters=8, tol_Nm=5.0):
    """자세 q 를 정지해 버틸 수 있는 최대 하중 배율 (몸 + 기구 무게에 곱함; 1 미만이면 지금 무게도 못 버팀).
    제어기 QP 로 다리·허리 토크 결손이 tol_Nm 을 넘는 배율을 이분법으로 찾음 — 여러 관절·자유도에 걸친 근육의 결합,
    개별 근육 포화까지 반영한 '이 자세의 1RM 여유'. 근육군 평균(질량 가중)이나 관절별 '그 방향 근육 최대 토크 합'은
    효율 좋은 근육(장늑근 L1·L2, 외측광근, 대둔근)이 먼저 상한에 붙는 것과 허리 근육의 옆굽힘·회전 결합을 가려 버림
    (백스쿼트 45 kg 정강이 −9°: 관절별 기준 허리 65 %, 기립근 평균 54 % 인데 핵심 근육은 상한 → 실제로 바닥에서 무너짐)."""
    ok = lambda s_: static_effort(w, act, q, s_)["_deficit_Nm"] <= tol_Nm
    lo, hi_ = (1.0, hi) if ok(1.0) else (0.4, 1.0)
    if lo > 0.9 and ok(hi):
        return hi
    for _ in range(iters):
        mid = 0.5 * (lo + hi_)
        if ok(mid):
            lo = mid
        else:
            hi_ = mid
    return 0.5 * (lo + hi_)


def reserve_bottom(w, act, lo=-14.0, hi=6.0, step=4.0):
    """스쿼트 바닥 자세의 정강이 기울기를 '정지해 버틸 수 있는 하중 여유(static_reserve)가 가장 큰' 값으로 고름
    (깊이·무게중심-발 중앙은 유지). 사람도 같은 깊이를 가장 덜 힘든(여유가 큰) 자세로 앉음 — 오버헤드 프레스 경로(poses.OHP_MID)를
    고른 것과 같은 원리. 예전(최소 노름 보정: 발목·고관절을 야코비안 크기대로 섞음)은 바벨을 지면 정강이가 38–40° 까지 숙어
    무릎 위주였음 (45 kg 바닥 고관절 86 · 무릎 127 Nm). 반환: (고른 정강이 변화 °, {"reserve": 하중 배율, "cands": [(°, 배율)]})."""
    b = _bottom_index(w)
    ref = _Ref(w)
    q0 = w.frames_q[b].copy()
    depth0 = _depth(w, act, _kin(w, q0))

    def ev(dsh):
        q = _shin_solve(w, act, ref, q0, np.radians(dsh), depth0, False)
        if _frame_res(w, act, q, depth0, False) > 0.01:
            return None
        return (static_reserve(w, act, q), float(dsh), q)
    cands = [x for x in (ev(v) for v in np.arange(lo, hi + 1e-9, step)) if x is not None]
    if not cands:
        return 0.0, {}
    key_ = lambda x: (round(x[0], 2), -abs(x[1]))      # 여유가 같으면(0.01 안) 원래 자세에 가까운 쪽
    best = max(cands, key=key_)
    for dsh in (best[1] - step / 2, best[1] + step / 2):      # 격자 사이 다듬기
        x = ev(dsh)
        if x is not None and key_(x) > key_(best):
            best = x
    w.frames_q[b] = best[2]
    info = {"reserve": best[0], "cands": [(c_[1], round(c_[0], 3)) for c_ in sorted(cands, key=lambda x: x[1])]}
    return best[1], info


# ------------------------------------------------------------------ World 연결
FOOT_LEN = 0.179          # 뒤꿈치(종골 원점) → 발볼 m
GIRDLE_CM_PER_RAD = 13.75  # 흉쇄관절 오프셋 1 rad 당 어깨 관절 이동 cm (10° → 2.4 cm, 위팔 방향은 그대로)


def _girdle_setup(w):
    """견갑대(쇄골·견갑골)는 어깨 거상에 고정 비율로 묶여 있음 (견갑상완 리듬). 흉쇄관절과 그 '보상 관절'(unrot)에 같은 크기·반대 부호
    상수 오프셋을 주면 위팔 방향은 그대로 어깨 관절만 내리거나(하강) 앞으로(전인) 옮김 — 물리 구속(eq_data)과 제어기 결합 계수를 같이 바꿈."""
    import mujoco
    if getattr(w, "_girdle", None) is not None:
        return w._girdle
    m = w.m
    nm = lambda i: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i) or ""
    eqi = {nm(m.eq_obj1id[e]): e for e in range(m.neq) if m.eq_type[e] == mujoco.mjtEq.mjEQ_JOINT}
    g = {}
    for side in ("_r", "_l"):
        for j in ("sternoclavicular_r2", "unrotscap_r2", "sternoclavicular_r3", "unrotscap_r3"):
            n = j + side
            jid = w.jid[n]
            adr = int(m.jnt_qposadr[jid])
            dps = [dp for dp in w.ctrl.dep if dp["q1"] == adr]
            g[n] = dict(eq=eqi[n], c0=float(m.eq_data[eqi[n], 0]), dep=dps, c0d=[float(dp["c"][0]) for dp in dps], jid=jid)
            m.jnt_range[jid] = [min(m.jnt_range[jid][0], -0.6), max(m.jnt_range[jid][1], 0.6)]     # 오프셋 여유
    w._girdle = g
    return g


def set_girdle(w, dep_cm=0.0, pro_cm=0.0):
    """견갑 하강 dep_cm (어깨를 아래로)·전인 pro_cm (앞으로), 양쪽 같게."""
    g = _girdle_setup(w)
    r2 = pro_cm / GIRDLE_CM_PER_RAD
    r3 = -dep_cm / GIRDLE_CM_PER_RAD
    for side in ("_r", "_l"):
        for n, off in (("sternoclavicular_r2", r2), ("unrotscap_r2", -r2), ("sternoclavicular_r3", r3), ("unrotscap_r3", -r3)):
            e = g[n + side]
            w.m.eq_data[e["eq"], 0] = e["c0"] + off
            for dp, c in zip(e["dep"], e["c0d"]):
                dp["c"][0] = c + off


def reset(w):
    """기법이 바꾼 모델 값을 원래대로 (매 start 마다)."""
    w.heel_pitch = 0.0
    w.com_shift = 0.0
    if getattr(w, "_girdle", None) is not None:
        set_girdle(w, 0.0, 0.0)
    bd = w.bike_dev
    bd.ankle_mean, bd.ankle_amp, bd.ankle_phase = -5.0, 0.0, 0.0
    g = w.gm
    b = g.body("att_eq_back")          # 몸통에 붙은 바벨 질량점 (eq_back 은 그림용 소품)
    if not hasattr(w, "_eq_back_pos0"):
        w._eq_back_pos0 = w.m.body_pos[b].copy()
    w.m.body_pos[b] = w._eq_back_pos0


def apply_pre(w, act, tech: dict):
    """키프레임을 만들기 전: 템포, 자전거 설정, 뒤꿈치 높이, 바 위치."""
    w.period_scale = float(tech.get("tempo", 1.0))
    w.heel_pitch = float(np.arctan2(tech.get("heel", 0.0) / 100.0, FOOT_LEN))      # 뒤꿈치를 올린 만큼 발이 앞으로 기욺
    w.com_shift = float(tech.get("balance", 0.0)) / 100.0      # 균형점(= 바 경로): 무게중심을 발 중앙에서 뒤꿈치(+)/발볼(−) 쪽으로
    if tech.get("girdle_dep") or tech.get("girdle_pro"):
        set_girdle(w, float(tech.get("girdle_dep", 0.0)), float(tech.get("girdle_pro", 0.0)))
    if tech.get("bar", 0.0):
        b = w.gm.body("att_eq_back")
        w.m.body_pos[b] = w._eq_back_pos0 + np.array([0.0, -tech["bar"] / 100.0, 0.0])   # 몸통 축(y)을 따라 아래로 = 로우바
    if act.prop == "bike":
        b = w.bike_dev
        b.offset = b.offset0 + np.array([0.0, -tech.get("setback", 0.0), -tech.get("saddle", 0.0)]) / 100.0
        if "cadence" in tech:
            b.cadence_rpm = float(tech["cadence"])
        b.ankle_mean = float(tech.get("ankle_mean", -5.0))
        b.ankle_amp = float(tech.get("ankle_amp", 0.0))
        b.ankle_phase = float(tech.get("ankle_phase", 0.0))


def apply_frames(w, act, tech: dict):
    """선 자세 보정(_stand_solve)이 끝난 키프레임에 스탠스·발 각도·정강이를 적용 (과제는 고정).
    결과: 위·아래 + 사이 키프레임 N_MID 개, 모두 발이 같은 자리에 평평. 못 맞추면 w.tech_infeasible 에 이유."""
    w.tech_infeasible = ""
    if act.key not in LIFTS or len(w.frames_q) != 2:
        return
    ref = _Ref(w)
    b = _bottom_index(w)
    depth0 = _depth(w, act, _kin(w, w.frames_q[b]))        # 기준 기법의 깊이 = 과제
    if act.key == "deadlift_floor" and tech.get("depth") is None:
        depth0 = FLOOR_BAR
    if tech.get("depth") is not None:
        depth0 = float(tech["depth"])                       # 과제 깊이를 직접 지정 (예: 바닥에서 드는 데드리프트 바 높이)
    w.tech_depth0 = depth0
    W0, T0 = stand_geom(w)
    W = (tech.get("stance") if tech.get("stance") is not None else W0) / 100.0
    psi = tech.get("toe") if tech.get("toe") is not None else T0
    arms = act.key.startswith("deadlift")
    replant = lambda qs: [_flatten(w, ref, _plant(w, ref, q, W, psi)) for q in qs]
    w.frames_q = replant(w.frames_q)
    for _ in range(2):                                      # 앞뒤 균형 ↔ 발 고정 번갈아
        w._stand_solve(act)
        w.frames_q = replant(w.frames_q)
    w.arm_target = float(tech.get("arm_lead", 0.0)) / 100.0
    q = w.frames_q[b].copy()
    if tech.get("spine"):
        js = w.jid.get("flex_extension")
        a = w.m.jnt_qposadr[js]
        lo, hi = w.body.anat_range[js]
        q[a] = float(np.clip(q[a] + np.radians(tech["spine"]), lo + 0.02, hi - 0.02))    # + = 상체를 더 세움(신전)
        q = w.ctrl.consistent(q)
    dshin = np.radians(tech.get("shin", 0.0))
    for _ in range(2):
        q = _shin_solve(w, act, ref, q, dshin, depth0, arms)
        q = replant([q])[0]
        dshin = 0.0                                         # 두 번째는 발목 그대로 두고 다시 맞춤
    w.frames_q[b] = q
    # 사이 키프레임: 관절 공간 보간 → 발 고정·균형 (위·아래 두 장만 있으면 그 사이 보간 중 발이 바닥에서 끌림)
    f0, f1 = w.frames_q
    mids = []
    for u in np.linspace(0, 1, N_MID + 2)[1:-1]:
        qm = (1 - u) * f0 + u * f1
        qm[3:7] /= np.linalg.norm(qm[3:7])
        mids.append(w.ctrl.consistent(qm))
    w.frames_q = [f0, *replant(mids), f1]
    kb = 0 if b == 0 else -1                                # 바닥 프레임 자리
    qb = w.frames_q[kb]
    for _ in range(2):
        w._stand_solve(act)
        w.frames_q = replant(w.frames_q)
        w.frames_q[kb] = qb                                 # 바닥 프레임은 _shin_solve 해(깊이·정강이·팔 수직) 그대로 (균형 보정이 덮어쓰지 않게)
    b = _bottom_index(w)
    fit = _frame_res(w, act, w.frames_q[b], depth0, arms)
    pe = np.max([_plant_err(w, ref, q, W, psi) for q in w.frames_q], axis=0)
    w.tech_fit_err = fit
    w.tech_plant_err = pe.tolist()
    why = []
    if fit > 0.015:
        why.append(f"깊이·균형 못 맞춤 {fit*100:.1f} cm")
    if pe[0] > 1.5 or pe[1] > 4 or pe[2] > 4:
        why.append(f"발 고정 못 함 (관절 한계: 위치 {pe[0]:.1f} cm, 각도 {pe[1]:.0f}°, 기울기 {pe[2]:.0f}°)")
    if arms:
        cl = min(bar_shin_clearance(w, _kin(w, q)) for q in w.frames_q)
        w.tech_bar_shin = cl
        if cl < -0.01:
            why.append(f"바가 정강이를 뚫음 {cl*100:.1f} cm")
    # 몸끼리 겹침 (예: 바를 잡은 팔뚝이 허벅지·정강이를 파고듦 → 접촉이 밀어내며 무너짐)
    import mujoco
    worst = 0.0
    for q in w.frames_q:
        sd = w.scratch
        sd.qpos[:] = q
        mujoco.mj_forward(w.m, sd)
        for i in range(sd.ncon):
            c = sd.contact[i]
            b1, b2 = w.m.geom_bodyid[c.geom1], w.m.geom_bodyid[c.geom2]
            if b1 and b2 and w.m.body_rootid[b1] == w.m.body_rootid[b2]:
                worst = min(worst, float(c.dist))
    w.tech_overlap = worst
    if worst < -0.015:      # 1.5 cm: 팔뚝-허벅지 연조직 눌림 (바닥 데드리프트 기본 기법이 시작에서 1.2 cm — 실제로도 팔이 허벅지 바깥을 스침)
        why.append(f"몸끼리 겹침 {-worst*100:.1f} cm")
    w.tech_infeasible = "; ".join(why)
    w.log(f"기법 적용: 스탠스 {W*100:.0f} cm, 발 각도 {psi:.0f}°, 깊이·균형 잔차 {fit*100:.1f} cm" + (f" — 불가: {w.tech_infeasible}" if why else ""))


# ------------------------------------------------------------------ 평가 (작업 프로세스)
_SAVE = None


def _init_worker(save_path, root):
    global _SAVE
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    import warnings
    warnings.filterwarnings("ignore")
    if root and root not in sys.path:
        sys.path.insert(0, root)
    _SAVE = save_path


_TEMPLATE = None


def _new_world(opts):
    """새 몸: 저장된 몸 상태(--save, 없으면 기본 저장 파일)에서 시작 — 모든 후보가 같은 출발점.
    작업 프로세스마다 한 번 만든 처음 상태의 World 를 깊은 복사 (World() 4.4 초 → 0.08 초; 새로 만든 것과 결과가 비트 단위로 같음을 확인)."""
    import copy
    global _TEMPLATE
    if _TEMPLATE is None:
        from .world import World
        _TEMPLATE = World()
        if _SAVE and os.path.exists(_SAVE):
            _TEMPLATE.phys.load(_SAVE)
    w = copy.deepcopy(_TEMPLATE)
    if opts.get("genome"):
        # 체형·가동범위 등 유전형 일부를 바꾼 사람 (예: 대퇴 +10 %, 발목 배측굴곡 30°) — 같은 운동의 최적 기법이 달라지는지
        from .body import Genome
        g = Genome.from_dict(dict(w.body.genome.to_dict(), **opts["genome"]))
        w.body.set_genome(g, reset_fat=False)
        w.phys.apply()
    if opts.get("lesion"):
        # 근육 손실 (파열·마비·부분) — lesion.py 사양 목록
        from .lesion import apply as lesion_apply
        lesion_apply(w.phys, opts["lesion"])
    w.phys.no_injury = True
    kg = opts.get("kg", 40.0)
    w.equipment.load_kg = max(kg, 20.0)      # 바벨은 봉 20 kg 이 최소
    w.equipment.kb_kg = kg
    w.equipment.db_kg = kg
    w.bike_dev.power_W = opts.get("power", 100.0)
    w.bike_dev.cadence_rpm = opts.get("cadence", 60.0)
    w.bike_dev.brake_mode = opts.get("brake", "power")    # 실험실 일정 파워 모드: 케이던스가 달라도 같은 출력에서 비교
    return w


def evaluate(args):
    key, params, opts = args
    t_wall = time.time()
    try:
        return _evaluate(key, params, opts, t_wall)
    except Exception as e:          # 평가 하나가 죽어도 탐색은 계속
        return dict(params=params, fail=True, why=f"오류: {e!r}", err=99.0, reps=0, wall=time.time() - t_wall)


def _evaluate(key, params, opts, t_wall):
    from .joints import JKEYS
    w = _new_world(opts)
    if key in LIFTS and opts.get("inner_met", 1e-5) > 0:
        # 안쪽 제어기도 대사 최소화(2단계)로 — 사람은 같은 동작을 가장 싼 근육 조합으로 함
        w.met_w_by_act = dict(w.met_w_by_act, **{key: float(opts.get("inner_met", 1e-5))})
    w.technique = {key: dict(params, **({"depth": opts["depth"]} if opts.get("depth") is not None else {}))} if params else {}
    w.tech_infeasible = ""
    w.start(key)
    act = w.act
    base = dict(params=params, plant_err=getattr(w, "tech_plant_err", None), fit=float(getattr(w, "tech_fit_err", 0.0)),
                bar_shin=float(getattr(w, "tech_bar_shin", 1.0)))
    if w.tech_infeasible:
        return dict(base, fail=True, infeasible=True, why="기구학 불가: " + w.tech_infeasible, err=99.0, reps=0,
                    wall=time.time() - t_wall)
    J = w.h.joints
    BWN = w.h.body.mass_kg * 9.81
    ix = {k: JKEYS.index(k) for k in ("lumbar", "knee_r", "knee_l", "hip_r", "hip_l")}
    knee_q = w.m.jnt_qposadr[w.jid["knee_angle_r"]]
    chunk = w.ctrl_every                       # 제어 주기(100 Hz)마다 표본
    dt = chunk * w.m.opt.timestep
    bike = act.prop == "bike"
    N = int(opts.get("reps", 2))
    if bike:
        t0, t1 = 5.0, 15.0
        T = t1 + 4.0
    else:
        per = act.period * w.period_scale
        t0, t1 = per, per * (1 + N)            # 측정 구간 = 첫 회 이후 정확히 N 회 시간
        T = t1 + 0.4                           # 마지막 회 판정 여유 (에너지에는 안 넣음)
    depth0 = getattr(w, "tech_depth0", None)
    if depth0 is None and key in LIFTS:
        depth0 = _depth(w, act, _kin(w, w.frames_q[_bottom_index(w)]))
    E = 0.0
    errs, lum, knee, hip, zmp, kq, deps = [], [], [], [], [], [], []
    shear = []
    an = w.anat
    F0 = w.m.actuator_gainprm[w.ctrl.mus, 2]
    stim = np.zeros(len(an.keys))
    lim_n = 0
    pull0 = None
    cart0 = comp0 = None
    reps0 = 0
    bk0 = None
    rev_t1 = None
    while w.t_act < T:
        w._run_steps(chunk)
        if w.result.startswith(("실패", "블랙아웃")) or w.result in ("부상", "악력 실패"):
            break
        if w.t_act < t0:
            reps0 = w.reps
            continue
        if pull0 is None:
            pull0 = w.unphys_pull
            cart0, comp0 = J.cart.copy(), J.comp.copy()
        if bike:
            if bk0 is None:
                bk0 = (w.bike.E_mech, w.bike.E_met, w.bike.crank_angle(w), w.t_act)
            rev = (w.bike.crank_angle(w) - bk0[2]) / (2 * np.pi)
            if w.t_act >= t1:
                if rev_t1 is None:
                    rev_t1 = np.floor(rev)
                elif np.floor(rev) > rev_t1:
                    break                            # 정수 회전에서 끝냄 (반 바퀴 위상 치우침 없게)
        elif w.t_act > t1:
            continue                                 # 마지막 회 판정만
        E += w.phys.last_met_W * dt
        errs.append(w.pose_err)
        lum.append(J.load[ix["lumbar"]])
        shear.append(getattr(J, "lumbar_shear", 0.0))
        knee.append(max(J.load[ix["knee_r"]], J.load[ix["knee_l"]]))
        hip.append(max(J.load[ix["hip_r"]], J.load[ix["hip_l"]]))
        zmp.append(w.balance_ratio.get("ZMP", 0.0) if w.balance_ratio else 0.0)
        kq.append(np.degrees(w.d.qpos[knee_q]))
        if getattr(w.ctrl, "FL", None) is not None:
            act_f = w.d.act[w.ctrl.actadr] * w.ctrl.FL * w.ctrl.FV          # 능동 힘 비율 (기계적 긴장)
            stim += an.group_mean(act_f, F0)
        lim_n += w.limit_load > w.limit_max
        if depth0 is not None:
            deps.append(_depth(w, act, w.d))
    n = max(len(errs), 1)
    tm = max(n * dt, 1e-6)
    r = dict(base, result=w.result, reps=int(w.reps), t=float(w.t_act),
             err=float(np.mean(errs)) if errs else 99.0,
             lumbar_N=float(np.max(lum) * BWN) if lum else 0.0, knee_BW=float(np.max(knee)) if knee else 0.0,
             hip_BW=float(np.max(hip)) if hip else 0.0, zmp=float(np.percentile(zmp, 95)) if zmp else 9.0,
             knee_min=float(np.min(kq)) if kq else 0.0, knee_max=float(np.max(kq)) if kq else 0.0,
             met_W=E / tm, limit_frac=lim_n / n, pull_s=float(w.unphys_pull - (pull0 or 0.0)),
             stim={k: float(v / n) for k, v in zip(an.keys, stim)},
             depth_short=float(np.min(deps) - depth0) if deps else 0.0,
             # 관절 마모: 측정 구간 연골 구조 손상(거의 영구, 하중^6 누적)·단기 압축(수 시간 회복) 증가 — 1회당, ×10⁹·×10⁶
             lumbar_shear_N=float(np.percentile(shear, 98)) if shear else 0.0,
             wear=float((J.cart - cart0).sum() / max(N, 1) * 1e9) if cart0 is not None and not bike else 0.0,
             comp=float((J.comp - comp0).sum() / max(N, 1) * 1e6) if comp0 is not None and not bike else 0.0)
    failed = not errs or (w.result.startswith(("실패", "블랙아웃")) or w.result in ("부상", "악력 실패"))
    why = w.result
    if bike:
        if bk0 is not None:
            dT = max(w.t_act - bk0[3], 1e-6)
            Pm = (w.bike.E_mech - bk0[0]) / dT
            Em = (w.bike.E_met - bk0[1]) / dT
            cad = (w.bike.crank_angle(w) - bk0[2]) / (2 * np.pi) / dT * 60
        else:
            Pm = Em = cad = 0.0
        r.update(P_W=float(Pm), cadence=float(cad), met_W=float(Em), eff=float(Pm / max(Em, 1e-6)))
        r["E_rep"] = Em / max(Pm, 1e-6)        # 출력 1 W 당 대사 W
        if Pm < 0.75 * opts.get("power", 100.0) or cad < 0.6 * w.bike_dev.cadence_rpm:
            failed, why = True, why or f"출력·케이던스 부족 ({Pm:.0f} W, {cad:.0f} rpm)"
    else:
        done = w.reps - reps0
        r.update(reps_measured=int(done), E_rep=E / N, period=float(per))
        if done < N or r["err"] > act.tol_deg:
            failed, why = True, why or "반복 못 채움"
    if r["pull_s"] > 0.2:
        failed, why = True, why or f"발이 바닥을 당김 {r['pull_s']:.1f} s (불가능한 힘)"
    if r["zmp"] > 1.5 and not bike:
        failed, why = True, why or f"균형 이탈 (ZMP {r['zmp']:.1f})"
    r["fail"] = bool(failed)
    r["why"] = why if failed else ""
    r["wall"] = time.time() - t_wall
    return r


def cost(r, objective="energy", ref=None):
    """ref = 기준 기법 결과. 에너지 최적화는 관절 안전을 팔지 않음: 요추·무릎·고관절 부하가 기준보다 10 % 넘게 늘면 벌점.
    (NIOSH 3.4 kN 은 반복 작업 기준이라 근력 운동에는 맞지 않음 — 백스쿼트 30 kg 도 요추 ~5 kN, Cappozzo 1985 6–10 BW)
    실제 도달 깊이가 기준보다 1 cm 넘게 얕으면 cm 당 +10 %, 4 cm 넘게 얕으면 실패 (얕게 앉아 아끼는 반칙)."""
    if r.get("fail", True):
        return 1e6 + 1e4 * r.get("err", 99) - 1e3 * r.get("reps", 0)
    if objective == "lumbar":
        base = r["lumbar_N"]
    elif objective == "wear":
        base = r.get("wear", 0.0) + 1e-6
    elif objective == "knee":
        base = r["knee_BW"] * 1000
    else:
        base = r["E_rep"]
    pen = 1.0 + 0.03 * max(0.0, r["err"] - 8.0) + 0.5 * r.get("limit_frac", 0.0)
    pen += 1.0 * max(0.0, r.get("lumbar_shear_N", 0.0) / 1000.0 - 1.0)     # 요추 전단 1000 N 초과 (McGill 2002) 벌점
    if ref and not ref.get("fail"):
        keys = ("knee_BW",) if "P_W" in r else ("lumbar_N", "knee_BW", "hip_BW")
        for k in keys:
            if objective in ("lumbar", "knee") and k == {"lumbar": "lumbar_N", "knee": "knee_BW"}[objective]:
                continue
            if ref.get(k, 0) > 0:
                pen += 2.0 * max(0.0, r[k] / ref[k] - 1.10)
        if objective in ("lumbar", "knee", "wear") and ref.get("E_rep"):
            pen += 2.0 * max(0.0, r["E_rep"] / ref["E_rep"] - 1.10)   # 관절을 아끼려고 에너지를 크게 더 쓰지 않음
        if "P_W" not in r:
            short = (r.get("depth_short", 0.0) - ref.get("depth_short", 0.0)) * 100     # 기준보다 얕게 간 cm
            if short > 4.0:
                return 1e6 + 1e4 * short
            pen += 0.1 * max(0.0, short - 1.0)
    return float(base * pen)


# ------------------------------------------------------------------ 탐색
def _fmt(knobs, p):
    return " ".join(f"{k.key} {p[k.key]:.3g}" for k in knobs)


def _line(r, bike):
    if r.get("fail"):
        return f"실패 ({r.get('why', '')}{'' if r.get('infeasible') else ', 오차 %.0f°, %d회' % (r.get('err', 0), r.get('reps', 0))})"
    if bike:
        return (f"대사 {r['met_W']:.0f} W / 출력 {r['P_W']:.0f} W → 효율 {r['eff']*100:.1f} %, 케이던스 {r['cadence']:.0f}, "
                f"무릎 {r['knee_min']:.0f}–{r['knee_max']:.0f}° · 무릎 부하 {r['knee_BW']:.1f} BW")
    return (f"1회 {r['E_rep']:.0f} J (대사 {r['met_W']:.0f} W) · 요추 {r['lumbar_N']:.0f} N · 무릎 {r['knee_BW']:.1f} BW · 마모 {r.get('wear', 0):.2f} · "
            f"고관절 {r['hip_BW']:.1f} BW · 전단 {r.get('lumbar_shear_N', 0):.0f} N · 오차 {r['err']:.1f}° · 깊이 {r['depth_short']*100:+.1f} cm"
            + (f" · 바-정강이 {r['bar_shin']*100:.1f} cm" if r.get("bar_shin", 1.0) < 0.9 else ""))


def optimize(key, opts, workers=5, rounds=5, sweep_n=4, objective="energy", save_path=None, log=print, tempo=False, verify_k=3, extra=True):
    from multiprocessing import get_context
    os.makedirs(OUT_DIR, exist_ok=True)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    _init_worker(save_path, root)
    w0 = _new_world(opts)
    geom = stand_geom(w0)
    del w0
    knobs = knobs_for(key, geom, tempo, extra)
    if not knobs:
        raise SystemExit(f"{key}: 기법 손잡이가 정의되지 않은 동작")
    if key == "bike":
        knobs[2].base = float(opts.get("cadence", 60.0))
    bike = key == "bike"
    base = {k.key: k.base for k in knobs}
    cache = {}
    out = dict(mode="technique", key=key, opts=opts, objective=objective, knobs=[asdict(k) for k in knobs], done=False,
               save=save_path)

    def tkey(p):
        return tuple(round(p[k.key], 2) for k in knobs)

    def clip(p):
        return {k.key: float(round(np.clip(p[k.key], k.lo, k.hi), 2)) for k in knobs}

    def run(batch):
        batch = [clip(p) for p in batch]
        todo, seen = [], set()
        for p in batch:
            t = tkey(p)
            if t not in cache and t not in seen:
                todo.append(p)
                seen.add(t)
        if todo:
            for r in pool.map(evaluate, [(key, p, opts) for p in todo], chunksize=1):
                cache[tkey(r["params"])] = r
        ref = cache.get(tkey(base))
        for r in cache.values():
            r["cost"] = cost(r, objective, ref)
        return [cache[tkey(p)] for p in batch]

    def dump(best):
        out.update(baseline=cache.get(tkey(base)), best=best, best_params=best["params"] if best else None,
                   evals=list(cache.values()))
        tag = ("_" + opts["tag"]) if opts.get("tag") else ""
        with open(os.path.join(OUT_DIR, f"tech_{key}{tag}.json"), "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, default=float)

    ctx = get_context("spawn")
    with ctx.Pool(workers, initializer=_init_worker, initargs=(save_path, root)) as pool:
        b0 = run([base])[0]
        log(f"기준 기법 [{_fmt(knobs, base)}]: {_line(b0, bike)}")
        # 1) 손잡이별 1차원 훑기 (나머지는 기준값) + 앞 두 손잡이 2차원 격자 (묶인 골짜기)
        batch = []
        for k in knobs:
            for v in np.linspace(k.lo, k.hi, sweep_n):
                batch.append(dict(base, **{k.key: float(v)}))
        k0, k1 = knobs[0], knobs[1]
        grid = [dict(base, **{k0.key: float(a), k1.key: float(c)})
                for a in np.linspace(k0.lo, k0.hi, 3)[1:] for c in np.linspace(k1.lo, k1.hi, 3)]
        run(batch + grid)
        sweeps = {}
        for k in knobs:
            rows = {}
            for r in cache.values():
                if all(abs(r["params"][o.key] - base[o.key]) < 1e-6 for o in knobs if o.key != k.key):
                    rows[round(r["params"][k.key], 2)] = r
            sweeps[k.key] = [rows[v] for v in sorted(rows)]
            log(f"── {k.label} ({k.unit}) 훑기")
            for r in sweeps[k.key]:
                log(f"   {r['params'][k.key]:7.2f}: {_line(r, bike)}")
        log(f"── {k0.label} × {k1.label} 격자")
        for p in grid:
            r = cache[tkey(clip(p))]
            log(f"   {p[k0.key]:6.1f} × {p[k1.key]:5.1f}: {_line(r, bike)}")
        out["sweeps"] = {k: [(r["params"][k], r["cost"]) for r in s] for k, s in sweeps.items()}
        best = min(cache.values(), key=lambda r: r["cost"])
        comb = {k.key: min(sweeps[k.key], key=lambda r: r["cost"])["params"][k.key] for k in knobs}
        rc = run([comb])[0]
        if rc["cost"] < best["cost"]:
            best = rc
        dump(best)
        log(f"훑기·격자 최고 [{_fmt(knobs, best['params'])}]: {_line(best, bike)}")
        # 2) Hooke-Jeeves 패턴 탐색
        step = {k.key: k.step for k in knobs}
        prev = None
        for rd in range(rounds):
            cur = best["params"]
            batch = []
            if prev is not None:      # 패턴 이동: 지난번 개선 방향으로 한 번 더 (대각선 골짜기를 따라감)
                batch.append({k.key: cur[k.key] + (cur[k.key] - prev[k.key]) for k in knobs})
            for k in knobs:
                for sg in (-1, 1):
                    batch.append(dict(cur, **{k.key: cur[k.key] + sg * step[k.key]}))
            batch = [p for p in batch if tkey(clip(p)) != tkey(cur)]
            res = run(batch)
            cand = min(res, key=lambda r: r["cost"]) if res else best
            if cand["cost"] < best["cost"] - 1e-9:
                prev = cur
                best = cand
                log(f"패턴 {rd+1}: 개선 [{_fmt(knobs, best['params'])}] {_line(best, bike)}")
            else:
                prev = None
                step = {k: s / 2 for k, s in step.items()}
                log(f"패턴 {rd+1}: 개선 없음 → 보폭 절반")
            dump(best)
        # 3) 검증: 닫힌 고리 시뮬레이션은 아주 작은 차이도 키워서 같은 기법이라도 ±0.3–0.8 % 흔들림(잡음 바닥).
        #    상위 후보 3개 + 기준을 손잡이 범위의 ±0.2 % 만큼 살짝 바꿔 다시 돌려 평균 ± 표준편차로 비교 → 차이가 잡음보다 큰지
        cands, seen = [], set()
        for r in sorted([r for r in cache.values() if not r.get("fail")], key=lambda r: r["cost"]):
            t = tkey(r["params"])
            if t not in seen:
                cands.append(r["params"]); seen.add(t)
            if len(cands) >= verify_k:
                break
        if tkey(base) not in seen:
            cands.append(base)
        jitter = lambda p, sg: {k.key: p[k.key] + sg * 0.002 * (k.hi - k.lo) for k in knobs}
        vb = []
        for p in cands:
            vb += [jitter(p, 1), jitter(p, -1)]
        run([dict(p) for p in cands])
        vres = pool.map(evaluate, [(key, {k: float(v) for k, v in q.items()}, opts) for q in vb], chunksize=1)
        ver = []
        for i, p in enumerate(cands):
            rs = [cache[tkey(clip(p))]] + vres[2 * i: 2 * i + 2]
            ok = [r for r in rs if not r.get("fail")]
            vals = [r["E_rep"] for r in ok]
            ver.append(dict(params=p, mean=float(np.mean(vals)) if vals else None, sd=float(np.std(vals)) if vals else None,
                            n=len(vals), fails=len(rs) - len(ok), is_base=tkey(p) == tkey(base)))
        out["verify"] = ver
        ok = [v for v in ver if v["mean"] is not None and v["fails"] == 0]
        if ok:
            bv = min(ok, key=lambda v: v["mean"])
            best = cache[tkey(clip(bv["params"]))]
        unit = "W/W" if bike else "J/회"
        log("── 검증 (원래 + 살짝 바꾼 2번, 평균 ± 표준편차)")
        for v in ver:
            tag = " (기준)" if v["is_base"] else ""
            log(f"   [{_fmt(knobs, v['params'])}]{tag}: " + (f"{v['mean']:.{2 if bike else 0}f} ± {v['sd']:.{2 if bike else 0}f} {unit}"
                                                           if v["mean"] is not None else "실패") + (f", 실패 {v['fails']}/3" if v["fails"] else ""))
        vb0 = next((v for v in ver if v["is_base"]), None)
        if vb0 and vb0["fails"]:
            log(f"검증 결과: 기준 기법이 3번 중 {vb0['fails']}번 실패 — 이 몸에는 기준 기법이 (거의) 안 됨, 찾은 기법은 "
                f"{'3번 모두 성공' if ok else '역시 불안정'}")
        elif vb0 and vb0["mean"] and ok:
            d = bv["mean"] - vb0["mean"]
            noise = 3 * np.hypot(bv["sd"], vb0["sd"]) + 1e-9
            log(f"검증 결과: 기준 대비 {d / vb0['mean'] * 100:+.1f} % ({'잡음(3σ) 보다 큼 — 유의' if abs(d) > noise else '잡음 안 — 유의하지 않음'})")
        # 4) 파레토 전선: 에너지 · 요추 · 무릎 중 어느 것도 다른 후보에게 지지 않는 기법들 (한 점이 아니라 선택지)
        objs = (("E_rep", "knee_BW") if bike else ("E_rep", "lumbar_N", "knee_BW"))
        succ = [r for r in cache.values() if not r.get("fail") and all(np.isfinite(r.get(k, np.nan)) for k in objs)]
        front = [r for r in succ if not any(all(o[k] <= r[k] for k in objs) and any(o[k] < r[k] for k in objs) for o in succ)]
        front.sort(key=lambda r: r["E_rep"])
        out["pareto"] = [dict(params=r["params"], **{k: r[k] for k in objs}) for r in front]
        log(f"── 파레토 전선 ({len(front)}개: {' · '.join(objs)} 중 어느 것도 다른 후보에 지지 않음)")
        for r in front[:10]:
            log(f"   [{_fmt(knobs, r['params'])}]: " + " · ".join(f"{k} {r[k]:.{2 if k != 'lumbar_N' else 0}f}" for k in objs))
        dump(best)
    out["done"] = True
    dump(best)
    if not b0.get("fail") and not best.get("fail"):
        if objective == "energy":
            d = (best["E_rep"] / b0["E_rep"] - 1) * 100
            log(f"결과: 기준 대비 {'출력 1 W 당 대사' if bike else '1회당 대사'} {d:+.1f} %  ({len(cache)}번 평가)")
        else:
            k = {"lumbar": "lumbar_N", "knee": "knee_BW", "wear": "wear"}[objective]
            lab = {"lumbar": "요추 압박", "knee": "무릎 부하", "wear": "관절 마모(연골 영구 손상)"}[objective]
            log(f"결과: 기준 대비 {lab} {(best[k]/max(b0[k], 1e-12)-1)*100:+.1f} %, "
                f"1회당 대사 {(best['E_rep']/b0['E_rep']-1)*100:+.1f} %  ({len(cache)}번 평가)")
    log("가장 좋은 기법: " + ", ".join(f"{k.label} {best['params'][k.key]:.3g} {k.unit}" for k in knobs))
    return out


STIM_SHOW = ("quads", "glutes", "hams", "erector", "adductor", "calves")


def _parse_spec(spec, geom):
    k, _, kv = spec.partition(":")
    params = {kb.key: kb.base for kb in knobs_for(k, geom)} or None
    for item in filter(None, kv.split(",")):
        n, v = item.split("=")
        params = dict(params or {}, **{n: float(v)})
    return k, params


def _bisect_rm(args):
    """그 운동을 (기본 기법으로) 2회 해내는 최대 무게 — 1RM 의 ~95 %. 이분 탐색 (5번, ~4 kg 간격)."""
    k, params, opts, lo, hi = args
    ok_lo = None
    for _ in range(5):
        mid = 0.5 * (lo + hi)
        r = evaluate((k, params, dict(opts, kg=mid, reps=1)))
        if r.get("fail"):
            hi = mid
        else:
            lo, ok_lo = mid, mid
    return k, ok_lo


def onerm(keys, opts, workers=5, log=print):
    """운동별 모델 1RM 추정 (2RM ÷ 0.95)."""
    from multiprocessing import get_context
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    _init_worker(None, root)
    geom = stand_geom(_new_world(opts))
    jobs = []
    for spec in keys:
        k, params = _parse_spec(spec, geom)
        jobs.append((k, params, opts, 20.0, 120.0 if not k.startswith("db") else 30.0))
    with get_context("spawn").Pool(min(workers, len(jobs)), initializer=_init_worker, initargs=(None, root)) as pool:
        res = pool.map(_bisect_rm, jobs, chunksize=1)
    out = {}
    for spec, (k, kg2) in zip(keys, res):
        rm = kg2 / 0.95 if kg2 else None
        out[spec] = rm
        log(f"   {spec:22s} 2회 최대 {kg2 if kg2 is None else round(kg2, 1)} kg → 추정 1RM {rm if rm is None else round(rm, 1)} kg")
    return out


def compare(keys, opts, workers=5, log=print):
    """운동 변형 비교: 같은 무게(기본 기법)에서 1회당 대사·관절 부하·근육군별 자극(능동 힘 비율)과 자극 ÷ 에너지."""
    from multiprocessing import get_context
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    # 'back_squat:bar=5,heel=2' 처럼 변형 지정. 기법 기본값(발 고정 + 사이 키프레임)으로 평가 — 원래 두 장 키프레임은 보간 중 발이 끌려
    # 프론트 스쿼트처럼 2회 뒤 균형을 잃기도 함
    _init_worker(None, root)
    geom = stand_geom(_new_world(opts))
    jobs = []
    rel = opts.get("rel")
    rms = onerm(keys, opts, workers, log) if rel else {}
    for spec in keys:
        k, params = _parse_spec(spec, geom)
        o = dict(opts, reps=opts.get("reps", 2))
        if rel and rms.get(spec):
            o["kg"] = rel * rms[spec]          # 각자 1RM 의 같은 비율 (상대 강도) — 문헌 비교 방식
        jobs.append((k, params, o))
    if rel:
        log(f"상대 강도 {rel*100:.0f} % 1RM: " + ", ".join(f"{s_} {j[2]['kg']:.1f} kg" for s_, j in zip(keys, jobs)))
    with get_context("spawn").Pool(min(workers, len(keys)), initializer=_init_worker, initargs=(None, root)) as pool:
        res = pool.map(evaluate, jobs, chunksize=1)
    head = f"{'운동':22s} {'J/회':>6s} {'요추 N':>7s} {'무릎 BW':>7s} " + " ".join(f"{g:>8s}" for g in STIM_SHOW)
    log(head)
    rows = []
    for k, r in zip(keys, res):
        if r.get("fail"):
            log(f"{k:22s} 실패 ({r.get('why', '')})")
            continue
        st = r.get("stim", {})
        log(f"{k:22s} {r['E_rep']:6.0f} {r['lumbar_N']:7.0f} {r['knee_BW']:7.1f} " + " ".join(f"{st.get(g, 0) * 100:7.1f}%" for g in STIM_SHOW))
        rows.append((k, r))
    log("자극 ÷ 에너지 (근육군 평균 능동 힘 % per kJ/회):")
    for k, r in rows:
        st = r.get("stim", {})
        log(f"   {k:22s} " + " ".join(f"{g} {st.get(g, 0) * 100 / (r['E_rep'] / 1000):.1f}" for g in STIM_SHOW))
    return res


LESION_HELP = ("근육 손실 JSON (lesion.py), 예 '{\"preset\": \"distal_biceps\", \"side\": \"r\"}' 또는 "
               "'[{\"muscles\": [\"soleus\"], \"side\": \"l\", \"kind\": \"partial\", \"frac\": 0.5}]'")


def _lesion_arg(text):
    from .lesion import parse
    return parse(text) or None


def main():
    import argparse
    if len(sys.argv) > 1 and sys.argv[1] == "compare":
        q = argparse.ArgumentParser()
        q.add_argument("cmd")
        q.add_argument("keys", nargs="+")
        q.add_argument("--kg", type=float, default=20.0)
        q.add_argument("--rel", type=float, default=None, help="각 운동 모델 1RM 의 이 비율로 비교 (예 0.7)")
        q.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
        q.add_argument("--lesion", default=None, help=LESION_HELP)
        a = q.parse_args()
        compare(a.keys, dict(kg=a.kg, reps=2, rel=a.rel, lesion=_lesion_arg(a.lesion)), a.workers)
        return
    if len(sys.argv) > 1 and sys.argv[1] == "onerm":
        q = argparse.ArgumentParser()
        q.add_argument("cmd")
        q.add_argument("keys", nargs="+")
        q.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
        a = q.parse_args()
        onerm(a.keys, dict(kg=20.0), a.workers)
        return
    p = argparse.ArgumentParser()
    p.add_argument("activity")
    p.add_argument("--kg", type=float, default=40.0)
    p.add_argument("--power", type=float, default=100.0)
    p.add_argument("--cadence", type=float, default=60.0)
    p.add_argument("--reps", type=int, default=2)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--sweep", type=int, default=4)
    p.add_argument("--objective", choices=["energy", "lumbar", "knee", "wear"], default="energy",
                   help="energy = 1회당 대사, lumbar/knee = 최대 관절 부하, wear = 1회당 연골 영구 손상(관절 마모)")
    p.add_argument("--inner-met", type=float, default=1e-5, help="안쪽 제어기 대사 가중 (0 = 활성도²만)")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--save", default=None)
    p.add_argument("--tempo", action="store_true", help="템포(1회 시간)도 최적화")
    p.add_argument("--basic", action="store_true", help="스탠스·발 각도·정강이만 (상체·뒤꿈치·바 위치 손잡이 끔)")
    p.add_argument("--genome", default=None, help='유전형 덮어쓰기 JSON, 예 {"seg_thigh": 1.1, "rom_ankle_df": 30}')
    p.add_argument("--lesion", default=None, help=LESION_HELP)
    p.add_argument("--tag", default="", help="결과 파일 이름 뒤에 붙임 (tech_<동작>_<tag>.json)")
    p.add_argument("--depth", type=float, default=None,
                   help="과제 깊이 직접 지정 m (스쿼트: 고관절−무릎 높이, 데드리프트: 손−뒤꿈치 높이, 예 0.40 = 무릎 아래)")
    a = p.parse_args()
    t0 = time.time()

    def log(s):
        print(f"[{time.time()-t0:6.0f}s] {s}", flush=True)
    opts = dict(kg=a.kg, power=a.power, cadence=a.cadence, reps=a.reps, inner_met=a.inner_met, depth=a.depth,
                genome=json.loads(a.genome) if a.genome else None, tag=a.tag, lesion=_lesion_arg(a.lesion))
    optimize(a.activity, opts, a.workers, a.rounds, a.sweep, a.objective, a.save, log, a.tempo, extra=not a.basic)


if __name__ == "__main__":
    main()
