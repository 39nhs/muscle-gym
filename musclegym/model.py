"""MyoSuite MyoFullBody(근육 416개, Apache-2.0)를 불러와 게임용 소품/그립 구속을 추가한다.

좌표계(모델 기준): +z 위, -y 앞, -x 오른쪽.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import os

import mujoco
import numpy as np

# 손/발을 소품(봉, 평행봉, 바닥)에 고정하는 지지점. weld 구속 + mocap 손잡이로 구현한다.
PASSIVE_SHIFT_MAX = 0.3   # 수동 장력 기준 길이 보정 상한 (정규화 길이). 0.15 면 선 자세 66 W, 0.3 이면 45 W
BIKE_INERTIA = 3.0      # 크랭크 기준 플라이휠 등가 관성 kg·m² (에르고미터 플라이휠 × 기어비²; 기종마다 ~1–10)

SUPPORTS = {
    "hand_r": "thirdmc_r",
    "hand_l": "thirdmc_l",
    "foot_r": "calcn_r",
    "foot_l": "calcn_l",
    "back": "torso",        # 벤치에 등을 댄 지지 (벤치프레스)
    "seat": "pelvis",       # 벤치에 엉덩이를 댄 지지
}


# 출렁이는 연조직(wobbling mass): (부모 뼈, 서 있는 자세에서의 월드 위치, 고유진동수 Hz, 감쇠비, 이동 한계 m)
#   스프링-댐퍼 3축 슬라이드 관절로 매달린 질량 → 출렁임이 실제 물리(무게중심·반력)에 들어간다.
WOBBLE = {
    "belly":   ("lumbar3",   (-0.025, 0.060, 1.06), 4.0, 0.25, 0.05),
    "glutes":  ("sacrum",    (-0.025, 0.255, 0.88), 5.0, 0.30, 0.04),
    "thigh_r": ("femur_r",   (-0.105, 0.125, 0.67), 7.0, 0.30, 0.03),
    "thigh_l": ("femur_l",   (0.055, 0.125, 0.67), 7.0, 0.30, 0.03),
    "arm_r":   ("humerus_r", (-0.200, 0.215, 1.28), 6.0, 0.30, 0.025),
    "arm_l":   ("humerus_l", (0.150, 0.215, 1.28), 6.0, 0.30, 0.025),
    "chest":   ("torso",     (-0.025, 0.095, 1.33), 3.5, 0.25, 0.04),
    "stomach": ("lumbar1",   (0.020, 0.120, 1.16), 3.0, 0.20, 0.03),   # 위 + 내용물 (출렁임)
    "brain":   ("head",      (-0.025, 0.215, 1.66), 18.0, 0.50, 0.004), # 뇌척수액에 떠 있는 뇌
}
# 고정 부착 질량: 장기(모델 몸통에서 분리) + 주머니
ATTACH = {
    "heart":      ("torso",   (0.000, 0.150, 1.33)),
    "lungs":      ("torso",   (-0.025, 0.190, 1.37)),
    "liver":      ("torso",   (-0.080, 0.150, 1.19)),
    "kidneys":    ("lumbar2", (-0.025, 0.230, 1.12)),
    "intestines": ("lumbar4", (-0.025, 0.115, 1.00)),
    "bladder":    ("sacrum",  (-0.025, 0.105, 0.87)),
    "csf":        ("head",    (-0.025, 0.215, 1.66)),
    "pk_front_r": ("femur_r", (-0.165, 0.115, 0.80)),
    "pk_front_l": ("femur_l", (0.115, 0.115, 0.80)),
    "pk_back_r":  ("sacrum",  (-0.090, 0.255, 0.86)),
    "pk_back_l":  ("sacrum",  (0.040, 0.255, 0.86)),
    "pk_chest":   ("torso",   (0.045, 0.085, 1.36)),
    "pk_jacket_r": ("lumbar3", (-0.150, 0.130, 1.02)),
    "pk_jacket_l": ("lumbar3", (0.100, 0.130, 1.02)),
    "backpack":   ("torso",   (-0.025, 0.370, 1.25)),
    # 기구 (바벨·덤벨·케틀벨의 질량이 실제로 있는 곳)
    "eq_back":    ("torso",   (-0.025, 0.290, 1.50)),      # 하이바 백스쿼트: 승모근 위
    "eq_front":   ("torso",   (-0.025, 0.130, 1.45)),      # 프론트 스쿼트: 쇄골 앞·전면 삼각근 위 (어깨 관절 중심보다 ~5 cm 앞)
    "eq_hand_r":  ("thirdmc_r", (0.0, 0.0, 0.0)),          # 손에 쥔 기구 (위치는 아래에서 손뼈 원점으로)
    "eq_hand_l":  ("thirdmc_l", (0.0, 0.0, 0.0)),
}


@dataclass
class GameModel:
    m: mujoco.MjModel
    d: mujoco.MjData
    support_eq: dict = field(default_factory=dict)      # 지지점 이름 -> weld equality id
    ball_eq: dict = field(default_factory=dict)         # 지지점 이름 -> connect equality id
    support_body: dict = field(default_factory=dict)    # 지지점 이름 -> body id
    support_mocap: dict = field(default_factory=dict)   # 지지점 이름 -> mocap index
    root_body: int = 1
    pelvis: int = 0
    total_mass: float = 0.0
    wobble: dict = field(default_factory=dict)          # 이름 -> (body id, [dof 3개], [joint 3개])
    attach: dict = field(default_factory=dict)          # 이름 -> body id
    passive_dofs: list = field(default_factory=list)    # 근육이 직접 못 움직이는 연조직 자유도
    passive_shift: object = None                        # 근육별 수동 장력 기준 길이 보정량 (정규화 길이)
    body_pos0: object = None                            # 장기 기준 위치 (호흡 변위 기준)
    breath_organs: dict = field(default_factory=dict)   # body id -> 횡격막 1 m 당 로컬 변위
    bike_crank: int = -1
    bike_dof: int = -1
    bike_pedal: dict = field(default_factory=dict)
    pedal_eq: dict = field(default_factory=dict)
    pedal_eq2: dict = field(default_factory=dict)       # 발볼 두 번째 점 (발이 페달 축 둘레로만 돌게)

    def body(self, name: str) -> int:
        return mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, name)

    def joint(self, name: str) -> int:
        return mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, name)


COUPLED_SOLREF = 0.005     # 관절 결합 구속 시간 상수 s (원본 0.02)


# 비복근의 선 자세 수동 장력 보정 남기는 비율 (1 = 다른 근육과 같음). 무릎 편 발목 배측굴곡 10° / 20° 수동 저항:
#   1.0 → 3.2 / 11 Nm,  0.2 → 11.4 / 22 Nm,  0 → 14.8 / 26 Nm  (Silder 2007: 15–20 / 25–50). 무릎 90° 쪽은 어느 값이든 그대로.
#   대신 선 자세 대사 30 → 35 W (0.2) / 39 W (0) — 문헌 15–35 W 안에 두려고 0.2
#   12-11: 어깨 미끄럼 자유도(회전근개가 상완골두를 붙잡는 몫)·인대 저항으로 선 자세 +0.9 W → 0.25 (10.6 / 21.1 Nm, 34.2 W)
GASTROC_SHIFT_KEEP = 0.25


def fix_coupled_dofs(m):
    """관절 결합(종속) 자유도 정리 — 무릎 결합 병진·슬개 회전, 요추 분절, 견갑대처럼 주 관절에 다항식으로 묶여 따라
    움직이는 자유도:
      - 감쇠 0: 원본은 종속 자유도마다 주 관절과 같은 감쇠(0.5–1.05)를 또 걸어 관절 점성이 두세 배로 이중 계산됨
        (자전거 100 W 에서 관절 감쇠 소산 31 → 26 W).
      - 결합 구속 시간 상수 0.02 → 0.005 s: 연성 구속이 어긋났다 되돌아오며 에너지를 버림 (무릎 결합만 ~10 W).
    주 관절(knee_angle, flex_extension, shoulder_elv …)의 감쇠는 그대로."""
    for e in range(m.neq):
        if m.eq_type[e] == mujoco.mjtEq.mjEQ_JOINT:
            m.dof_damping[m.jnt_dofadr[m.eq_obj1id[e]]] = 0.0
            m.eq_solref[e, 0] = COUPLED_SOLREF


# 이두 원위 힘줄의 요골 감김 (회외 모멘트암 보정). 값은 사체 곡선 + 원래 굴곡 모멘트암에 맞춘 격자 탐색 결과 — README "이두 회외 모멘트암" 참조
BIC_WRAP_R = 0.010          # 감김 구 반지름 m (요골 목 + 결절)
BIC_WRAP_H = 0.010          # 구 중심: 원래 정지점 높이에서 회내축을 따라 옮긴 거리 m
BIC_WRAP_PHI = 340.0        # 정지점 각도 (원래 결절 방향 u 에서 v = 축 × u 쪽으로) °
BIC_WRAP_PSI = 270.0        # 감김 방향을 고르는 sidesite 각도 °
_TENDON_PROPS = ("stiffness", "damping", "springlength", "range", "limited", "width", "rgba", "group", "armature",
                 "frictionloss", "margin", "actfrclimited", "actfrcrange", "solref_limit", "solimp_limit",
                 "solref_friction", "solimp_friction")


def fix_biceps_radius_wrap(spec):
    """이두 원위 힘줄이 전완을 엎칠(회내) 때 요골 목을 감아 도는 '캠'을 넣음.
    원본: 위팔뼈 끝 점 → 요골 위 두 점. 회외 모멘트암이 20° 회외에서 최대(17 mm)이고 80° 회내에서는 거꾸로 회내근이 됨.
    사체 실험: 회외 위치에서 작고(60° 회외 5.7 mm), 중립 ~10 mm, 회내 쪽에서 유지되며 이두는 회내근이 되지 않음
    (Haugstvedt 2001, Weir 2010). 회외 모멘트암은 팔꿈치를 펼수록 작아짐 (Murray 1995).
    새 경로: 위팔뼈 마지막 점 (장두 P8 = 단두 P5, 같은 자리) → 요골 목의 구 (중심이 회내축 위라 전완을 돌려도 제자리) → 결절 위 정지점.
    장두·단두가 같은 원위 힘줄을 씀 (실제로도 한 힘줄). 단두의 팔꿈치 감김 타원은 뺌 (장두에는 원래 없음).
    경유점을 두지 않아 굴곡·회외 모멘트암이 함께 기하로 정해짐: 회외 때 굴곡 모멘트암이 커지는 원래 성질도 유지."""
    for side in ("r", "l"):
        sfx = "" if side == "r" else "_l"
        rad = spec.body(f"radius_{side}")
        a = np.array(spec.joint(f"pro_sup_{side}").axis, float); a /= np.linalg.norm(a)
        p11 = np.array(spec.site(f"BIClong_BIClong-P11_{side}").pos, float)
        p10 = np.array(spec.site(f"BIClong_BIClong-P10_{side}").pos, float)
        c0 = (p11 @ a) * a                                   # 정지점 높이의 회내축 위 점 (축은 요골 원점을 지남)
        u = (p10 - c0) - ((p10 - c0) @ a) * a; u /= np.linalg.norm(u)
        v = np.cross(a, u)                                   # 왼쪽은 거울상 → 같은 식이 거울 대칭 형상을 줌
        c = c0 + BIC_WRAP_H * np.sign(a[1]) * a              # 몸쪽(팔꿈치 쪽)으로: 왼쪽은 축 방향이 반대
        dirn = lambda deg: np.cos(np.radians(deg)) * u + np.sin(np.radians(deg)) * v
        cyl = rad.add_geom()
        cyl.name = f"BIC_radius_wrap_{side}"
        cyl.type = mujoco.mjtGeom.mjGEOM_SPHERE            # 원통은 팔을 다 펴면 힘줄이 축과 나란해져 감김이 튐 (길이 ~9 mm 불연속)
        cyl.pos = c
        cyl.size = [BIC_WRAP_R, 0, 0]
        cyl.contype = cyl.conaffinity = 0
        cyl.group = 3
        cyl.density = 0
        cyl.rgba = [0.5, 0.5, 0.9, 0.3]
        ss = rad.add_site()
        ss.name = f"BIC_radius_wrap_side_{side}"
        ss.pos = c + 3 * BIC_WRAP_R * dirn(BIC_WRAP_PSI)
        ss.group = 5
        for mn, ncut in (("BIClong", 2), ("BICshort", 3)):   # 장두: P10·P11 / 단두: 팔꿈치 타원·P6·P7 을 새 끝으로 바꿈
            old = spec.tendon(f"{mn}_tendon{sfx}")
            path = [(w.type, w.target.name, w.sidesite.name if w.sidesite else "") for w in old.path]
            props = {k: getattr(old, k) for k in _TENDON_PROPS}
            props = {k: (np.array(x) if not isinstance(x, (int, float, str)) and hasattr(x, "__len__") else x)
                     for k, x in props.items()}
            ins = rad.add_site()
            ins.name = f"{mn}_radius_insert_{side}"
            ins.pos = c + 1.05 * BIC_WRAP_R * dirn(BIC_WRAP_PHI)
            ins.group = 5
            ref = spec.add_tendon()                            # 원래 경로 복사본 (힘 없음, 숨김): 길이 맞춤 기준
            ref.name = f"{mn}_tendon{sfx}_ref"
            ref.group = 5
            ref.rgba = [0, 0, 0, 0]
            spec.delete(old)
            t = spec.add_tendon()
            t.name = f"{mn}_tendon{sfx}"
            for k, x in props.items():
                setattr(t, k, x)
            for tt, rows in ((ref, path), (t, path[:-ncut])):
                for ty, name, sd in rows:
                    if ty == mujoco.mjtWrap.mjWRAP_SITE:
                        tt.wrap_site(name)
                    else:
                        tt.wrap_geom(name, sd)
            t.wrap_geom(cyl.name, ss.name)
            t.wrap_site(ins.name)


def _rebuild_tendon(spec, name, rows, template=None):
    """힘줄 경로를 rows [(type, target, sidesite)] 로 다시 만듦 (mjsWrap 는 대상 교체가 안 됨). 속성·이름은 그대로.
    template 을 주면 그 힘줄의 속성으로 새 힘줄 name 을 더함 (원본은 그대로)."""
    old = spec.tendon(template or name)
    props = {k: getattr(old, k) for k in _TENDON_PROPS}
    props = {k: (np.array(x) if not isinstance(x, (int, float, str)) and hasattr(x, "__len__") else x)
             for k, x in props.items()}
    if template is None:
        spec.delete(old)
    t = spec.add_tendon()
    t.name = name
    for k, x in props.items():
        setattr(t, k, x)
    for ty, tg, sd in rows:
        if ty == mujoco.mjtWrap.mjWRAP_SITE:
            t.wrap_site(tg)
        else:
            t.wrap_geom(tg, sd)
    return t


LATFIX = os.environ.get("MG_LATFIX", "shaft")
LAT_SHAFT_MARGIN = float(os.environ.get("MG_LATMARGIN", "0.001"))   # m: 감김 원통 반지름 = 가장 가까운 정지점의 축 거리 − 이 값 (힘줄 두께)
# 옆 site: 정지점에서 감김 방향으로 돈 각도. MuJoCo 는 옆 site 로 감는 방향을 고르는데 이 site 가 위팔뼈와 같이 돌아, 감김이 길어지는
# 극단 외회전·머리 위에서 반대쪽으로 튐 → 60–90° 를 어깨 자세 8658 개에서 시험해 튀는 곳이 가장 적은 80° (60: 외회전 끝, 90: 감김이 풀리는 쪽)
LAT_SIDE_DEG = float(os.environ.get("MG_LATSIDE", "80"))
LAT_TMAJ = ("LAT1", "LAT2", "LAT3", "TMAJ")


def fix_lat_tmaj_path(spec):
    """광배근(1–3)·대원근: 위팔뼈 앞쪽(결절간 고랑 바닥·안쪽 입술)에 붙어 위팔뼈 몸통 안쪽을 감아 돌고 뒤로(어깨뼈 아래각·
    등) 감. 원본은 이 감김을 위팔뼈에 박힌 뒤안쪽 경유점 P2 로 흉내 내 (P1–P2 사이 원통은 두 점이 같은 뼈라 효과 없음),
    위팔을 안으로 돌리면 P2 가 축 둘레로 돌아 힘선이 축 반대편으로 넘어감 → 90° 벌림에서 내회전 +20° 부터 외회전근이 됨.
    또 광배근 1–3 의 둘째 감김 형상은 상완골두 구(LAT_TMAJ2hh, 옆 site 이름에 남음) 대신 삼각근 원통(delt2hum)으로 잘못
    걸려 있고 어느 쪽도 경로에 닿지 않음. → P2 와 그 앞 원통을 빼고, 위팔 회전축과 같은 축의 위팔뼈 몸통 원통을 감게 함:
    정지점 → 몸통 원통(원래 P2 쪽으로 안쪽·뒤로 감김) → 어깨뼈 P3 → …. 반지름 = 정지점들의 축 거리 최솟값 − 힘줄 두께 (~10 mm).
    원래 경로는 _ref 힘줄(힘 없음)로 남겨 lengthrange 맞춤에 씀."""
    if LATFIX == "off":
        return
    for side in ("r", "l"):
        sfx = "" if side == "r" else "_l"
        hum = spec.body(f"humerus_{side}")
        j = spec.joint(f"shoulder_rot_{side}")
        ax = np.array(j.axis, float); ax /= np.linalg.norm(ax); c0 = np.array(j.pos, float)
        perp = lambda p: (p - c0) - ((p - c0) @ ax) * ax
        rows = {mn: [(w.type, w.target.name, w.sidesite.name if w.sidesite else "") for w in spec.tendon(f"{mn}_tendon{sfx}").path]
                for mn in LAT_TMAJ}
        p1 = {mn: np.array(spec.site(r[0][1]).pos, float) for mn, r in rows.items()}
        p2 = {mn: np.array(spec.site(r[2][1]).pos, float) for mn, r in rows.items()}
        rad = min(np.linalg.norm(perp(p)) for p in p1.values()) - LAT_SHAFT_MARGIN
        hs = [(p - c0) @ ax for p in list(p1.values()) + list(p2.values())]
        cyl = hum.add_geom()
        cyl.name = f"LAT_TMAJ_shaft_{side}"
        cyl.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        cyl.pos = c0 + 0.5 * (min(hs) + max(hs)) * ax
        q = np.zeros(4); mujoco.mju_quatZ2Vec(q, ax); cyl.quat = q
        cyl.size = [rad, 0.5 * (max(hs) - min(hs)) + 0.02, 0]
        cyl.contype = cyl.conaffinity = 0
        cyl.group = 3
        cyl.density = 0
        cyl.rgba = [0.9, 0.5, 0.5, 0.3]
        for mn, r in rows.items():
            u1 = perp(p1[mn]); u1 /= np.linalg.norm(u1)
            u2 = perp(p2[mn]); u2 /= np.linalg.norm(u2)
            v = np.cross(ax, u1); v *= np.sign(v @ u2)                 # 감김 방향 (정지점 → 원래 P2 쪽)
            psi = np.radians(LAT_SIDE_DEG)
            u = np.cos(psi) * u1 + np.sin(psi) * v
            ss = hum.add_site()
            ss.name = f"{mn}_shaft_side_{side}"
            ss.pos = c0 + ((p2[mn] - c0) @ ax) * ax + 3 * rad * u
            ss.group = 5
            assert r[0][0] == mujoco.mjtWrap.mjWRAP_SITE and r[2][0] == mujoco.mjtWrap.mjWRAP_SITE and r[4][0] == mujoco.mjtWrap.mjWRAP_SITE
            _rebuild_tendon(spec, f"{mn}_tendon{sfx}", [r[0], (mujoco.mjtWrap.mjWRAP_CYLINDER, cyl.name, ss.name)] + r[4:])
            ref = _rebuild_tendon(spec, f"{mn}_tendon{sfx}_ref", r, template=f"{mn}_tendon{sfx}")
            ref.group = 5
            ref.rgba = [0, 0, 0, 0]


SUPFIX = os.environ.get("MG_SUPFIX", "1")


def fix_supsp_path(spec):
    """극상근: 정지점(큰결절 위) → 상완골두 구 감김 → 어깨뼈 P2(견봉 밑) → 가시위오목 P3. 팔을 벌리면 큰결절이 견봉 밑으로
    들어가 P2 가 정지점 바로 옆(위팔 축 방향으로 ~2 mm)에 놓여, P1–P2 토막이 위팔 축과 수직이 됨 → 위팔을 돌리면 힘선이
    축 둘레로 휩쓸려 90° 벌림 회전 모멘트암 +26(외회전 −80°) → −24 mm(중립). 실제 힘줄은 견봉 밑에서 상완골두 위를 미끄러져
    지나감 (견봉 밑은 막는 면이지 붙잡는 점이 아님). → P2 를 빼고 정지점 → 상완골두 구 → 가시위오목.
    대가: 팔을 내린 자세의 회전 모멘트암이 커짐 (원래 P2 가 머리 꼭대기를 축 위에 붙잡아 ~+1 mm 였음 → −25 ~ +16 mm).
    P2 를 가시위오목 쪽으로 25 · 50 % 만 옮긴 안은 내린 자세·벌림 둘 다 부호가 뒤집혀 버림."""
    if SUPFIX != "1":
        return
    for side in ("r", "l"):
        sfx = "" if side == "r" else "_l"
        tn = f"SUPSP_tendon{sfx}"
        rows = [(w.type, w.target.name, w.sidesite.name if w.sidesite else "") for w in spec.tendon(tn).path]
        assert rows[2][1] == f"SUPSP_SUPSP-P2_{side}", rows
        _rebuild_tendon(spec, tn, rows[:2] + rows[3:])
        ref = _rebuild_tendon(spec, tn + "_ref", rows, template=tn)
        ref.group = 5
        ref.rgba = [0, 0, 0, 0]


def _shoulder_sweep(m, side, tendons):
    """어깨 자세 격자(거상 0–180° × 면각 −30–130° × 회전 −90–90°, 결합 관절은 다항식)에서 힘줄 길이 (자세 수 × 힘줄 수)."""
    d = mujoco.MjData(m)
    eqs = [(m.jnt_qposadr[m.eq_obj1id[e]], m.jnt_qposadr[m.eq_obj2id[e]], m.eq_data[e, :5].copy())
           for e in range(m.neq) if m.eq_type[e] == mujoco.mjtEq.mjEQ_JOINT and m.eq_obj2id[e] >= 0]
    qa = {k: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{k}_{side}")]
          for k in ("shoulder_elv", "elv_angle", "shoulder_rot")}
    out = []
    for el in np.radians(np.arange(0, 181, 15)):
        for an in np.radians((-30, 10, 50, 90, 130)):
            for ro in np.radians(np.arange(-90, 91, 30)):
                q = m.qpos0.copy(); q[qa["shoulder_elv"]] = el; q[qa["elv_angle"]] = an; q[qa["shoulder_rot"]] = ro
                for q1, q2, c in eqs:
                    x = q[q2]; q[q1] = c[0] + c[1] * x + c[2] * x ** 2 + c[3] * x ** 3 + c[4] * x ** 4
                d.qpos[:] = q
                mujoco.mj_fwdPosition(m, d)
                out.append(d.ten_length[tendons].copy())
    return np.array(out)


def _qpos0_lengths(m, tendons):
    d = mujoco.MjData(m)
    d.qpos[:] = m.qpos0
    mujoco.mj_fwdPosition(m, d)
    return d.ten_length[tendons].copy()


REROUTED = ("LAT1", "LAT2", "LAT3", "TMAJ", "SUPSP")


def rerouted_lengthrange(m):
    """경로를 바꾼 근육(광배근·대원근·극상근)의 lengthrange: 선 자세(qpos0, 팔을 내림)에서 원래 경로(_ref, 힘 없음)와 길이가
    같아지도록 옮김 (L0 = 범위 폭은 그대로; 이두 원위 경로 보정 align_biceps_length 와 같은 방식. 자세 격자 평균으로 맞추면 극상근이
    선 자세 1.49 L0 로 늘어나 수동 185 N → 선 자세 대사 42 W). 광배근 1(LAT1)은 예외: 원래 lengthrange(0.377–0.454 m)가 MuJoCo
    경로(0.25–0.37 m)보다 12 cm 길어 정규화 근섬유 길이가 거의 모든 자세에서 0 아래 → 힘이 전혀 안 남 (다른 어깨 근육은 lengthrange ≈ 경로 범위, 어긋남 ≤ 3 cm).
    → LAT1 은 다른 근육처럼 lengthrange = 새 경로가 어깨 자세 격자에서 갖는 범위."""
    for side, sfx in (("r", ""), ("l", "_l")):
        rows = []
        for mn in REROUTED:
            a = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, mn + sfx)
            t = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_TENDON, f"{mn}_tendon{sfx}")
            r = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_TENDON, f"{mn}_tendon{sfx}_ref")
            if min(a, t, r) >= 0:
                rows.append((mn, a, t, r))
        if not rows:
            continue
        L0 = _qpos0_lengths(m, [t for _, _, t, _ in rows] + [r for _, _, _, r in rows])
        n = len(rows)
        for k, (mn, a, t, r) in enumerate(rows):
            if mn == "LAT1":
                L = _shoulder_sweep(m, side, [t])[:, 0]
                m.actuator_lengthrange[a] = [L.min(), L.max()]
            else:
                m.actuator_lengthrange[a] += L0[k] - L0[n + k]


# 견갑하근 감김 구: MyoSuite 값은 반지름 17.2 mm 로, 위팔뼈 메시에서 맞춘 상완골두(반지름 ~24 mm)보다 7 mm 작음 → 힘줄이
# 상완골두 앞쪽을 뼈 속으로 지나가 내회전 모멘트암이 최대 18 mm (문헌 최대 24.4 mm, Ackland & Pandy 2011; 중립 평균 20.6,
# Hik & Ackland 2019). 뒤쪽 극하근 원통(23.5 mm)·소원근 구(25 mm)는 머리 표면에 있어 앞뒤가 비대칭이었음.
# → 중심을 맞춘 상완골두 중심으로, 반지름을 머리 반지름까지 키우되 정지점(작은결절)보다 SUBSC_MARGIN 안쪽에 둠.
SUBSC_HEAD = os.environ.get("MG_SUBSCHEAD", "1") == "1"
SUBSC_MARGIN = 0.001


def _humeral_head_sphere(m, side):
    """위팔뼈 메시에서 관절 중심 4 cm 안 꼭짓점에 구를 최소제곱으로 맞춤 (몸 좌표). (중심, 반지름)."""
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"humerus_{side}")
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == b and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]].astype(float)
            R = np.zeros(9); mujoco.mju_quat2Mat(R, m.geom_quat[g])
            v = v @ R.reshape(3, 3).T + m.geom_pos[g]
            h = v[np.linalg.norm(v, axis=1) < 0.04]
            A = np.c_[2 * h, np.ones(len(h))]
            c, *_ = np.linalg.lstsq(A, (h ** 2).sum(1), rcond=None)
            return c[:3], float(np.sqrt(c[3] + c[:3] @ c[:3]))
    return None, None


def fix_subsc_head(m):
    if not SUBSC_HEAD:
        return
    for side, sfx in (("r", ""), ("l", "_l")):
        g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "SUBSCAP_ellipsoid_SUBSC" + sfx)
        a = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "SUBSC" + sfx)
        t = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_TENDON, "SUBSC_tendon" + sfx)
        p1 = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"SUBSC_SUBSC-P1_{side}")
        c, r = _humeral_head_sphere(m, side)
        if min(g, a, t, p1) < 0 or c is None:
            continue
        old = _qpos0_lengths(m, [t])[0]
        m.geom_pos[g] = c
        m.geom_size[g, 0] = min(r, np.linalg.norm(m.site_pos[p1] - c) - SUBSC_MARGIN)
        m.actuator_lengthrange[a] += _qpos0_lengths(m, [t])[0] - old


def align_biceps_length(m):
    """새 경로는 원래와 길이가 몇 mm 달라 같은 자세에서 정규화 근섬유 길이·수동 장력이 달라짐.
    선 자세 기준(qpos0: 팔꿈치 0°, 전완 중립)에서 원래 경로와 같은 길이가 되도록 lengthrange 를 옮김."""
    d = mujoco.MjData(m)
    d.qpos[:] = m.qpos0
    mujoco.mj_kinematics(m, d)
    mujoco.mj_comPos(m, d)
    mujoco.mj_tendon(m, d)
    for side, sfx in (("r", ""), ("l", "_l")):
        for mn in ("BIClong", "BICshort"):
            t = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_TENDON, f"{mn}_tendon{sfx}")
            r = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_TENDON, f"{mn}_tendon{sfx}_ref")
            a = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{mn}{sfx}")
            if min(t, r, a) < 0:
                continue
            m.actuator_lengthrange[a] += d.ten_length[t] - d.ten_length[r]


# 견갑흉곽 근육 (원본 팔 모델에 없음): 어깨뼈 상방 회전근. 어깨뼈는 견봉쇄골 관절이 shoulder_elv 에 선형으로 묶여
# (견갑상완 리듬) 움직이므로, 몸통→어깨뼈 근육의 힘은 결합 구속을 거쳐 팔 거상 토크가 됨 (실제로 거상의 ~1/3 을 맡는 몫).
# 기시·정지점: 선 자세 해부 위치를 몸 좌표로 옮긴 값 (오른쪽, 왼쪽은 거울).
#   전거근 하부: 5–8 갈비뼈 옆면 → 어깨뼈 아래각 앞면 (아래각을 앞·바깥으로 → 상방 회전)
#   승모근 상부: 목덜미 인대(C4–C7 높이) → 견봉·쇄골 바깥끝 (견봉을 안쪽 위로)
#   승모근 하부: T8–T12 가시돌기 → 어깨뼈 가시 뿌리 (가시 뿌리를 아래·안으로)
# 최대 힘: PCSA 문헌 범위 (전거근 전체 ~10–15 cm², 승모근 상부 ~5–8, 하부 ~4–6; Garner & Pandy 2001, Ward 2006 계열) ×
# 근육 고유 장력 — 값은 README '견갑흉곽 근육' 의 근력 보정으로 정함 (SCAP_F0)
SCAP_MUSCLES = {
    "SERRlo": ("torso", (0.014, 0.2433, 0.145), "scapula", (-0.0981, -0.1051, -0.0704)),
    "TRAPup": ("cervical_spine", (-0.0297, 0.1083, 0.015), "scapula", (-0.0112, 0.0133, -0.0002)),
    "TRAPlo": ("torso", (-0.101, 0.1933, 0.0), "scapula", (-0.079, -0.0208, -0.0666)),
}
SCAP_F0 = {"SERRlo": 700.0, "TRAPup": 450.0, "TRAPlo": 350.0}
# 근섬유 작동 범위 (팔을 내렸을 때 1.15 L0 ~ 머리 위 0.8 L0): 기본 0.75–1.05 면 머리 위에서 0.75 L0 (힘-길이 ~0.5)로 떨어져
# 상방 회전근이 정작 머리 위에서 힘을 못 냄. 승모근·전거근은 근섬유가 길어(10–20 cm) 넓은 범위에서 힘을 냄
SCAP_RANGE = (0.8, 1.15)
_ACT_PROPS = ("dyntype", "gaintype", "biastype", "dynprm", "gainprm", "biasprm", "ctrllimited", "ctrlrange",
              "actlimited", "actrange", "forcelimited", "forcerange", "actdim", "actearly", "group")


def add_scapular_muscles(spec):
    tmpl = spec.actuator("DELT2")
    props = {k: getattr(tmpl, k) for k in _ACT_PROPS if hasattr(tmpl, k)}
    props = {k: (np.array(x) if not isinstance(x, (int, float, str, bool)) and hasattr(x, "__len__") else x) for k, x in props.items()}
    ttmpl = spec.tendon("DELT2_tendon")
    for side in ("r", "l"):
        sgn = 1.0 if side == "r" else -1.0
        sfx = "" if side == "r" else "_l"
        for mn, (ob, op, ib, ip) in SCAP_MUSCLES.items():
            sites = []
            for b, p, tag in ((ob, op, "O"), (ib, ip, "I")):
                body = spec.body(f"{b}_{side}" if b == "scapula" else b)
                st = body.add_site()
                st.name = f"{mn}_{tag}_{side}"
                st.pos = [p[0], p[1], sgn * p[2]]          # 몸·어깨뼈 좌표의 z 가 좌우 (왼쪽은 거울)
                st.group = 5
                sites.append(st.name)
            t = spec.add_tendon()
            t.name = f"{mn}_tendon{sfx}"
            t.width = ttmpl.width
            t.rgba = ttmpl.rgba
            for sn in sites:
                t.wrap_site(sn)
            a = spec.add_actuator()
            a.name = f"{mn}{sfx}"
            for k, x in props.items():
                setattr(a, k, x)
            a.trntype = mujoco.mjtTrn.mjTRN_TENDON
            a.target = t.name
            a.lengthrange = [0.1, 0.2]                        # 임시 (0 이면 컴파일러가 시뮬레이션으로 계산 → scapular_lengthrange 가 덮어씀)
            g = np.array(a.gainprm, float); g[2] = SCAP_F0[mn]; g[0:2] = SCAP_RANGE; a.gainprm = g
            b_ = np.array(a.biasprm, float); b_[2] = SCAP_F0[mn]; a.biasprm = b_


# 어깨(관절와상완) 앞·아래·안쪽 미끄럼 자유도: 원본은 상완골두가 관절와 중심에 고정된 회전만 있어 탈구가 없음.
# 상완골두가 관절와 테두리(관절순)를 넘으면 앞아래 탈구 (전체 어깨 탈구의 ~95 %, 오구돌기 아래로). 힘은 glenohumeral.py 가 냄.
# 축 = 관절와 면의 '앞' 방향: 어깨뼈 면은 이마면보다 ~35° 앞으로 돌아 있어 관절와는 바깥·앞(35°)을 봄 → 면 안의 앞 방향 =
#   흉곽 앞 0.82 + 안쪽 0.57 (압박 방향과 수직). 흉곽 정렬 프레임(scapphant: 어깨뼈 회전을 되돌린 좌표, x 앞 · y 위 · z 바깥).
#   아래 성분을 섞으면(예전 시도: 앞 0.85·아래 0.45·안쪽 0.25) 매달리기에서 광배근이 팔을 끌어내리는 힘이 '앞 전단'으로 잡혀
#   풀업 0.8 초 만에 빠짐 — 실제 관절와는 위아래가 앞뒤보다 깊어(~9 vs 5 mm) 그 방향이 훨씬 안정
#   humphant(elv_angle 뒤)에 두면 축이 거상 면과 같이 돌아 팔을 앞으로 들면 '앞'이 '옆'이 됨
GH_AXIS = np.array([float(x) for x in os.environ.get("MG_GHAXIS", "0.82,0,-0.57").split(",")])
GH_RANGE = (-0.006, 0.035)       # m: 뒤로 6 mm (뒤쪽 관절와·관절낭) ~ 앞으로 35 mm (탈구 뒤 견갑골 목·오구돌기에 걸림)


def add_gh_translation(spec):
    for side, sgn in (("r", 1.0), ("l", -1.0)):
        b = spec.body(f"scapphant_{side}")      # 어깨뼈 회전을 되돌린 몸 (흉곽 정렬); humphant 에 두면 elv_angle 과 같이 돌아감
        if b is None:
            continue
        j = b.add_joint()
        j.name = f"gh_trans_{side}"
        j.type = mujoco.mjtJoint.mjJNT_SLIDE
        ax = GH_AXIS.copy(); ax[2] *= sgn
        j.axis = ax / np.linalg.norm(ax)
        j.limited = mujoco.mjtLimited.mjLIMITED_TRUE
        j.range = list(GH_RANGE)
        j.damping = [float(os.environ.get("MG_GHDAMP", "1000")), 0.0, 0.0]   # N·s/m: 연골·활액·관절낭 점성. 테두리 강성 ~2e5 N/m × 팔 4 kg 의 임계 감쇠 ~1200 — 20 이면 35 Hz 로 울려 근육이 따라가며 대사 +2 W
        j.armature = 0.05


# 회전근개 최대 힘 비율: 원본(MyoSuite)은 극하근 2167 N · 견갑하근 1176 N 으로 외회전근이 내회전근의 거의 두 배인데, 해부학적으로
# 견갑하근이 회전근개에서 가장 큼. 원래 팔 모델(MoBL-ARMS, Holzbaur 2005)은 극하근 ~1210 · 견갑하근 ~1377 N (비 0.88, 기억값) → 극하근을 그 비율로.
# 결과: 90° 벌림 외회전 최대 등척성 75 → 58 Nm (사람 ~30–45: 0.36 Nm/kg 구심성 × 등척성 ~1.2), 여전히 큼 — 위팔세갈래 긴갈래의
# 회전 모멘트암(경유점 기하 ±3.5 cm)이 남은 몫
INFSP_PER_SUBSC = float(os.environ.get("MG_INFSP", "0.88"))


def fix_rotator_cuff_f0(m):
    for sfx in ("", "_l"):
        a = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "INFSP" + sfx)
        b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "SUBSC" + sfx)
        if a < 0 or b < 0 or INFSP_PER_SUBSC <= 0:
            continue
        f = INFSP_PER_SUBSC * m.actuator_gainprm[b, 2] / m.actuator_gainprm[a, 2]
        m.actuator_gainprm[a, 2] *= f
        m.actuator_biasprm[a, 2] *= f


# 연조직 쿠션: 몸 충돌 형상(몸통·머리·팔·골반·다리 — 발·손 제외)이 뼈처럼 딱딱했음 (MuJoCo 기본 solref 0.02 s, 침투 폭 1 mm).
# 실제로는 근육·지방·피부 1–3 cm 가 충격을 펴서 받음 → 침투 2 cm 에 걸쳐 단단해지고(solimp 0.5 → 0.95) 시간상수 0.04 s.
# 우선순위를 높여 바닥과 닿을 때 이 값이 쓰이게 함. 발·손은 체중·악력을 받는 지지라 그대로.
SOFT_SOLREF = (float(os.environ.get("MG_SOFT_T", "0.04")), 1.0)
SOFT_SOLIMP = (0.5, 0.95, float(os.environ.get("MG_SOFT_W", "0.02")), 0.5, 2.0)


def soft_tissue_contacts(m):
    if SOFT_SOLREF[0] <= 0:
        return
    keep = ("foot_col", "bofoot", "ph", "mcsk", "thumb")
    for g in range(m.ngeom):
        if not (m.geom_contype[g] or m.geom_conaffinity[g]) or m.geom_bodyid[g] == 0:
            continue
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if any(k in nm for k in keep) or not nm:
            continue
        m.geom_solref[g] = SOFT_SOLREF
        m.geom_solimp[g] = SOFT_SOLIMP
        m.geom_priority[g] = 1


# 위팔세갈래 긴갈래: 상완골두 높이의 위팔뼈 경유점(P1b)이 회전축에서 4.2 cm (뒤 3.6 · 안쪽 2.1 cm) 떨어져 있어 위팔을 돌리면 경로가
# 축 둘레로 휩쓸림 → 어깨 회전 모멘트암 ±24–35 mm (중립 외회전 19 Nm, 외회전 자리 내회전 18 Nm). 실제 긴갈래는 관절와 아래 결절에서
# 상완골두 '아래'를 지나 위팔뼈와 거의 나란히 내려가 회전 모멘트암이 작음 (회전 모멘트암 연구들에 아예 안 실림; 견갑하근 최대 24 mm).
# → P1b 의 축 수직 성분을 TRI_VIA_KEEP 배로 (긴 축 성분은 그대로)
TRI_VIA_KEEP = float(os.environ.get("MG_TRIVIA", "0.4"))


def fix_trilong_via(m):
    if TRI_VIA_KEEP >= 1.0:
        return
    for side in ("r", "l"):
        s_ = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"TRIlong_TRIlong-P1b_{side}")
        j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"shoulder_rot_{side}")
        if s_ < 0 or j < 0:
            continue
        u = m.jnt_axis[j] / np.linalg.norm(m.jnt_axis[j])
        p = m.site_pos[s_].copy()
        along = (p @ u) * u
        m.site_pos[s_] = along + TRI_VIA_KEEP * (p - along)


def scapular_lengthrange(m):
    """새 근육의 길이 범위: 어깨 거상 0–180° × 면각 −30–120° 에서 잰 최소·최대 MTU 길이 (MuJoCo 근육은 이 범위가 근섬유
    0.75–1.05 L0 가 되도록 L0 를 정함 → 팔을 내리면 길고, 머리 위에서 짧음). 결합 관절은 다항식으로 맞춤."""
    d = mujoco.MjData(m)
    eqs = [(m.jnt_qposadr[m.eq_obj1id[e]], m.jnt_qposadr[m.eq_obj2id[e]], m.eq_data[e, :5].copy())
           for e in range(m.neq) if m.eq_type[e] == mujoco.mjtEq.mjEQ_JOINT and m.eq_obj2id[e] >= 0]
    ids = {}
    for side, sfx in (("r", ""), ("l", "_l")):
        for mn in SCAP_MUSCLES:
            a = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{mn}{sfx}")
            if a >= 0:
                ids[a] = side
    if not ids:
        return
    L = {a: [] for a in ids}
    for side in ("r", "l"):
        je = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"shoulder_elv_{side}")]
        ja = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"elv_angle_{side}")]
        for el in np.radians(np.arange(0, 181, 10)):
            for an in np.radians((-30, 0, 45, 90, 120)):
                q = m.qpos0.copy(); q[je] = el; q[ja] = an
                for q1, q2, c in eqs:
                    x = q[q2]; q[q1] = c[0] + c[1] * x + c[2] * x ** 2 + c[3] * x ** 3 + c[4] * x ** 4
                d.qpos[:] = q
                mujoco.mj_fwdPosition(m, d)
                for a, sd in ids.items():
                    if sd == side:
                        L[a].append(d.actuator_length[a])
    for a, ls in L.items():
        m.actuator_lengthrange[a] = [min(ls), max(ls)]


def build() -> GameModel:
    import myo_sim

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        spec = myo_sim.load_spec("myofullbody")
    fix_biceps_radius_wrap(spec)
    fix_lat_tmaj_path(spec)
    fix_supsp_path(spec)
    add_scapular_muscles(spec)
    if os.environ.get("MG_GHJ", "1") == "1":
        add_gh_translation(spec)

    # 시각 품질 / 오프스크린 버퍼
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 720
    spec.visual.map.force = 0.002  # 힘 화살표 스케일

    for name in SUPPORTS:
        b = spec.worldbody.add_body()
        b.name = f"grip_{name}"
        b.mocap = True
        b.pos = [0, 0, -5]  # 사용하지 않을 때는 바닥 아래에 숨김
        g = b.add_geom()
        g.type = mujoco.mjtGeom.mjGEOM_SPHERE
        g.size = [0.012, 0, 0]
        g.contype = 0
        g.conaffinity = 0
        g.group = 5
        g.rgba = [1, 0.8, 0.1, 0.8]
    for name, bname in SUPPORTS.items():
        e = spec.add_equality()
        e.name = f"support_{name}"
        e.type = mujoco.mjtEq.mjEQ_WELD
        e.objtype = mujoco.mjtObj.mjOBJ_BODY
        e.name1 = bname
        e.name2 = f"grip_{name}"
        e.active = False
        e.solref = [0.01, 1.0]
        data = np.zeros(12)
        data[6] = 1.0   # relquat = identity
        data[10] = 1.0  # torquescale
        e.data = data
        # 봉 잡기용: 회전이 자유로운 볼 구속 (실제 그립처럼 몸이 진자처럼 매달림)
        c = spec.add_equality()
        c.name = f"ball_{name}"
        c.type = mujoco.mjtEq.mjEQ_CONNECT
        c.objtype = mujoco.mjtObj.mjOBJ_BODY
        c.name1 = bname
        c.name2 = f"grip_{name}"
        c.active = False
        c.solref = [0.01, 1.0]
        c.data = np.zeros(12)

    for name, (parent, _, _, _, lim) in WOBBLE.items():
        b = spec.body(parent).add_body()
        b.name = f"wob_{name}"
        b.mass = 0.05
        b.explicitinertial = True
        b.inertia = [1e-5, 1e-5, 1e-5]
        for k, ax in enumerate(([1, 0, 0], [0, 1, 0], [0, 0, 1])):
            j = b.add_joint()
            j.name = f"wob_{name}_{'xyz'[k]}"
            j.type = mujoco.mjtJoint.mjJNT_SLIDE
            j.axis = ax
            j.limited = True
            j.range = [-lim, lim]
            j.stiffness = [100.0, 0.0, 0.0]   # MuJoCo 4: 다항식 강성 계수
            try:
                j.damping = 1.0
            except TypeError:
                j.damping = [1.0, 0.0, 0.0]
    for name, (parent, _) in ATTACH.items():
        b = spec.body(parent).add_body()
        b.name = f"att_{name}"
        b.mass = 1e-4
        b.explicitinertial = True
        b.inertia = [1e-7, 1e-7, 1e-7]

    # 자전거 에르고미터: 크랭크(경첩, 플라이휠 등가 관성) + 페달 2개. 위치는 동작 시작 때 몸에 맞춰 옮김 (안 쓸 땐 바닥 아래)
    cr = spec.worldbody.add_body()
    cr.name = "bike_crank"
    cr.pos = [0, 0, -3]
    cr.mass = 0.2
    cr.explicitinertial = True
    cr.inertia = [0.01, 0.01, 0.01]
    jc = cr.add_joint()
    jc.name = "bike_crank"
    jc.type = mujoco.mjtJoint.mjJNT_HINGE
    jc.axis = [1, 0, 0]
    jc.armature = BIKE_INERTIA
    g = cr.add_geom()
    g.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    g.size = [0.11, 0.01, 0]
    g.quat = [0.7071068, 0, 0.7071068, 0]
    g.contype = 0
    g.conaffinity = 0
    g.rgba = [0.25, 0.25, 0.28, 1]
    for side, sx in (("r", -1), ("l", 1)):
        pb = cr.add_body()
        pb.name = f"bike_pedal_{side}"
        pb.mass = 0.05
        pb.explicitinertial = True
        pb.inertia = [1e-4, 1e-4, 1e-4]
        pb.pos = [sx * 0.1, 0, -0.17 if side == "r" else 0.17]
        g = pb.add_geom()
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.size = [0.05, 0.04, 0.01]
        g.contype = 0
        g.conaffinity = 0
        g.rgba = [0.15, 0.15, 0.15, 1]
        c = spec.add_equality()
        c.name = f"pedal_{side}"
        c.type = mujoco.mjtEq.mjEQ_CONNECT
        c.objtype = mujoco.mjtObj.mjOBJ_BODY
        c.name1 = f"calcn_{side}"            # 발볼(중족골두) 아래 = 발 본체에 고정한 점 (예전: 발가락 몸 → 힘이 약한 발가락 관절을 거침)
        c.name2 = f"bike_pedal_{side}"
        c.active = False
        c.solref = [0.01, 1.0]
        c.data = np.zeros(12)
        # 두 번째 점: 발볼 안쪽·바깥쪽 두 점을 페달 축 위 두 점에 묶음 → 발은 페달 축(좌우) 둘레로만 돎.
        # 점 하나(구 관절)면 발이 페달 위에서 비틀리고 옆으로 구르는 3 자유도를 근육이 매 순간 잡아야 함
        # (실제 페달은 클리트·신발 바닥 마찰이 그 회전을 막음)
        c2 = spec.add_equality()
        c2.name = f"pedal2_{side}"
        c2.type = mujoco.mjtEq.mjEQ_CONNECT
        c2.objtype = mujoco.mjtObj.mjOBJ_BODY
        c2.name1 = f"calcn_{side}"
        c2.name2 = f"bike_pedal_{side}"
        c2.active = False
        c2.solref = [0.01, 1.0]
        c2.data = np.zeros(12)

    myo_sim.add_posture_keyframes(spec, "myofullbody", ["standing"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = spec.compile()
    fix_coupled_dofs(m)
    align_biceps_length(m)
    scapular_lengthrange(m)
    rerouted_lengthrange(m)
    fix_subsc_head(m)
    fix_rotator_cuff_f0(m)
    fix_trilong_via(m)
    soft_tissue_contacts(m)
    d = mujoco.MjData(m)
    gm = GameModel(m=m, d=d)
    for name, bname in SUPPORTS.items():
        gm.support_eq[name] = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, f"support_{name}")
        gm.ball_eq[name] = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, f"ball_{name}")
        gm.support_body[name] = gm.body(bname)
        gm.support_mocap[name] = m.body_mocapid[gm.body(f"grip_{name}")]
    gm.root_body = m.jnt_bodyid[0]
    gm.bike_crank = gm.body("bike_crank")
    gm.bike_dof = int(m.jnt_dofadr[gm.joint("bike_crank")])
    gm.bike_pedal = {s: gm.body(f"bike_pedal_{s}") for s in ("r", "l")}
    gm.pedal_eq = {s: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, f"pedal_{s}") for s in ("r", "l")}
    gm.pedal_eq2 = {s: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, f"pedal2_{s}") for s in ("r", "l")}
    # 크랭크는 '추종 관절'로 둠: 근육이 직접 못 움직이므로 계획은 크랭크 토크를 발-페달 힘으로만 만들어야 함
    # (자유 자유도로 두면 두 다리 관절 오차가 사점 근처에서 서로 상쇄돼 크랭크를 밀지 못함)
    gm.pelvis = gm.body("pelvis")
    gm.total_mass = float(m.body_subtreemass[gm.root_body])
    for name in WOBBLE:
        b = gm.body(f"wob_{name}")
        jids = [gm.joint(f"wob_{name}_{a}") for a in "xyz"]
        dofs = [int(m.jnt_dofadr[j]) for j in jids]
        gm.wobble[name] = (b, dofs, jids)
        gm.passive_dofs += dofs
    for name in ATTACH:
        gm.attach[name] = gm.body(f"att_{name}")
    # 서 있는 자세의 월드 위치 → 각 부모 뼈의 로컬 좌표로 배치
    if m.nkey:
        mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_kinematics(m, d)
    for name, (parent, wpos, *_) in list(WOBBLE.items()) + [(k, v) for k, v in ATTACH.items()]:
        pb = gm.body(parent)
        b = gm.body(("wob_" if name in WOBBLE else "att_") + name)
        R = d.xmat[pb].reshape(3, 3)
        m.body_pos[b] = R.T @ (np.asarray(wpos) - d.xpos[pb])
        if name in ("eq_hand_r", "eq_hand_l"):
            m.body_pos[b] = (0.0, 0.0, 0.0)                   # 손바닥 (3번째 손허리뼈)
    # 발목 배측굴곡 한계: 원본 30° 는 체중 부하 시 측정치보다 좁음 (깊은 스쿼트 ~38°, Hemmerich 2006;
    # 체중 부하 런지 테스트 정상 35–45°). 30° 에 막히면 스쿼트 바닥에서 상체를 과하게 숙여야 균형이 맞음 → 40°
    for s in ("_r", "_l"):
        j = gm.joint("ankle_angle" + s)
        m.jnt_range[j, 1] = max(m.jnt_range[j, 1], np.radians(40))
    # 호흡: 횡격막이 내려가면 밀리는 장기 (부모 뼈 로컬 좌표의 '아래' 방향, 비율)
    gm.body_pos0 = m.body_pos.copy()
    gm.breath_organs = {}
    for name, k in (("att_liver", 1.0), ("wob_stomach", 0.8), ("att_intestines", 0.5), ("att_kidneys", 0.3), ("att_lungs", 0.5)):
        b = gm.body(name)
        R = d.xmat[m.body_parentid[b]].reshape(3, 3)
        gm.breath_organs[b] = k * (R.T @ np.array([0.0, 0.0, -1.0]))
    # 수동 장력 기준 길이 보정: 원본 모델은 바로 선 자세에서 일부 근육(복직근·대퇴이두 단두·비복근 등)이 이미 늘어나
    # 수동 장력이 걸려 있음 (선 자세 근육 수동력 합 ~5,600 N, 복직근 수동 굴곡 ~97 → 척추기립근이 110 으로 맞서 서 있기만 해도 ~180 W).
    # 실제로는 바로 선 자세에서 대부분 근육이 느슨한 길이 근처 → 선 자세에서 정규화 길이가 1(수동력 시작점)을 넘는 근육은
    # 수동 곡선만 그만큼(최대 PASSIVE_SHIFT_MAX) 늦춤. 능동 힘-길이 곡선(gainprm)은 그대로.
    if m.nkey:
        mujoco.mj_resetDataKeyframe(m, d, 0)
        mujoco.mj_forward(m, d)
        mus = np.where(m.actuator_dyntype == mujoco.mjtDyn.mjDYN_MUSCLE)[0]
        lr = m.actuator_lengthrange[mus]
        bp = m.actuator_biasprm[mus]
        bL0 = (lr[:, 1] - lr[:, 0]) / np.maximum(1e-15, bp[:, 1] - bp[:, 0])
        bLn = bp[:, 0] + (d.actuator_length[mus] - lr[:, 0]) / np.maximum(1e-15, bL0)
        shift = np.clip(bLn - 1.0, 0.0, PASSIVE_SHIFT_MAX)
        # 팔꿈치·아래팔·손 근육은 제외: 이들의 수동력을 없애면 덤벨 컬이 무너짐 (원인 미확인). 어깨 근육은 보정 (안 하면 광배근이
        # 팔을 붙잡느라 선 자세 대사가 124 W 로 돌아감)
        arm = ("TRI", "ANC", "SUP", "BIC", "BRA", "BRD",
               "ECR", "ECU", "FCR", "FCU", "PL", "PT", "PQ", "FDS", "FDP", "EDC", "EDM", "EIP", "EPL", "EPB", "FPL", "APL",
               "OP", "ADP", "FPB", "APB", "ADM", "FDM", "RI", "LU", "UI", "DI", "ODM", "PI", "MP", "MD")
        names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, int(i)) or "" for i in mus]
        shift[np.array([nm.startswith(arm) for nm in names])] = 0.0
        # 비복근: 무릎을 편 발목 배측굴곡 수동 저항이 문헌(Silder 2007)의 1/5–1/2 이라 보정 일부만 (GASTROC_SHIFT_KEEP)
        gas = np.array([nm.startswith(("gasmed", "gaslat")) for nm in names])
        shift[gas] *= GASTROC_SHIFT_KEEP
        m.actuator_biasprm[mus, 0] -= shift
        m.actuator_biasprm[mus, 1] -= shift
        gm.passive_shift = shift
    m.key_qpos[:] = m.key_qpos  # 슬라이드 관절 초기값 0 (키프레임 qpos 에 포함)
    if m.nkey:
        mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    return gm
