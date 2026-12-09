"""MyoSuite MyoFullBody(근육 416개, Apache-2.0)를 불러와 게임용 소품/그립 구속을 추가한다.

좌표계(모델 기준): +z 위, -y 앞, -x 오른쪽.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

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

    def body(self, name: str) -> int:
        return mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, name)

    def joint(self, name: str) -> int:
        return mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, name)


COUPLED_SOLREF = 0.005     # 관절 결합 구속 시간 상수 s (원본 0.02)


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


def build() -> GameModel:
    import myo_sim

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        spec = myo_sim.load_spec("myofullbody")
    fix_biceps_radius_wrap(spec)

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

    myo_sim.add_posture_keyframes(spec, "myofullbody", ["standing"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = spec.compile()
    fix_coupled_dofs(m)
    align_biceps_length(m)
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
        m.actuator_biasprm[mus, 0] -= shift
        m.actuator_biasprm[mus, 1] -= shift
        gm.passive_shift = shift
    m.key_qpos[:] = m.key_qpos  # 슬라이드 관절 초기값 0 (키프레임 qpos 에 포함)
    if m.nkey:
        mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    return gm
