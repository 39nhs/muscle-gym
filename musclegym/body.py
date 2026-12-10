"""개인차(유전) + 신체 구성(부위별 질량) + 근육 부착점.

유전으로 거의 고정되는 것 (훈련으로 안 바뀜):
  · 근섬유 수 (fiber_count)        → 같은 굵기여도 최대 근력·성장 상한이 다름 (근섬유 증식은 거의 없음)
  · 속근/지근 비율 (fast_frac)     → 수축 속도(vmax), 피로 속도, 비대 반응
  · 힘줄 부착 위치 (insertion)      → 모멘트암: 길면 토크↑ 속도↓, 짧으면 반대
  · 근섬유 1개당 비대 상한 (size_max), 훈련 반응성(responder), 회복력, 힘줄/근육 내구성, 기초대사
  · 지방 분포 (복부형 ↔ 하체형)
  · 체형 = 뼈 길이 비율 (대퇴·정강이·몸통·위팔·아래팔 길이 배율) → 같은 운동이라도 최적 자세가 사람마다 다른 주된 이유
    (대퇴가 길면 스쿼트에서 상체를 더 숙여야 무게중심이 발 위에 옴 — 요추 모멘트↑)
  · 관절 가동범위 (발목 배측굴곡·고관절 굴곡·무릎 굴곡·어깨 거상 한계)
훈련으로 바뀌는 것은 physiology.py (근섬유 굵기, 피로, 손상, 글리코겐...)

부위별 질량: 모델 원래 질량(평균 남성 84 kg, 체지방 ~15% 가정) + 지방 증감 + 근육량 증감 + 외부 웨이트
→ MuJoCo body_mass/inertia 에 직접 반영 → 무게중심, 필요 토크, 균형이 실제 물리로 달라진다.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import os

import mujoco
import numpy as np

SET_CONST = os.environ.get("MG_SETCONST", "1") == "1"
LIGAMENTS = os.environ.get("MG_LIG", "1") == "1"   # 인대 끝범위 저항 (0 = 예전처럼 각도 한계로 딱 막음)
BASE_FAT_FRAC = 0.15          # 원본 모델에 이미 포함됐다고 보는 체지방률
MUSCLE_DENSITY = 1060.0       # kg/m³

# 근육군별 평균 속근 비율 (문헌 대략치: 가자미근 지근 우세, 삼두·비복근 속근 많음)
FAST_BASE = dict(chest=0.55, lats=0.5, delt_f=0.53, delt_s=0.53, delt_r=0.5, cuff=0.4, biceps=0.55, triceps=0.62,
                 grip=0.5, forearm=0.48, hand=0.45, abs=0.45, oblique=0.45, erector=0.38, ql=0.4, hipflex=0.5,
                 glutes=0.5, quads=0.52, hams=0.55, adductor=0.48, calves=0.35, shin=0.3)

# 체형(뼈 길이) 배율이 적용되는 몸통(body) — 그 뼈 좌표계 안의 자식 관절 위치·근육 경유점·충돌/감김 형상·질량중심을 늘림
BONE_SCALE = {
    "seg_thigh": ("femur_r", "femur_l"),
    "seg_shank": ("tibia_r", "tibia_l"),
    "seg_trunk": ("lumbar5", "lumbar4", "lumbar3", "lumbar2", "lumbar1", "torso"),
    "seg_upper_arm": ("humerus_r", "humerus_l"),
    "seg_forearm": ("ulna_r", "ulna_l", "radius_r", "radius_l"),
}
# 개인 관절 가동범위 (상한 °): Genome 필드 → 관절들
ROM_JOINTS = {
    "rom_ankle_df": ("ankle_angle_r", "ankle_angle_l"),
    "rom_hip_flex": ("hip_flexion_r", "hip_flexion_l"),
    "rom_knee_flex": ("knee_angle_r", "knee_angle_l"),
    "rom_shoulder_elv": ("shoulder_elv_r", "shoulder_elv_l"),
}

# 부위별 근육군 (성별 근력 차이: 여성 상체 ~52–55 %, 하체 ~66–72 %, 몸통 ~65 % — Miller 1993 *Eur J Appl Physiol*)
UPPER = ("chest", "lats", "delt_f", "delt_s", "delt_r", "cuff", "biceps", "triceps", "grip", "forearm", "hand")
LOWER = ("hipflex", "glutes", "quads", "hams", "adductor", "calves", "shin")
TRUNK = ("abs", "oblique", "erector", "ql")


def age_sex_factors(g) -> dict:
    """나이·성별 → 몸 변화 배율 (문헌 대표값, 개인차 큼).
    근감소: 30–50 세 −0.5 %/년, 50 세 이후 −1 %/년 (Janssen 2000; Mitchell 2012), 속근 단면적이 더 줄어듦 (Lexell 1988).
    키: 40 세 이후 척추 압박으로 ~0.1 cm/년 감소 (Sorkin 1999). 골밀도: 40 세 이후 −0.5 %/년, 여성은 폐경(50) 후 5 년 −2 %/년.
    가동범위: 고관절 굴곡·발목 배측굴곡·어깨 거상이 나이에 따라 감소 (Roach & Miles 1991). VO2max: 25 세 이후 ~−1 %/년 (Fleg 2005).
    여성: 키 ~163/175 cm (체절 ×0.93), 골반 폭 ~×1.12 → 고관절 중심·골반 부착점이 바깥 (Q각↑), 근력 상체 0.55·하체 0.70·몸통 0.65 배,
    지근 비율 조금 높음, VO2max ~−20 % (헤모글로빈↓·근육량↓), 체지방 기본 25–30 %(하체형)."""
    age = float(getattr(g, "age", 25.0))
    fem = getattr(g, "sex", "male") == "female"
    sarc = 1.0 - 0.005 * float(np.clip(age - 30, 0, 20)) - 0.010 * max(0.0, age - 50)
    sarc = max(sarc, 0.45)
    fast_shift = -0.002 * max(0.0, age - 40) - (0.04 if fem else 0.0)        # 속근 위축 → 유효 속근 비율↓
    height_loss_cm = 0.1 * max(0.0, age - 40) + (0.05 * max(0.0, age - 50) if fem else 0.0)
    bmd = 1.0 - 0.005 * max(0.0, age - 40)
    if fem:
        bmd -= 0.02 * float(np.clip(age - 50, 0, 5)) + 0.005 * max(0.0, age - 55)
    grp = {}
    for k in UPPER:
        grp[k] = sarc * (0.55 if fem else 1.0)
    for k in LOWER:
        grp[k] = sarc * (0.70 if fem else 1.0)
    for k in TRUNK:
        grp[k] = sarc * (0.65 if fem else 1.0)
    return dict(age=age, female=fem, strength=grp, fast_shift=fast_shift, stature=0.93 if fem else 1.0,
                trunk_loss=height_loss_cm, pelvis=1.12 if fem else 1.0, bmd=max(bmd, 0.4),
                rom=dict(rom_hip_flex=-0.20 * max(0.0, age - 40), rom_ankle_df=-0.15 * max(0.0, age - 40),
                         rom_shoulder_elv=-0.25 * max(0.0, age - 40), rom_knee_flex=-0.10 * max(0.0, age - 40)),
                recovery=float(np.clip(1.0 - 0.008 * max(0.0, age - 30), 0.5, 1.0)),
                vo2=float(np.clip(1.0 - 0.01 * max(0.0, age - 25), 0.35, 1.0)) * (0.80 if fem else 1.0),
                flex=0.1 if fem else 0.0)


# 지방 분포: (body 이름, 복부형 가중, 하체형 가중)
FAT_REGIONS = [
    ("torso", 0.30, 0.18), ("lumbar1", 0.03, 0.02), ("lumbar2", 0.03, 0.02), ("lumbar3", 0.03, 0.02),
    ("lumbar4", 0.03, 0.02), ("lumbar5", 0.03, 0.02), ("sacrum", 0.15, 0.17), ("pelvis", 0.12, 0.17),
    ("femur_r", 0.07, 0.13), ("femur_l", 0.07, 0.13), ("tibia_r", 0.015, 0.03), ("tibia_l", 0.015, 0.03),
    ("humerus_r", 0.04, 0.04), ("humerus_l", 0.04, 0.04), ("ulna_r", 0.005, 0.005), ("ulna_l", 0.005, 0.005),
    ("head", 0.02, 0.01),
]

# 외부 웨이트 장착 위치
LOAD_SLOTS = {
    "vest": ("중량 조끼", ["torso"]),
    "belt": ("딥 벨트 (허리 원판)", ["pelvis"]),
    "ankle": ("발목 웨이트 (양쪽)", ["tibia_r", "tibia_l"]),
    "wrist": ("손목 웨이트 (양쪽)", ["ulna_r", "ulna_l"]),
    "thigh": ("허벅지 웨이트 (양쪽)", ["femur_r", "femur_l"]),
}

# 화면/표 표시용 부위 묶음
SEGMENTS = [
    ("머리", ["head", "neck"]), ("몸통(흉부)", ["torso", "chest_r", "Abdomen"]),
    ("요추", ["lumbar1", "lumbar2", "lumbar3", "lumbar4", "lumbar5"]), ("골반", ["sacrum", "pelvis"]),
    ("오른팔 위", ["humerus_r", "scapula_r", "clavicle_r"]), ("왼팔 위", ["humerus_l", "scapula_l", "clavicle_l"]),
    ("오른팔 아래+손", ["ulna_r", "radius_r"]), ("왼팔 아래+손", ["ulna_l", "radius_l"]),
    ("오른 허벅지", ["femur_r", "patella_r"]), ("왼 허벅지", ["femur_l", "patella_l"]),
    ("오른 정강이", ["tibia_r"]), ("왼 정강이", ["tibia_l"]),
    ("오른 발", ["talus_r", "calcn_r", "toes_r"]), ("왼 발", ["talus_l", "calcn_l", "toes_l"]),
]


@dataclass
class Genome:
    name: str = "평균인"
    seed: int = 0
    fiber_count: dict = field(default_factory=dict)     # 근육군 → 상대 근섬유 수 (1.0 = 평균)
    fast_frac: dict = field(default_factory=dict)       # 근육군 → 속근 비율
    insertion: dict = field(default_factory=dict)       # 근육군 → 부착점 거리 배율 (1.0 = 평균)
    size_max: float = 2.2      # 근섬유 굵기 성장 상한 (배)
    responder: float = 1.0     # 훈련 반응성
    recovery: float = 1.0      # 회복력
    resilience: float = 1.0    # 근육·힘줄 내구성 (부상 저항)
    metabolism: float = 1.0    # 기초대사 배율
    fat_frac: float = 0.15     # 시작 체지방률
    fat_pattern: float = 0.5   # 0 = 복부형, 1 = 하체형
    seg_thigh: float = 1.0     # 대퇴(넙다리뼈) 길이 배율 (원본 40 cm)
    seg_shank: float = 1.0     # 정강이 길이 배율 (원본 40 cm)
    seg_trunk: float = 1.0     # 몸통(요추 + 흉곽, 골반→어깨) 길이 배율
    seg_upper_arm: float = 1.0  # 위팔 길이 배율 (원본 29 cm)
    seg_forearm: float = 1.0   # 아래팔 길이 배율 (원본 24 cm)
    bone_width: float = 1.0    # 뼈 굵기·관절 크기 배율 (골격 체격; 손목·무릎 너비 개인차 ±~8 %): 뼈 축에 수직인 성분 —
                               # 근육 부착점·관절 중심의 옆 거리, 감김 형상(관절 둥근 면) 반지름, 뼈 메시·충돌 형상 굵기, 뼈 질량 ×w²
    rom_ankle_df: float = 40.0     # 발목 배측굴곡 한계 ° (체중 부하 런지 정상 35–45°)
    rom_hip_flex: float = 130.0    # 고관절 굴곡 한계 ° (무릎 굽힌 수동 굴곡 정상 ~120–140°; 원본 모델 120° 는 바닥 데드리프트가 안 됨)
    rom_knee_flex: float = 140.0   # 무릎 굴곡 한계 ° (수동 ~135–150°, 모델 원본 120° — 자전거 위 사점에서 한계에 걸렸음)
    rom_shoulder_elv: float = 180.0  # 어깨 거상 한계 °
    age: float = 25.0          # 나이: 근감소(속근 먼저)·키 감소(척추 압박)·골밀도·가동범위·회복·VO2max
    sex: str = "male"          # "male" / "female": 체격·골반 폭(Q각)·부위별 근력·섬유형·체지방 분포

    def get(self, table: str, key: str, default: float) -> float:
        return float(getattr(self, table).get(key, default))

    def to_dict(self):
        return dict(self.__dict__)

    @staticmethod
    def from_dict(dct):
        g = Genome()
        for k, v in dct.items():
            if hasattr(g, k):
                setattr(g, k, v)
        return g


def preset(name: str, groups: list[str], seed: int = 0) -> Genome:
    rng = np.random.default_rng(seed)
    g = Genome(name=name, seed=seed)
    if name == "평균인":
        pass
    elif name == "체조 선수형":
        g.fiber_count = {k: 1.15 for k in ("lats", "chest", "delt_f", "delt_s", "delt_r", "biceps", "triceps", "abs", "grip")}
        g.fast_frac = {k: FAST_BASE[k] + 0.1 for k in groups}
        g.insertion = {k: 1.08 for k in ("delt_f", "lats", "biceps", "chest")}
        g.fat_frac, g.responder, g.size_max = 0.09, 1.15, 2.3
    elif name == "마라토너형":
        g.fiber_count = {k: 0.9 for k in groups}
        g.fast_frac = {k: max(0.15, FAST_BASE[k] - 0.2) for k in groups}
        g.fat_frac, g.responder, g.size_max, g.recovery, g.metabolism = 0.10, 0.75, 1.8, 1.2, 1.1
    elif name == "타고난 근육형":
        g.fiber_count = {k: 1.25 for k in groups}
        g.fast_frac = {k: FAST_BASE[k] + 0.08 for k in groups}
        g.responder, g.size_max, g.fat_frac = 1.4, 2.6, 0.14
    elif name == "하드게이너":
        g.fiber_count = {k: 0.85 for k in groups}
        g.responder, g.size_max, g.metabolism, g.fat_frac = 0.6, 1.9, 1.2, 0.11
    elif name == "통뼈·과체중형":
        g.fiber_count = {k: 1.1 for k in groups}
        g.fat_frac, g.fat_pattern, g.metabolism, g.resilience = 0.28, 0.2, 0.9, 1.2
    elif name == "고령 70세 남성":
        g.age, g.fat_frac = 70.0, 0.22
    elif name == "여성 평균":
        g.sex, g.fat_frac, g.fat_pattern = "female", 0.27, 0.8
    elif name == "고령 70세 여성":
        g.sex, g.age, g.fat_frac, g.fat_pattern = "female", 70.0, 0.33, 0.7
    elif name == "랜덤":
        g.fiber_count = {k: float(np.clip(rng.normal(1.0, 0.13), 0.7, 1.35)) for k in groups}
        shift = rng.normal(0, 0.08)
        g.fast_frac = {k: float(np.clip(FAST_BASE[k] + shift + rng.normal(0, 0.05), 0.1, 0.85)) for k in groups}
        g.insertion = {k: float(np.clip(rng.normal(1.0, 0.05), 0.88, 1.12)) for k in groups}
        g.size_max = float(np.clip(rng.normal(2.2, 0.2), 1.7, 2.8))
        g.responder = float(np.clip(rng.lognormal(0, 0.3), 0.5, 1.8))
        g.recovery = float(np.clip(rng.normal(1.0, 0.15), 0.7, 1.35))
        g.resilience = float(np.clip(rng.normal(1.0, 0.15), 0.7, 1.35))
        g.metabolism = float(np.clip(rng.normal(1.0, 0.08), 0.85, 1.2))
        g.fat_frac = float(np.clip(rng.normal(0.17, 0.05), 0.07, 0.35))
        g.fat_pattern = float(rng.uniform(0.1, 0.9))
    return g


PRESETS = ["평균인", "체조 선수형", "마라토너형", "타고난 근육형", "하드게이너", "통뼈·과체중형", "고령 70세 남성", "여성 평균", "고령 70세 여성", "랜덤"]


class Body:
    """유전형을 근육(부착점·섬유 비율)과 부위별 질량에 적용."""

    def __init__(self, gm, mus_idx: np.ndarray, anatomy):
        m = gm.m
        self.gm, self.m, self.mus, self.anat = gm, m, mus_idx, anatomy
        rid = m.body_rootid[gm.root_body]                    # 사람 몸 = 골반 루트 아래만 (자전거 크랭크·페달은 따로 월드에 붙어 있음)
        self.human = np.array([b for b in range(1, m.nbody) if m.body_mocapid[b] < 0 and m.body_rootid[b] == rid])
        self.mass0 = m.body_mass.copy()
        self.inertia0 = m.body_inertia.copy()
        self.inertia_orig = m.body_inertia.copy()
        self.body_pos0 = m.body_pos.copy()
        self.body_ipos0 = m.body_ipos.copy()
        self.geom_pos0 = m.geom_pos.copy()
        self.jnt_range0 = m.jnt_range.copy()
        self.seg_scale = np.ones(m.nbody)      # body 별 길이 배율 (체형)
        self.site_pos0 = m.site_pos.copy()
        # 체형: 무릎 결합 병진(정강이·무릎뼈가 무릎 각도의 다항식으로 미끄러짐)·뼈 메시도 뼈 길이에 맞춰 늘림
        self.eq_data0 = m.eq_data.copy()
        self.mesh_vert0 = m.mesh_vert.copy()
        self.mesh_changed: set = set()          # 바뀐 메시 id (화면: viewer.update_mesh)
        self.lr0 = m.actuator_lengthrange.copy()
        self.vmax0 = m.actuator_gainprm[:, 6].copy()
        self.total0 = float(self.mass0[self.human].sum())
        self.lean0 = self.total0 * (1 - BASE_FAT_FRAC)
        self.bid = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b): b for b in range(m.nbody)}
        # 근육 경로: 시작(기시) 사이트, 끝(정지) 사이트
        self.origin_site, self.insert_site = [], []
        self.wrap_geoms = []
        self.insert_sites_all = []              # 정지 뼈 위의 모든 경유점 (감김 형상은 wrap_geoms)
        self.geom_size0 = m.geom_size.copy()
        for a in mus_idx:
            t = m.actuator_trnid[a, 0]
            adr, num = m.tendon_adr[t], m.tendon_num[t]
            sites = [m.wrap_objid[k] for k in range(adr, adr + num) if m.wrap_type[k] == mujoco.mjtWrap.mjWRAP_SITE]
            self.wrap_geoms.append([int(m.wrap_objid[k]) for k in range(adr, adr + num)
                                    if m.wrap_type[k] in (mujoco.mjtWrap.mjWRAP_SPHERE, mujoco.mjtWrap.mjWRAP_CYLINDER)])
            self.origin_site.append(sites[0])
            self.insert_site.append(sites[-1])
            self.insert_sites_all.append([x for x in sites if m.site_bodyid[x] == m.site_bodyid[sites[-1]]])
        self.origin_body = m.site_bodyid[self.origin_site]
        self.insert_body = m.site_bodyid[self.insert_site]
        # 근육 질량 추정: m = ρ · PCSA · L0,  PCSA = F0/σ  (σ 는 전체 근육량 ≈ 제지방의 45% 가 되도록 보정)
        prm = m.actuator_gainprm[mus_idx]
        L0 = (self.lr0[mus_idx, 1] - self.lr0[mus_idx, 0]) / np.maximum(1e-9, prm[:, 1] - prm[:, 0])
        vol_per_sigma = prm[:, 2] * L0
        self.sigma = MUSCLE_DENSITY * vol_per_sigma.sum() / (0.45 * self.lean0)
        self.muscle_mass0 = MUSCLE_DENSITY * vol_per_sigma / self.sigma
        self.fat_kg = self.total0 * BASE_FAT_FRAC
        self.loads: dict[str, float] = {k: 0.0 for k in LOAD_SLOTS}
        self.equip: dict[str, float] = {"eq_back": 0.0, "eq_front": 0.0, "eq_hand_r": 0.0, "eq_hand_l": 0.0}
        self.genome = Genome()
        self.fiber_count = np.ones(len(mus_idx))
        self.fast = np.array([FAST_BASE.get(anatomy.keys[g], 0.5) if g >= 0 else 0.5 for g in anatomy.group_of])
        self.insertion = np.ones(len(mus_idx))
        self.extra_mass = np.zeros(m.nbody)
        self.h = None                       # Homeostasis (나중에 연결)
        self.pockets = {k: 0.0 for k in ("pk_front_r", "pk_front_l", "pk_back_r", "pk_back_l", "pk_chest",
                                         "pk_jacket_r", "pk_jacket_l", "backpack")}
        self.pocket_items = {k: [] for k in self.pockets}
        self.jiggle = 0.6                   # 지방 중 출렁이는 비율
        self.head_fix = True
        self.tone = {}                      # 출렁임 부위 → 아래 근육 긴장도 (0~1)
        self.wob_mass = {}
        self.wob_freq = {}
        self.clothes_kg = 0.0
        self._setup_organs()

    # ------------------------------------------------------------------ 장기
    def _setup_organs(self):
        """원본 모델은 장기 질량이 몸통 뼈에 뭉쳐 있다 → 해부학 위치의 개별 질량으로 분리(총질량 보존).
        또 원본 머리(2.1 kg)는 실제(약 5 kg)보다 가벼워서 몸통에서 3 kg 를 머리로 옮겨 보정."""
        bid = self.bid
        base = self.mass0.copy()
        if self.head_fix:
            base[bid["torso"]] -= 3.0
            base[bid["head"]] += 3.0
        self.organ_base = {"heart": 0.30, "lungs": 1.10, "liver": 1.60, "kidneys": 0.30, "intestines": 2.0,
                           "bladder": 0.05, "stomach": 0.15}
        trunk = [bid[n] for n in ("torso", "lumbar1", "lumbar2", "lumbar3", "lumbar4", "lumbar5", "sacrum")]
        tot = sum(self.organ_base.values())
        share = base[trunk] / base[trunk].sum()
        base[trunk] -= tot * share
        self.brain_base, self.csf_base = 1.40, 0.15
        base[bid["head"]] -= self.brain_base + self.csf_base
        for k, v in self.organ_base.items():
            b = bid["wob_stomach"] if k == "stomach" else bid[f"att_{k}"]
            base[b] = v
        base[bid["wob_brain"]] = self.brain_base
        base[bid["att_csf"]] = self.csf_base
        self.base = base
        self.base0 = base.copy()
        self.total_base = float(base[self.human].sum())

    # ------------------------------------------------------------------ 유전
    def set_genome(self, g: Genome, reset_fat: bool = True):
        self.genome = g
        self.age_sex = age_sex_factors(g)
        self.bmd = self.age_sex["bmd"]                  # 골밀도 (젊은 성인 = 1)
        an = self.anat
        rng = np.random.default_rng(g.seed + 7)
        noise = rng.normal(0, 0.03, len(self.mus))    # 같은 근육군 안 개별 근육 편차
        for i, gi in enumerate(an.group_of):
            key = an.keys[gi] if gi >= 0 else ""
            self.fiber_count[i] = max(0.25, g.get("fiber_count", key, 1.0) * (1 + noise[i]) * self.age_sex["strength"].get(key, 1.0))
            self.fast[i] = float(np.clip(g.get("fast_frac", key, FAST_BASE.get(key, 0.5)) + self.age_sex["fast_shift"], 0.05, 0.95))
            self.insertion[i] = g.get("insertion", key, 1.0)
        self.apply_rom()
        self.apply_attachments()
        self.apply_fiber_type()
        if reset_fat:
            # 체지방률은 그 사람의 제지방 기준 (체격·근육량·근감소 반영) — 예전엔 원본 남성 제지방으로 계산해 여성 몸무게가 85 kg 로 나옴
            base_fat = self.total0 * BASE_FAT_FRAC
            lean = self.total_base - base_fat + float((self.muscle_mass0 * (self.fiber_count - 1.0)).sum())
            self.fat_kg = lean * g.fat_frac / (1 - g.fat_frac)

    def apply_rom(self):
        """개인 관절 가동범위: 굴곡(상한) 한계를 유전형 값으로. 원본보다 넓히면 근육은 lengthrange 밖 길이에서도
        힘-길이·수동 곡선대로 계산됨 (힘이 줄고 수동 저항이 커짐)."""
        m = self.m
        m.jnt_range[:] = self.jnt_range0
        for key, joints in ROM_JOINTS.items():
            v = getattr(self.genome, key, None)
            if v is None:
                continue
            v = float(v) + getattr(self, "age_sex", {}).get("rom", {}).get(key, 0.0)     # 나이에 따른 감소
            for jn in joints:
                j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)
                if j >= 0 and m.jnt_limited[j]:        # 이 네 관절은 모두 + 방향이 굴곡(배측굴곡·거상)
                    m.jnt_range[j, 1] = max(np.radians(float(v)), m.jnt_range[j, 0] + 0.1)
        # 해부학적 가동범위는 따로 두고 (인대 저항이 여기서 시작 — ligament.py), MuJoCo 딱딱한 한계는 뼈끼리 닿는 곳(+25°)으로
        self.anat_range = m.jnt_range.copy()
        if LIGAMENTS:
            from .ligament import ligament_joints, BONE_MARGIN
            js = ligament_joints(m, self.gm)
            m.jnt_range[js, 0] -= BONE_MARGIN
            m.jnt_range[js, 1] += BONE_MARGIN

    def _bone_axis(self, b):
        """뼈의 긴 축 (body 좌표계 단위 벡터): 팔다리 = 먼 쪽 자식 관절 방향, 몸통 = 위(y)."""
        m = self.m
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ""
        side = nm[-2:] if nm[-2:] in ("_r", "_l") else ""
        dist = {"femur": ["tibia"], "tibia": ["talus"], "humerus": ["ulna"], "ulna": ["radius", "lunate"], "radius": ["lunate"]}
        base = nm[:-2] if side else nm
        if base in dist:
            v = sum(self.body_pos0[self.bid[c + side]] for c in dist[base])
            return v / np.linalg.norm(v)
        return np.array([0.0, 1.0, 0.0])

    def _apply_segments(self):
        """체형(뼈 길이 비율): 뼈의 긴 축 방향 성분만 k 배 (자식 관절 위치·근육 경유점·형상 위치·질량중심).
        굵기·모멘트암의 가로 성분은 그대로 (Neon 지적: 3차원으로 늘리면 뼈가 굵어지고 모멘트암이 같이 변함).
        질량 ×k (같은 굵기), 관성 = 2차 모멘트 텐서를 긴 축으로 늘려서 다시 계산. 무릎 결합 병진 계수·뼈 메시도 긴 축으로 늘림."""
        m, g = self.m, self.genome
        m.body_pos[:] = self.body_pos0
        m.body_ipos[:] = self.body_ipos0
        m.geom_pos[:] = self.geom_pos0
        slide_eq = [e for e in range(m.neq) if m.eq_type[e] == mujoco.mjtEq.mjEQ_JOINT and m.eq_obj2id[e] >= 0
                    and m.jnt_type[m.eq_obj1id[e]] == mujoco.mjtJoint.mjJNT_SLIDE]
        for e in slide_eq:
            m.eq_data[e, :5] = self.eq_data0[e, :5]
        prev_mesh = set(self.mesh_changed)
        for mid in prev_mesh:
            a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
            m.mesh_vert[a:a + n] = self.mesh_vert0[a:a + n]
        mesh_ref = np.bincount(m.geom_dataid[m.geom_type == mujoco.mjtGeom.mjGEOM_MESH], minlength=m.nmesh)
        self.mesh_changed = set()
        self.base = self.base0.copy()
        self.inertia0 = self.inertia_orig.copy()
        self.seg_scale = np.ones(m.nbody)
        asx = getattr(self, "age_sex", None) or age_sex_factors(g)
        bw = float(getattr(g, "bone_width", 1.0))
        for key, names in BONE_SCALE.items():
            k = float(getattr(g, key, 1.0)) * asx["stature"]
            if key == "seg_trunk":
                k *= max(0.8, 1.0 - asx["trunk_loss"] / 41.0)       # 척추 압박으로 몸통(골반→어깨 ~41 cm)이 짧아짐
            w = bw if key != "seg_trunk" else 1.0                   # 몸통 너비는 골반·흉곽 쪽 (뼈 굵기 아님)
            if abs(k - 1.0) < 1e-6 and abs(w - 1.0) < 1e-6:
                continue
            for n in names:
                b = self.bid.get(n)
                if b is None:
                    continue
                u = self._bone_axis(b)
                Ab = w * np.eye(3) + (k - w) * np.outer(u, u)        # 긴 축 ×k, 수직 ×w (대칭 행렬)
                stretch = lambda V, Ab=Ab: V @ Ab
                self.seg_scale[b] = k
                kids = np.where(m.body_parentid == b)[0]
                m.body_pos[kids] = stretch(self.body_pos0[kids])
                sites = np.where(m.site_bodyid == b)[0]
                m.site_pos[sites] = stretch(self.site_pos0[sites])
                geoms = np.where(m.geom_bodyid == b)[0]
                m.geom_pos[geoms] = stretch(self.geom_pos0[geoms])
                for gi in geoms:
                    if m.geom_type[gi] in (mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER) and m.geom_contype[gi]:
                        R = np.zeros(9)
                        mujoco.mju_quat2Mat(R, m.geom_quat[gi])
                        if abs(R.reshape(3, 3)[:, 2] @ u) > 0.8:          # 뼈와 나란한 충돌 형상만 길이를 늘림
                            m.geom_size[gi, 1] = self.geom_size0[gi, 1] * k
                    if m.geom_type[gi] in (mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_SPHERE):
                        m.geom_size[gi, 0] = self.geom_size0[gi, 0] * w   # 굵기 · 관절 둥근 면(감김 구·원통) 반지름
                    elif m.geom_type[gi] == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
                        m.geom_size[gi, :3] = self.geom_size0[gi, :3] * w
                m.body_ipos[b] = stretch(self.body_ipos0[b])
                # 결합 병진 관절 (자식 몸에 있는 슬라이드, 부모 = 이 뼈 좌표): 다항식 계수 × 뼈 긴 축 성분 배율
                for e in slide_eq:
                    j = m.eq_obj1id[e]
                    cb = m.jnt_bodyid[j]
                    if m.body_parentid[cb] != b:
                        continue
                    Rc = np.zeros(9)
                    mujoco.mju_quat2Mat(Rc, m.body_quat[cb])
                    ax = Rc.reshape(3, 3) @ m.jnt_axis[j]
                    c2 = float(ax @ u) ** 2
                    m.eq_data[e, :5] = self.eq_data0[e, :5] * (1.0 + (k - 1.0) * c2 + (w - 1.0) * (1.0 - c2))   # 무릎뼈 등: 수직 성분은 굵기 배율
                # 뼈 메시 (그림): 몸 좌표에서 긴 축으로 늘림 (메시 좌표 = 형상 좌표, 여러 형상이 같이 쓰는 메시는 그대로)
                for gi in geoms:
                    if m.geom_type[gi] != mujoco.mjtGeom.mjGEOM_MESH:
                        continue
                    mid = int(m.geom_dataid[gi])
                    if mid < 0 or mesh_ref[mid] != 1:
                        continue
                    Rg = np.zeros(9)
                    mujoco.mju_quat2Mat(Rg, m.geom_quat[gi])
                    Rg = Rg.reshape(3, 3)
                    Mv = Rg.T @ Ab @ Rg
                    a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
                    m.mesh_vert[a:a + n] = (self.mesh_vert0[a:a + n] @ Mv.T).astype(m.mesh_vert.dtype)
                    self.mesh_changed.add(mid)
                self.base[b] = self.base0[b] * k * (1.0 + 0.2 * (w * w - 1.0))   # 분절 질량 중 뼈 몫 ~20 % 만 단면적(w²)으로
                # 관성: 주축 좌표계에서 2차 모멘트 S = tr(I)/2 − I, 긴 축으로 A = 1 + (k−1)uuᵀ 늘림 → I' = tr(S')·1 − S'.
                # 질량 배율(~k)은 apply_mass 가 곱하므로 여기선 모양만.
                R = np.zeros(9)
                mujoco.mju_quat2Mat(R, m.body_iquat[b])
                ui = R.reshape(3, 3).T @ u
                I = np.diag(self.inertia_orig[b])
                Sm = 0.5 * np.trace(I) * np.eye(3) - I
                A = w * np.eye(3) + (k - w) * np.outer(ui, ui)
                S2 = A @ Sm @ A.T
                I2 = np.trace(S2) * np.eye(3) - S2
                self.inertia0[b] = np.maximum(np.diag(I2), 1e-9)
        # 체구 (여성 ×0.93): 길이 말고 너비·두께도 같이 작아짐 → 모든 몸 부위 질량 ×k² (길이 몫 ×k 는 위에서), 관성도 같은 비율
        st = asx["stature"]
        if abs(st - 1.0) > 1e-6:
            self.base[self.human] *= st * st
            self.inertia0[self.human] *= st * st
        # 골반 폭 (여성 ~×1.12): 고관절 중심과 골반 근육 부착점·형상의 좌우 성분을 넓힘 → Q각·외전근 모멘트암이 달라짐
        pw = asx["pelvis"]
        if abs(pw - 1.0) > 1e-6:
            pb = self.bid.get("pelvis")
            kids = np.where(m.body_parentid == pb)[0]
            m.body_pos[kids, 2] = m.body_pos[kids, 2] * pw
            sites = np.where(m.site_bodyid == pb)[0]
            m.site_pos[sites, 2] = m.site_pos[sites, 2] * pw
            geoms = np.where(m.geom_bodyid == pb)[0]
            m.geom_pos[geoms, 2] = m.geom_pos[geoms, 2] * pw
        self.total_base = float(self.base[self.human].sum())
        self.mesh_dirty = prev_mesh | self.mesh_changed   # 화면에 다시 올릴 메시 (원래로 돌린 것 포함)

    def hip_width(self):
        """좌우 고관절 중심 간격 cm (여성은 골반 폭 ×1.12). 해부학적 Q각은 이 골격에서 대퇴가 선 자세에 수직이라 직접 안 나옴 —
        넓은 골반 + 발 간격 고정(기법 경로)일 때 대퇴가 안쪽으로 기울어 무릎 외반 경향으로 나타남."""
        m = self.m
        return 100 * float(abs(m.body_pos[self.bid["femur_r"]][2] - m.body_pos[self.bid["femur_l"]][2]))

    def segment_lengths(self):
        """현재 체형의 뼈 길이 cm (오른쪽)."""
        m = self.m
        L = lambda child: 100 * float(np.linalg.norm(m.body_pos[self.bid[child]]))
        Ly = lambda child: 100 * float(m.body_pos[self.bid[child]][1])
        trunk = sum(Ly(n) for n in ("lumbar4", "lumbar3", "lumbar2", "lumbar1", "torso", "Arm_attachment"))   # 세로 성분만
        return dict(대퇴=L("tibia_r"), 정강이=L("talus_r"), 몸통=trunk, 위팔=L("ulna_r"), 아래팔=L("lunate_r"))

    def apply_attachments(self):
        """체형(뼈 길이) + 정지점(insertion) 사이트를 그 뼈의 관절 중심(body 원점)에서 멀리/가깝게 → 모멘트암 변화.
        lengthrange: 체형은 기준 자세 경로 길이 비율로 곱해 늘림(근섬유·힘줄이 뼈와 같이 길어짐 → 정규화 길이·가동 비율 유지),
        부착점은 길이 차만큼 옮김(같은 근육이 다른 자리에 붙음)."""
        m = self.m
        sd = mujoco.MjData(m)
        sd.qpos[:] = m.key_qpos[0] if m.nkey else m.qpos0
        m.site_pos[:] = self.site_pos0
        m.geom_size[:] = self.geom_size0
        m.body_pos[:] = self.body_pos0
        m.body_ipos[:] = self.body_ipos0
        m.geom_pos[:] = self.geom_pos0
        mujoco.mj_forward(m, sd)
        L_orig = sd.actuator_length[self.mus].copy()
        self._apply_segments()
        gsize_seg = m.geom_size.copy()
        mujoco.mj_forward(m, sd)
        L_seg = sd.actuator_length[self.mus].copy()
        lr_seg = self.lr0[self.mus] * (L_seg / np.maximum(L_orig, 1e-6))[:, None]
        site_seg = m.site_pos.copy()
        L_before = L_seg
        for i, sl in enumerate(self.insert_sites_all):
            for s in sl:
                m.site_pos[s] = site_seg[s] * self.insertion[i]
        # 감김 형상 반지름도 같은 비율로 (여러 근육이 공유하면 평균 배율)
        acc = {}
        for i, gl in enumerate(self.wrap_geoms):
            for g in gl:
                acc.setdefault(g, []).append(self.insertion[i])
        for g, fs in acc.items():
            m.geom_size[g, 0] = gsize_seg[g, 0] * float(np.mean(fs))
        mujoco.mj_forward(m, sd)
        dL = sd.actuator_length[self.mus] - L_before
        m.actuator_lengthrange[self.mus] = lr_seg + dL[:, None]
        # MuJoCo 는 subtree_com 등에 컴파일 때 질량을 쓰는 곳이 있어 apply_mass 가 다시 맞춤 (여기선 기본 질량만 바꿈)

    def apply_fiber_type(self):
        # 속근이 많을수록 최대 수축 속도↑ (vmax: 최적길이/초)
        self.vmax_gen = self.vmax0[self.mus] * (0.75 + 0.5 * self.fast)
        self.m.actuator_gainprm[self.mus, 6] = self.vmax_gen

    # ------------------------------------------------------------------ 질량
    def apply_mass(self, muscle_scale: np.ndarray):
        """muscle_scale: 근육별 현재 단면적 배율 (근섬유 수 × 굵기). 1 = 원본 모델.
        질량 구성: 기준(장기 분리·머리 보정) + 근육량 변화 + 지방 변화 + 출렁임 분리 + 장기 내용물
                 + 혈액 이동 + 체수분 + 옷 + 주머니 + 외부 웨이트  →  MuJoCo body_mass/inertia"""
        m, bid = self.m, self.bid
        base = self.base
        new = base.copy()
        h = self.h
        self._muscle_scale = muscle_scale
        # 근육량 변화 → 기시/정지 뼈에 반반
        dmm = self.muscle_mass0 * (muscle_scale - 1.0)
        np.add.at(new, self.origin_body, 0.5 * dmm)
        np.add.at(new, self.insert_body, 0.5 * dmm)
        mm_b = np.zeros(m.nbody)
        np.add.at(mm_b, self.origin_body, 0.5 * self.muscle_mass0 * muscle_scale)
        np.add.at(mm_b, self.insert_body, 0.5 * self.muscle_mass0 * muscle_scale)
        # 지방: 총 지방을 분포대로 (원본에 들어있던 15% 는 평균 분포로 빼고 다시 배분)
        p = self.genome.fat_pattern
        w_now = {n: (1 - p) * a + p * b for n, a, b in FAT_REGIONS}
        w_avg = {n: 0.5 * a + 0.5 * b for n, a, b in FAT_REGIONS}
        sn, sa = sum(w_now.values()), sum(w_avg.values())
        fat_b = np.zeros(m.nbody)
        base_fat = self.total0 * BASE_FAT_FRAC
        for n in w_now:
            if n in bid:
                fat_b[bid[n]] = self.fat_kg * w_now[n] / sn
                new[bid[n]] += self.fat_kg * w_now[n] / sn - base_fat * w_avg[n] / sa
        # 출렁이는 살: 해당 부위 지방의 일부 + 연부 근육 일부를 출렁임 질량으로 옮김 (총질량 보존)
        src = {"belly": [("lumbar1", 1), ("lumbar2", 1), ("lumbar3", 1), ("lumbar4", 1), ("lumbar5", 1), ("torso", 0.3)],
               "chest": [("torso", 0.3)], "glutes": [("sacrum", 0.5), ("pelvis", 0.5)],
               "thigh_r": [("femur_r", 0.6)], "thigh_l": [("femur_l", 0.6)],
               "arm_r": [("humerus_r", 0.6)], "arm_l": [("humerus_l", 0.6)]}
        soft = {"glutes": ("pelvis", 0.06), "thigh_r": ("femur_r", 0.08), "thigh_l": ("femur_l", 0.08),
                "arm_r": ("humerus_r", 0.08), "arm_l": ("humerus_l", 0.08), "chest": ("torso", 0.03)}
        for wname, parts in src.items():
            wb = bid[f"wob_{wname}"]
            mw = 0.0
            for n, frac in parts:
                take = min(self.jiggle * frac * fat_b[bid[n]], 0.5 * new[bid[n]])
                new[bid[n]] -= take
                mw += take
            if wname in soft:
                n, frac = soft[wname]
                take = min(frac * mm_b[bid[n]], 0.3 * new[bid[n]])
                new[bid[n]] -= take
                mw += take
            new[wb] = max(mw, 0.02)
        # 장기 내용물·수분·혈액 (항상성 상태)
        clothes_kg = 0.0
        if h is not None:
            st, gt = h.stomach, h.gut
            new[bid["wob_stomach"]] = self.organ_base["stomach"] + st["food"] + st["water"]
            new[bid["att_intestines"]] = self.organ_base["intestines"] + gt["food"] + gt["water"] + h.residue
            new[bid["att_bladder"]] = self.organ_base["bladder"] + h.urine
            wd = h.water_deficit
            new[bid["wob_brain"]] = self.brain_base - 0.01 * wd      # 탈수 시 뇌 수분도 약간 감소
            new[bid["att_csf"]] = max(0.08, self.csf_base - 0.008 * wd)
            new += h.blood_shift()                                     # 혈류 재분배 + 혈장 감소
            rest = wd * (1 - 0.12) - 0.018 * wd                       # 나머지 체수분 결핍: 제지방 비례
            lean_w = np.maximum(base, 0) * (self.mass0 > 0.3)
            new -= rest * lean_w / max(lean_w.sum(), 1e-9)
            from .homeostasis import CLOTHES
            _, clothes_kg, dist = CLOTHES[h.clothes]
            for n, frac in dist.items():
                new[bid[n]] += clothes_kg * frac
        # 주머니
        for slot, kg in self.pockets.items():
            new[bid[f"att_{slot}"]] = 1e-4 + kg
        # 기구 (바벨·덤벨·케틀벨)
        for slot in ("eq_back", "eq_front", "eq_hand_r", "eq_hand_l"):
            new[bid[f"att_{slot}"]] = 1e-4 + self.equip.get(slot, 0.0)
        # 외부 웨이트
        for slot, kg in self.loads.items():
            bodies = LOAD_SLOTS[slot][1]
            for bn in bodies:
                new[bid[bn]] += kg / len(bodies)
        new = np.where(self.mass0 > 0, np.maximum(new, 1e-4), 0.0)
        # 관성: 뼈는 질량비로, 장기·출렁임·주머니는 구로 근사
        ratio = np.where(self.mass0 > 1e-3, new / np.maximum(self.mass0, 1e-9), 1.0)
        inertia = self.inertia0 * ratio[:, None]
        for name in list(self.gm.wobble) + list(self.gm.attach):
            b = bid[("wob_" if name in self.gm.wobble else "att_") + name]
            r = (3 * new[b] / (4 * np.pi * 1000)) ** (1 / 3)
            inertia[b] = 0.4 * new[b] * r * r + 1e-8
        m.body_mass[:] = new
        m.body_inertia[:] = inertia
        # MuJoCo 는 subtree_com 계산에 컴파일 때의 body_subtreemass 를 쓴다 → 질량을 바꾸면 직접 갱신해야 함
        sub = new.copy()
        for b in range(m.nbody - 1, 0, -1):
            sub[m.body_parentid[b]] += sub[b]
        m.body_subtreemass[:] = sub
        cm = getattr(self, "_const_mass", None)
        if SET_CONST and (cm is None or float(np.abs(new - cm).max()) > 0.5):   # 기구·체형이 바뀔 때만 (10 Hz 혈류 이동은 제외)
            self._const_mass = new.copy()
            # 구속 연화용 파생 상수(dof_invweight0 · body_invweight0 · actuator_acc0 …)를 바뀐 질량으로 다시 계산.
            # 예전에는 컴파일 때 값(바벨 자리 0.1 g)이 남아, 무거운 바벨·체형 변화 뒤에도 용접·접촉의 연화 정도가 그대로였음
            mujoco.mj_setConst(m, mujoco.MjData(m))           # 새 데이터에서 계산 (qpos0 자세로 덮어써서 실제 상태와 분리)
        self.extra_mass = new - self.base
        self.clothes_kg = clothes_kg
        self.gm.total_mass = float(new[self.human].sum())
        self.muscle_kg = float((self.muscle_mass0 * muscle_scale).sum())
        self._tune_wobble()

    def _tune_wobble(self):
        """출렁임 스프링: k = m(2πf)², 감쇠 c = 2ζ√(km). 지방 많으면 말랑(f↓), 근육이 긴장하면 단단(f↑)."""
        from .model import WOBBLE
        m = self.m
        fat_frac = self.fat_kg / max(self.total_kg, 1)
        for name, (_, _, f0, zeta, _) in WOBBLE.items():
            b, dofs, jids = self.gm.wobble[name]
            mw = float(m.body_mass[b])
            f = f0
            if name not in ("brain", "stomach"):
                f = f0 * np.clip(1.25 - 1.5 * (fat_frac - 0.15), 0.6, 1.6) * (1 + 1.2 * self.tone.get(name, 0.0))
            k = mw * (2 * np.pi * f) ** 2
            c = 2 * zeta * np.sqrt(k * mw)
            m.jnt_stiffness[jids] = k
            m.dof_damping[dofs] = c
            self.wob_mass[name] = mw
            self.wob_freq[name] = f

    def apply_breath(self, disp: float):
        """횡격막 하강 disp(m) 만큼 간·위·장·신장·폐 질량중심을 아래로 (호흡에 따른 장기 이동)."""
        gm = self.gm
        if gm.body_pos0 is None:
            return
        for b, v in gm.breath_organs.items():
            self.m.body_pos[b] = gm.body_pos0[b] + v * disp
        self.breath_disp = disp

    def jiggle_com_shift(self, d) -> np.ndarray:
        """살 출렁임(연조직 변위)에 의한 전신 무게중심 이동 (m)."""
        m = self.m
        shift = np.zeros(3)
        for name, (b, dofs, jids) in self.gm.wobble.items():
            disp_local = d.qpos[m.jnt_qposadr[jids]]
            R = d.xmat[m.body_parentid[b]].reshape(3, 3)
            shift += m.body_mass[b] * (R @ disp_local)
        return shift / max(self.gm.total_mass, 1e-6)

    def blood_com_shift(self, d) -> np.ndarray:
        """혈류 재분배에 의한 무게중심 이동 (m)."""
        if self.h is None:
            return np.zeros(3)
        dm = self.h.blood_shift()
        return (dm[:, None] * d.xipos).sum(axis=0) / max(self.gm.total_mass, 1e-6)

    def organ_table(self):
        m, bid = self.m, self.bid
        names = [("뇌", "wob_brain"), ("뇌척수액", "att_csf"), ("심장", "att_heart"), ("폐", "att_lungs"), ("간", "att_liver"),
                 ("위 (+내용물)", "wob_stomach"), ("장 (+내용물)", "att_intestines"), ("신장", "att_kidneys"),
                 ("방광 (+소변)", "att_bladder")]
        return [(lab, float(m.body_mass[bid[n]]), bid[n]) for lab, n in names]

    @property
    def total_kg(self):
        return float(self.m.body_mass[self.human].sum())

    @property
    def load_kg(self):
        """몸이 아닌 것: 외부 웨이트 + 옷 + 주머니."""
        return float(sum(self.loads.values()) + sum(self.pockets.values()) + getattr(self, "clothes_kg", 0.0)) + sum(self.equip.values())

    @property
    def mass_kg(self):
        """몸무게 = 전체 − 웨이트·옷·주머니. 관절 부하 BW 의 기준 (문헌 BW 는 들고 있는 무게를 뺀 체중)."""
        return self.total_kg - self.load_kg

    def fat_pct(self):
        body = self.mass_kg
        return 100 * self.fat_kg / max(body, 1)

    def lean_kg(self):
        return self.total_kg - self.load_kg - self.fat_kg

    def segment_table(self, d):
        """부위별 질량(kg)과 그 부위 질량중심."""
        m = self.m
        rows = []
        children = {}
        for name in list(self.gm.wobble) + list(self.gm.attach):
            b = self.bid[("wob_" if name in self.gm.wobble else "att_") + name]
            children.setdefault(int(m.body_parentid[b]), []).append(b)
        for label, names in SEGMENTS:
            ids = [self.bid[n] for n in names if n in self.bid]
            ids += [c for i in list(ids) for c in children.get(i, [])]
            mass = float(m.body_mass[ids].sum())
            if mass <= 0:
                continue
            com = (m.body_mass[ids][:, None] * d.xipos[ids]).sum(axis=0) / mass
            extra = float(self.extra_mass[ids].sum())
            rows.append((label, mass, extra, com))
        return rows
