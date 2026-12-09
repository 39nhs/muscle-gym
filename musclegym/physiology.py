"""근육 생리 시뮬레이션 (훈련으로 바뀌는 것).

근육 i 의 최대 등척력:  F0_i = F0_모델_i × 근섬유수_i(유전) × 굵기_i(훈련)
실제로 낼 수 있는 최대 활성도 a_max_i =
    (1 − 급성피로) × (1 − 0.5·손상) × (1 − 0.85·부상) × 글리코겐계수 × 중추계수 × (1 − 0.15·근육통)

[운동 중, 실시간]
  급성 피로   : 크레아틴인산·대사산물. 활성도²에 비례해 쌓이고, 쉬면 수 분 안에 회복. 속근이 빨리 지침.
  글리코겐    : 근육별 연료. 쓰면 줄고 탄수화물로 하루에 걸쳐 회복. 낮으면 힘·지구력↓
  중추 피로   : 고강도 반복 → 신경 구동력↓ (전신). 수면으로 회복.
  근손상      : 신장성(늘어나며 버티는) 수축 + 피로 상태에서 크게 증가. 반복 운동 효과(RBE)로 감소.
  부상        : 손상이 한계를 넘거나 지친 근육에 큰 신장성 부하 → 확률적으로 발생. 회복 며칠.
  동화 자극   : 기계적 장력(높은 활성도) → 회복 시간 동안 근단백질 합성(MPS)으로 소모되며 근비대.
[시간 경과(회복), 시간 단위]
  손상 회복(τ≈28h), 지연성 근육통(DOMS: 손상을 16h 지연 추종 → 24~48h 정점), 부상 회복(τ≈90h)
  MPS(τ≈30h) × 단백질 × 에너지 균형 × 수면 × 훈련 반응성(유전) × (상한까지 남은 여유)
  디트레이닝: 72시간 넘게 자극 없으면 서서히 위축, 에너지 결핍+저단백이면 더 빠르게 분해
  에너지: 섭취 − (기초대사(제지방 기반) + 활동 + 운동) → 체지방 증감 (7700 kcal/kg) → 부위별 질량 변화
  수면 부족 → 회복·합성 효율↓,  코르티솔(스트레스·수면 부족·저혈당) → 회복↓,  테스토스테론/코르티솔 비 → 합성 ±10%
  근 글리코겐: 식사 탄수화물 → 혈당 → 인슐린 → 근육 흡수 (고갈된 근육 우선, 근육 1 kg 당 최대 15 g)
  회복 중 활동: 완전휴식 / 가벼운 활동(혈류↑, 회복 약간↑) / 일상 / 육체노동(회복↓, 에너지·글리코겐 소모)
"""
from __future__ import annotations

import json
import os

import mujoco
import numpy as np

SAVE_PATH = os.path.join(os.path.expanduser("~"), ".muscle_gym_save.json")
SAVE_VERSION = 3

ACTIVITY_LEVELS = ["완전 휴식", "가벼운 활동 (산책·스트레칭)", "일상생활", "육체노동"]
ACT_RECOVERY = [1.0, 1.15, 0.95, 0.6]       # 손상 회복 배율
ACT_NEAT = [150, 400, 700, 1500]            # 하루 활동 소비 kcal
CARB_LEVELS = {"저탄수": 0.2, "보통": 0.5, "고탄수": 0.65}   # 열량 중 탄수화물 비율 → 혈당 → 근 글리코겐
GLYCO_G_PER_KG = 15.0                                          # 근육 1 kg 당 글리코겐 최대 g
LES_EPS = 1e-6     # 마비·파열 근육의 힘 배율 (0 대신 — F0 로 나누는 코드 보호)
LES_FLOOR = 0.5    # 마비·파열 근육 위축 바닥 (굵기). 완전 척수손상 뒤 근육 크기 ~50 % 작음 (Castro 1999 인용 수치)
LES_TAU_WK = 10.0  # 위축 시간상수 (주): 6 주 −20 %, 24 주 −45 % (조정값)


ABS_GAIN = 1.8    # 몸통 굴곡근 보정 (아래 설명). 1.6 은 푸시업 2회째에 엉덩이가 처짐
# 다리 근력 보정: 원본(Rajagopal 계열) 최대 등척성 토크가 무릎 신전 420·굴곡 222·발목 저측굴곡 350 Nm 로 문헌(비훈련 남성
# 무릎 신전 230–300 Knapik 1983, 굴곡 120–160, 저측굴곡 ~140–200)의 1.4–2.5 배 → 대퇴사두 ×0.72 (~300), 햄스트링 ×0.75 (~165),
# 종아리 ×0.55 (~190). 신경 활성 0.85 는 따로 곱해짐. 동작: 백스쿼트 30 kg·데드리프트·프론트 스쿼트·맨몸 스쿼트 그대로,
# 백스쿼트 50 kg 는 보정 전에도 1 회 뒤 무너지던 한계 근처 무게
LEG_GAIN = {"quads": 0.72, "hams": 0.75, "calves": 0.55}
# 전·측면 삼각근·극상근 배율. 예전엔 견갑흉곽 근육이 아예 없어 ×2.0 으로 대신했음. 지금은 승모근 상·하부·전거근 하부를
# 직접 넣고(model.add_scapular_muscles) ×1.5 만 남김: 이 모델의 어깨뼈는 팔 거상에 고정 비율로 묶여 있어
# 으쓱(거상)·내밀기를 따로 못 하고, 중부 승모근·능형근·견갑거근이 없음. ×1.0 이면 90° 굴곡 66 Nm 로 문헌(60–80) 안이지만
# 오버헤드 프레스 15 kg 도 머리 위를 못 지남 (비훈련 남성 1RM 35–45 kg) → ×1.5: 90° ~80 Nm, 프레스 20 kg 3 회
ELEV_PROXY = 1.5


WORK_COST = 2.5     # 양의 근육 일 1 W 당 추가 대사 W (일 + 단축열, 유산소 회복 포함)
ECC_COST = 0.3      # 음의 일 1 W 당 추가 대사 W (신장열)
# 활성·유지열 (완전 활성 1 kg 당 W): Umberger 2003 h_AM = 1.28 × 속근% + 25 W/kg, 유산소 계수 S ~1.4 (논문 1.5).
# 속근 50 % → ~125 W/kg (예전 단일값과 같음). 지근 위주(가자미근 ~20 % 속근 → 71 W/kg)는 싸고 속근 위주는 비쌈.
HEAT_S = 1.4
FAT_KF, FAT_P, FAT_Q, FAT_A0 = 0.0163, 0.4, 20, 0.10     # 근육 국소 피로 (아래 update 주석)


def heat_rate(fast):
    """근육별 활성·유지열 W/kg (완전 활성 기준)."""
    return HEAT_S * (1.28 * 100.0 * np.asarray(fast) + 25.0)


class Physiology:
    def __init__(self, gm, mus_idx: np.ndarray, anatomy, body):
        m = gm.m
        self.m, self.gm, self.mus, self.anat, self.body = m, gm, mus_idx, anatomy, body
        n = len(mus_idx)
        self.F0_gain = m.actuator_gainprm[mus_idx, 2].copy()
        self._t_stretch = None
        self._F_lp = None
        self.tendon_tau = 0.05
        self.tendon_on = False          # 힘줄 탄성 에너지 계산 (실험): 제어기가 강체 힘줄로 힘을 정하므로 기본 끔 — 자전거 +18 %, 스쿼트 −1 %
        self.tendon_W = 0.0
        _sd = mujoco.MjData(m)
        _sd.qpos[:] = m.key_qpos[0] if m.nkey else m.qpos0
        mujoco.mj_forward(m, _sd)
        _prm, _lr = m.actuator_gainprm[mus_idx], m.actuator_lengthrange[mus_idx]
        _L0 = (_lr[:, 1] - _lr[:, 0]) / np.maximum(1e-9, _prm[:, 1] - _prm[:, 0])
        self.tendon_slack = np.maximum(_sd.actuator_length[mus_idx] - _L0, 0.0)   # 힘줄 길이 추정 m
        self.F0_bias = m.actuator_biasprm[mus_idx, 2].copy()
        # 몸통 신전근 보정: 원본 모델의 최대 몸통(L5) 신전 토크가 ~140 Nm 로, 일반 성인 남성 등척성 측정값 200–300 Nm 보다
        # 약해 맨몸 스쿼트·가벼운 데드리프트의 상체 기울기도 못 버팀 → 척추기립근·다열근·요방형근 ×2.2
        # (완전 활성 ~310 Nm, 비훈련자 신경 활성 0.85 적용 시 ~260 Nm = 문헌 범위 중앙)
        back = np.isin(np.asarray(anatomy.group_of), [anatomy.keys.index(k) for k in ("erector", "ql")])
        self.F0_gain[back] *= 2.2
        self.F0_bias[back] *= 2.2
        # 팔꿈치 신전근 보정: 원본 삼두+주근 최대 신전 토크 ~35 Nm (팔꿈치 90°, 완전 활성) 로, 일반 성인 남성
        # 등척성 측정 범위 40–60 Nm 보다 약해 푸시업 바닥에서 팔이 무너짐 → ×1.5 (~52 Nm, 신경 활성 0.85 적용 시 ~45 Nm)
        tri = np.asarray(anatomy.group_of) == anatomy.keys.index("triceps")
        self.F0_gain[tri] *= 1.5
        self.F0_bias[tri] *= 1.5
        # 어깨 거상 보정 (예전): 원본 팔 모델에는 견갑흉곽 근육(승모근·전거근)이 없어 거상을 삼각근·극상근만 담당.
        # 지금은 그 근육들을 직접 추가해 ELEV_PROXY = 1 (아래는 예전 사정).
        # 실제로는 견갑상완 리듬(2:1)으로 거상의 ~1/3 을 견갑골 상방회전이 맡아 머리 위 근력이 훨씬 큼
        # (모델 90° 굴곡 ~48 Nm, 135° ~30 Nm → 빈 바 20 kg 오버헤드 프레스도 이마 높이에서 멈춤) → 전·측면 삼각근, 극상근 ×2.0
        # (×1.5 는 여전히 이마 높이에서 정지, ×2.0 에서 빈 바가 올라감 — 비훈련 남성 프레스 1RM 35–45 kg 보다는 아직 약함)
        names = anatomy.names
        elev = np.asarray(anatomy.group_of) == anatomy.keys.index("delt_f")
        elev |= np.asarray(anatomy.group_of) == anatomy.keys.index("delt_s")
        elev |= np.array([nm.startswith("SUPSP") for nm in names], dtype=bool)
        self.F0_gain[elev] *= ELEV_PROXY
        self.F0_bias[elev] *= ELEV_PROXY
        # 몸통 굴곡근(복직근·복사근) 보정: 원본 최대 몸통 굴곡 토크(L5) ~126 Nm, 남성 측정 150–250 Nm.
        # 이전엔 바로 선 자세에서부터 늘어난 복직근의 '수동 장력'이 플랭크·푸시업에서 몸통 처짐을 대신 막아줬음
        # (수동 장력 기준 길이 보정 후 능동 근력만으로 버텨야 함) → ×1.8 (완전 활성 ~227 Nm, 문헌 범위 안)
        absm = np.isin(np.asarray(anatomy.group_of), [anatomy.keys.index(k) for k in ("abs", "oblique")])
        self.F0_gain[absm] *= ABS_GAIN
        self.F0_bias[absm] *= ABS_GAIN
        for gk, gmul in LEG_GAIN.items():            # 능동 근력만 (수동 장력 = 결합조직·힘줄은 그대로: 줄이면 발목 배측굴곡 수동 저항이 문헌의 1/3)
            sel = np.asarray(anatomy.group_of) == anatomy.keys.index(gk)
            self.F0_gain[sel] *= gmul
        self.width0 = m.tendon_width[anatomy.tendon].copy()
        prm = m.actuator_gainprm[mus_idx]
        self.L0 = (m.actuator_lengthrange[mus_idx, 1] - m.actuator_lengthrange[mus_idx, 0]) / np.maximum(1e-9, prm[:, 1] - prm[:, 0])
        self.rng = np.random.default_rng(1234)
        from .homeostasis import Homeostasis
        self.h = Homeostasis(body, self)
        body.h = self.h
        self.world = None
        self._reset_state(n)
        # 생활 설정
        self.kcal = 2900.0          # 유지 열량 근처 (기초대사 + 일상 활동 + 식이 열생산 10%)
        self.protein = 1.6          # g/kg 체중
        self.carbs = "보통"
        self.sleep_h = 8.0
        self.activity = 2
        # 디버그
        self.god_mode = False
        self.no_fatigue = False
        self.no_injury = False
        self.width_scale = 1.6
        self.kf, self.kr = 0.05, 1 / 180
        self.rate = 0.006           # 현실 속도 기준 근비대율 (주 4회 훈련 시 ~1.5%/주)
        self.time_scale = 5.0       # 성장·위축 시간 압축 (1 = 현실, 기본 5배로 게임 진행)
        self.apply()

    def _reset_state(self, n):
        self.size = np.ones(n)             # 근섬유 굵기 (훈련)
        self.size_peak = np.ones(n)        # 근육 기억: 지금까지 가장 굵었던 굵기 (근핵은 위축돼도 남음 → 다시 키울 때 빠름)
        self.fatigue = np.zeros(n)         # 급성 피로 (= 빠른 성분 + 느린 성분)
        self.fat_fast = np.zeros(n)        # 빠른 회복 성분 (PCr·무기인산, 쉬면 τ ~40 s)
        self.fat_slow = np.zeros(n)        # 느린 회복 성분 (대사산물·흥분-수축 연결, τ ~4 분)
        self.glyco = np.ones(n)            # 근 글리코겐
        self.damage = np.zeros(n)          # 근손상
        self.soreness = np.zeros(n)        # 지연성 근육통
        self.injury = np.zeros(n)          # 부상 정도
        self.anabolic = np.zeros(n)        # 대기 중인 동화 자극
        self.stimulus = np.zeros(n)        # 오늘 누적 자극 (표시용)
        self.rbe = np.zeros(n)             # 반복 운동 효과 (손상 보호)
        self.neural = np.full(n, 0.85)     # 신경 적응 (운동 단위 동원 능력): 초보 근력 향상의 주 원인
        self.peak_damage = np.zeros(n)
        self.hours_idle = np.zeros(n)      # 마지막 자극 후 경과 시간
        # 근육 손실 (lesion.py): 종류 0 없음 · 1 부분 · 2 마비 · 3 파열, 남은 근섬유 비율 (부분 손실)
        self.lesion_kind = np.zeros(n, dtype=int)
        self.lesion_fib = np.ones(n)
        self.lesion_desc: list[str] = []
        self.cns = 0.0
        self.sleep_debt = 0.0
        self.clock_h = 8.0                 # 1일차 아침 8시
        self.train_kcal = 0.0
        self.today_kcal_out = 0.0
        self.today_kcal_in = 0.0
        self.cleared: dict[str, float] = {}
        self.best_reps: dict[str, int] = {}
        self.train_log: dict[str, list] = {}   # 기구 운동 세션 기록 (무게·반복·추정 1RM)
        self.events: list[str] = []

    # ------------------------------------------------------------------ 파생값
    @property
    def day(self) -> int:
        return int(self.clock_h // 24) + 1

    @property
    def growth(self) -> np.ndarray:
        """모델 기준 근력 배율 (근섬유 수 × 굵기 × 근육 손실로 남은 근섬유)."""
        return self.body.fiber_count * self.size * self.lesion_fib

    @property
    def gmax(self) -> float:
        return float(self.body.fiber_count.max() * self.body.genome.size_max)

    def clock_str(self) -> str:
        h = self.clock_h % 24
        return f"{self.day}일차 {int(h):02d}:{int((h % 1) * 60):02d}"

    def protein_factor(self):
        """실제로 흡수된 단백질(하루, g/kg) 기준 — 식물성·견과류는 소화율이 낮아 같은 양을 먹어도 덜 흡수됨."""
        absorbed = self.h.protein_abs_24h / max(self.body.lean_kg() / 0.8, 1.0)
        return float(np.clip(absorbed / 1.45, 0.35, 1.1))

    def bmr(self):
        f = self.h.met.bmr_factor() if hasattr(self, "h") and hasattr(self.h, "met") else 1.0   # 갑상선(T3) 적응성 열생산
        return (370 + 21.6 * self.body.lean_kg()) * self.body.genome.metabolism * f

    def tdee(self):
        return self.bmr() + ACT_NEAT[self.activity] + 0.1 * self.kcal     # + 식이 열생산 10%

    def energy_balance(self):
        """실제 에너지 수지 (흡수 − 산화, 24시간 평균). 대사 모델이 아직 하루를 못 보냈으면 설정값으로."""
        m = getattr(getattr(self, "h", None), "met", None)
        if m is not None and m.intake_24h > 300:
            return float(m.eb_24h)
        return self.kcal - self.tdee()

    def sleep_factor(self):
        return float(np.clip(1.05 - 0.04 * max(0.0, self.sleep_debt - 2), 0.5, 1.05))

    def energy_factor(self):
        return float(np.clip(1 + self.energy_balance() / 1500, 0.4, 1.15))

    # ------------------------------------------------------------------ 물리 반영
    def apply(self):
        g = self.growth if not self.god_mode else np.maximum(self.growth, 4.0)
        # 마비·파열: 능동 힘 없음, 파열은 수동 장력도 없음 (0 대신 아주 작은 값 — F0 로 나누는 코드가 있음)
        ga = np.where(self.lesion_kind >= 2, LES_EPS, 1.0)
        gb = np.where(self.lesion_kind == 3, LES_EPS, 1.0)
        self.m.actuator_gainprm[self.mus, 2] = self.F0_gain * g * ga
        self.m.actuator_biasprm[self.mus, 2] = self.F0_bias * g * gb
        self.m.tendon_width[self.anat.tendon] = self.width0 * np.sqrt(self.growth) * self.width_scale
        self.body.apply_mass(self.growth)
        asx = getattr(self.body, "age_sex", None)
        if asx is not None and getattr(self, "h", None) is not None:
            self.h.age = asx["age"]
            self.h.vo2max_base = 40.0 * asx["vo2"]                   # 유전 기준 VO2max (훈련으로 ×1.35 까지)
            if getattr(self.h, "blood", None) is not None:
                self.h.blood.hct_ref = 0.40 if asx["female"] else 0.45     # 헤마토크릿 기준 (여성 Hb ~12–15.5, 남성 13.5–17.5)
            circ = getattr(self.h, "circ", None)
            if circ is not None and hasattr(circ, "scale_body"):
                f = self.h.blood_kg() / 1.06 * 1000 / 5200.0
                if abs(f - getattr(circ, "size_f", 1.0)) > 0.03:     # 체구가 바뀌었을 때만 (매번 바꾸면 순환 상태가 흔들림)
                    circ.scale_body(f)

    def amax(self) -> np.ndarray:
        return np.where(self.lesion_kind >= 2, 0.0, self._amax())     # 마비·파열 근육은 켤 수 없음

    def _amax(self) -> np.ndarray:
        if self.no_fatigue or self.god_mode:
            return np.clip(self.neural * (1 - 0.85 * self.injury), 0.05, 1) if not self.god_mode else np.ones_like(self.fatigue)
        gf = 0.65 + 0.35 * np.clip(self.glyco / 0.4, 0, 1)
        cap = self.h.performance(self.body.fast) * self.neural * (1 - self.fatigue) * (1 - 0.5 * self.damage) * (1 - 0.85 * self.injury) * gf \
            * (1 - 0.5 * self.cns) * (1 - 0.15 * self.soreness) * self.h.joints.inhibition(len(self.fatigue))
        return np.clip(cap, 0.03, 1.0)

    # ------------------------------------------------------------------ 운동 중 (실시간)
    def update(self, a: np.ndarray, dt: float, d=None, world=None) -> list[str]:
        """a: 실제 활성도. d: MjData (근육 속도로 신장성 수축 판정). 새 부상 메시지 목록 반환."""
        fast = self.body.fast
        news = []
        self.clock_h += dt / 3600
        # 근육 에너지 (Umberger 2003 꼴 단순화):
        #   활성·유지열  = 활성 근육 질량 × ~125 W/kg (완전 활성, 유산소 회복 계수 포함)
        #   단축 일·단축열 = 양의 근육 일 × WORK_COST (일 1 + 단축열 ~0.6, × 유산소 회복 1.5 ≈ 2.5)
        #   신장열        = 음의 일(늘어나며 버팀) 크기 × ECC_COST (신장성 수축은 같은 힘에서 훨씬 쌈)
        # 활성만 세면 일을 해도 대사가 거의 안 늘어 '델타 효율'이 100 %를 넘음 (자전거 출력 45→117 W 에 대사 +44 W)
        mm = self.body.muscle_mass0 * self.growth
        act_W = float((a * mm * heat_rate(fast)).sum())        # 섬유형별 (예전: 모든 근육 0.03 × 4184 = 125.5 W/kg)
        work_W = ecc_W = 0.0
        if d is not None:
            # 능동 근섬유 힘만 일로 셈: actuator_force 에는 수동 탄성력(biasprm)도 들어 있는데, 늘어난 결합조직이 되튀며 하는 일은
            # 대사 비용이 아님 (자전거 무부하에서 수동 되튐 ~23 W × 2.5 = ~58 W 를 대사로 잘못 셈)
            from .muscle_curves import muscle_gain_vec
            _, _, _, passive = muscle_gain_vec(self.m, d, self.mus)
            # 힘줄 탄성 (에너지 쪽): 힘줄이 늘었다 줄어드는 만큼 근섬유는 덜 움직임 → 근섬유 속도 = 근육-힘줄 속도 − 힘줄 늘어남 속도.
            # 힘줄 늘어남 = 힘 ÷ 최대 근력 × 3.3 % × 힘줄 길이 (Zajac 1989). 힘줄 길이 = 선 자세 근육-힘줄 길이 − 최적 근섬유 길이
            # (가자미근 28 cm·비복근 39 cm·대퇴직근 34 cm·전경골근 24 cm — OpenSim 값과 비슷). 동역학은 여전히 강체 힘줄 (MuJoCo 근육).
            Ftot = -d.actuator_force[self.mus]                                   # 당김 + (능동 + 수동)
            F0 = np.maximum(self.m.actuator_gainprm[self.mus, 2], 1e-6)
            if self._F_lp is None or self._F_lp.shape != Ftot.shape:
                self._F_lp = Ftot.copy()
            self._F_lp += (Ftot - self._F_lp) * (dt / (dt + self.tendon_tau))   # 제어 틱마다 흔들리는 힘(채터링)을 걸러 힘줄 속도에 잡음이 안 들어가게
            stretch = self._F_lp / F0 * 0.033 * self.tendon_slack
            if self._t_stretch is None or self._t_stretch.shape != stretch.shape:
                self._t_stretch = stretch.copy()
            v_t = (stretch - self._t_stretch) / max(dt, 1e-6)
            self._t_stretch = stretch
            v_fib = d.actuator_velocity[self.mus] - (v_t if self.tendon_on else 0.0)
            te = getattr(world, "tendon", None) if getattr(world, "tendon_elastic", False) else None
            if te is not None and te.ready(d):
                Ftot = te.F                                # 탄성 힘줄: 참 힘 (힘줄 = 근섬유) · 근섬유 자체 속도
                v_fib = te.v
            self.tendon_W = float(np.maximum(-(Ftot * v_t), 0).sum())             # 힘줄이 되돌려준 탄성 일 (진단용)
            pw = np.maximum(Ftot + passive, 0.0) * -v_fib       # 능동 근섬유 힘(양수, 0 아래 없음) × 근섬유 단축 속도 → 양의 일
            work_W = float(np.maximum(pw, 0.0).sum())
            ecc_W = float(np.maximum(-pw, 0.0).sum())
        self.last_work_W = work_W
        self.last_act_W, self.last_ecc_W = act_W, ecc_W               # 진단용 (활성·유지열, 음의 일)
        self.last_met_W = act_W + WORK_COST * work_W + ECC_COST * ecc_W    # 근육 대사 파워 W
        kcal_s = self.last_met_W / 4184.0
        self.train_kcal += kcal_s * dt
        if d is not None and world is not None:
            self.h.update(dt, a, kcal_s * 4184, d, world)
        if self.no_fatigue or self.god_mode:
            self.stimulus += dt * np.maximum(0, a - 0.3) ** 2
            self.anabolic += dt * np.maximum(0, a - 0.3) ** 2 * (0.8 + 0.4 * fast)
            return news
        lowg = 1 + 1.0 * (1 - self.glyco)
        # 근육이 있는 부위(팔·다리·몸통)의 실제 산소 부족 (혈류가 부족하거나 정적 수축으로 혈관이 눌림) + 산증(젖산·H+)
        reg = self.h._regions()
        anaer = self.h.energy.fatigue_factor() * (1 + 1.5 * self.h.region_deficit[reg]) * (1 + 1.0 * self.h.blood.acid())
        aero = (self.h.vo2max / 40.0) * (1 - 0.5 * min(1.0, max(0.0, self.h.demand)))   # 유산소 능력 → 회복 빠름
        # 피로 속도 = FAT_KF × (a − 문턱)^p (문턱 10 % 이하는 지치지 않음), 수축 중 회복은 (1−a)^q 로 거의 멈춤 (쉴 때만 빠름, Looft 2018).
        # 등척성 버티기 시간 곡선(Frey-Law & Avin 2010: ET = 14.86 f^−1.83 s)에 맞춤: 20/30/50/80 % MVC → 291/153/65/17 s
        # (문헌 283/135/53/22 s). 예전 kf·a² 는 80 % 10 s · 30 % 461 s 로 너무 가팔랐음
        f_old = self.fatigue.copy()
        self.fatigue += dt * (FAT_KF * np.maximum(a - FAT_A0, 0.0) ** FAT_P * (1 - self.fatigue) * (0.6 + 0.8 * fast) * lowg * anaer
                              - self.kr * aero * self.fatigue * (1 - a) ** FAT_Q * (1.4 - 0.8 * fast))
        np.clip(self.fatigue, 0, 0.95, out=self.fatigue)
        # 두 성분으로 나눔: 새로 쌓이는 피로의 70 % 는 빠른 성분, 30 % 는 느린 성분 (세트 사이 회복이 2상 — Sahlin 1979; Willardson 2006)
        df = self.fatigue - f_old
        if not hasattr(self, "fat_fast") or self.fat_fast.shape != self.fatigue.shape:
            self.fat_fast, self.fat_slow = 0.7 * f_old, 0.3 * f_old
        up = np.maximum(df, 0.0)
        down = np.minimum(df, 0.0) / np.maximum(f_old, 1e-9)        # 줄어든 비율만큼 두 성분 모두
        self.fat_fast = np.maximum(self.fat_fast * (1 + down) + 0.7 * up, 0.0)
        self.fat_slow = np.maximum(self.fat_slow * (1 + down) + 0.3 * up, 0.0)
        self.fatigue = np.minimum(self.fat_fast + self.fat_slow, 0.95)
        self.glyco = np.clip(self.glyco - dt * 0.004 * a * (0.4 + 0.8 * fast) * anaer, 0, 1)
        self.cns = float(np.clip(self.cns + dt * 0.0015 * float(np.mean(a**2)) * 10 - dt * 0.0002 * self.cns, 0, 0.6))
        tension = np.maximum(0, a - 0.3) ** 2
        self.stimulus += dt * tension
        self.neural = np.minimum(1.0, self.neural + dt * 0.02 * tension)   # 연습할수록 동원 능력↑ (빠름)
        self.anabolic += dt * tension * (0.8 + 0.4 * fast)
        self.hours_idle[a > 0.5] = 0.0
        # 신장성 수축 (근육이 늘어나는데 힘을 쓰는 중)
        if d is not None:
            v = d.actuator_velocity[self.mus] / np.maximum(1e-6, self.L0 * self.m.actuator_gainprm[self.mus, 6])
            ecc = np.clip(v, 0, 1)
        else:
            ecc = np.zeros_like(a)
        res = self.body.genome.resilience
        dD = dt * 0.1 * a * (0.05 + 6.0 * ecc) * (1 + self.fatigue) * (1 - self.rbe) / res
        dD *= np.where(self.injury > 0.05, 3.0, 1.0)
        self.damage = np.clip(self.damage + dD, 0, 1)
        self.anabolic += 0.3 * dD                       # 적당한 손상도 합성 신호
        self.peak_damage = np.maximum(self.peak_damage, self.damage)
        # 부상 위험
        if not self.no_injury:
            risk = np.maximum(0, self.damage - 0.5 * res) * 2 \
                + ((a > 0.9) & (self.fatigue > 0.6) & (ecc > 0.15)) * 0.5
            p = 1 - np.exp(-dt * 0.05 * risk / res)
            hit = (self.rng.random(len(a)) < p) & (self.injury < 0.1)
            for i in np.nonzero(hit)[0]:
                sev = float(np.clip(0.3 + 0.5 * self.rng.random(), 0, 0.9))
                self.injury[i] = sev
                news.append(f"부상! {self.anat.names[i]} ({self.anat.labels[self.anat.group_of[i]]}) 정도 {sev:.0%}")
        if news:
            self.events.extend(news)
        return news

    # ------------------------------------------------------------------ 시간 경과 (회복)
    def pass_time(self, hours: float, activity: int | None = None, asleep: bool = False) -> dict:
        """hours 만큼 시간을 흘린다. 성장·손실 요약을 반환."""
        if activity is None:
            activity = self.activity
        size_before = self.size.copy()
        fat_before = self.body.fat_kg
        steps = max(1, int(np.ceil(hours / 0.25)))
        dt = hours / steps
        g = self.body.genome
        fast = self.body.fast
        carb = CARB_LEVELS.get(self.carbs, 0.5)
        for k in range(steps):
            act_lvl = 0 if asleep else activity
            rec = g.recovery * getattr(self.body, "age_sex", {}).get("recovery", 1.0) * self.protein_factor() ** 0.5 * self.sleep_factor() * ACT_RECOVERY[act_lvl] \
                * (0.8 if self.energy_balance() < -700 else 1.0) * self.h.ans.recovery_factor()   # 코르티솔↑ → 회복↓
            # 급성 피로 (3분 시상수)
            if not hasattr(self, "fat_fast") or self.fat_fast.shape != self.fatigue.shape:
                self.fat_fast, self.fat_slow = 0.7 * self.fatigue, 0.3 * self.fatigue
            self.fat_fast *= np.exp(-dt / (40.0 / 3600))      # 빠른 성분 τ 40 s (PCr 재합성)
            self.fat_slow *= np.exp(-dt / (240.0 / 3600))     # 느린 성분 τ 4 분
            self.fatigue = self.fat_fast + self.fat_slow
            # 항상성 (체온·소화·수분·심장) + 자동 식사
            h = self.h
            hour = self.clock_h % 24
            if h.auto_meals and not asleep:
                times = h.meal_times()
                share = 1.0 / len(times)          # 하루 열량을 끼니 수로 나눔 → 끼니가 적으면 한 끼가 커져 과식
                for t_meal in times:
                    if hour <= t_meal < hour + dt:
                        kc = self.kcal * share
                        if h.met.appetite_mode:          # 식욕(그렐린·렙틴·혈당)대로 먹기
                            kc *= float(np.clip(0.6 + 0.6 * h.met.hunger_drive(), 0.5, 1.6))
                        h.eat(kc, water=0.3, protein_g=self.protein * self.body.lean_kg() / 0.8 * share * 0.8,
                              carb_frac=carb, label=f"자동 식사 {int(t_meal):02d}:{int(t_meal % 1 * 60):02d}")
            h.step_hours(dt, act_lvl, asleep)
            # 근 글리코겐: 혈당에서 인슐린으로 흡수된 포도당을 고갈된 근육부터 채움
            self._refill_glycogen()
            self.glyco = np.clip(self.glyco - (0.001 * act_lvl ** 2) * dt, 0, 1)   # 일상 활동 소모 (대부분 지방 연소)
            # 손상·근육통·부상
            self.damage *= np.exp(-dt * rec / 28.0)
            self.soreness = np.clip(self.soreness + (1.2 * self.damage - self.soreness) * dt / 16.0, 0, 1)
            self.injury *= np.exp(-dt * rec / 90.0)
            self.injury[self.injury < 0.03] = 0
            self.rbe = np.maximum(self.rbe * np.exp(-dt / 504.0), np.minimum(0.8, 3.0 * self.peak_damage))
            self.peak_damage *= np.exp(-dt / 24.0)
            # 근단백질 합성 → 근비대
            consume = self.anabolic * (1 - np.exp(-dt / 30.0))
            self.anabolic -= consume
            room = np.clip((g.size_max - self.size) / max(g.size_max - 0.7, 1e-3), 0, 1)
            gain = consume * self.rate * self.time_scale * g.responder * self.protein_factor() * self.energy_factor() \
                * self.sleep_factor() * (1 + 0.3 * fast) * room * (1 - 0.6 * self.injury) * self.h.ans.anabolic_factor()
            # 근육 기억 (Bruusgaard 2010 근핵 유지, Staron 1991 재훈련, Seaborne 2018 후성유전): 예전 최고 굵기 아래면 재성장이
            # 최대 4배 빠름. 최고 기록은 수십 년에 걸쳐 아주 천천히 잊힘
            mem = 1.0 + 3.0 * np.clip((self.size_peak - self.size) / np.maximum(self.size_peak - 0.6, 1e-3), 0, 1)
            self.size += gain * mem
            self.size_peak = np.maximum(self.size_peak * np.exp(-dt / (24 * 365 * 15)) + (1 - np.exp(-dt / (24 * 365 * 15))) * 1.0, self.size)
            # 디트레이닝 / 분해
            self.hours_idle += dt
            idle = self.hours_idle > 72
            self.size[idle] -= dt * self.time_scale * 0.00004 * (self.size[idle] - 0.85)
            self.neural -= dt * 0.0005 * (self.neural - 0.85) * (self.hours_idle > 72)
            if self.energy_balance() < -400 and self.protein < 1.2:
                self.size -= dt * self.time_scale * 0.00008 * (-self.energy_balance() / 1000) * (self.size - 0.7)
            # 마비·파열 근육: 쓰지 못해 위축 (바닥 LES_FLOOR, τ LES_TAU_WK 주 — 쓰지 않는 디트레이닝보다 훨씬 빠르고 깊음)
            les = self.lesion_kind >= 2
            if les.any():
                self.size[les] += (LES_FLOOR - self.size[les]) * (1 - np.exp(-dt * self.time_scale / (24 * 7 * LES_TAU_WK)))
            self.size = np.clip(self.size, np.where(les, 0.3, 0.6), g.size_max)
            # 중추 피로·수면
            self.cns *= np.exp(-dt / (6.0 if asleep else 24.0))
            self.sleep_debt = max(0.0, self.sleep_debt - dt) if asleep else self.sleep_debt + 0.5 * dt
            # 에너지 수지 → 체지방
            spend_h = (self.bmr() + ACT_NEAT[act_lvl]) / 24
            # 운동에서 쓴 에너지는 이번 시간 경과 동안 나눠서 정산
            train_part = self.train_kcal / max(1, steps - k)
            self.train_kcal -= train_part
            out = spend_h * dt + train_part
            if h.auto_meals or h.absorbed_kcal > 0:
                inn = 0.9 * h.absorbed_kcal           # 소화관에서 흡수된 열량 (10%는 소화 열로 소모)
                h.absorbed_kcal = 0.0
            else:
                inn = 0.0
            self.today_kcal_out += out
            self.today_kcal_in += inn
            # 체지방은 이제 기질 수지(먹은 지방 + 지방 합성 − 지방 산화)로 metabolism.py 가 바꿈
            prev_day = self.day
            self.clock_h += dt
            if self.day != prev_day:
                self.stimulus[:] = 0
                self.today_kcal_out = self.today_kcal_in = 0.0
        self.apply()
        dsize = self.size - size_before
        return dict(dgrowth=dsize * self.body.fiber_count, dfat=self.body.fat_kg - fat_before)

    def _refill_glycogen(self):
        up = self.h.ans.gly_uptake
        self.h.ans.gly_uptake = 0.0
        if up <= 0:
            return
        cap = GLYCO_G_PER_KG * self.body.muscle_mass0 * self.growth          # 근육별 글리코겐 용량 g
        deficit = (1 - self.glyco) * cap
        tot = float(deficit.sum())
        if tot <= 1e-9:
            return
        up = min(up, tot)
        self.glyco = np.clip(self.glyco + up * deficit / tot / np.maximum(cap, 1e-9), 0, 1)

    def glycogen_g(self):
        return float((GLYCO_G_PER_KG * self.body.muscle_mass0 * self.growth * self.glyco).sum())

    def set_rest(self, minutes: float = 2.0):
        return self.pass_time(minutes / 60, activity=0)

    def sleep(self):
        return self.pass_time(self.sleep_h, asleep=True)

    def rest(self):
        """하루 마무리: 다음 날 아침 8시까지 (밤잠 포함)."""
        h_now = self.clock_h % 24
        to_sleep = (23 - h_now) % 24
        size0 = self.size.copy(); fat0 = self.body.fat_kg
        if to_sleep > 0.1:
            self.pass_time(to_sleep)
        self.pass_time(self.sleep_h, asleep=True)
        wake = (8 - self.clock_h % 24) % 24
        if 0.1 < wake < 12:
            self.pass_time(wake)
        return (self.size - size0) * self.body.fiber_count, self.body.fat_kg - fat0

    # ------------------------------------------------------------------ 디버그
    def boost_all(self, factor: float):
        self.size = np.clip(self.size * factor, 0.6, max(self.body.genome.size_max, 4))
        self.apply()

    def set_group_growth(self, g_index: int, value: float):
        mem = self.anat.members[g_index]
        self.size[mem] = value / self.body.fiber_count[mem]
        self.apply()

    def heal_all(self):
        self.fatigue[:] = 0; self.fat_fast = np.zeros_like(self.fatigue); self.fat_slow = np.zeros_like(self.fatigue); self.damage[:] = 0; self.soreness[:] = 0; self.injury[:] = 0
        self.glyco[:] = 1; self.cns = 0; self.sleep_debt = 0
        h = self.h
        h.water_deficit = 0.0; h.T_core, h.T_muscle, h.T_skin = 37.0, 36.0, 33.5; h.o2_debt = 0.0; h.urine = 0.1
        h.nausea = 0.0; h.ans.G = 5.0; h.ans.liver_gly = 90.0; h.ans.cortisol = 1.0
        bl = h.blood
        bl.lactate, bl.K, bl.na_ratio, bl.ketone, bl.bac, bl.ck = 1.0, 4.2, 1.0, 0.1, 0.0, 120.0
        bl.conscious, bl.brain_o2, bl.vision, bl.confusion, bl.breath_mode = True, 1.0, 1.0, 0.0, "보통"
        bl.PAO2, bl.PACO2, bl.PaO2, bl.PaCO2, bl.SaO2 = 105.0, 40.0, 100.0, 40.0, 0.98
        J = h.joints
        for k in ("comp", "cart", "lax", "sprain", "effusion"):
            getattr(J, k)[:] = 0
        if J.tendon_dam is not None:
            J.tendon_dam[:] = 0
        J.guard = {k: 0.0 for k in J.guard}
        J.stitch = J.rib_pain = 0.0
        h.energy.pcr, h.energy.m_la = 1.0, 0.0

    # ------------------------------------------------------------------ 저장
    def save(self, path: str = SAVE_PATH):
        arr = {k: getattr(self, k).tolist() for k in ("size", "size_peak", "fatigue", "fat_fast", "fat_slow", "glyco", "damage", "soreness", "injury",
                                                      "anabolic", "stimulus", "rbe", "peak_damage", "hours_idle", "neural")}
        data = dict(version=SAVE_VERSION, names=self.anat.names, arrays=arr,
                    scalars=dict(cns=self.cns, sleep_debt=self.sleep_debt, clock_h=self.clock_h, train_kcal=self.train_kcal,
                                 kcal=self.kcal, protein=self.protein, carbs=self.carbs, sleep_h=self.sleep_h,
                                 activity=self.activity, time_scale=self.time_scale),
                    genome=self.body.genome.to_dict(), fat_kg=self.body.fat_kg, loads=self.body.loads,
                    pockets=self.body.pockets, pocket_items=self.body.pocket_items, jiggle=self.body.jiggle,
                    homeostasis=self.h.to_dict(),
                    cleared=self.cleared, best_reps=self.best_reps, train_log=self.train_log,
                    lesion=dict(kind=self.lesion_kind.tolist(), fib=self.lesion_fib.tolist(), desc=self.lesion_desc))
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)

    def load(self, path: str = SAVE_PATH) -> bool:
        if not os.path.exists(path):
            return False
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError):
            return False
        if data.get("version") != SAVE_VERSION:
            return False
        old_names = data.get("names") or []
        remap = None
        if old_names != self.anat.names:
            # 근육 목록이 바뀐 저장 (예: 견갑흉곽 근육 6개 추가 전 416개): 이름이 같은 근육 값만 옮기고 새 근육은 기본값
            pos = {n: i for i, n in enumerate(old_names)}
            remap = [(i, pos[n]) for i, n in enumerate(self.anat.names) if n in pos]
            if len(remap) < 0.9 * len(self.anat.names):
                return False

        def per_muscle(cur, v, dtype=float):
            v = np.array(v, dtype=dtype)
            if remap is None or v.ndim == 0 or len(v) != len(old_names):
                return v
            out = np.array(cur, dtype=dtype).copy()
            for i, j in remap:
                out[i] = v[j]
            return out
        from .body import Genome
        self.body.set_genome(Genome.from_dict(data["genome"]), reset_fat=False)
        self.body.fat_kg = float(data["fat_kg"])
        self.body.loads.update(data.get("loads", {}))
        self.body.pockets.update(data.get("pockets", {}))
        self.body.pocket_items.update(data.get("pocket_items", {}))
        self.body.jiggle = float(data.get("jiggle", self.body.jiggle))
        self.h.from_dict(data.get("homeostasis", {}))
        for k, v in data["arrays"].items():
            setattr(self, k, per_muscle(getattr(self, k, np.zeros(len(self.anat.names))), v))
        les = data.get("lesion")
        if les:
            self.lesion_kind = per_muscle(getattr(self, "lesion_kind", np.zeros(len(self.anat.names), int)), les["kind"], int)
            self.lesion_fib = per_muscle(getattr(self, "lesion_fib", np.ones(len(self.anat.names))), les["fib"])
            self.lesion_desc = list(les.get("desc", []))
        if "fat_fast" not in data["arrays"]:          # 예전 저장: 2상 피로가 없으면 합계를 빠른 70 %·느린 30 % 로 나눔 (안 하면 첫 갱신에서 피로가 0 으로 지워짐)
            self.fat_fast, self.fat_slow = 0.7 * self.fatigue, 0.3 * self.fatigue
        for k, v in data["scalars"].items():
            setattr(self, k, v)
        self.cleared = dict(data.get("cleared", {}))
        self.best_reps = dict(data.get("best_reps", {}))
        self.train_log = dict(data.get("train_log", {}))
        self.apply()
        return True

    def reset(self, genome=None):
        if genome is not None:
            self.body.set_genome(genome)
        else:
            self.body.set_genome(self.body.genome)
        self._reset_state(len(self.mus))
        h = self.h
        h.water_deficit = 0.0; h.T_core, h.T_muscle, h.T_skin = 37.0, 36.0, 33.5
        from .homeostasis import _empty_gi
        h.stomach, h.gut = _empty_gi(), _empty_gi()
        h.ans.__init__(h); h.nausea = 0.0; h.stomach_cap = 1.0
        h.met.__init__(h)
        h.st_bol, h.gut_bol = {}, {}
        keep = {k: getattr(h.blood, k) for k in ("altitude", "disease_scale", "salt_g_day", "no_blackout", "auto_valsalva")}
        h.blood.__init__(h)
        for k, v in keep.items():
            setattr(h.blood, k, v)
        h._sum_gi()
        h.urine, h.residue, h.o2_debt, h.aero_stim = 0.15, 0.0, 0.0, 0.0
        h.vo2max = h.vo2max_base
        self.apply()
