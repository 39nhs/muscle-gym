"""항상성: 체온(열), 수분, 소화관·식사, 방광, 심장·순환, 혈류 분포, 뇌.

[체온 — 3구획 열 모델]  심부(장기·뇌·혈액) / 근육 / 피부+피하지방
  열용량 C = Σ 질량 × 비열,  비열 = 수분비율 × 4186 J/kg·K(물) + (1−수분비율) × 1500 (건조 조직·지방)
  열 생산: 기초대사(심부), 근육 대사열 = 대사 파워 × (1 − 기계적 효율 0.22), 떨림
  열 이동: 근육↔심부 (혈류, 근육이 일하면 ↑), 심부↔피부 (조직 전도 ÷ 지방 단열 + 피부 혈류: 더우면 확장, 추우면 수축)
  환경으로: 대류+복사 ∝ (피부온 − 주변온) ÷ (1 + 옷 단열), 호흡, 땀 증발 (2.43 MJ/kg, 습도가 높으면 증발 한계↓ → 흘러내린 땀은 냉각 없이 수분만 잃음)
  효과: 근육 온도 Q10=2 로 수축 속도, 낮으면 힘↓(준비운동 효과) / 심부 38.5℃↑ 중추 피로 / 35.5℃↓ 저체온
[수분]  체수분 결핍(kg). 땀·호흡·피부 증발로 잃고, 위→장에서 흡수. 남으면 신장 → 방광(소변).
  결핍 1.5%↑ 근력↓, 심박↑, 땀↓(체온 조절 저하). 혈장량·뇌·뇌척수액도 같이 줄어듦.
[소화관]  식사 → 위 → 장(흡수, 열량·탄수화물·수분) → 잔여물.
  과식 = 식사량:  포만도 = 위 내용물 부피 ÷ 위 수용 용량(약 1 L, 미주신경 수용성 이완으로 부교감이 높으면 더 늘어남).
  공복 / 출출 / 적당 / 배부름 / 과식(>110%) / 폭식(>150%).  한 끼를 크게 먹을수록(끼니 수가 적을수록) 과식이 됨.
  위 배출 = 열량 제한 (120 + 0.3 × 위 열량) kcal/h × 위장 운동(부교감↑ 교감↓) ÷ (1 + 지방 비율),  물은 τ≈15분.
  과식 효과: 팽만 → 교감↑·불편감·근력↓, 소화 중 부교감↑(식곤증), 내장 혈류↑, 식이 열생산(흡수 열량의 10%)
  거꾸로 서거나 고강도 운동 + 꽉 찬 위 → 역류·구역 → 심하면 구토(위 내용물이 빠져나감 → 질량·무게중심 변화)
  자주 과식하면 위 수용 용량이 조금씩 늘어남.
[심장]  산소 요구 = 대사 파워/348 (L/min). 심박은 자율신경(autonomic.py)이 결정: 교감·아드레날린 ↑, 부교감 ↓.
  VO2max 를 넘으면 무산소 → 피로 가속, 산소 부채. 심박 예비량 60%↑ 시간은 유산소 적응 자극.
[혈류 분포]  혈액 질량을 부위별로: 기본(제지방 비례) + 일하는 근육 관류↑ + 더울 때 피부·사지 + 식후 내장 + 중력에 따른 정맥 고임
  (서 있으면 다리로, 물구나무면 머리 쪽으로). 수십 초에 걸쳐 이동 → 부위 질량 → 무게중심이 아주 미세하게 이동.
[뇌]  뇌척수액에 떠 있는 출렁임 질량. 머리 가속도(g)·뇌 변위(mm) 측정, 뇌 온도(심부+0.2), 뇌 수분.
  인지·운동 조절 지수 = f(뇌 온도, 탈수, 중추 피로, 수면 부채) → 자세 제어 정밀도(게인)에 반영.
"""
from __future__ import annotations

import mujoco
import numpy as np

from .fastmath import clip as _clip

C_WATER = 4186.0      # J/kg·K  물의 비열
C_DRY = 1500.0        # J/kg·K  건조 조직·지방
LATENT_SWEAT = 2.43e6  # J/kg   땀 증발 잠열

CLOTHES = {  # 이름: (단열 clo, 질량 kg, 부위 배분)
    "벗음 (속옷)": (0.1, 0.15, {"sacrum": 1.0}),
    "운동복 (반팔·반바지)": (0.35, 0.5, {"torso": 0.5, "sacrum": 0.3, "femur_r": 0.1, "femur_l": 0.1}),
    "청바지+후드티": (0.9, 1.9, {"torso": 0.35, "humerus_r": 0.1, "humerus_l": 0.1, "sacrum": 0.15, "femur_r": 0.15, "femur_l": 0.15}),
    "겨울 외투 차림": (2.0, 3.8, {"torso": 0.45, "humerus_r": 0.1, "humerus_l": 0.1, "sacrum": 0.1, "femur_r": 0.1, "femur_l": 0.1, "ulna_r": 0.025, "ulna_l": 0.025}),
}

POCKET_SLOTS = {
    "pk_front_r": "바지 앞주머니 (오른쪽)", "pk_front_l": "바지 앞주머니 (왼쪽)",
    "pk_back_r": "바지 뒷주머니 (오른쪽)", "pk_back_l": "바지 뒷주머니 (왼쪽)",
    "pk_chest": "상의 가슴주머니", "pk_jacket_r": "외투 주머니 (오른쪽)", "pk_jacket_l": "외투 주머니 (왼쪽)",
    "backpack": "백팩",
}
POCKET_ITEMS = {"스마트폰": 0.2, "지갑": 0.12, "열쇠 꾸러미": 0.08, "동전 한 줌": 0.06, "보조배터리": 0.3,
                "물병 500ml": 0.55, "물병 1L": 1.05, "노트북": 1.6, "원판 5kg": 5.0}

from .nutrition import FOODS, MENU, PORTION_G, NUTRIENTS, bolus, bolus_kcal, mixed_meal
from .circulation import Circulation, BED_VREST_O2, BEDS, AO as AO_IDX, LA, LV, RA, RV, PA, PV, VC, B0
from .blood import Blood

AMOUNT_KEYS = NUTRIENTS + ("solids", "water")
MAX_EXTRACT = np.array([0.75, 0.8, 0.85, 0.88, 0.85, 0.7, 0.4, 0.7])   # 다리 0.85 → 0.88: 최대 운동 다리 산소 추출 ~85–90 % (Calbet 2006); VO2peak 38 → 39
# 순환 구획 → 몸 부위 (혈액 질량이 실제로 있는 곳)
COMP_BODIES = {LA: {"att_heart": 1}, LV: {"att_heart": 1}, RA: {"att_heart": 1}, RV: {"att_heart": 1},
               AO_IDX: {"torso": 0.6, "lumbar3": 0.4}, VC: {"torso": 0.5, "lumbar2": 0.5}, PA: {"att_lungs": 1}, PV: {"att_lungs": 1},
               B0 + 0: {"head": 1}, B0 + 1: {"att_heart": 1},
               B0 + 2: {"humerus_r": 0.3, "humerus_l": 0.3, "ulna_r": 0.1, "ulna_l": 0.1, "radius_r": 0.1, "radius_l": 0.1},
               B0 + 3: {"femur_r": 0.3, "femur_l": 0.3, "tibia_r": 0.2, "tibia_l": 0.2},
               B0 + 4: {"torso": 0.5, "lumbar1": 0.1, "lumbar2": 0.1, "lumbar3": 0.1, "lumbar4": 0.1, "lumbar5": 0.1},
               B0 + 5: {"att_liver": 0.4, "att_intestines": 0.6}, B0 + 6: {"att_kidneys": 1},
               B0 + 7: {"pelvis": 0.3, "sacrum": 0.2, "torso": 0.2, "femur_r": 0.1, "femur_l": 0.1, "humerus_r": 0.05, "humerus_l": 0.05}}


def fullness_label(f: float) -> str:
    for lim, lab in ((0.15, "공복"), (0.5, "출출"), (0.85, "적당"), (1.1, "배부름"), (1.5, "과식 (팽만·불편)")):
        if f < lim:
            return lab
    return "폭식 (통증·구역)"


def _empty_gi():
    return dict(food=0.0, kcal=0.0, water=0.0, protein=0.0, carb=0.0, fat=0.0)


GE_BASE, GE_K, GE_MAX = 60.0, 0.8, 500.0   # 위 배출 kcal/h = min(기본 + 비율 × 위 내용 kcal, 상한) (아래 _gut_step)


class Homeostasis:
    def __init__(self, body, phys):
        self.body = body
        self.phys = phys
        # 환경
        self.ambient = 22.0       # ℃
        self.humidity = 0.5
        self.wind = 0.1           # m/s
        self.air_speed = 0.3      # 몸 움직임에 의한 상대 풍속 (운동 종류에 따라)
        self.clothes = "운동복 (반팔·반바지)"
        # 체온
        self.T_core, self.T_muscle, self.T_skin = 37.0, 36.0, 33.5
        self.sweat_rate = 0.0     # kg/h
        self.shiver = 0.0         # W
        self.heat = {}            # 디버그 표시용 열 흐름 (W)
        # 수분·소화
        self.water_deficit = 0.0  # kg (양수 = 탈수)
        self.stomach = _empty_gi()
        self.gut = _empty_gi()
        self.residue = 0.0
        self.urine = 0.15
        self.hours_since_meal = 3.0
        self.auto_meals = True
        self.auto_toilet = True
        self.meals_per_day = 3    # 하루 열량을 몇 끼로 나눠 먹나 (적을수록 한 끼가 커져 과식)
        self.meal_food = "쌀밥"
        self.water_per_day = 2.5  # L (식사와 별도로 마시는 물)
        self.absorbed_kcal = 0.0  # 아직 에너지 수지에 반영 안 된 흡수 열량
        self.stomach_cap = 1.0    # 위 수용 용량 L (과식 습관으로 늘어남)
        self.tef_W = 0.0          # 식이 열생산
        self.nausea = 0.0
        self.peak_fullness = 0.0
        self._reflux_warned = False
        # 심장
        self.age = 25.0
        self.vo2max = 40.0        # ml/kg/min (유전 기본값에서 시작, 유산소로 향상)
        self.vo2max_base = 40.0
        self.hr = 65.0
        self.hr_phase = 0.0
        self.o2_debt = 0.0        # L
        self.aero_stim = 0.0
        self.demand = 0.0
        self.demand_s = 0.0      # 산소 섭취 동역학을 거친 요구 (교감 '운동' 입력)
        # 혈류
        # 뇌
        self.head_acc_g = 0.0
        self.head_acc_peak = 0.0
        self.brain_disp_mm = 0.0
        self._prev_head_v = None
        self.events = []
        from .autonomic import Autonomic
        self.ans = Autonomic(self)
        # 음식 덩어리 (위·장, 음식별 성분·흡수 속도)
        self.st_bol: dict = {}
        self.gut_bol: dict = {}
        self.protein_abs_24h = 1.6 * body.lean_kg() * 0.9
        self.purine_24h, self.fructose_24h, self.iron_abs_24h = 400.0, 20.0, 1.2
        self.ethanol_24h, self.satfat_24h = 0.0, 20.0
        self.fat_abs_rate_g_h = 0.0
        self.fructose_abs_rate_g_h = 0.0
        self.glucosuria_g = 0.0
        self.exercise_kcal_day = 0.0
        self.vco2, self.vo2_tot = 200.0, 250.0
        self.carb_abs_rate = self.prot_abs_rate = self.absorbed_rate_kcal_h = 0.0
        self.carb_abs_24h = 300.0
        from .metabolism import Metabolism
        self.met = Metabolism(self)
        # 혈액·순환
        self.blood = Blood(self)
        self.circ = Circulation(self.blood_kg() / 1.06 * 1000)
        self.circ_ref = None
        self.heart_acc = np.zeros(3)
        self._prev_heart_v = None
        self.g_app = np.array([0, 0, -9.81])
        self.Gz = 1.0
        self.vaso_skin = 1.0
        self.region_deficit = np.zeros(3)
        self._reg = None
        self._prev_a = None
        self._vals_t = 0.0
        self._vals_cool = 0.0
        from .energy import EnergySystems
        self.energy = EnergySystems(self)
        from .joints import JointHealth
        self.joints = JointHealth(self)

    # ------------------------------------------------------------------ 소화 상태
    def stomach_volume(self):
        return self.stomach["food"] + self.stomach["water"]

    def fullness(self):
        """포만도: 위 내용물 ÷ 수용 용량 (부교감이 높으면 위가 더 이완되어 많이 들어감)."""
        cap = self.stomach_cap * (0.85 + 0.3 * self.ans.P)
        return self.stomach_volume() / max(cap, 0.3)

    def digest_load(self):
        return float(_clip((self.stomach["kcal"] + 0.5 * self.gut["kcal"]) / 700, 0, 1.5))

    def meal_times(self):
        n = max(1, int(self.meals_per_day))
        if n == 1:
            return [13.0]
        return list(np.linspace(7.5, 20.0, n))

    # ------------------------------------------------------------------ 파생
    @property
    def mass(self):
        return self.body.total_kg - self.body.load_kg

    def tbw0(self):
        return 0.73 * self.body.lean_kg()     # 정상 체수분 (kg)

    def dehydration_pct(self):
        return 100 * self.water_deficit / max(self.mass, 1)

    def blood_kg(self):
        return 0.075 * self.body.lean_kg() - 0.12 * self.water_deficit

    def hr_rest(self):
        a = self.ans
        return a.hr_intrinsic() * (1 + 1.1 * 0.09) * (1 - 0.6 * a.P_rest())

    def hr_max(self):
        return 208 - 0.7 * self.age

    def stroke_ml(self):
        return (60 + 1.6 * (self.vo2max - 35)) * (1 - 0.02 * max(0, self.dehydration_pct()))

    def cardiac_output(self):
        return self.hr * self.ans.sv / 1000   # L/min (교감 수축력 포함)

    def clo(self):
        return CLOTHES[self.clothes][0]

    def brain_index(self):
        """인지·운동 조절 지수 0~1."""
        T = self.T_core + 0.2
        f = 1.0
        f -= 0.25 * _clip((T - 38.5) / 1.5, 0, 1)
        f -= 0.25 * _clip((36.0 - T) / 2.0, 0, 1)
        f -= 0.04 * max(0, self.dehydration_pct() - 1.5)
        f -= 0.3 * self.phys.cns
        f -= 0.02 * max(0, self.phys.sleep_debt - 2)
        f += self.ans.brain_mod()                                # 각성·식곤증·저혈당·카페인
        f -= 0.15 * min(1.0, self.nausea)
        bl = self.blood
        f -= 0.45 * float(_clip((0.9 - bl.brain_o2) / 0.45, 0, 1))      # 뇌 산소 부족 (어지러움)
        f -= 0.3 * bl.confusion                                           # 의식 회복 직후 멍함
        f -= 0.2 * bl.acid()
        f -= 0.03 * max(0.0, 134 - bl.Na)                                 # 저나트륨 → 뇌부종
        f -= 2.0 * bl.bac_pct()                                           # 혈중 알코올 0.1% → −0.2
        f -= 0.1 * float(_clip((30 - bl.PaCO2) / 10, 0, 1))             # 과호흡 저탄산 → 어지러움
        if not bl.conscious:
            return 0.0
        return float(_clip(f, 0.2, 1.0))

    def performance(self, fast: np.ndarray) -> np.ndarray:
        """근육별 힘 배율 (체온·탈수·위·방광)."""
        f = np.ones_like(fast)
        Tm = self.T_muscle
        f *= 1 - 0.02 * max(0.0, 36.0 - Tm)                    # 차가운 근육 힘↓
        f *= 1 - 0.015 * max(0.0, self.dehydration_pct() - 1.5)
        f *= 1 - 0.3 * _clip((self.T_core - 38.5) / 2.0, 0, 1)
        f *= 1 - 0.4 * _clip((35.5 - self.T_core) / 3.0, 0, 1)
        f *= 1 - 0.08 * float(_clip(self.fullness() - 0.6, 0, 1.5))   # 배가 찬 채 운동 (과식일수록)
        f *= 1 - 0.15 * min(1.0, self.nausea)
        f *= 1 - 0.25 * float(_clip((3.5 - self.ans.G) / 1.5, 0, 1))  # 저혈당
        f *= self.ans.force_factor()                                     # 아드레날린·카페인
        if self.urine > 0.6:
            f *= 0.97
        bl = self.blood
        f *= 1 - 0.3 * bl.confusion
        f *= 1 - 0.25 * bl.acid()                                         # 산증 (젖산·케톤)
        f *= 1 - 0.3 * float(_clip((bl.K - 6.0) / 2, 0, 1))                 # 고칼륨
        if not bl.conscious:
            return np.full_like(f, 0.02)                                  # 의식 소실 → 근육 힘 빠짐
        return _clip(f, 0.02, 1.08)

    def vmax_factor(self):
        return 2.0 ** ((self.T_muscle - 37.0) / 10.0)          # Q10 = 2

    # ------------------------------------------------------------------ 열 (공통)
    def _heat_step(self, dt_s: float, M_muscle_W: float, M_core_W: float, perf_muscle: float):
        """perf_muscle: 근육 혈류 정도 0(안정)~1(전력 운동)."""
        b = self.body
        shiv_prev = self.shiver
        lean = b.lean_kg()
        m_muscle = getattr(b, "muscle_kg", 0.45 * lean)
        m_skin = b.fat_kg + 0.06 * lean                         # 피부 + 피하지방
        m_core = max(10.0, self.mass - m_muscle - m_skin)
        C_core = m_core * (0.75 * C_WATER + 0.25 * C_DRY)
        C_mus = m_muscle * (0.75 * C_WATER + 0.25 * C_DRY)
        fat_wf = 0.15 * b.fat_kg / max(m_skin, 1e-3) + 0.7 * (0.06 * lean) / max(m_skin, 1e-3)
        C_skin = m_skin * (fat_wf * C_WATER + (1 - fat_wf) * C_DRY)
        A = 0.202 * self.mass ** 0.425 * 1.78 ** 0.725             # 체표면적 (DuBois, 키 1.78 m)
        # 피부 혈류: 더우면 확장, 추우면 수축
        vaso = _clip(1 + 4 * (self.T_core - 37.0) + 0.5 * (self.T_skin - 34.0), 0.15, 8.0) * self.ans.skin_vasoconstrict()
        self.vaso_skin = float(vaso)
        M_core_W += self.tef_W                                      # 식이 열생산 (소화)
        fat_thick = b.fat_kg / (A * 900)                          # 평균 피하지방 두께 m
        K_cs = A * 0.2 / (fat_thick + 0.005) * 0.5 + 25.0 * vaso        # 조직 전도(지방 0.2 W/mK) + 피부 혈류(최대 ~8 L/min)  W/K
        K_mc = 20.0 + 350.0 * min(1.0, perf_muscle) + shiv_prev / 2  # 근육 혈류 열교환 W/K (운동 시 근혈류 ~20 L/min)
        v_air = self.wind + self.air_speed                         # 상대 풍속 (달리면 바람이 생김)
        h_c = max(3.1, 8.3 * v_air ** 0.6)                         # 대류 W/m²K
        h = h_c + 4.7                                              # + 복사
        R_cloth = 0.155 * self.clo()                              # m²K/W
        Q_env = A * (self.T_skin - self.ambient) / (1 / h + R_cloth)
        # 땀 (심부·피부 온도에 반응), 탈수 3% 넘으면 감소
        drive = 0.6 * max(0.0, self.T_core - 37.3) + 0.1 * max(0.0, self.T_skin - 34.5)
        drive += 0.12 * self.ans.stress_in * self.ans.S                                  # 긴장 시 식은땀 (교감 콜린성)
        sweat_h = min(2.0, drive) * (1 - 0.15 * max(0, self.dehydration_pct() - 3))   # kg/h, 생리적 상한 ~2 L/h
        sweat = max(0.0, sweat_h) / 3600                                                # kg/s
        # 증발 한계: 루이스 관계 h_e = 16.5 h_c, 피부(포화)와 공기의 수증기압 차 (kPa)
        p_sat = lambda T: 0.6108 * np.exp(17.27 * T / (T + 237.3))
        dP = max(0.0, p_sat(self.T_skin) - self.humidity * p_sat(self.ambient))
        E_max = 16.5 * h_c * dP * A / (1 + 1.5 * self.clo())
        E_sweat = min(sweat * LATENT_SWEAT, E_max)
        E_resp = 0.12 * (M_core_W + M_muscle_W) * (1 - self.humidity * 0.5) * (1 + (20 - self.ambient) / 40)
        # 떨림
        # 추위 방어: 비떨림 열생산(갈색지방 등, 최대 기초대사 +30%) + 심부 온도에 따른 떨림
        nst = 0.3 * M_core_W * _clip((32.5 - self.T_skin) / 3.0, 0, 1) * (0.5 + 0.8 * self.ans.nor)   # 노르아드레날린 → 갈색지방
        shiv = 40 * max(0.0, 31.0 - self.T_skin) + 250 * max(0.0, 36.7 - self.T_core)
        shiv = min(shiv, 450.0)
        M_core_W += nst
        Q_mc = K_mc * (self.T_muscle - self.T_core)
        Q_cs = K_cs * (self.T_core - self.T_skin)
        K_ms = A * 0.2 / (fat_thick + 0.01) * 0.4 + 10.0 * vaso      # 근육 → 피부 (지방층 너머)
        Q_ms = K_ms * (self.T_muscle - self.T_skin)
        self.T_muscle += dt_s * (M_muscle_W + shiv - Q_mc - Q_ms) / C_mus
        self.T_core += dt_s * (M_core_W + Q_mc - Q_cs - E_resp) / C_core
        self.T_skin += dt_s * (Q_cs + Q_ms - Q_env - E_sweat) / C_skin
        self.sweat_rate = sweat * 3600
        self.shiver = shiv
        self.water_deficit += dt_s * (sweat + E_resp / LATENT_SWEAT * 0.5 + 0.02 / 3600)
        self.heat = dict(muscle=M_muscle_W + shiv, core=M_core_W, env=Q_env, sweat=E_sweat, resp=E_resp,
                         core_skin=Q_cs, muscle_core=Q_mc, C_core=C_core, C_mus=C_mus, C_skin=C_skin)
        return shiv

    # ------------------------------------------------------------------ 소화·흡수 (공통)
    def _sum_gi(self):
        for dst, bl in ((self.stomach, self.st_bol), (self.gut, self.gut_bol)):
            vals = list(bl.values())
            dst.update(food=sum(b["solids"] for b in vals), water=sum(b["water"] for b in vals),
                       kcal=sum(bolus_kcal(b) for b in vals), protein=sum(b["protein"] for b in vals),
                       carb=sum(b["carb"] for b in vals), fat=sum(b["fat"] for b in vals))

    @staticmethod
    def _add(dst: dict, b: dict, frac_n: float = 1.0, frac_w: float = 1.0):
        """b 의 일부(영양소·고형물 frac_n, 물 frac_w)를 dst 의 같은 음식 덩어리로 옮김."""
        g = dst.get(b["name"])
        if g is None:
            g = {k: (0.0 if k in AMOUNT_KEYS else v) for k, v in b.items()}
            dst[b["name"]] = g
        for k in AMOUNT_KEYS:
            f = frac_w if k == "water" else frac_n
            mv = b[k] * f
            g[k] += mv
            b[k] -= mv

    def _ema(self, name, amount, dt_h, tau=24.0):
        """하루 섭취·흡수량 추적 (단위/일)."""
        rate = amount / max(dt_h, 1e-9) * 24
        setattr(self, name, getattr(self, name) + (rate - getattr(self, name)) * (1 - np.exp(-dt_h / tau)))

    def _gut_step(self, dt_h: float):
        a, bl = self.ans, self.blood
        mot = a.gut_motility() / (1 + 0.15 * self.met.glp1)                # GLP-1 이 위 배출을 조금 늦춤
        spl = a.splanchnic()
        self._sum_gi()
        st = self.stomach
        # ---- 위 배출: 열량 제한, 지방·섬유가 늦춤, 액체는 빨리. 자율신경(위장 운동) 반영
        kc = st["kcal"]
        fat_frac = 9 * st["fat"] / max(kc, 1.0)
        fiber = sum(b["fiber"] for b in self.st_bol.values())
        # 위 배출 ~2–4 kcal/min (Hunt & Stubbs 1975, Brener 1983), 고형식 반배출 60–120분 (Abell 2008), 지방·섬유가 늦춤
        # 내용물에 비례하는 꼴(1차 + 상수): 큰 식사는 처음 ~6–7 kcal/분 → 줄수록 느려짐. 예전 0차형(시간당 ~220 kcal 일정)은
        # 700 kcal 식사의 포도당 흡수가 100분 뒤 21 g/h 정점 → 식후 혈당 정점 5.6 (2시간 뒤)으로 낮고 늦었음
        # (사람: 30–60분에 6.5–7.5, Dalla Man 2007 식사 모델도 초기 빠른 위 배출). 700 kcal 반배출 ~50–60분
        rate = min(GE_BASE + GE_K * kc, GE_MAX) * mot / (1 + 0.4 * fat_frac + 0.02 * fiber)
        frac_s = min(1.0, rate * dt_h / kc) if kc > 1e-6 else 1 - np.exp(-dt_h / 0.5)
        frac_liq = 1 - np.exp(-dt_h * (0.3 + 0.7 * mot) / 0.3)
        eth = 0.0
        for b in list(self.st_bol.values()):
            e = b["ethanol"] * (1 - np.exp(-dt_h / 2.0))          # 위에서도 알코올 일부 흡수
            b["ethanol"] -= e
            eth += e
            fn = max(frac_s, frac_liq) if b["liquid"] else frac_s
            self._add(self.gut_bol, b, fn, frac_liq if (b["liquid"] or b["solids"] < 1e-6) else max(fn, 0.3 * frac_liq))
            if b["solids"] + b["water"] < 1e-5 and bolus_kcal(b) < 0.05:
                del self.st_bol[b["name"]]
        # ---- 장 흡수: 음식마다 성분별 속도(τ)·흡수율. 부교감·내장 혈류가 빠르게
        f = (0.5 + 0.6 * a.P) * spl
        iron_adapt = float(_clip(1.8 - bl.iron_store / 600, 0.5, 2.0))   # 철 저장이 적으면 흡수↑ (헵시딘↓)
        tot = dict(carb=0.0, fru=0.0, prot=0.0, prot_q=0.0, fat=0.0, sat=0.0, na=0.0, k=0.0, iron=0.0, pur=0.0, caf=0.0, water=0.0)
        for g in list(self.gut_bol.values()):
            def take(key, tau):
                d = g[key] * (1 - np.exp(-dt_h * f / max(tau, 0.05)))
                g[key] -= d
                return d
            c = take("carb", g["carb_tau"])
            fr = take("fructose", g["carb_tau"])
            tot["carb"] += 0.98 * c
            tot["fru"] += fr
            self.residue += 0.02 * c / 1000
            p = take("protein", g["prot_tau"])
            tot["prot"] += p * g["prot_dig"]
            tot["prot_q"] += p * g["prot_dig"] * min(1.0, g.get("diaas", 0.8))
            self.residue += p * (1 - g["prot_dig"]) / 1000
            fa = take("fat", 3.0)
            sf = take("satfat", 3.0)
            tot["fat"] += fa * g["fat_avail"]
            tot["sat"] += sf * g["fat_avail"]
            self.residue += fa * (1 - g["fat_avail"]) / 1000
            eth += take("ethanol", 0.5)
            tot["na"] += 0.98 * take("na", 1.0)
            tot["k"] += 0.9 * take("k", 1.5)
            fe = take("iron", 2.0)
            tot["iron"] += fe * min(0.6, g["iron_avail"] * iron_adapt)
            tot["pur"] += take("purine", 2.0)
            tot["caf"] += take("caffeine", 0.6)
            fib = take("fiber", 8.0)
            self.residue += fib / 1000 * 3                          # 섬유는 물을 잡아 대변 부피↑
            so = take("solids", 4.0)
            self.residue += 0.15 * so
            tot["water"] += g["water"] * (1 - np.exp(-dt_h * spl / 0.7))
            g["water"] -= g["water"] * (1 - np.exp(-dt_h * spl / 0.7))
            if g["solids"] + g["water"] < 1e-5 and bolus_kcal(g) < 0.05:
                del self.gut_bol[g["name"]]
        self._sum_gi()
        kcal = 4 * tot["carb"] + 4 * tot["prot"] + 9 * tot["fat"] + 7 * eth
        self.absorbed_kcal += kcal
        a.carb_abs += tot["carb"]
        a.caffeine += tot["caf"]
        bl.bac += eth
        self.tef_W = 0.1 * kcal * 4184 / max(dt_h * 3600, 1e-6)
        self.water_deficit -= tot["water"]
        # 하루 흡수량 추적
        for name, key in (("protein_abs_24h", "prot_q"), ("purine_24h", "pur"), ("fructose_24h", "fru"), ("iron_abs_24h", "iron"),
                          ("satfat_24h", "sat")):
            self._ema(name, tot[key], dt_h)
        self._ema("ethanol_24h", eth, dt_h)
        k_r = 1 - np.exp(-dt_h / 0.5)
        self.fat_abs_rate_g_h += (tot["fat"] / max(dt_h, 1e-9) - self.fat_abs_rate_g_h) * k_r
        k_q = 1 - np.exp(-dt_h / 0.25)
        self.carb_abs_rate += (tot["carb"] / max(dt_h, 1e-9) - self.carb_abs_rate) * k_q
        self.prot_abs_rate += (tot["prot"] / max(dt_h, 1e-9) - self.prot_abs_rate) * k_q
        self.absorbed_rate_kcal_h += (kcal / max(dt_h, 1e-9) - self.absorbed_rate_kcal_h) * k_q
        self._ema("carb_abs_24h", tot["carb"], dt_h)
        self.fructose_abs_rate_g_h += (tot["fru"] / max(dt_h, 1e-9) - self.fructose_abs_rate_g_h) * k_r
        # 나트륨: 흡수 → 총 Na↑,  신장이 수 시간에 걸쳐 배설 (교감·탈수면 보존)
        na_tot0 = 140.0 * self.tbw0()
        bl.na_ratio += tot["na"] / 23.0 / na_tot0
        bl.na_ratio -= 0.1 * dt_h * (bl.na_ratio - 0.985) * a.renal() * (0.5 if self.water_deficit > 0.5 else 1.0)
        # ---- 신장: 남는 물 → 소변.  교감이면 신혈류↓, 카페인·알코올 이뇨, 고혈당이면 당뇨(삼투성 이뇨)
        excess = max(0.0, -self.water_deficit)
        urine = dt_h * (0.04 + 0.8 * excess) * a.renal() * (1 + 0.4 * min(1.0, a.caffeine / 200))
        urine += 0.010 * eth                                        # 알코올 1 g → 소변 약 10 ml (ADH 억제)
        if a.G > 10.0:                                              # 신장 포도당 역치 초과
            gl = (a.G - 10.0) * 1.35 * dt_h * bl.gfr_factor()       # 사구체 여과 ~7.5 L/h × 역치 초과 농도 (0.18 g/mmol)
            a.G = max(10.0, a.G - gl / (0.18 * a.pool_L()))
            urine += 0.015 * gl
            self.glucosuria_g += gl
        self.urine += urine
        self.water_deficit += urine
        self.hours_since_meal += dt_h
        if self.residue > 0.4 and self.auto_toilet and a.can_void():
            self.residue = 0.0
        self.peak_fullness = max(self.peak_fullness, self.fullness())

    def eat_food(self, food: str, grams: float, label: str | None = None, quiet: bool = False):
        b = bolus(food, grams)
        self._add(self.st_bol, b)
        self._sum_gi()
        kc = bolus_kcal(bolus(food, grams))
        if kc > 50:
            self.hours_since_meal = 0.0
        if not quiet:
            f = self.fullness()
            self.events.append(f"{label or food}: {food} {grams:.0f} g ({kc:.0f} kcal) → 위 {self.stomach_volume():.2f} kg, "
                               f"포만도 {f:.0%} {fullness_label(f)}")
        if self.stomach_volume() > 2.8 * self.stomach_cap:
            self.vomit("위 용량 초과")

    def eat_items(self, items, label="식사"):
        kc = 0.0
        for food, g in items:
            self.eat_food(food, g, quiet=True)
            kc += bolus_kcal(bolus(food, g))
        f = self.fullness()
        desc = ", ".join(f"{n} {g:.0f}g" for n, g in items if n not in ("소금", "식용유"))
        self.events.append(f"{label}: {kc:.0f} kcal ({desc}) → 위 {self.stomach_volume():.2f} kg, 포만도 {f:.0%} {fullness_label(f)}")

    def eat(self, kcal: float, food: str | None = None, water: float = 0.25, protein_g: float | None = None,
            carb_frac: float | None = None, label="식사"):
        """열량으로 먹기. food 가 없으면 밥·고기·채소·국으로 구성한 일반 식사."""
        if food in FOODS and FOODS[food]["kcal"] > 0:
            self.eat_food(food, kcal / FOODS[food]["kcal"] * 100, label)
        else:
            n = max(1, len(self.meal_times()))
            items = mixed_meal(kcal, carb_frac if carb_frac is not None else 0.5,
                               protein_g if protein_g is not None else 0.2 * kcal / 4, self.blood.salt_g_day / n)
            self.eat_items(items, label)
        if water > 0:
            self.eat_food("물", water * 1000, quiet=True)

    def coffee(self):
        self.eat_food("아메리카노", 350, "커피")

    def drink(self, kg: float):
        self.eat_food("물", kg * 1000, quiet=True)
        self.events.append(f"물 {kg*1000:.0f} ml")

    def vomit(self, why=""):
        lost = self.stomach_volume()
        self.water_deficit += self.stomach["water"] + 0.1
        self.blood.na_ratio -= 0.002                         # 위산·전해질 손실
        self.st_bol = {}
        self._sum_gi()
        self.nausea = 0.2
        self.events.append(f"구토! ({why}) 위 내용물 {lost:.2f} kg 배출 — 질량·무게중심 변화, 수분 손실")

    def toilet(self):
        u, r = self.urine, self.residue
        if not self.ans.can_void():
            self.events.append("교감신경이 너무 높아 소변이 안 나옴 (방광 괄약근 수축) — 진정 후 다시")
            return
        self.urine, self.residue = 0.0, 0.0
        self.events.append(f"화장실: 소변 {u*1000:.0f} ml, 대변 {r*1000:.0f} g")

    # ------------------------------------------------------------------ 순환 (박동 모델) 연결
    def vo2max_eff(self):
        """헤모글로빈·산소포화도에 따른 실제 최대 산소 섭취 (빈혈·고도에서 ↓)."""
        bl = self.blood
        return self.vo2max * (bl.hb() / 15.0) ** 0.8 * min(1.0, bl.SaO2 / 0.97)

    def _regions(self):
        if self._reg is None:
            b = self.body
            m = b.m
            names = [m.body(i).name for i in range(m.nbody)]
            arm = ("humerus", "ulna", "radius", "lunate", "scaphoid", "pisiform", "triquetrum", "capitate", "trapezium",
                   "trapezoid", "hamate", "mc_", "mc", "proxph", "midph", "distph", "thumb")
            leg = ("femur", "tibia", "talus", "calcn", "toes", "patella")
            reg = np.full(len(b.insert_body), 2)
            for i, bi in enumerate(b.insert_body):
                n = names[bi]
                if any(k in n for k in leg):
                    reg[i] = 1
                elif any(k in n for k in arm):
                    reg[i] = 0
            self._reg = reg
        return self._reg

    def _bed_pos(self, d):
        bid = self.body.bid
        X = lambda *ns: np.mean([d.xipos[bid[n]] for n in ns], axis=0)
        return [X("head"), X("att_heart"), X("humerus_r", "humerus_l", "ulna_r", "ulna_l", "radius_r", "radius_l"),
                X("femur_r", "femur_l", "tibia_r", "tibia_l"), X("torso", "lumbar3"), X("att_liver", "att_intestines"),
                X("att_kidneys"), X("sacrum", "torso", "pelvis")]

    def _hydro(self, d, dt, accel=True):
        """겉보기 중력(중력 − 심장 가속도) 방향으로 장기 높이 → 정수압 (mmHg)."""
        b, c = self.body, self.circ
        m = b.m
        hb = b.bid["att_heart"]
        xh = d.xipos[hb].copy()
        if accel:
            v = np.zeros(6)
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, hb, v, 0)
            lin = v[3:].copy()
            if self._prev_heart_v is not None and dt > 0:
                acc = (lin - self._prev_heart_v) / dt
                self.heart_acc += (_clip(acc, -300, 300) - self.heart_acc) * (1 - np.exp(-dt / 0.08))
            self._prev_heart_v = lin
        else:
            self.heart_acc[:] = 0
            self._prev_heart_v = None
        g_app = m.opt.gravity - self.heart_acc
        self.g_app = g_app
        H = lambda p: 1060.0 * float(np.dot(-g_app, p - xh)) / 133.322 / 1000 * 1000
        pos = self._bed_pos(d)
        c.H = np.array([H(p) for p in pos])
        head = d.xipos[b.bid["head"]]
        c.H_car = H(xh + 0.6 * (head - xh))
        c.H_eye = H(head)
        ax = head - xh
        self.Gz = float(np.dot(-g_app, ax / max(np.linalg.norm(ax), 1e-6)) / 9.81)

    def _dilation(self, dt, r):
        """근육 대사성 혈관 확장 신호의 시간 지연. 운동 충혈은 수축 1–2회 안의 빠른 상 + 20–30 초 느린 상
        (Tschakovsky & Sheriff 2004). 순간 에너지 소비를 그대로 쓰면 갑작스런 최대 힘주기에 모든 근육 혈관이
        0.1초 만에 열려 압반사(수 초)가 못 따라가고 혈압이 40대로 떨어짐 → 올라갈 때 τ 4 s, 내려갈 때 τ 8 s."""
        r = np.asarray(r, float)
        if getattr(self, "_r_dil", None) is None or len(self._r_dil) != len(r):
            self._r_dil = r.copy()
        tau = np.where(r > self._r_dil, 4.0, 8.0)
        self._r_dil = self._r_dil + (r - self._r_dil) * (1 - np.exp(-dt / tau))
        return self._r_dil

    def _circ_step(self, dt, d, a, power_W, perf, metabo, accel=True, region=None):
        """한 제어 주기(dt) 동안 박동 순환·에너지 시스템·산소·혈액을 진행.
        d=None 이면 (운동 생리 실험실) 정수압은 이미 설정된 값, 근육 부위 정보는 region 으로 받음."""
        b, c, bl, ans, ph = self.body, self.circ, self.blood, self.ans, self.phys
        if d is not None:
            self._hydro(d, dt, accel)
        if region is None:
            reg = self._regions()
            mm = b.muscle_mass0 * ph.growth
            w = a * mm
            tot = max(float(w.sum()), 1e-9)
            share = np.array([w[reg == k].sum() / tot for k in range(3)])
            act_m = np.array([float(a[reg == k].mean()) for k in range(3)])
            rate = np.abs(a - self._prev_a).mean() / max(dt, 1e-6) if self._prev_a is not None else 0.0
            self._prev_a = a.copy()
            top = float(np.sort(a)[-40:].mean())
            trunk = float(a[reg == 2].mean())
            static = act_m
        else:
            share, act_m, rate, top, trunk = (np.asarray(region["share"]), np.asarray(region["act"]), region.get("rate", 0.0),
                                              region.get("top", 0.3), region.get("trunk", 0.1))
            static = np.asarray(region.get("static", act_m))
        rest = BED_VREST_O2[[2, 3, 4]]
        # 에너지 시스템: 산화(유산소)는 혈류로 받은 산소 한도 안에서 τ≈30초로 따라감, 나머지는 PCr·해당(젖산)
        o2 = bl.o2
        if "bed_do2" in o2:
            cap_W = float((MAX_EXTRACT[2:5] * o2["bed_do2"][2:5]).sum() - rest.sum()) * 20.9
        else:
            cap_W = None
        en = self.energy
        lac_flux = en.step(dt, power_W, cap_W)
        musc_vo2 = rest + en.vo2_ml_s() * share
        musc_vo2[2] += self.shiver / 20.9
        c.pump[:] = 0
        c.pump[3] = float(_clip(2.0 * act_m[1] + 0.05 * rate, 0, 0.75))
        c.pump[2] = float(_clip(1.5 * act_m[0], 0, 0.5))
        # 혈액량·혈관 상태
        c.set_volume(c.total() + (self.blood_kg() / 1.06 * 1000 - c.total()) * min(1.0, dt / 5))
        if not hasattr(c, "Ra0_base"):
            c.Ra0_base = c.Ra0.copy()
        c.Ra0 = c.Ra0_base * (1 + 0.35 * bl.htn)
        c.C[AO_IDX] = 2.0 / (1 + bl.art_stiff)
        # 발살바 (숨 참고 힘주기): 흉강·복강 내압↑ → 정맥 환류↓
        # 자동 발살바: 최대 힘을 쓸 때 반사적으로 숨을 참고 힘줌. 사람은 5~8초 이상 못 버티고 숨을 쉼
        strain = bl.auto_valsalva and top > 0.75 and trunk > 0.35 and bl.conscious and self._vals_cool <= 0
        self._vals_t = self._vals_t + dt if (strain or bl.breath_mode == "발살바") and bl.valsalva > 0.5 else 0.0
        if self._vals_t > 6.0 and bl.breath_mode != "발살바":
            self._vals_cool = 3.0
        self._vals_cool -= dt
        want = 1.0 if (bl.breath_mode == "발살바" or strain) else 0.0
        bl.valsalva += (want - bl.valsalva) * (1 - np.exp(-dt / 0.8))
        c.P_it_extra = 40.0 * bl.valsalva                 # 표준 발살바 검사 40 mmHg
        c.P_abd_extra = 40.0 * bl.valsalva
        c.breath = 0.5 if bl.VE <= 0.01 else 0.5 * (1 - np.cos(2 * np.pi * ans.breath_phase))
        se = ans.S_eff()
        contract = (1 + 1.2 * se) * (self.vo2max / 40) ** 0.3 * (1 - 0.3 * bl.acid())     # 교감·아드레날린 수축력 (운동 시 1회 박출↑)
        cardiac_work = self.hr * contract / 70
        c.regulate(hr=self.hr * (1 + 0.06 * ans.P * np.sin(2 * np.pi * ans.breath_phase)), contract=contract, nor=ans.nor,
                   # 혈관 확장은 달성한 소비가 아니라 대사 요구(아데노신·K⁺·젖산 신호)를 따름
                   # 대사성 확장은 '산소 소비'를 따름 (아데노신·K⁺·저산소 신호). 짧고 무거운 세트의 에너지는 대부분 PCr·해당이라
                   # 총 대사 파워로 확장시키면 데드리프트 같은 근력 운동에서 혈압이 50 까지 떨어짐 (실제는 크게 오름)
                   muscle_vo2_ratio=self._dilation(dt, (rest + getattr(en, "ox_demand", en.ox) / 20.9 * share) / rest),
                   static_act=static, digest=self.digest_load(), splanchnic=ans.splanchnic(),
                   renal=ans.renal(), skin_vaso=self.vaso_skin, cardiac_work=cardiac_work, paco2=bl.PaCO2, sao2=bl.SaO2, dt=dt)
        c.run(dt)
        bt = c.beat
        ans.map, ans.sys, ans.dia, ans.sv = bt["MAP"], bt["sys"], bt["dia"], max(bt["SV"], 1.0)
        ans.co = bt["CO"]
        ans.tpr = bt["MAP"] / max(bt["CO"], 0.3)
        self.hr_phase = c.t_beat / c.RR
        # 산소
        vo2 = np.array([50 / 60 * (1 + 0.1 * se), 25 / 60 * cardiac_work, musc_vo2[0], musc_vo2[1], musc_vo2[2],
                        55 / 60 * (1 + 0.5 * self.digest_load()), 18 / 60, 36 / 60])
        cons, deficit, _ = bl.oxygen(c.bed_flow, vo2, MAX_EXTRACT)
        self.region_deficit = deficit[2:5] / np.maximum(vo2[2:5], 1e-6)
        lac = lac_flux + 0.18 * float(deficit[2:5].sum())                    # 근육→혈액 젖산 + 혈류 부족분
        vo2_tot = float(cons.sum() * 60)
        rer = 0.8 + 0.2 * float(_clip(self.demand, 0, 1))                 # 강도↑ → 탄수화물 연소 비율↑ (대사 RQ)
        clear_lac = max(0.0, bl.lactate - 0.8) / 1200 * (0.3 * self.mass)
        vco2 = min(rer, 1.0) * vo2_tot + max(0.0, lac - clear_lac) * 22.4 * 60   # 대사 CO2 + 젖산 완충 CO2 (RER > 1)
        self.vco2, self.vo2_tot = vco2, vo2_tot
        bl.lungs(dt, ans.ve, vo2_tot, ans.rr, self.T_core, vco2, ans.stress_in)
        bl.brain(dt, float(c.bed_flow[0] * bl.cao2() / 100), float(vo2[0]), bt["eye"], ans.G)
        bl.chemistry(dt, demand=self.demand, lac_prod_mmol_s=lac, glucose=ans.G, insulin=ans.insulin, adr=ans.adr, gh=ans.gh,
                     fasting_h=self.hours_since_meal, liver_gly=ans.liver_gly, power_W=power_W,
                     damage_mean=float(ph.damage.mean()), sweat_kg_h=self.sweat_rate)
        bl.insulin_step(dt / 3600)

    def _mean_blood_step(self, dt_s, power_W, demand, asleep):
        """시간 경과(분 단위): 박동 모델 대신 정상상태 가스 + 혈액 화학."""
        bl, ans = self.blood, self.ans
        lac = self.energy.step(dt_s, power_W, None)
        vo2 = 250 + self.energy.vo2_ml_s() * 60 + self.shiver / 20.9 * 60
        bl.lungs_steady(ans.ve, vo2, ans.rr, self.T_core)
        bl.brain(dt_s, None, 50 / 60, None, ans.G)
        bl.chemistry(dt_s, demand=demand, lac_prod_mmol_s=lac, glucose=ans.G, insulin=ans.insulin, adr=ans.adr, gh=ans.gh,
                     fasting_h=self.hours_since_meal, liver_gly=ans.liver_gly, power_W=power_W,
                     damage_mean=float(self.phys.damage.mean()), sweat_kg_h=self.sweat_rate)
        bl.insulin_step(dt_s / 3600)

    def settle(self, d, seconds=4.0, baseline=False):
        """자세가 바뀐 뒤(시작할 때) 순환을 몇 초 돌려 그 자세의 혈액 분포·혈압에 맞춤."""
        n = int(round(seconds / 0.01))
        a = np.zeros(len(self.body.insert_body))
        for _ in range(n):
            self._hydro(d, 0.01, accel=False)
            self.ans.step(0.01, demand=0.0, central=0.0, metabo=0.0, perf=0.0, carotid=self.circ.beat["carotid"],
                          power_W=0.0, clock_h=self.phys.clock_h)
            self.hr += (self.ans.hr_target - self.hr) * (1 - np.exp(-0.01 / 2.0))
            self._circ_step(0.01, d, a, 0.0, 0.0, 0.0, accel=False)
        if baseline or self.circ_ref is None:
            self.circ_ref = self.circ.V.copy()
        self._prev_a = None

    def blood_shift(self) -> np.ndarray:
        """기준(서서 쉼) 대비 부위별 혈액 질량 변화 (kg) — 박동 순환 모델의 구획 부피에서."""
        b = self.body
        out = np.zeros(b.m.nbody)
        if self.circ_ref is None:
            return out
        dv = (self.circ.V - self.circ_ref) * 1.06e-3
        for ci, wts in COMP_BODIES.items():
            for name, wv in wts.items():
                if name in b.bid:
                    out[b.bid[name]] += dv[ci] * wv
        return out

    # ------------------------------------------------------------------ 실시간 (운동 중)
    def update(self, dt: float, a: np.ndarray, power_W: float, d, world) -> None:
        b = self.body
        self.exercise_kcal_day += power_W * dt / 4184
        bmr_W = self.phys.bmr() * 4184 / 86400
        vo2_abs = self.vo2max_eff() * self.mass / 1000                 # L/min
        vo2 = 0.25 + power_W / 348
        self.demand = (vo2 - 0.25) / max(vo2_abs - 0.25, 0.1)
        # 교감의 대사 입력은 산소 섭취(VO2)를 따라감: 운동 시작·변화 뒤 2상 시상수 ~30 s (Whipp 1982; Poole & Jones 2012).
        # 순간 대사(제어기가 실패하며 동시수축하는 0.5 초의 2–4 kW 급등 포함)를 바로 넣으면 컬 세트에서 심박이 155 까지 튐.
        # 심박의 빠른 첫 상승은 중추 명령에 의한 부교감 철회(autonomic central)로 남음
        self.demand_s += (self.demand - self.demand_s) * (1 - np.exp(-dt / 30.0))
        if self.demand > 1:
            self.o2_debt += (vo2 - vo2_abs) * dt / 60
        else:
            self.o2_debt = max(0.0, self.o2_debt - dt / 60 * 0.5 * (1 - self.demand))
        top = np.sort(a)[-40:]
        ph = self.phys
        act_fat = float((ph.fatigue * a).sum() / max(float(a.sum()), 1e-6))
        metabo = float(_clip(1.5 * np.mean(top ** 2) + 0.6 * act_fat + 0.5 * self.region_deficit.max(), 0, 1))
        perf = min(1.0, 4 * float(np.mean(a)))
        # 연료 산화에는 유산소(산화) 몫만 — PCr·해당은 산화가 아님 (해당 젖산은 나중에 산화·재합성)
        self.met.step(dt, E_kcal_h=self.phys.bmr() / 24 + self.tef_W * 0.86, exercise_W=max(0.0, self.energy.ox - 100.0),
                      demand=self.demand)
        self.ans.step(dt, demand=self.demand_s, central=float(top.mean()), metabo=metabo, perf=perf,
                      carotid=self.circ.beat["carotid"], power_W=power_W, clock_h=ph.clock_h, fatigue=float(ph.fatigue.mean()))
        self.hr += (self.ans.hr_target - self.hr) * (1 - np.exp(-dt / 2.0))
        hrr = (self.hr - self.hr_rest()) / max(self.hr_max() - self.hr_rest(), 1)
        if hrr > 0.6:
            self.aero_stim += dt / 3600 * (hrr - 0.6)
        self._heat_step(dt, power_W * 0.78 + 0.2 * bmr_W, 0.8 * bmr_W, perf)
        self._gut_step(dt / 3600)
        self._circ_step(dt, d, a, power_W, perf, metabo)
        # 역류·구역
        f = self.fullness()
        bid = b.bid
        st_z = d.xipos[bid["wob_stomach"]][2]
        inverted = d.xipos[bid["head"]][2] < st_z - 0.05
        drive = 0.0
        if f > 0.7:
            drive = (1.0 if inverted else 0.0) * (f - 0.5) + 2 * max(0.0, self.ans.S_eff() - 0.6) * (f - 0.7) \
                + 0.05 * max(0.0, self.head_acc_g - 3)
        drive += 0.5 * max(0.0, self.blood.ketone - 4) / 4 + 2 * max(0.0, self.blood.bac_pct() - 0.12)
        self.nausea = max(0.0, self.nausea + dt * (drive / 15 - self.nausea / 90))
        if self.nausea > 0.5 and not self._reflux_warned:
            self._reflux_warned = True
            self.events.append(f"속이 울렁거림 (포만도 {f:.0%}{', 거꾸로 선 자세 → 역류' if inverted else ''})")
        if self.nausea < 0.2:
            self._reflux_warned = False
        if self.nausea > 1.0 and self.stomach_volume() > 0.2:
            self.vomit("운동 중 구역")
        self._brain(d, world, dt)
        while self.blood.events:
            self.events.append(self.blood.events.pop(0))

    # ------------------------------------------------------------------ 시간 경과 (휴식 시)
    def step_hours(self, dt_h: float, act_lvl: int, asleep: bool):
        bmr_W = self.phys.bmr() * 4184 / 86400 * (0.9 if asleep else 1.0)
        act_W = [0, 60, 120, 350][0 if asleep else act_lvl]
        vo2_abs = self.vo2max_eff() * self.mass / 1000
        demand = (act_W / 348) / max(vo2_abs - 0.25, 0.1)
        n = max(1, int(round(dt_h * 60)))
        sub = dt_h / n
        for _ in range(n):
            self._heat_step(sub * 3600, act_W * 0.78 + 0.2 * bmr_W, 0.8 * bmr_W, 0.08 * act_lvl)
            self._gut_step(sub)
            from .physiology import ACT_NEAT
            self.met.step(sub * 3600, E_kcal_h=(self.phys.bmr() * (0.9 if asleep else 1.0) + (0 if asleep else ACT_NEAT[act_lvl])) / 24
                          + self.tef_W * 0.86)
            self.ans.step(sub * 3600, demand=demand, central=0.05 * act_lvl, perf=0.08 * act_lvl, asleep=asleep,
                          power_W=act_W, clock_h=self.phys.clock_h, head_dz=None)
            self.hr = self.ans.hr_target
            self._mean_blood_step(sub * 3600, act_W, demand, asleep)
        bl, ans, ph = self.blood, self.ans, self.phys
        self.energy.adapt(dt_h, ph.time_scale, ph.body.genome.responder)
        self.met.adapt(dt_h, self.exercise_kcal_day)
        self.joints.step_hours(dt_h, asleep, ph.time_scale, ph.sleep_debt, self.T_skin)
        while self.joints.events:
            self.events.append(self.joints.events.pop(0))
        bl.slow(dt_h, glucose=ans.G, sat_fat_g_day=self.satfat_24h, energy_balance=ph.energy_balance(), fat_pct=self.body.fat_pct(),
                sleep_debt=ph.sleep_debt, cortisol=ans.cortisol, exercise_kcal_day=self.exercise_kcal_day,
                hypoxia=max(0.0, 0.95 - bl.SaO2) / 0.2, age=self.age)
        self.exercise_kcal_day *= np.exp(-dt_h / 24)
        while bl.events:
            self.events.append(bl.events.pop(0))
        if not asleep:
            self.eat_food("물", self.water_per_day / 16 * dt_h * 1000, quiet=True)
            if self.auto_toilet and self.urine > 0.45 and self.ans.can_void():
                self.urine = 0.0
        self.nausea *= np.exp(-dt_h * 2)
        if self.peak_fullness > 1.2:
            self.stomach_cap = min(1.8, self.stomach_cap + 0.01 * (self.peak_fullness - 1.2) * dt_h)
        self.stomach_cap += (1.0 - self.stomach_cap) * dt_h / (24 * 30)
        self.peak_fullness = self.fullness()
        self.o2_debt *= np.exp(-dt_h * 4)
        gain = min(self.aero_stim, self.aero_stim * dt_h / 24) * 6 * self.phys.time_scale * self.phys.body.genome.responder
        self.aero_stim -= min(self.aero_stim, self.aero_stim * dt_h / 24)
        cap = self.vo2max_base * 1.35
        self.vo2max = min(cap, self.vo2max + gain * (cap - self.vo2max) / cap)
        self.vo2max -= dt_h * 0.0004 * self.phys.time_scale * (self.vo2max - self.vo2max_base * 0.95)
        self._prev_head_v = None
        self._prev_heart_v = None

    def cardio_session(self, minutes: float, intensity: float = 0.7):
        """러닝머신 등 유산소 (심박 예비량 intensity 로 유지). 자율신경·소화·체온·혈액을 1분 간격으로."""
        dt_h = minutes / 60
        vo2_abs = self.vo2max_eff() * self.mass / 1000
        power = (0.25 + intensity * (vo2_abs - 0.25)) * 348
        kcal = power * minutes * 60 / 4184
        n = max(1, int(minutes))
        self.air_speed = 3.0
        bmr_W = self.phys.bmr() * 4184 / 86400
        for _ in range(n):
            self._heat_step(60.0, power * 0.78, 0.8 * bmr_W, intensity)
            self._gut_step(1 / 60)
            self.met.step(60.0, E_kcal_h=self.phys.bmr() / 24 + self.tef_W * 0.86, exercise_W=power, demand=intensity)
            self.ans.step(60.0, demand=intensity, central=0.25, metabo=0.1 + 0.3 * max(0, intensity - 0.6), perf=intensity,
                          power_W=power, clock_h=self.phys.clock_h, fatigue=0.2 * intensity)
            self.hr = self.ans.hr_target
            self.demand = intensity
            self._mean_blood_step(60.0, power, intensity, False)
            f = self.fullness()
            if f > 0.7:
                self.nausea += 60 * (2 * max(0.0, self.ans.S_eff() - 0.6) * (f - 0.7) + 0.3 * (f - 0.7)) / 15 - self.nausea * 60 / 90
                if self.nausea > 1.0:
                    self.vomit("배부른 채 달리기")
        self.demand = 0.0
        self.demand_s = 0.0
        self.air_speed = 0.3
        self.exercise_kcal_day += kcal
        self.aero_stim += dt_h * max(0, intensity - 0.6) * 1.0 + dt_h * 0.2
        self.phys.train_kcal += kcal
        legs = [i for i, g in enumerate(self.phys.anat.group_of) if self.phys.anat.keys[g] in ("quads", "hams", "calves", "glutes")]
        self.phys.glyco[legs] = _clip(self.phys.glyco[legs] - 0.25 * intensity * minutes / 30, 0, 1)
        self.phys.damage[legs] += 0.01 * minutes / 30
        while self.blood.events:
            self.events.append(self.blood.events.pop(0))
        self.events.append(f"유산소 {minutes:.0f}분 (심박 {self.hr:.0f}, 혈당 {self.ans.G:.1f}, 젖산 {self.blood.lactate:.1f}), 땀 {self.sweat_rate:.2f} kg/h")
        return kcal

    # ------------------------------------------------------------------ 뇌
    def _brain(self, d, world, dt):
        gm = world.gm
        head = self.body.bid["head"]
        v = np.zeros(6)
        mujoco.mj_objectVelocity(gm.m, d, mujoco.mjtObj.mjOBJ_BODY, head, v, 0)
        lin = v[3:].copy()
        if self._prev_head_v is not None:
            acc = (lin - self._prev_head_v) / dt
            self.head_acc_g = float(np.linalg.norm(acc) / 9.81)
            self.head_acc_peak = max(self.head_acc_peak * np.exp(-dt / 3), self.head_acc_g)
            if self.head_acc_g > 40:
                self.events.append(f"머리 충격 {self.head_acc_g:.0f} g — 뇌진탕 위험")
        self._prev_head_v = lin
        b, dofs, _ = gm.wobble["brain"]
        self.brain_disp_mm = float(np.linalg.norm(d.qpos[gm.m.jnt_qposadr[gm.wobble["brain"][2]]]) * 1000)

    # ------------------------------------------------------------------ 저장
    def to_dict(self):
        keys = ("ambient", "humidity", "wind", "clothes", "T_core", "T_muscle", "T_skin", "water_deficit", "residue", "urine",
                "hours_since_meal", "auto_meals", "auto_toilet", "water_per_day", "age", "vo2max", "vo2max_base", "hr",
                "o2_debt", "aero_stim", "meals_per_day", "meal_food", "stomach_cap", "nausea")
        out = {k: getattr(self, k) for k in keys}
        out["stomach"] = dict(self.stomach)
        out["gut"] = dict(self.gut)
        out["ans"] = self.ans.to_dict()
        out["blood"] = self.blood.to_dict()
        out["energy"] = self.energy.to_dict()
        out["met"] = self.met.to_dict()
        out["joints"] = self.joints.to_dict()
        out["valve"] = self.circ.disease
        out["st_bol"], out["gut_bol"] = self.st_bol, self.gut_bol
        for k in ("protein_abs_24h", "purine_24h", "fructose_24h", "iron_abs_24h", "ethanol_24h", "satfat_24h", "exercise_kcal_day"):
            out[k] = getattr(self, k)
        return out

    def from_dict(self, dct):
        for k, v in dct.items():
            if k == "ans":
                self.ans.from_dict(v)
            elif k == "blood":
                self.blood.from_dict(v)
            elif k == "energy":
                self.energy.from_dict(v)
            elif k == "met":
                self.met.from_dict(v)
            elif k == "joints":
                self.joints.from_dict(v)
            elif k == "valve":
                self.circ.set_disease(v)
            elif k in ("st_bol", "gut_bol"):
                setattr(self, k, {n: dict(b) for n, b in v.items()})
            elif k in ("stomach", "gut"):
                pass                                         # 덩어리에서 다시 계산
            elif hasattr(self, k):
                setattr(self, k, v)
        self._sum_gi()
