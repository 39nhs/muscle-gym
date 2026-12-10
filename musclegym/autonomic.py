"""자율신경계(교감·부교감)와 호르몬, 혈당, 호흡, 혈압.

[신경 활성]  교감 S, 부교감(미주신경) P  (0~1).  목표값으로 다가가는 1차 동역학.
  교감 ↑ : 운동 강도(산소 요구 30%↑부터), 중추 명령(근육 동원), 대사 반사(지친 근육·정적 수축),
           더위·추위, 저혈당(역조절), 혈액량↓·탈수 / 머리가 심장보다 높아 경동맥 압력↓(압수용체),
           통증(근육통·부상), 긴장(어려운 자세), 카페인, 방광 팽만
  부교감 ↑: 안정(체력 좋을수록 미주신경 긴장도↑), 수면, 식후 소화, 머리가 낮아 경동맥 압력↑(물구나무)
  부교감은 운동 시작 몇 초 만에 빠지고(심박 급상승), 운동 후 재활성은 느림(유산소 능력이 좋을수록 빠름).
[호르몬]  아드레날린(부신수질, 강한 교감·저혈당·긴장), 노르아드레날린(교감 말단), 인슐린(혈당↑·소화 중↑, 교감이 억제),
  글루카곤(저혈당·운동), 코르티솔(일주기 아침 정점 + 만성 스트레스·수면 부족·저혈당 → 회복↓),
  테스토스테론(수면·에너지 수지), 성장호르몬(깊은 잠·고강도 운동) — 동화/이화 비율로 근단백 합성에 ±10% 이내 영향
  (급성 호르몬 변화가 근비대에 주는 영향은 실제로 작음).
[장기별 효과]
  심장  : 심박 = 고유 심박(118−0.57·나이) × (1 + 0.9·교감효과) × (1 − 0.6·부교감) + 체온 표류,  호흡성 동성 부정맥(RSA)
          수축력(1회 박출) ↑ 교감,  심박변이도(RMSSD) ∝ 부교감
  혈관  : 말초저항 = 기준 × 노르아드레날린 수축 ÷ 운동 근육 확장 ÷ 더위 피부 확장 → 평균 혈압 = 심박출 × 저항
  폐    : 환기량 = 산소소비 × 환기당량(젖산역치 이후↑), 호흡수·1회 호흡량, 기관지 확장(교감).  횡격막이 내려가며
          간·위·장이 아래로 밀림 → 무게중심 미세 이동
  위·장 : 위 배출·장 운동·흡수 = 부교감↑ / 교감↓ (고강도 운동 중 거의 멈춤),  내장 혈류 교감 시 최대 75%↓
  간    : 글리코겐 분해·포도당 신생(아드레날린·글루카곤↑, 인슐린↓) → 혈당
  신장  : 신혈류 교감 시↓ → 소변 생성↓,  카페인 이뇨
  방광  : 교감 = 저장(배뇨근 이완·괄약근 수축),  부교감 = 배뇨.  교감이 높으면 화장실 못 감
  피부  : 교감 혈관 수축(운동 초기·추위) vs 열 확장,  교감 콜린성 땀(+ 긴장 시 식은땀)
  갈색지방: 노르아드레날린 → 비떨림 열생산
  근육  : 아드레날린 소폭 근력↑, 생리적 떨림(아드레날린·피로·카페인·저혈당) → 근육 명령에 곱셈 노이즈
  동공  : 교감 확대 / 부교감 축소.   침샘: 부교감 묽은 침 / 교감 입 마름
  뇌    : 각성(교감)은 역U자(적당하면 집중↑, 과하면↓), 식곤증(소화 중 부교감), 저혈당 → 조절 지수↓
[혈당]  혈당 풀(세포외액 0.2 L/kg) ← 장 흡수 탄수화물 + 간 방출,  → 뇌(5 g/h)·기타 조직, 인슐린 의존 근육 흡수(→ 근 글리코겐,
  고갈된 근육 우선), 간 저장, 운동 중 수축 매개 흡수.  간 글리코겐(최대 ~110 g)은 밤새 공복·운동으로 줄어듦.
"""
from __future__ import annotations

import numpy as np

RHO_G_MMHG = 1060 * 9.81 / 133.3     # 혈액 정수압 mmHg/m (~78)


def _toward(x, target, dt, tau_up, tau_dn):
    tau = tau_up if target > x else tau_dn
    return x + (target - x) * (1 - np.exp(-dt / max(tau, 1e-6)))


LIVER_FF = 0.6   # 운동 중 근육 포도당 흡수를 간이 피드포워드로 메우는 비율 (글루카곤·아드레날린 효과는 hep_drive 에 따로)

class Autonomic:
    def __init__(self, h):
        self.h = h
        self.S, self.P = 0.12, 0.6
        self.adr, self.nor = 0.04, 0.2
        self.insulin, self.glucagon = 0.4, 1.0
        self.ins_endo = 0.4
        self.cortisol, self.testo, self.gh = 1.0, 1.0, 0.2
        self.G = 5.0                 # mmol/L
        self.liver_gly = 90.0        # g
        self.caffeine = 0.0          # mg (체내)
        self.stress_in = 0.0         # 외부 입력: 자세 긴장도 0~1
        self.rr, self.vt, self.ve = 12.0, 0.5, 6.0
        self.breath_phase = 0.0
        self.sv, self.co = 70.0, 5.0
        self.map, self.sys, self.dia, self.tpr = 93.0, 120.0, 80.0, 18.6
        self.pupil = 3.5
        self.rmssd = 45.0
        self.drives: dict[str, float] = {}
        self.organ: dict[str, float] = {}
        self.carb_abs = 0.0          # g, 장에서 흡수되어 아직 혈당에 반영 안 된 탄수화물
        self.gly_uptake = 0.0        # g, 근 글리코겐으로 들어갈 포도당 (Physiology 가 소비)
        self.hypo_events = 0.0
        self.tremor = 0.0
        self.diaphragm = 0.0         # m, 횡격막 하강량 (장기 변위)
        self.sleep_h_acc = 0.0       # 잠든 지 경과 (성장호르몬)

    # ------------------------------------------------------------------ 파생
    def S_eff(self):
        return 0.6 * self.S + 0.4 * min(1.0, self.adr)

    def P_rest(self):
        return float(np.clip(0.6 + 0.012 * (self.h.vo2max - 40), 0.35, 0.85))

    def hr_intrinsic(self):
        return 118 - 0.57 * self.h.age

    def pool_L(self):
        return 0.2 * self.h.mass

    def gut_motility(self):
        s = self.S_eff()
        return float(np.clip((0.4 + 0.9 * self.P) * (1 - 0.8 * np.clip((s - 0.35) / 0.5, 0, 1)), 0.08, 1.5))

    def splanchnic(self):
        return float(np.clip(1 - 0.75 * np.clip((self.S_eff() - 0.25) / 0.6, 0, 1), 0.2, 1.0))

    def renal(self):
        return float(np.clip(1 - 0.65 * np.clip((self.S_eff() - 0.25) / 0.6, 0, 1), 0.3, 1.0))

    def skin_vasoconstrict(self):
        """운동 교감에 의한 피부 혈관 수축 배율 (더우면 열 확장이 이김)."""
        heat = np.clip(self.h.T_core - 37.2, 0, 1)
        return float(1 - 0.4 * np.clip((self.S_eff() - 0.3) / 0.6, 0, 1) * (1 - heat))

    def can_void(self):
        return self.P > 0.3 and self.S_eff() < 0.55

    def force_factor(self):
        return 1 + 0.04 * min(1.0, self.adr) + 0.03 * min(1.0, self.caffeine / 200)

    def brain_mod(self):
        """뇌 조절 지수 가감: 각성 역U자, 식곤증, 저혈당, 카페인."""
        ar = self.S_eff()
        f = 0.04 * float(np.clip(1 - ((ar - 0.45) / 0.35) ** 2, -4, 1))
        f = max(f, -0.15)
        f -= 0.1 * self.h.digest_load() * self.P
        f -= 0.35 * float(np.clip((4.0 - self.G) / 1.5, 0, 1))
        f += 0.03 * min(1.0, self.caffeine / 150)
        return f

    def anabolic_factor(self):
        ratio = self.testo / max(self.cortisol, 0.3)
        return float(np.clip(0.88 + 0.12 * ratio + 0.03 * self.gh, 0.82, 1.1))

    def recovery_factor(self):
        return float(np.clip(1.2 - 0.2 * self.cortisol, 0.7, 1.05))

    def hunger(self):
        h = self.h
        return float(np.clip(0.12 * h.hours_since_meal - 0.7 * h.fullness() + 0.6 * np.clip((4.5 - self.G) / 1.5, 0, 1)
                             + 0.1 * (1 - self.liver_gly / 110), 0, 1))

    # ------------------------------------------------------------------ 한 스텝
    def step(self, dt: float, *, demand: float, central: float = 0.0, metabo: float = 0.0, perf: float = 0.0,
             head_dz: float | None = None, asleep: bool = False, power_W: float = 0.0, clock_h: float = 12.0,
             fatigue: float = 0.0, carotid: float | None = None):
        """dt 초. demand: 산소 요구/VO2 예비량, central: 상위 근육 평균 활성, metabo: 정적 수축·피로,
        perf: 근육 혈류 0~1, head_dz: 머리 − 심장 높이 (m), None 이면 서 있음(누워 있으면 0)."""
        h, ph = self.h, self.h.phys
        dt_h = dt / 3600
        # ---- 입력 (드라이브)
        if head_dz is None:
            head_dz = 0.0 if asleep else 0.3
        if carotid is not None:      # 박동 순환 모델에서 측정한 경동맥동 압력 (설정점: 서서 쉴 때 ≈74)
            # 경동맥동(목 높이) + 대동맥궁(심장 높이) 압수용체를 함께: 서 있으면 경동맥 압력이 ~13 mmHg 낮음
            aortic = h.circ.beat["MAP"]
            baro = float(np.clip((0.7 * (carotid - 80.0) + 0.3 * (aortic - 93.0)) / 25, -1, 1))
        else:                        # 시간 경과(평균 모델): 자세·혈액량으로 추정
            dev = RHO_G_MMHG * (0.3 - head_dz) - 3.0 * max(0.0, h.dehydration_pct()) \
                - 25 * max(0.0, 1 - h.blood_kg() / max(0.075 * h.body.lean_kg(), 1e-3))
            baro = float(np.clip(dev / 40, -1, 1))
        bl = h.blood
        hypox = float(np.clip((0.92 - bl.SaO2) / 0.2, 0, 1))
        hcap = float(np.clip((bl.PaCO2 - 45) / 15, 0, 1))
        acid = bl.acid()
        ex = float(np.clip((demand - 0.25) / 0.75, 0, 1.2))
        heat = float(np.clip(h.T_core - 37.2, 0, 2) / 2)
        cold = float(np.clip((33.0 - h.T_skin) / 5, 0, 1))
        hypo = float(np.clip((3.9 - self.G) / 1.4, 0, 1))      # 역조절 호르몬 3.8, 자율 증상 3.2, 신경 저당 2.8 mmol/L (Mitrakou 1991)
        vol = float(np.clip(h.dehydration_pct() / 5, 0, 1))
        pain = float(np.clip(0.5 * ph.soreness.mean() + ph.injury.max() + h.joints.pain(), 0, 1))
        caf = float(np.clip(self.caffeine / 300, 0, 1))
        digest = h.digest_load()
        bladder = float(np.clip((h.urine - 0.3) / 0.4, 0, 1))
        stress = float(np.clip(self.stress_in, 0, 1))
        over = float(np.clip(h.fullness() - 1.0, 0, 1))          # 과식 팽만 → 불편 (교감)
        sl = 1.0 if asleep else 0.0
        S_t = (0.12 + 0.45 * ex + 0.12 * central + 0.15 * metabo + 0.1 * heat + 0.25 * cold + 0.4 * hypo
               + 0.25 * vol + 0.6 * max(0.0, -baro) + 0.15 * pain + 0.25 * stress + 0.12 * caf + 0.08 * bladder
               + 0.1 * over - 0.07 * sl - 0.05 * digest * (1 - min(1.0, ex)) + 0.3 * hypox + 0.15 * hcap + 0.2 * acid)
        # 부교감 철회: 대사 요구 + 중추 명령 (힘을 주는 순간 몇 박 안에 심박이 오름 — 대사 입력은 산소 섭취를 따라 느림)
        P_t = (self.P_rest() * (1 - np.clip(demand / 0.55 + 1.5 * max(0.0, central - 0.1), 0, 1)) * (1 - 0.3 * heat) + 0.35 * max(0.0, baro) - 0.35 * max(0.0, -baro)
               + 0.15 * digest + 0.15 * sl - 0.25 * stress - 0.15 * hypo - 0.1 * pain)
        S_t, P_t = float(np.clip(S_t, 0, 1)), float(np.clip(P_t, 0, 1))
        self.drives = dict(운동=0.45 * ex, 중추명령=0.12 * central, 대사반사=0.15 * metabo, 더위=0.1 * heat, 추위=0.25 * cold,
                           저혈당=0.4 * hypo, 탈수=0.25 * vol, 압수용체=0.6 * max(0.0, -baro) - 0.35 * max(0.0, baro),
                           통증=0.15 * pain, 긴장=0.25 * stress, 카페인=0.12 * caf, 방광=0.08 * bladder, 과식=0.1 * over,
                           소화=-0.15 * digest, 수면=-0.15 * sl, 저산소=0.3 * hypox, 고탄산=0.15 * hcap, 산증=0.2 * acid)
        tau_p_up = float(np.clip(80 - 1.2 * h.vo2max, 15, 60))
        self.S = _toward(self.S, S_t, dt, 4.0, 45.0)
        self.P = _toward(self.P, P_t, dt, tau_p_up, 3.0)
        adr_t = float(np.clip(0.03 + 1.5 * max(0.0, self.S - 0.35) ** 1.2 + 0.6 * hypo + 0.3 * stress + 0.2 * caf, 0, 1.5))
        self.adr = _toward(self.adr, adr_t, dt, 30.0, 120.0)
        self.nor = _toward(self.nor, 0.1 + 0.9 * self.S, dt, 6.0, 60.0)
        se = self.S_eff()
        # ---- 심장·혈관
        hr = self.hr_intrinsic() * (1 + 1.1 * se) * (1 - 0.6 * self.P) + 2 * max(0.0, h.T_core - 37.0) + 5 * min(h.o2_debt, 3)
        self.hr_target = float(np.clip(hr, 35, h.hr_max()))
        self.sv = h.stroke_ml() * (1 + 0.2 * se) * (1 - 0.08 * heat) * (1 + 0.05 * float(np.clip(-head_dz, 0, 0.5)))
        self.co = h.hr * self.sv / 1000
        vaso_heat = float(np.clip(h.T_core - 37.0, 0, 2)) * 0.4
        # 말초저항: 교감 수축 × 정적 수축의 혈관 압박 ÷ 대사 요구에 따른 근육 혈관 확장 ÷ 더위 피부 확장
        self.tpr = 18.6 * (1 + 0.35 * h.blood.htn) * (1 + 0.5 * (self.nor - 0.2)) * (1 + 0.5 * metabo) / (1 + 2.5 * float(np.clip(demand, 0, 1.2)) * (1 - 0.6 * metabo)) / (1 + vaso_heat)
        self.map = float(np.clip(self.co * self.tpr, 45, 170))
        pp = 40 * (self.sv / 70) * (1 + 0.4 * se) * (1 + h.blood.art_stiff)
        self.sys, self.dia = self.map + 2 * pp / 3, self.map - pp / 3
        self.rmssd = 5 + 70 * self.P ** 1.5
        # ---- 호흡
        vo2 = 0.25 + power_W / 348
        ve_eq = 25 + 15 * float(np.clip((demand - 0.6) / 0.4, 0, 1.5))
        self.ve = vo2 * ve_eq * (1 + 0.15 * stress)
        self.rr = float(np.clip(12 + 26 * np.clip(demand, 0, 1.2) ** 1.6 + 3 * heat + 4 * stress - 2 * sl, 8, 55))
        self.vt = self.ve / self.rr
        self.breath_phase = (self.breath_phase + self.rr / 60 * dt) % 1.0
        amp = 0.012 + 0.05 * min(1.0, self.vt / 2.5)
        self.diaphragm = amp * 0.5 * (1 - np.cos(2 * np.pi * self.breath_phase)) if dt < 5 else amp * 0.5
        self.pupil = float(np.clip(3.0 + 4.0 * se - 1.5 * self.P, 2.0, 8.0))
        # ---- 내분비
        # 인슐린 = 내인성(베타세포 기능 × 분비 신호) + 주사한 외인성
        bc = bl.beta_cell
        met = h.met
        sec = met.insulin_secretion(self.G, dt, digest, self.P, se)     # 2상 + 1상 + 인크레틴 + 두뇌상 (metabolism.py)
        self.ins_endo = _toward(self.ins_endo, float(np.clip(sec * bc, 0.0, 5.0 * bc)), dt, 240, 480)
        self.insulin = self.ins_endo + bl.exo_insulin_rel()
        self.glucagon = _toward(self.glucagon, met.glucagon_target(self.G, hypo, ex, self.insulin), dt, 300, 600)
        circ = 0.5 + 0.5 * np.cos(2 * np.pi * ((clock_h % 24) - 8) / 24)
        cort_t = 0.55 + 0.6 * circ + 0.6 * se + 0.5 * hypo + 0.06 * max(0.0, ph.sleep_debt - 2) + 0.4 * ph.cns + 0.4 * pain
        self.cortisol = _toward(self.cortisol, cort_t, dt, 1800, 3600)
        eb = float(np.clip(1 + ph.energy_balance() / 1500, 0.5, 1.2))
        self.testo = _toward(self.testo, float(np.clip(ph.sleep_factor() * (0.8 + 0.2 * eb) - 0.15 * (self.cortisol - 1), 0.4, 1.3)),
                             dt, 7200, 7200)
        self.sleep_h_acc = self.sleep_h_acc + dt_h if asleep else 0.0
        gh_t = 0.2 + (1.5 * np.exp(-((self.sleep_h_acc - 1.2) / 0.8) ** 2) if asleep else 0) + 0.8 * max(0.0, demand - 0.7)
        self.gh = _toward(self.gh, gh_t, dt, 900, 1800)
        # ---- 혈당
        pool_g = self.G * 0.18 * self.pool_L()
        inflow = self.carb_abs; self.carb_abs = 0.0
        sens = met.sens_eff()                                              # 만성 + 코르티솔·성장호르몬·유리지방산·수면
        hep_sens = float(np.clip(sens * (1 - 0.015 * max(0.0, bl.liver_fat - 5)), 0.1, 1.4))   # 지방간 → 간 인슐린 저항
        hep_drive = (1 + 2.5 * max(0.0, self.glucagon - 1) + 1.5 * min(1.0, self.adr)) * (1 - 0.6 * min(1.0, self.insulin * hep_sens))
        brain = 0.0
        other = met.cho_ox_blood * dt_h                                    # 뇌 + 안정 조직의 탄수화물 산화 (연료 선택: metabolism.py)
        cho_g_h = met.cho_ex                                               # 운동 탄수 산화 g/h (유산소 몫, metabolism.py)
        exer = 0.25 * cho_g_h * dt_h
        # 포도당 신생: 코르티솔·글루카곤↑, 인슐린↓ / 지방 분해의 글리세롤(~10 %)도 원료 (단식 24–48 h 혈당 유지)
        gng = (4.5 * (1 + 0.3 * (self.cortisol - 1)) * (1 + 0.5 * max(0.0, self.glucagon - 1)) * (1 + 2.0 * max(0.0, 1 - self.insulin / 0.3))
               + 0.1 * met.lipolysis) * dt_h   # 포도당 신생 — 인슐린이 없으면 2~3배 (케톤산증 고혈당)
        # 간 방출: 호르몬 + 운동 중 근육 흡수를 거의 맞춰주는 피드포워드 (글리코겐이 바닥나면 신생만 남음 → '벽')
        liver_out = (11.0 * hep_drive * dt_h) + LIVER_FF * exer
        if self.liver_gly < 15:
            liver_out = min(liver_out, gng + self.liver_gly * 0.5)
        liver_out = max(liver_out, gng)
        # 문맥 1차 통과: 흡수된 포도당의 일부는 바로 간에 저장
        first_pass = 0.4 * inflow * max(0.0, 1 - self.liver_gly / 110)
        inflow -= first_pass
        glyco_room = float(np.clip(1 - ph.glyco.mean() ** 2 * 0.65, 0.05, 1))     # 꽉 차도 초과 저장(과보상) 여지
        musc = 12.0 * self.insulin * sens * (self.G / 5) * glyco_room * dt_h * met.disposal_factor() \
            * (1 + 1.5 * max(0.0, 0.8 - float(ph.glyco.mean())))       # 근육량·GLUT4·운동 후 감수성
        liv_up = 10.0 * self.insulin * hep_sens * max(0.0, self.G - 5.0) / 2 * max(0.0, 1 - self.liver_gly / 110) * dt_h
        # 탄수화물 → 지방 합성(DNL): 간 글리코겐이 차고 혈당·인슐린이 높을 때만 (사람은 보통 적음, 과잉 탄수에서 ↑ — Acheson 1988)
        dnl = 4.0 * min(self.insulin, 2.5) * max(0.0, self.G - 6.5) * dt_h if self.liver_gly > 100 else 0.0
        met.dnl = dnl / max(dt_h, 1e-9) * 0.33 if dt_h > 0 else 0.0
        pool_g += inflow + liver_out - brain - other - exer - musc - liv_up - dnl
        pool_g = max(pool_g, 0.18 * self.pool_L() * 2.0)   # 바닥 2 mmol/L (비현실적 붕괴 방지)
        self.liver_gly = float(np.clip(self.liver_gly - max(0.0, liver_out - gng) + liv_up + first_pass, 0, 110))
        self.G = pool_g / (0.18 * self.pool_L())
        self.gly_uptake += musc
        self.caffeine *= 0.5 ** (dt_h / 5.0)
        # ---- 떨림 (곱셈 근육 노이즈 표준편차)
        self.tremor = 0.006 + 0.02 * min(self.adr, 1.5) + 0.02 * caf + 0.03 * fatigue + 0.03 * hypo
        # ---- 장기별 상태 (표시용, 1 = 평소)
        self.organ = dict(심장=self.hr_target / max(self.hr_intrinsic(), 1), 위장운동=self.gut_motility(), 내장혈류=self.splanchnic(),
                          신장혈류=self.renal(), 간당방출=hep_drive, 기관지=1 + 0.3 * se, 침=float(np.clip(self.P - 0.5 * se + 0.5, 0, 1.5)),
                          동공=self.pupil, 피부혈관=self.skin_vasoconstrict())

    # ------------------------------------------------------------------ 식사 연동
    def coffee(self, mg=95.0):
        self.caffeine += mg

    def to_dict(self):
        keys = ("S", "P", "adr", "nor", "insulin", "ins_endo", "glucagon", "cortisol", "testo", "gh", "G", "liver_gly", "caffeine")
        return {k: float(getattr(self, k)) for k in keys}

    def from_dict(self, d):
        for k, v in d.items():
            if hasattr(self, k):
                setattr(self, k, float(v))
