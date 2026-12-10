"""폐·혈액 가스·산소 운반·뇌 산소·의식, 혈액 화학, 대사 질환.

[폐]  흡입 산소분압 PIO2 = FiO2 × (기압 − 47),  기압 = 760·exp(−고도/8434 m)
  폐포 O2·CO2 는 질량 보존 미분방정식: 폐포 환기(VA = 분당환기 − 호흡수 × 사강 0.18 L)로 들어오고,
  혈액이 가져감(O2 소비) / 내놓음(CO2 생산 = 호흡교환율 × O2).  숨 참기 → VA = 0 → O2↓ CO2↑.
  화학 반사: CO2↑·산증·저산소 → 환기↑.  과호흡 → CO2↓ → 뇌혈관 수축·알칼리증.
[산소 운반]  SaO2 = Severinghaus 해리 곡선 (Kelman 보정: pH·체온·CO2 → Bohr 효과)
  CaO2 = 1.34 × Hb × SaO2 + 0.003 × PaO2  (ml/dl),   장기별 전달 DO2 = 혈류 × CaO2
  소비 = min(요구, 최대 추출률 × 전달) → 부족분은 근육은 젖산(무산소), 뇌는 산소 저장 고갈.
[뇌·의식]  뇌 조직 산소 지수(수 초 저장분) ← 뇌 혈류 × CaO2 ÷ 뇌 소비(약 50 ml/min)
  시야: 눈 높이 동맥압 − 안압(≈20) 이 낮으면 회색(그레이아웃) → 흑시(블랙아웃) — 뇌보다 먼저 옴.
  뇌 산소 지수 < 0.35 또는 혈당 < 2 mmol/L 또는 심한 산증·저나트륨 → 의식 소실 (근육 힘 빠짐, 수 초~수십 초).
[혈액 화학]  젖산(무산소 대사 ↔ 간·심장·근육 제거), 중탄산·pH(Henderson–Hasselbalch), 칼륨(운동 시 근육에서 유출),
  나트륨(땀 손실 vs 물만 마시기 → 저나트륨), 헤모글로빈·헤마토크리트(탈수 시 농축, 고도 적응·철분),
  케톤(인슐린↓·공복·저탄수 → ↑, 제1형 당뇨 인슐린 없으면 케톤산증), 유리지방산, 중성지방(지방 식사·과당·간 지방),
  LDL/HDL(포화지방·체지방·운동, 주 단위), HbA1c(혈당 3개월 평균), 요산(퓨린·과당·알코올·탈수·케톤),
  BUN(단백질·탈수), 크레아티닌(근육량 ÷ 신장 기능 → 근육 많으면 eGFR 낮게 '오진'),
  CK(근손상), 혈중 알코올.
[대사 질환]  인슐린 감수성(내장지방·간 지방·수면 부족·운동 부족 ↓ / 운동 ↑), 베타세포 기능(만성 고혈당 독성 ↓ / 체중 감량 시 일부 회복),
  간 지방(열량 과잉·과당·알코올), 혈관 경직(나이·고혈압·당뇨), 고혈압(비만·염분·수면 부족·스트레스),
  철 저장(빈혈), 요산 체질.  → 진단 기준(대한당뇨병학회·ADA, 고혈압, 대사증후군 NCEP) 자동 판정.
"""
from __future__ import annotations

import numpy as np

DISEASE_PRESETS = {
    "건강": dict(insulin_sens=1.0, beta_cell=1.0, liver_fat=3.0, art_stiff=0.0, htn=0.0, iron_store=800.0, uric_gene=1.0, rbc=1.0),
    "인슐린 저항성 (당뇨 전단계)": dict(insulin_sens=0.55, beta_cell=0.85, liver_fat=8.0),
    "제2형 당뇨병": dict(insulin_sens=0.4, beta_cell=0.45, liver_fat=12.0, art_stiff=0.3, htn=0.3),
    "제1형 당뇨병 (인슐린 주사 필요)": dict(insulin_sens=1.0, beta_cell=0.0),
    "대사증후군": dict(insulin_sens=0.5, beta_cell=0.8, liver_fat=14.0, htn=0.5, art_stiff=0.2),
    "고혈압": dict(htn=0.8, art_stiff=0.4),
    "철결핍성 빈혈": dict(iron_store=20.0, rbc=0.72),
    "고요산혈증·통풍 체질": dict(uric_gene=1.6),
}

REF = {  # 검사 이름: (단위, 낮음, 높음)
    "공복 혈당": ("mg/dL", 70, 99), "HbA1c": ("%", 4.0, 5.6), "인슐린": ("µU/mL", 2, 20), "케톤(BHB)": ("mmol/L", 0, 0.6),
    "중성지방": ("mg/dL", 0, 149), "LDL": ("mg/dL", 0, 129), "HDL": ("mg/dL", 40, 200), "총콜레스테롤": ("mg/dL", 0, 199),
    "젖산": ("mmol/L", 0.5, 2.0), "pH": ("", 7.35, 7.45), "PaO2": ("mmHg", 80, 105), "PaCO2": ("mmHg", 35, 45),
    "HCO3": ("mmol/L", 22, 28), "SpO2": ("%", 95, 100), "Hb": ("g/dL", 13.5, 17.5), "Hct": ("%", 40, 52),
    "Na": ("mmol/L", 135, 145), "K": ("mmol/L", 3.5, 5.0), "요산": ("mg/dL", 3.5, 7.0), "BUN": ("mg/dL", 7, 20),
    "크레아티닌": ("mg/dL", 0.7, 1.2), "eGFR": ("mL/min/1.73m²", 90, 200), "CK": ("U/L", 40, 200), "페리틴": ("ng/mL", 30, 400),
    "혈중 알코올": ("%", 0, 0.03), "코르티솔(상대)": ("", 0.5, 1.5),
    "HOMA-IR": ("", 0.5, 2.5), "HOMA-β": ("%", 80, 250), "C-펩타이드": ("ng/mL", 0.8, 3.1), "유리지방산": ("mmol/L", 0.1, 0.7),
    "렙틴": ("ng/mL", 2, 15), "T3(상대)": ("", 0.9, 1.1),
}


def p_sat_o2(po2, ph=7.4, temp=37.0, pco2=40.0):
    """Severinghaus 해리 곡선 + Kelman 보정 (Bohr 효과)."""
    x = po2 * 10 ** (0.024 * (37 - temp) + 0.40 * (ph - 7.40) + 0.06 * np.log10(40.0 / max(pco2, 1.0)))
    x = max(x, 0.01)
    return 1.0 / (23400.0 / (x ** 3 + 150.0 * x) + 1.0)


KETO_GLY = 2.0   # 간 글리코겐 고갈 시 케톤 생성 배율 − 1: 단식 24 h 0.45 · 48 h 1.34 mmol/L (문헌 0.2–0.5 · 1–2, Cahill 2006)


class Blood:
    def __init__(self, h):
        self.h = h
        # 환경·호흡 모드
        self.altitude = 0.0       # m
        self.fio2 = 0.21
        self.breath_mode = "보통"  # 보통 / 숨 참기 / 과호흡
        self.hold_s = 0.0
        self.force_hold = False    # 참기 강행 (숨 참기 한계 무시)
        self.valsalva = 0.0        # 0~1 (힘주며 숨 참기)
        self.auto_valsalva = True
        # 가스
        self.PAO2, self.PACO2 = 105.0, 40.0
        self.PaO2, self.PaCO2 = 100.0, 40.0
        self.SaO2 = 0.98
        self.VA = 4.2              # L/min
        self.VE = 6.0
        # 산염기·전해질
        self.lactate = 1.0
        self.hco3_renal = 0.0      # 신장 보상 (시간 단위)
        self.K = 4.2
        self.na_ratio = 1.0        # 총 Na / 정상
        self.Na = 140.0
        # 혈구
        self.rbc = 1.0             # 적혈구 질량 (정상 = 1)
        self.iron_store = 800.0    # mg
        # 대사
        self.ketone = 0.1
        self.ffa = 0.4
        self.tg = 90.0
        self.ldl = 100.0
        self.hdl = 55.0
        self.a1c = 5.2
        self.uric = 5.0
        self.bun = 13.0
        self.ck = 120.0
        self.bac = 0.0             # g (체내 알코올)
        self.exo_rapid1 = self.exo_rapid2 = 0.0   # 속효성 인슐린 피하 저장 (U)
        self.exo_basal = 0.0       # 지속형 (U, 24h)
        self.exo_rate = 0.0        # U/h 혈중 유입
        # 건강 파라미터 (대사 질환)
        self.insulin_sens = 1.0
        self.beta_cell = 1.0
        self.liver_fat = 3.0       # %
        self.art_stiff = 0.0
        self.htn = 0.0
        self.uric_gene = 1.0
        self.disease_scale = 10.0  # 만성 변화 시간 압축
        self.preset = "건강"
        # 뇌·의식
        self.brain_o2 = 1.0
        self.sjvo2 = 0.65
        self.vision = 1.0
        self.conscious = True
        self.unc_timer = 0.0
        self.confusion = 0.0
        self.no_blackout = False
        self.cause = ""
        self.o2 = dict(DO2=1000.0, VO2=250.0, SvO2=0.75, CaO2=20.0, deficit=np.zeros(3))
        self.events = []
        self.salt_g_day = 8.0      # 한국인 평균 나트륨 3,136 mg/일 ≈ 소금 8 g (국민건강영양조사 2023)
        self.exercise_ema = 0.0    # kcal/일 운동 평균 (지질·감수성)
        self.acclim = 0.0          # 고도 적응 (환기 반응↑, 수일)
        self.glucose_ema = 5.2
        self.fat_kcal_ema = 0.0

    # ------------------------------------------------------------------ 파생
    def patm(self):
        """기압 (mmHg) — West 1996 모델 대기: 에베레스트 정상 ≈ 253 mmHg (실측 253, West 1983)."""
        hk = self.altitude / 1000.0
        return float(np.exp(6.63268 - 0.1112 * hk - 0.00149 * hk * hk))

    def pio2(self):
        return self.fio2 * (self.patm() - 47.0)

    def hct(self):
        """적혈구 질량 ÷ 혈액량 (탈수 → 농축)."""
        h = self.h
        bv = h.blood_kg() / max(0.075 * h.body.lean_kg(), 1e-3)
        return float(np.clip(getattr(self, "hct_ref", 0.45) * self.rbc / max(bv, 0.5) * (1 if bv > 0 else 1), 0.15, 0.7))   # 여성 기준 0.40

    def hb(self):
        return self.hct() * 33.0

    def hco3(self):
        return max(2.0, 24.0 - 0.9 * (self.lactate - 1.0) - 0.9 * (self.ketone - 0.1) + self.hco3_renal)

    def ph(self):
        return 6.1 + np.log10(max(self.hco3(), 2.0) / (0.03 * max(self.PaCO2, 5.0)))

    def cao2(self):
        return 1.34 * self.hb() * self.SaO2 + 0.003 * self.PaO2     # ml/dl

    def bac_pct(self):
        return self.bac / (0.68 * self.h.mass * 1000) * 100 * 1.06    # 혈중 알코올 % (Widmark)

    def endo_insulin_capacity(self):
        return self.beta_cell

    def exo_insulin_rel(self):
        return 0.35 * self.exo_rate                                   # 기저 1 U/h ≈ 공복 인슐린 수준

    def acid(self):
        return float(np.clip((7.38 - self.ph()) / 0.3, 0, 1))

    def a1c_from_glucose(self, g_mmol):
        return (g_mmol * 18.0 + 46.7) / 28.7

    # ------------------------------------------------------------------ 폐·가스
    def lungs(self, dt, ve_drive, vo2_ml_min, rr, temp, vco2_ml_min=None, stress=0.0):
        """폐포 가스 질량 보존.
        환기 = CO2 생산을 PaCO2 40 으로 유지하는 양(대사 구동) × 화학 반사(CO2↑·산증·저산소) × 긴장.
        CO2 생산 = 0.85 × 산소 소비 + 젖산 완충(HCO3⁻ → CO2) → 고강도에서 호흡교환율 > 1."""
        if vco2_ml_min is None:
            vco2_ml_min = 0.85 * vo2_ml_min
        K0 = self.patm() - 47.0
        # 대사성 산증이면 호흡 보상 목표 PaCO2 = 1.5×HCO3 + 8 (Winter 공식, Albert 1967)
        target_co2 = float(np.clip(1.5 * self.hco3() + 8.0, 15.0, 40.0))
        ve_metab = K0 * vco2_ml_min / 1000 / target_co2 + rr * 0.18
        # 화학 반사 (절대량): 고탄산 ~1.5 L/min/mmHg (Kawakami 1981 ~1.2),  저산소 Weil 곡선 ΔVE = A/(PaO2−32) (A≈150)
        hcvr = 1.5 * max(0.0, self.PaCO2 - target_co2)
        hvr = (150.0 / max(self.PaO2 - 32.0, 1.0) - 150.0 / 68.0) * (1 + self.acclim) if self.PaO2 < 100 else 0.0
        ve = (ve_metab + hcvr + max(0.0, hvr)) * (1 + 0.15 * stress)
        if self.bac_pct() > 0.15:
            ve *= 1 - 0.8 * min(1.0, (self.bac_pct() - 0.15) / 0.25)     # 알코올 호흡 억제
        if not self.conscious:
            ve = max(ve, 4.0)
        mode = self.breath_mode
        if mode == "숨 참기" or self.valsalva > 0.3:
            self.hold_s += dt
            ve = 0.0
            # 참기 한계: PaO2 ≈ 62 (Lin 1974) 와 CO2 상승의 조합 — 고정된 PaCO2 한계는 없음 (Parkes 2006)
            urge = (self.PaCO2 - 38) / 12 + max(0.0, 62 - self.PaO2) / 45
            if urge > 1.0 and not self.force_hold and mode == "숨 참기" and self.conscious:
                self.breath_mode = "보통"
                self.events.append(f"숨 참기 한계 {self.hold_s:.0f}초 (PaCO2 {self.PaCO2:.0f}) → 숨을 쉼")
        else:
            self.hold_s = 0.0
            if mode == "과호흡":
                ve = max(ve, 30.0)
        self.VE = ve
        self.VA = max(0.0, ve - rr * 0.18) if ve > 0 else 0.0
        K = self.patm() - 47.0
        vo2 = vo2_ml_min / 1000
        vco2 = vco2_ml_min / 1000
        # 폐 용적(기능적 잔기량 3 L) + 혈액 저장 효과
        ph = self.ph()
        dsdp = (p_sat_o2(self.PaO2 + 1, ph, temp, self.PaCO2) - p_sat_o2(max(self.PaO2 - 1, 1), ph, temp, self.PaCO2)) / 2
        blood_L = self.h.blood_kg() / 1.06
        cap_o2 = 3.0 / K + dsdp * 1.34 * self.hb() / 100 * blood_L          # L O2/mmHg: 폐 + 혈액 (해리 곡선 기울기)
        dPAO2 = (self.VA * (self.pio2() - self.PAO2) / K - vo2) / 60 / max(cap_o2, 1e-3)
        # CO2 저장: 처음엔 폐·혈액만 (첫 1분 ~12 mmHg 상승), 이후 조직 저장이 같이 → ~3.4 mmHg/min (Stock 1989)
        cap_co2 = 3.0 / K + 0.008 + 0.05 * min(1.0, self.hold_s / 60.0)
        dPACO2 = (vco2 - self.VA * self.PACO2 / K) / 60 / cap_co2
        self.PAO2 = float(np.clip(self.PAO2 + dPAO2 * dt, 5, self.pio2()))
        self.PACO2 = float(np.clip(self.PACO2 + dPACO2 * dt, 8, 120))
        aa = 5 + 20 * min(1.0, vo2 / 4)                                    # A-a 차이: 안정 5–10, 최대 운동 ~25 mmHg
        self.PaO2 = max(5.0, self.PAO2 - aa)
        self.PaCO2 = self.PACO2
        self.SaO2 = float(p_sat_o2(self.PaO2, self.ph(), temp, self.PaCO2))

    def lungs_steady(self, ve_drive, vo2_ml_min, rr, temp):
        """분 단위 시간 경과용: 폐포 가스 방정식의 정상상태 (PAO2 = PIO2 − K·VO2/VA)."""
        K = self.patm() - 47.0
        vo2 = vo2_ml_min / 1000
        # 실시간과 같은 원리: CO2 생산을 목표 PaCO2(산증이면 Winter 공식)로 유지 + 저산소 반응
        target_co2 = float(np.clip(1.5 * self.hco3() + 8.0, 15.0, 40.0))
        hvr = (150.0 / max(self.PaO2 - 32.0, 1.0) - 150.0 / 68.0) * (1 + self.acclim) if self.PaO2 < 100 else 0.0
        self.VA = max(0.5, K * 0.85 * vo2 / target_co2 + max(0.0, hvr) * 0.7)
        self.VE = self.VA + rr * 0.18
        self.PACO2 = float(np.clip(K * 0.85 * vo2 / self.VA, 10, 90))
        self.PAO2 = float(np.clip(self.pio2() - K * vo2 / self.VA, 15, self.pio2()))
        self.PaO2 = max(10.0, self.PAO2 - 5 - 10 * min(1.0, vo2 / 3))
        self.PaCO2 = self.PACO2
        self.SaO2 = float(p_sat_o2(self.PaO2, self.ph(), temp, self.PaCO2))
        self.hold_s = 0.0
        if self.breath_mode != "보통":
            self.breath_mode = "보통"

    # ------------------------------------------------------------------ 산소 전달
    def oxygen(self, bed_flow_ml_s, bed_vo2_ml_s, max_extract):
        ca = self.cao2() / 100                                    # ml O2 / ml 혈액
        do2 = bed_flow_ml_s * ca
        cons = np.minimum(bed_vo2_ml_s, max_extract * do2)
        deficit = np.maximum(0.0, bed_vo2_ml_s - cons)
        sv = np.where(do2 > 1e-6, self.SaO2 * (1 - cons / np.maximum(do2, 1e-9)), 0.0)
        Q = bed_flow_ml_s.sum()
        svo2 = float((sv * bed_flow_ml_s).sum() / max(Q, 1e-6))
        self.o2 = dict(DO2=float(do2.sum() * 60), VO2=float(cons.sum() * 60), SvO2=svo2, CaO2=self.cao2(),
                       bed_sv=sv, bed_def=deficit, bed_do2=do2, bed_cons=cons)
        return cons, deficit, sv

    def brain(self, dt, brain_do2, brain_vo2, eye_pressure, G):
        """뇌 조직 산소 (저장 ~5초) + 시야 + 의식."""
        # 뇌정맥(경정맥) 산소포화도 SjvO2 = SaO2 × (1 − 소비/전달),  정상 0.65 → 지수 1.0
        if brain_do2 is None:
            brain_do2 = 12.5 * self.cao2() / 100 * (1 + 1.5 * max(0.0, 0.9 - self.SaO2))
        sjv = self.SaO2 * max(0.0, 1 - brain_vo2 / max(brain_do2, 1e-6))
        self.sjvo2 = sjv
        target = float(np.clip(sjv / 0.65, 0, 1.3))
        self.brain_o2 += (target - self.brain_o2) * (1 - np.exp(-dt / 5.5))   # 뇌 산소 완충 ~6초 (Whinnery G-LOC 기능 완충)
        vis_t = float(np.clip((eye_pressure - 18) / 35, 0, 1)) * float(np.clip((self.SaO2 - 0.6) / 0.25, 0, 1)) \
            if eye_pressure is not None else float(np.clip((self.SaO2 - 0.6) / 0.25, 0, 1))
        vis_t = min(vis_t, float(np.clip((self.brain_o2 - 0.3) / 0.4, 0, 1)))
        self.vision += (vis_t - self.vision) * (1 - np.exp(-dt / 1.5))
        causes = []
        if self.brain_o2 < 0.42:
            causes.append("뇌 산소 부족")
        if G < 2.0:
            causes.append("저혈당")
        if self.ph() < 6.95:
            causes.append("심한 산증")
        if self.PaCO2 > 100:
            causes.append("CO2 마취 (PaCO2 >100)")                           # 급성 >70–75 의식 저하, >100–120 무반응
        if self.Na < 118:
            causes.append("저나트륨 (뇌부종)")
        if self.bac_pct() > 0.35:
            causes.append("알코올 중독")
        if self.no_blackout:
            causes = []
        if self.conscious and causes:
            self.conscious = False
            self.unc_timer = 0.0
            self.cause = ", ".join(causes)
            self.events.append(f"⚠ 의식 소실 (블랙아웃): {self.cause}")
        elif not self.conscious:
            self.unc_timer += dt
            ok = self.brain_o2 > 0.6 and G > 2.6 and self.ph() > 7.05 and self.Na > 122 and self.bac_pct() < 0.3
            if ok and self.unc_timer > 12.0:            # 절대 무능력 ~12 s (Whinnery & Whinnery 1990, G-LOC 500례)
                self.conscious = True
                self.confusion = 1.0
                self.events.append(f"의식 회복 ({self.unc_timer:.0f}초 만). 잠시 멍함")
        self.confusion = max(0.0, self.confusion - dt / 16.0)   # 상대 무능력(멍함) ~15–16 s

    # ------------------------------------------------------------------ 혈액 화학 (dt 초)
    def chemistry(self, dt, *, demand, lac_prod_mmol_s, glucose, insulin, adr, gh, fasting_h, liver_gly, power_W, damage_mean,
                  sweat_kg_h, exo_absorbed=None):
        h = self.h
        dt_h = dt / 3600
        vd = 0.5 * 0.6 * h.mass                                  # 젖산 분포 부피 L
        # 혈중 젖산 제거: 안정 회복 반감기 15–25분, 가벼운 활동(역치 근처) 회복 6–12분 (Freund 1981, Menzies 2010)
        clear = (self.lactate - 0.8) * (1 / 1500 + 1 / 1300 * float(np.clip(1 - abs(demand - 0.45) / 0.45, 0, 1)))
        self.lactate = float(np.clip(self.lactate + (lac_prod_mmol_s / vd - clear) * dt, 0.5, 30))
        # 칼륨: 운동 강도에 따라 근육에서 유출, 인슐린·아드레날린이 세포 안으로
        k_t = 4.2 + 1.8 * float(np.clip(demand, 0, 1.3)) - 0.4 * max(0.0, insulin - 1) - 0.3 * max(0.0, adr - 0.5) \
            + 1.0 * self.acid()
        self.K += (k_t - self.K) * (1 - np.exp(-dt / 40))
        # 나트륨: 땀(45 mmol/L)으로 잃고, 물만 마시면 희석.  신장이 수 시간에 걸쳐 조절
        tbw0 = h.tbw0()
        tbw = max(tbw0 - h.water_deficit, 10.0)
        na_tot0 = 140.0 * tbw0
        self.na_ratio -= sweat_kg_h * dt_h * 36.0 / na_tot0              # 전신 땀 Na 평균 36 (18–71) mmol/L (Baker 2016)
        self.Na = 140.0 * self.na_ratio * tbw0 / tbw
        # 알코올: 간 분해 일정 속도 (~0.1 g/kg/h)
        self.bac = max(0.0, self.bac - 0.11 * h.mass * dt_h)            # 제거 ~0.017 %/h (Widmark 평균 0.018, 법의학 0.017–0.020)
        # 케톤·유리지방산
        # 간 글리코겐이 바닥나면 말로닐-CoA ↓ → CPT1 이 풀려 지방산이 케톤 쪽으로 (McGarry & Foster 1980). 예전 ×1.5 에선 단식 48 h 0.7 mmol/L
        low_ins = float(np.clip(1 - insulin / 0.6, 0, 1))
        # 유리지방산은 지방 분해 속도로 metabolism.py 가 정함
        # 케톤 생성: 인슐린↓ + 유리지방산↑ (간 글리코겐이 적으면 더). 이용(뇌·근육)은 ~2 mmol/L 근처에서 포화 → 인슐린이 없으면 쌓임
        # 공복 24h 0.2–0.5, 48h 1–2 mmol/L (Cahill 2006), 제1형 인슐린 중단 시 12–24h 에 케톤산증
        keto_prod = 0.08 * self.ffa ** 2 * low_ins ** 1.5 * (1 + KETO_GLY * (1 - min(1.0, liver_gly / 110))) * (1 + 0.3 * self.bac_pct() * 10)
        keto_clear = (0.03 + 0.1 * min(1.0, demand)) * min(self.ketone, 2.0)
        self.ketone = float(np.clip(self.ketone + (keto_prod - keto_clear) * dt / 60, 0.02, 25))
        # 중성지방: 식사 지방(유미미립자) + 과당·간 지방 VLDL, 지단백 분해효소(인슐린·운동)로 제거
        fat_in = h.fat_abs_rate_g_h                               # g/h
        tg_t = 60 + 1.5 * self.liver_fat + 25 * (1 - self.insulin_sens) + 10 * h.fructose_abs_rate_g_h
        tg_clear = (1 + 0.5 * min(1.0, demand)) * (self.tg - tg_t) / 3.0
        self.tg = float(np.clip(self.tg + (fat_in * 3.0 - tg_clear) * dt_h, 30, 3000))
        # BUN, CK
        bun_t = 8 + 0.07 * h.protein_abs_24h + 0.8 * max(0.0, h.dehydration_pct())
        self.bun += (bun_t - self.bun) * (1 - np.exp(-dt_h / 12))
        ck_t = 110 + 20000 * damage_mean                               # 신장성 운동 후 1,000–10,000 U/L, 3–5일 정점 (Clarkson 2006)
        self.ck += (ck_t - self.ck) * (1 - np.exp(-dt_h / (36 if ck_t > self.ck else 48)))
        # 요산: 퓨린·과당·알코올 ↑, 탈수·케톤(배설 경쟁) ↑
        uric_t = (4.5 + 0.004 * h.purine_24h + 0.02 * h.fructose_24h + 0.04 * h.ethanol_24h
                  + 0.25 * max(0.0, h.dehydration_pct()) + 0.4 * max(0.0, self.ketone - 1)) * self.uric_gene
        self.uric += (uric_t - self.uric) * (1 - np.exp(-dt_h / 48))
        if self.uric > 8.5 and h.dehydration_pct() > 2 and np.random.random() < dt_h * 0.02:
            self.events.append("통풍 발작! 엄지발가락 관절에 극심한 통증 (요산 결정)")
            h.phys.injury[[i for i, g in enumerate(h.phys.anat.group_of) if h.phys.anat.keys[g] == "calves"]] = 0.3
        # 신장 산염기 보상 (수 시간): 만성 저CO2·산증 보상
        comp_t = -0.4 * (40 - self.PaCO2) * (1 if self.PaCO2 < 40 else -0.35)
        self.hco3_renal += (comp_t - self.hco3_renal) * (1 - np.exp(-dt_h / 24))
        self.glucose_ema += (glucose - self.glucose_ema) * (1 - np.exp(-dt_h / 24))

    def slow(self, dt_h, *, glucose, sat_fat_g_day, energy_balance, fat_pct, sleep_debt, cortisol, exercise_kcal_day, hypoxia, age):
        """주~월 단위 변화 (만성 변화 시간 압축 적용)."""
        k = dt_h * self.disease_scale
        h = self.h
        # HbA1c: 적혈구 수명 → 혈당 평균을 ~2개월에 걸쳐 반영
        self.a1c += (self.a1c_from_glucose(self.glucose_ema) - self.a1c) * (1 - np.exp(-k / (24 * 60)))
        self.exercise_ema += (exercise_kcal_day - self.exercise_ema) * (1 - np.exp(-k / (24 * 14)))
        fit = float(np.clip(self.exercise_ema / 400, 0, 1.5))
        # 간 지방: 열량 과잉·과당·알코올 ↑, 적자·운동 ↓
        lf_t = float(np.clip(3 + 0.006 * max(0.0, energy_balance) + 0.08 * h.fructose_24h + 0.1 * h.ethanol_24h
                             + 0.4 * max(0.0, fat_pct - 20) - 2 * fit, 1, 40))
        self.liver_fat += (lf_t - self.liver_fat) * (1 - np.exp(-k / (24 * 21)))
        # 인슐린 감수성
        is_t = float(np.clip((1 - 0.025 * max(0.0, fat_pct - 18)) * (1 - 0.012 * max(0.0, self.liver_fat - 5))
                             * (1 + 0.25 * fit) * (1 - 0.04 * max(0.0, sleep_debt - 2)) * (1 - 0.15 * max(0.0, cortisol - 1.2)),
                             0.15, 1.4))
        self.insulin_sens += (is_t - self.insulin_sens) * (1 - np.exp(-k / (24 * 30)))
        # 베타세포: 만성 고혈당(포도당 독성) → 감소,  정상 혈당 + 간 지방↓ → 일부 회복 (제1형 제외)
        if self.preset != "제1형 당뇨병 (인슐린 주사 필요)":
            tox = max(0.0, self.glucose_ema - 7.0) * 0.02 + max(0.0, self.liver_fat - 10) * 0.002
            rec = 0.004 * max(0.0, 1 - self.beta_cell) * (1 if self.glucose_ema < 6.5 and self.liver_fat < 8 else 0)
            self.beta_cell = float(np.clip(self.beta_cell + (rec - tox * self.beta_cell) * k / 24, 0.05, 1.0))
        # 혈압·혈관
        htn_t = float(np.clip(0.03 * max(0.0, fat_pct - 22) + 0.04 * max(0.0, self.salt_g_day - 6) + 0.05 * max(0.0, sleep_debt - 2)
                              + 0.3 * max(0.0, cortisol - 1.2) - 0.2 * fit + 0.01 * max(0.0, age - 40), 0, 2))
        self.htn += (htn_t - self.htn) * (1 - np.exp(-k / (24 * 60)))
        st_t = float(np.clip(0.012 * max(0.0, age - 30) + 0.3 * self.htn + 0.2 * max(0.0, self.a1c - 6.5), 0, 2))
        self.art_stiff += (st_t - self.art_stiff) * (1 - np.exp(-k / (24 * 180)))
        # 지질
        # 포화지방 에너지 1%당 LDL +2 mg/dL (Mensink 2016, WHO) — 2600 kcal 기준 1% ≈ 2.9 g → 0.69 mg/dL per g
        # 유산소 훈련 HDL +2.5 mg/dL (Kodama 2007), 체중 1 kg 감량당 LDL −0.8 (Dattilo 1992)
        ldl_t = 85 + 0.69 * (sat_fat_g_day - 20) + 1.0 * max(0.0, fat_pct - 15) + 0.4 * max(0.0, age - 25)
        hdl_t = 55 - 0.4 * max(0.0, fat_pct - 15) + 2.5 * min(fit, 1.2) - 0.05 * max(0.0, self.tg - 150)
        self.ldl += (ldl_t - self.ldl) * (1 - np.exp(-k / (24 * 21)))
        self.hdl += (hdl_t - self.hdl) * (1 - np.exp(-k / (24 * 30)))
        # 적혈구: EPO (저산소 → ↑) 와 철 저장 제한,  수명 120일
        epo = 1 + 2.5 * max(0.0, hypoxia)
        self.acclim += (min(1.0, hypoxia * 2) - self.acclim) * (1 - np.exp(-k / self.disease_scale / 72))   # 환기 적응은 실제 시간 (수일)
        prod = 1.0 / (24 * 120) * epo * float(np.clip(self.iron_store / 300, 0.15, 1.0))
        loss = self.rbc / (24 * 120)
        drbc = (prod - loss) * k
        self.rbc = float(np.clip(self.rbc + drbc, 0.4, 1.4))
        self.iron_store = float(np.clip(self.iron_store - max(0.0, drbc) * 2500 - 1.0 / 24 * k + h.iron_abs_24h / 24 * k, 0, 1500))

    # ------------------------------------------------------------------ 인슐린 주사
    def inject(self, units: float, kind="속효성"):
        if kind == "속효성":
            self.exo_rapid1 += units
        else:
            self.exo_basal += units
        self.events.append(f"인슐린 {kind} {units:.0f} U 주사")

    def insulin_step(self, dt_h):
        """피하 → 혈중 (속효성: 2단계 τ 0.5h → 최고 ~1h, 지속형: 24시간 일정)."""
        # 속효성 유사체: 10–15분 작용 시작, 최고 0.5–1.5시간, 3–5시간 지속 (라벨, ADA Standards §9) → 2단계 τ 0.75h
        a1 = self.exo_rapid1 * (1 - np.exp(-dt_h / 0.75))
        self.exo_rapid1 -= a1
        a2 = self.exo_rapid2 * (1 - np.exp(-dt_h / 0.75))
        self.exo_rapid2 += a1 - a2
        b = min(self.exo_basal, self.exo_basal / 24 * dt_h * 1.0 + 1e-12)
        self.exo_basal -= b
        self.exo_rate = (a2 + b) / max(dt_h, 1e-9)

    def apply_preset(self, name):
        base = DISEASE_PRESETS["건강"]
        for k, v in {**base, **DISEASE_PRESETS[name]}.items():
            setattr(self, k, v)
        self.preset = name
        if name.startswith("제2형") or name.startswith("대사"):
            self.glucose_ema = 7.5 if name.startswith("제2형") else 6.0
            self.a1c = self.a1c_from_glucose(self.glucose_ema)
        self.events.append(f"건강 상태: {name}")

    # ------------------------------------------------------------------ 검사·진단
    def labs(self):
        h, a = self.h, self.h.ans
        ins_uU = (a.insulin + 0.0) * 25
        cr = 0.95 * (h.body.muscle_kg / 30.0) / max(self.gfr_factor(), 0.1)
        egfr = 142 * min(cr / 0.9, 1) ** -0.302 * max(cr / 0.9, 1) ** -1.2 * 0.9938 ** h.age
        return {
            "공복 혈당": a.G * 18, "HbA1c": self.a1c, "인슐린": ins_uU, "케톤(BHB)": self.ketone, "중성지방": self.tg,
            "LDL": self.ldl, "HDL": self.hdl, "총콜레스테롤": self.ldl + self.hdl + self.tg / 5, "젖산": self.lactate,
            "pH": self.ph(), "PaO2": self.PaO2, "PaCO2": self.PaCO2, "HCO3": self.hco3(), "SpO2": self.SaO2 * 100,
            "Hb": self.hb(), "Hct": self.hct() * 100, "Na": self.Na, "K": self.K, "요산": self.uric, "BUN": self.bun,
            "크레아티닌": cr, "eGFR": egfr, "CK": self.ck, "페리틴": self.iron_store / 8, "혈중 알코올": self.bac_pct(),
            "코르티솔(상대)": a.cortisol,
            "HOMA-IR": h.met.homa()["HOMA_IR"], "HOMA-β": h.met.homa()["HOMA_B"], "C-펩타이드": h.met.homa()["C_peptide"],
            "유리지방산": self.ffa, "렙틴": h.met.leptin, "T3(상대)": h.met.t3,
        }

    def gfr_factor(self):
        return float(np.clip(1 - 0.006 * max(0.0, self.h.age - 30) - 0.15 * self.htn - 0.1 * max(0.0, self.a1c - 7), 0.2, 1.1)) \
            * self.h.ans.renal()

    def diagnose(self, fasting: bool):
        L = self.labs()
        h, a = self.h, self.h.ans
        out = []
        g = L["공복 혈당"]
        if fasting:
            if g >= 126 or L["HbA1c"] >= 6.5:
                out.append("당뇨병 (공복 혈당 ≥126 또는 HbA1c ≥6.5)")
            elif g >= 100 or L["HbA1c"] >= 5.7:
                out.append("당뇨 전단계 (공복혈당장애 / HbA1c 5.7–6.4)")
        elif L["HbA1c"] >= 6.5:
            out.append("당뇨병 (HbA1c ≥6.5)")
        sys_, dia = a.sys, a.dia
        # 대한고혈압학회 2018/2022: 고혈압 ≥140/90 (1기 140–159/90–99, 2기 ≥160/100), 고혈압 전단계 130–139/80–89, 주의혈압 120–129/<80
        if sys_ >= 160 or dia >= 100:
            out.append(f"고혈압 2기 ({sys_:.0f}/{dia:.0f})")
        elif sys_ >= 140 or dia >= 90:
            out.append(f"고혈압 1기 ({sys_:.0f}/{dia:.0f})")
        elif sys_ >= 130 or dia >= 80:
            out.append(f"고혈압 전단계 ({sys_:.0f}/{dia:.0f})")
        elif sys_ >= 120:
            out.append(f"주의혈압 ({sys_:.0f}/{dia:.0f})")
        if fasting and L["HOMA-IR"] >= 2.5:
            out.append(f"인슐린 저항성 (HOMA-IR {L['HOMA-IR']:.1f} ≥ 2.5)")
        if L["LDL"] >= 160 or L["중성지방"] >= 200 or L["HDL"] < 40:
            out.append("이상지질혈증")
        waist = h.body.fat_pct() > 25
        crit = sum([waist, L["중성지방"] >= 150, L["HDL"] < 40, sys_ >= 130 or dia >= 85, g >= 100])
        if crit >= 3:
            out.append(f"대사증후군 (기준 {crit}/5)")
        if L["Hb"] < 13:
            out.append("빈혈")
        if L["요산"] > 7:
            out.append("고요산혈증")
        if L["케톤(BHB)"] >= 3 and L["pH"] < 7.3 and (g >= 200 or self.beta_cell < 0.5):     # Umpierrez 2024
            out.append("당뇨병성 케톤산증 (응급)")
        if L["Na"] < 135:
            out.append("저나트륨혈증")
        if L["CK"] > 5000:
            out.append("횡문근융해 의심 (CK↑↑)")
        if self.liver_fat > 5.5:
            out.append(f"지방간 (간 지방 {self.liver_fat:.0f}%)")
        if L["eGFR"] < 90 and h.body.muscle_kg > 32:
            out.append("eGFR 낮음 — 근육량이 많아 크레아티닌이 높은 것일 수 있음")
        return out or ["이상 소견 없음"]

    # ------------------------------------------------------------------ 저장
    KEYS = ("altitude", "fio2", "lactate", "hco3_renal", "K", "na_ratio", "rbc", "iron_store", "ketone", "ffa", "tg", "ldl", "hdl",
            "a1c", "uric", "bun", "ck", "bac", "exo_rapid1", "exo_rapid2", "exo_basal", "insulin_sens", "beta_cell", "liver_fat",
            "art_stiff", "htn", "uric_gene", "disease_scale", "preset", "salt_g_day", "exercise_ema", "glucose_ema",
            "PAO2", "PACO2")

    def to_dict(self):
        return {k: getattr(self, k) for k in self.KEYS}

    def from_dict(self, d):
        for k, v in d.items():
            if k in self.KEYS:
                setattr(self, k, v)
