"""호르몬이 정하는 기질 대사 — 탄수화물·지방·단백질이 어디로 가는가 (Hall 2006 식 기질 수지 모델).

[에너지 소비] = 기초대사(× 갑상선 적응) + 일상 활동 + 운동 + 식이 열생산
  이 에너지를 무엇을 태워서 내는가(연료 선택):
  - 뇌: 포도당 ~5 g/h (케톤이 많으면 최대 60 %까지 케톤으로 대체 — 장기 공복)
  - 탄수화물 산화: 인슐린이 높고 글리코겐이 차 있을수록, 운동 강도가 높을수록 ↑ (Randle 회로, 교차 개념 — Brooks & Mercier 1994)
  - 단백질 산화: 흡수된 아미노산 대부분 + 공복 시 근단백 분해분
  - 지방 산화 = 나머지 에너지, 단 유리지방산 공급(지방 분해) 한도 안에서. 운동 시 최대 지방 산화(FATmax)는 ~60–65 % VO2max,
    그 위에서는 줄어듦 (Achten & Jeukendrup 2004). 지방이 모자라면 탄수화물(글리코겐)로.
[체지방 변화] = 먹은 지방(유미미립자 → 지방조직 LPL, 인슐린↑) + 탄수화물 → 지방 합성(DNL: 글리코겐이 차고 인슐린이 높을 때만, 효율 ~80 %)
               − 지방 산화.   → 같은 열량이라도 무엇을 언제 먹고 어떻게 움직이느냐에 따라 지방·글리코겐·근육으로 다르게 감.
[지방 분해] 아드레날린·성장호르몬·코르티솔·글루카곤 ↑,  인슐린이 강하게 억제 (반최대 억제 ~15 µU/mL 수준) → 유리지방산.
  유리지방산이 높으면 근육 인슐린 저항 (Randle, 지질 유도 인슐린 저항).
[당 처리 능력]
  인슐린 의존 근육 흡수 ∝ 인슐린 × 감수성 × 근육량 × GLUT4(유산소 훈련↑, 비활동↓) × 운동 직후 감수성↑(24–48 h, AMPK)
  인슐린 비의존: 뇌·적혈구·신장, 수축 매개 근육 흡수 (운동 중)
  인크레틴(GLP-1·GIP): 먹어서 들어온 당·지방 → 인슐린 분비 증폭 (경구 포도당 인슐린 반응의 50–70 %; 제2형 당뇨에서 감소 — Nauck 1986),
     GLP-1 은 위 배출을 늦추고 포만감↑
  1상 인슐린: 혈당이 오르는 속도에 반응 (제2형에서 먼저 소실)
  글루카곤: 저혈당·운동·아미노산(단백질 식사)↑, 인슐린·고혈당이 억제
  코르티솔·성장호르몬: 급성 인슐린 저항, 포도당 신생↑ (코르티솔), 지방 분해↑ (성장호르몬)
[적응 호르몬]
  렙틴 ∝ 체지방, 굶으면 2–3일에 빠르게 ↓ → 배고픔↑, 갑상선(T3)↓ → 기초대사 −5~15 % (적응성 열생산, Rosenbaum & Leibel 2010)
  과식 시 T3·교감 약간↑.  그렐린: 식사 전↑, 식후↓, 열량 적자 지속 시 ↑.
[검사]  HOMA-IR = 공복 인슐린(µU/mL) × 공복 혈당(mmol/L) / 22.5 (Matthews 1985), HOMA-β, C-펩타이드(내인성 분비만),
  경구 포도당 부하 인슐린 곡선 → Matsuda 지수 (Matsuda & DeFronzo 1999),
  고인슐린 정상혈당 클램프 → M 값 (mg/kg/분, DeFronzo 1979: 정상 ~6–10, 인슐린 저항 < 4)
"""
from __future__ import annotations

import numpy as np

from .fastmath import clip as _clip

KCAL_FAT, KCAL_CHO, KCAL_PRO = 9.0, 4.0, 4.0


# 베타세포 2상(혈당 수준)·1상(혈당 상승 속도) 분비 계수 (insulin_secretion). 1.6·0.7 이면 75 g OGTT 인슐린 정점 112 µU/mL,
# 혈당 정점 7.3 (사람 정상 내당능: 인슐린 50–100, 혈당 8–9 mmol/L) → 0.8·0.4: OGTT 8.1 @24분·인슐린 85, 700 kcal 일반식 6.4 @50분
INS_2ND, INS_1ST = 0.8, 0.4
INS_EX_SUPP = 0.7   # 운동 강도(산소 요구 비율)에 비례한 인슐린 분비 억제 (insulin_secretion)
FAST_LIPO = 1.5   # 단식 적응이 다 차면 지방 분해 구동 +1.5 (단식 72 h 유리지방산 ~1.2, 케톤 2–3 mmol/L 맞춤)

class Metabolism:
    def __init__(self, h):
        self.h = h
        self.cho_ox = 8.0          # g/h  (뇌 포함)
        self.cho_ox_blood = 8.0
        self.cho_ex = 0.0
        self.fat_ox = 4.0          # g/h
        self.prot_ox = 3.5         # g/h
        self.lipolysis = 4.0       # g/h
        self.dnl = 0.0             # g 지방/h
        self.fat_store = 0.0       # g/h (먹은 지방 → 지방조직)
        self.E = 90.0              # kcal/h 에너지 소비
        self.rq = 0.82
        self.incretin = 0.0
        self.glp1 = 0.0
        self.post_ex = 0.0         # 운동 후 인슐린 감수성 증가
        self.glut4 = 1.0
        self.t3 = 1.0
        self.leptin = 8.0          # ng/mL
        self.ghrelin = 1.0
        self.eb_24h = 0.0          # 실제 에너지 수지 kcal/일 (24 h 평균)
        self.intake_24h = 0.0
        self.aa_flux = 0.0         # 흡수 중인 아미노산 g/h
        self.aa_ema = 0.0
        self.fast_adapt = 0.0                                 # 단식 적응 (0–1): 인슐린이 낮게 머문 시간, τ 30 h
        self._G_prev = None
        self.first_phase = 0.0
        self.appetite_mode = False
        self.ogtt_last = None
        self.clamp_last = None

    # ------------------------------------------------------------------ 파생
    def muscle_factor(self):
        return float(_clip(getattr(self.h.body, "muscle_kg", 30.0) / 30.0, 0.5, 2.0))

    def ins_uU(self, rel=None):
        return 25.0 * (self.h.ans.insulin if rel is None else rel)

    def sens_eff(self):
        """현재 실효 인슐린 감수성 (만성 + 급성 요인)."""
        h, a, bl = self.h, self.h.ans, self.h.blood
        s = bl.insulin_sens
        s *= 1 - 0.15 * max(0.0, a.cortisol - 1.0)           # 코르티솔
        s *= 1 - 0.12 * max(0.0, a.gh - 0.4)                 # 성장호르몬
        s *= 1 - 0.30 * max(0.0, bl.ffa - 0.6)               # 유리지방산 (Randle)
        s *= 1 - 0.03 * max(0.0, h.phys.sleep_debt - 2)      # 수면 부족
        return float(_clip(s, 0.1, 2.0))

    def disposal_factor(self):
        """인슐린 의존 근육 당 흡수 능력 = 근육량 × GLUT4 × 운동 후 증가."""
        return self.muscle_factor() * self.glut4 * (1 + 1.0 * self.post_ex)

    def bmr_factor(self):
        return float(_clip(0.85 + 0.15 * self.t3, 0.82, 1.08))

    def hunger_drive(self):
        """배고픔 (그렐린·렙틴·혈당·위 팽만)."""
        h = self.h
        expected = 0.5 * h.body.fat_kg
        lep_def = float(_clip(1 - self.leptin / max(expected, 1.0), -0.5, 0.8))
        return float(_clip(0.4 * self.ghrelin + 0.6 * lep_def + 0.6 * _clip((4.5 - h.ans.G) / 1.5, 0, 1)
                             - 0.7 * h.fullness() - 0.4 * self.glp1, 0, 1.5))

    # ------------------------------------------------------------------ 인슐린·글루카곤 분비 신호 (autonomic 이 사용)
    def insulin_secretion(self, G, dt, digest, P, se):
        """베타세포 분비 신호 (상대값, 1 ≈ 25 µU/mL).  2상(혈당) + 1상(혈당 상승 속도) + 인크레틴 + 미주신경(두뇌상)."""
        bl = self.h.blood
        if self._G_prev is not None and dt > 0:
            dGdt = (G - self._G_prev) / dt * 60          # mmol/L/분
            self.first_phase += (max(0.0, dGdt) * 2.0 - self.first_phase) * (1 - np.exp(-dt / 120))
        self._G_prev = G
        resist_comp = 1 / max(bl.insulin_sens, 0.3) ** 0.5      # 저항성이면 더 분비 (보상)
        basal = 0.35 * resist_comp * (1 + 0.15 * (self.leptin / 8 - 1)) * float(_clip(G / 5.0, 0.3, 1.2)) ** 2   # 혈당이 내려가면 기저 분비도 ↓ (단식 3–5 µU/mL)
        second = INS_2ND * max(0.0, G - 5.0) / 2.5 * resist_comp
        incr_fn = float(_clip(0.4 + 0.6 * bl.beta_cell, 0.3, 1.0))   # 제2형: 인크레틴 효과 감소
        sec = (basal + second * (1 + 1.3 * self.incretin * incr_fn) + INS_1ST * self.first_phase * bl.beta_cell
               + 0.3 * digest * P - 1.0 * _clip(se - 0.25, 0, 0.75))
        # 운동: 섬으로 가는 교감신경(α-아드레날린)이 강도에 비례해 분비를 누름 — 중강도(60 % VO2max) 30–60 분에 인슐린 −30~50 %.
        # 위 교감 항(se > 0.25 부터)만으로는 60 % 에서 거의 0 이라 운동 중 인슐린이 오히려 올랐음 (9.8 → 13.2 µU/mL)
        sec *= 1.0 - INS_EX_SUPP * float(_clip(getattr(self.h, "demand", 0.0), 0.0, 1.0))
        return float(max(sec, 0.0))

    def glucagon_target(self, G, hypo, ex, insulin):
        aa = float(_clip(self.aa_flux / 25, 0, 1.5))        # 단백질 식사 → 글루카곤↑ (저혈당 방지)
        return 1 + 2.0 * hypo + 0.8 * ex + 0.5 * max(0.0, 5 - G) / 2 + 0.6 * aa - 0.3 * min(1.0, insulin) * max(0.0, G - 5) / 3

    # ------------------------------------------------------------------ 한 스텝 (dt 초)
    def step(self, dt, *, E_kcal_h, exercise_W=0.0, demand=0.0, asleep=False):
        """에너지 소비를 연료별 산화로 나누고 지방·단백질 흐름을 갱신. 탄수화물 산화량은 혈당 모델이 실제로 빼감."""
        h, a, bl, ph = self.h, self.h.ans, self.h.blood, self.h.phys
        dt_h = dt / 3600
        self.E = E_kcal_h
        I = a.insulin
        # 인크레틴·GLP-1: 장에서 흡수 중인 탄수화물·지방
        stim = h.carb_abs_rate / 30 + h.fat_abs_rate_g_h / 20
        self.incretin += (float(_clip(stim, 0, 2)) - self.incretin) * (1 - np.exp(-dt / 600))
        self.glp1 += (float(_clip(stim, 0, 2)) - self.glp1) * (1 - np.exp(-dt / 1200))
        self.aa_flux = h.prot_abs_rate
        self.aa_ema += (self.aa_flux - self.aa_ema) * (1 - np.exp(-dt / 7200))
        # 지방 분해 (g 지방/h): 기저 ~3–5 g/h, 운동·공복 시 ↑, 인슐린이 억제
        ins_supp = 1 / (1 + (self.ins_uU() / 15.0) ** 2)      # 인슐린 반최대 억제 ~15 µU/mL
        # 단식이 길어지면 지방 분해가 점점 늘어남 (교감·GH·β 수용체 민감도): 유리지방산 12 h ~0.5 → 72 h ~1.2 mmol/L (Klein 1993)
        low = float(_clip((12.0 - self.ins_uU()) / 6.0, 0, 1))
        self.fast_adapt += (low - self.fast_adapt) * (1 - np.exp(-dt / (30 * 3600 if low > self.fast_adapt else 4 * 3600)))
        drive = 1 + 2.0 * min(a.adr, 1.5) + 1.0 * a.gh + 0.4 * max(0.0, a.cortisol - 0.8) + 0.5 * max(0.0, a.glucagon - 1)             + FAST_LIPO * self.fast_adapt
        fat_mass_f = float(_clip(h.body.fat_kg / 12, 0.4, 3.0)) ** 0.5
        self.lipolysis = 6.0 * drive * (0.15 + 0.85 * ins_supp) * fat_mass_f
        ffa_t = 0.08 * self.lipolysis / max(1 + 2.0 * demand, 1) + 0.1
        bl.ffa += (float(_clip(ffa_t, 0.05, 2.5)) - bl.ffa) * (1 - np.exp(-dt / 900))
        # 연료 선택
        brain_cho = 5.0 * (1 - 0.6 * float(_clip(bl.ketone / 5, 0, 1)))
        prot = 0.85 * self.aa_flux + 0.04 * h.body.lean_kg() * (0.5 + 0.5 * (1 - min(1.0, I / 0.5))) * (1 + 0.3 * max(0.0, a.cortisol - 1))
        self.prot_ox = prot
        gly = float(ph.glyco.mean())
        # 안정 조직: 인슐린·혈당·글리코겐이 높으면 탄수, 유리지방산이 높으면 지방 (Randle 회로)
        E_rest = max(0.0, E_kcal_h - KCAL_PRO * prot - KCAL_CHO * brain_cho)
        # 공복(인슐린 낮음) 비뇌 조직 탄수 산화 ~2–4 g/h (전신 포도당 이용 ~2 mg/kg/분 중 절반이 뇌), 식후 인슐린↑ → 탄수 위주
        fc = float(_clip(0.05 + 0.4 * _clip((I * self.sens_eff() - 0.3) / 1.0, 0, 2.2) * min(a.G / 5, 1.6) ** 0.5
                           + 0.1 * gly - 0.2 * max(0.0, bl.ffa - 0.6), 0.03, 0.95))
        fat_rest = min(E_rest * (1 - fc) / KCAL_FAT, 4.0 + 40.0 * bl.ffa, self.lipolysis + 2.0)
        cho_rest = max(0.0, (E_rest - KCAL_FAT * fat_rest) / KCAL_CHO)
        # 운동: 강도↑ → 탄수 비율↑ (교차 개념). 지방 산화 최대(FATmax) ~60–65 % VO2max, 지구성 훈련으로 ↑
        E_ex = max(0.0, exercise_W) * 0.86                                 # W → kcal/h
        fc_ex = float(_clip(0.25 + 0.85 * demand ** 1.5 + 0.1 * gly - 0.15 * max(0.0, bl.ffa - 0.5), 0.15, 1.0))
        fat_cap_ex = (4.0 + 40.0 * bl.ffa) * (1 + 2.5 * min(demand, 0.62)) * float(_clip(1 - 2.5 * (demand - 0.65), 0.15, 1)) \
            * (1 + 2 * h.energy.lt_train)
        fat_ex = min(E_ex * (1 - fc_ex) / KCAL_FAT, max(0.0, fat_cap_ex - fat_rest)) if E_ex > 0 else 0.0
        cho_ex = max(0.0, (E_ex - KCAL_FAT * fat_ex) / KCAL_CHO)
        self.fat_ox = fat_rest + fat_ex
        self.cho_ox = brain_cho + cho_rest + cho_ex
        self.cho_ox_blood = brain_cho + cho_rest       # 혈당에서 빠지는 몫 (운동 탄수는 근 글리코겐 + 혈당 25 % — 혈당 모델)
        self.cho_ex = cho_ex
        tot = KCAL_CHO * self.cho_ox + KCAL_FAT * self.fat_ox + KCAL_PRO * prot
        self.rq = (self.cho_ox * 0.829 + self.fat_ox * 1.427 + prot * 0.774) / max(self.cho_ox * 0.829 + self.fat_ox * 2.019 + prot * 0.966, 1e-6)
        # 지방 저장: 흡수된 식이 지방 → 지방조직 (+ 간에서 만든 지방)
        self.fat_store = h.fat_abs_rate_g_h
        dfat_g = (self.fat_store + self.dnl - self.fat_ox) * dt_h
        h.body.fat_kg = max(2.0, h.body.fat_kg + dfat_g / 1000)
        # 운동 후 인슐린 감수성 (글리코겐을 쓴 만큼, 24–48 h)
        # 글리코겐을 많이 쓴 근육 → AMPK·GLUT4 이동 → 인슐린 감수성↑ 24–48 h (가장 고갈된 근육 25 % 기준)
        q = float(np.percentile(ph.glyco, 10))
        pe_t = 1.5 * max(0.0, 0.85 - q)
        self.post_ex += (max(pe_t, self.post_ex) - self.post_ex) * min(1.0, dt_h * 4) - self.post_ex * dt_h / 30
        self.post_ex = float(_clip(self.post_ex, 0, 1.2))
        # 하루 단위 신호
        intake = h.absorbed_rate_kcal_h
        eb = (intake - tot) * 24
        self.eb_24h += (eb - self.eb_24h) * (1 - np.exp(-dt_h / 24))
        self.intake_24h += (intake * 24 - self.intake_24h) * (1 - np.exp(-dt_h / 24))
        # 렙틴: 체지방 비례 (남성 ~0.5 ng/mL/kg 지방), 단기 에너지 수지에 빠르게 반응 (굶으면 2–3일에 −50 %)
        lep_t = 0.5 * h.body.fat_kg * float(_clip(1 + self.eb_24h / 2500, 0.45, 1.3))
        self.leptin += (lep_t - self.leptin) * (1 - np.exp(-dt_h / 24))
        # 갑상선 T3: 지속 열량 적자·저탄수 → ↓ (수일~수주), 과식 → 약간 ↑
        cho_frac = float(_clip(h.carb_abs_24h * 4 / max(self.intake_24h, 500), 0, 1))
        t3_t = float(_clip(1 + 0.25 * np.tanh(self.eb_24h / 1200) - 0.15 * max(0.0, 0.25 - cho_frac) / 0.25, 0.6, 1.2))
        self.t3 += (t3_t - self.t3) * (1 - np.exp(-dt_h / (24 * 7)))
        # 그렐린: 식후 ↓, 시간 지나면 ↑, 적자 지속이면 ↑
        gh_t = float(_clip(0.6 + 0.12 * h.hours_since_meal - 0.6 * h.fullness() + 0.3 * max(0.0, -self.eb_24h) / 1000, 0.2, 2.0))
        self.ghrelin += (gh_t - self.ghrelin) * (1 - np.exp(-dt / 1800))
        return tot

    # ------------------------------------------------------------------ 시간 단위 적응
    def adapt(self, dt_h, exercise_kcal_day):
        """GLUT4: 규칙적 운동 ↑ (며칠~수주), 비활동 ↓ (침상 안정 수일에 인슐린 감수성 ↓ — Stuart 1988)."""
        fit = float(_clip(exercise_kcal_day / 400, 0, 1.5))
        k = dt_h * self.h.blood.disease_scale
        g_t = 0.75 + 0.35 * fit
        self.glut4 += (g_t - self.glut4) * (1 - np.exp(-k / (24 * 10)))

    # ------------------------------------------------------------------ 검사
    def homa(self):
        G = self.h.ans.G
        I = self.ins_uU()
        return dict(HOMA_IR=I * G / 22.5, HOMA_B=20 * I / max(G - 3.5, 0.1), C_peptide=0.15 * 25 * self.h.ans.ins_endo + 0.1)

    @staticmethod
    def matsuda(g_mgdl, i_uU):
        g0, i0 = g_mgdl[0], i_uU[0]
        return 10000 / np.sqrt(max(g0 * i0, 1e-6) * max(np.mean(g_mgdl) * np.mean(i_uU), 1e-6))

    def clamp(self, minutes=120, insulin_rel=4.0):
        """고인슐린 정상혈당 클램프: 인슐린을 높게 고정하고 혈당 5.0 을 유지하는 데 필요한 포도당 주입량 = M 값.
        (게임 시간 2시간이 지나감)"""
        h, a, ph = self.h, self.h.ans, self.h.phys
        rates = []
        saved = h.blood.exo_rate
        for k in range(minutes):
            h.blood.exo_rapid1 = h.blood.exo_rapid2 = 0.0
            target_exo = max(0.0, insulin_rel - a.ins_endo)
            infuse = 0.0
            for _ in range(6):                                   # 10초 간격 피드백
                h.blood.exo_rate = target_exo / 0.35
                need = max(0.0, (5.0 - a.G) * 0.18 * a.pool_L() + 0.0)
                infuse_10s = need * 0.5
                a.carb_abs += infuse_10s
                infuse += infuse_10s
                a.step(10.0, demand=0.0, central=0.0, perf=0.0, power_W=0.0, clock_h=ph.clock_h, head_dz=0.0)
                self.step(10.0, E_kcal_h=(ph.bmr() * self.bmr_factor()) / 24)
            if k >= minutes - 30:
                rates.append(infuse)                             # g/분 (마지막 30분 정상상태)
            ph.clock_h += 1 / 60
        h.blood.exo_rate = saved
        M = float(np.mean(rates)) * 1000 / max(h.mass, 1)       # mg/kg/분
        self.clamp_last = M
        return M

    KEYS = ("fast_adapt", "post_ex", "glut4", "t3", "leptin", "ghrelin", "eb_24h", "intake_24h", "appetite_mode")

    def to_dict(self):
        return {k: (float(getattr(self, k)) if k != "appetite_mode" else bool(self.appetite_mode)) for k in self.KEYS}

    def from_dict(self, d):
        for k, v in d.items():
            if k in self.KEYS:
                setattr(self, k, v)
