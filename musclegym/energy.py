"""근육 에너지 시스템: 크레아틴인산(PCr) · 해당과정(젖산) · 유산소(산화) — 무산소/유산소 운동의 핵심.

에너지 단위는 '대사 와트'(산소로 환산한 ATP 회전율, 1 ml O2/s ≈ 20.9 W).  ATP 1 mol ≈ 84 kJ 대사 에너지.
  요구 P(t) = 근육 활성 × 근육량 (운동 강도)
  1) 산화(유산소): 산소 섭취가 요구를 바로 못 따라감 — 1차 동역학 τ≈30초(체력이 좋을수록 빠름)
     상한 = min(VO2max × 체중 (헤모글로빈·포화도 반영),  근육 혈관층이 실제로 받은 산소 × 최대 추출률)
  2) 모자라는 만큼(산소 결핍) → 먼저 PCr (저장 ~22 mmol/kg 근육, 최대 출력 ~4 kW, 전력 10초 정도)
  3) 그래도 모자라면 → 해당과정 (최대 ~2.5 kW, 글리코겐이 적거나 근육 pH 가 낮으면 감소)
     ATP 1.5 mol 당 젖산 1 mol.  젖산 역치(LT) 위에서는 산소가 충분해도 일부 해당과정 (넘침)
  4) 그래도 모자라면 → 요구를 못 냄 (탈진, 근육 피로 급증)
  회복: 운동이 끝나도 산소 섭취가 천천히 내려감 + PCr 재합성(τ≈30초)·젖산 산화에 산소를 씀 = 운동 후 초과 산소 소비(EPOC)
  근육 젖산 → 혈액으로 이동(단일 카르복실산 수송체, τ≈2.5분) → 혈중 젖산은 운동이 끝나고 3~7분 뒤 최고.
  근육 pH ≈ 7.05 − 0.015 × (근육 젖산 − 1).  6.7 아래면 해당과정 억제 + 피로↑ (H⁺ 축적)
  훈련: 고강도 인터벌 → 완충 능력·해당 능력↑, 유산소 → VO2 동역학 빨라지고 젖산 역치↑ (자극 누적 → 휴식 중 적응)
"""
from __future__ import annotations

import numpy as np

from .fastmath import clip as _clip

KJ_PER_ATP = 84.0
W_PER_MLO2 = 20.9


class EnergySystems:
    def __init__(self, h):
        self.h = h
        self.pcr = 1.0             # PCr 저장 비율
        self.ox = 100.0            # 현재 산화 출력 W (안정 시 근육 + 일부)
        self.m_la = 0.0            # 근육 안 젖산 총량 (mmol, 안정 이상분)
        self.lac_flux = 0.0        # 근육→혈액 젖산 이동 mmol/s
        self.glyc_W = 0.0
        self.pcr_W = 0.0
        self.unmet_W = 0.0
        self.deficit_kJ = 0.0      # 누적 산소 결핍
        self.epoc_l = 0.0
        self.buffer = 1.0          # 근육 완충 능력 (훈련으로 ↑)
        self.glyc_cap = 1.0        # 해당 능력 (훈련으로 ↑)
        self.lt_train = 0.0        # 젖산 역치 적응 (0~0.15)
        self.anaer_stim = 0.0
        self.P = 0.0

    # ------------------------------------------------------------------
    def muscle_kg(self):
        return max(getattr(self.h.body, "muscle_kg", 30.0), 10.0)

    def pcr_store_kJ(self):
        return 0.022 * self.muscle_kg() * KJ_PER_ATP          # 22 mmol/kg → mol × kJ/mol

    def muscle_la_conc(self):
        """활동 근육 안 젖산 농도 (mmol/L 근육수, 혈중 기준치 위)."""
        return self.h.blood.lactate + self.m_la / (0.75 * 0.5 * self.muscle_kg())

    def muscle_ph(self):
        """유효 완충(근육 β 35–50 + 중탄산·H⁺ 유출) ≈ 70 mmol/kg/pH → 젖산 25–30 mmol/kg 에서 pH ≈ 6.6 (Hermansen 1972, Edge 2006)."""
        mmol_per_kg = 0.75 * max(0.0, self.muscle_la_conc() - 1.0)
        return 7.05 - mmol_per_kg / (70.0 * self.buffer)

    def lt(self):
        """젖산 역치 (VO2max 대비)."""
        h = self.h
        return float(_clip(0.55 + 0.004 * (h.vo2max - 40) + self.lt_train, 0.45, 0.85))

    def tau(self):
        return float(_clip(30.0 * (40.0 / max(self.h.vo2max, 20)) ** 0.9, 10, 60))   # 2상 τ: 젊은 성인 20–35 s, 지구성 10–20, 좌식 40–60 (Poole & Jones 2012)

    # ------------------------------------------------------------------
    def step(self, dt: float, P_W: float, o2_cap_W: float | None = None):
        """P_W: 근육 대사 요구 (W).  o2_cap_W: 혈류로 받은 산소로 가능한 산화 상한 (박동 모델), None 이면 VO2max 만."""
        h, bl = self.h, self.h.blood
        self.P = P_W
        vo2max_W = h.vo2max_eff() * h.mass / 60 * W_PER_MLO2 - 0.25 * 1000 / 60 * W_PER_MLO2   # 근육용 (안정 대사 제외)
        cap = vo2max_W if o2_cap_W is None else min(vo2max_W, o2_cap_W)
        E = self.pcr_store_kJ() * 1000
        resynth = (1 - self.pcr) * E / 30.0                   # PCr 재합성에 필요한 산화 (τ≈30초)
        la_ox = 0.004 * self.m_la * KJ_PER_ATP * 1000 / 1000 * 0   # (혈중 젖산 산화는 혈액 쪽에서)
        # 느린 성분: 젖산 역치 위에서 2–3분에 걸쳐 산소 비용이 10–20% 더 듦 (Gaesser & Poole 1996)
        frac0 = min(self.ox, P_W) / max(vo2max_W, 1.0)
        sc_t = 0.15 * float(_clip((frac0 - self.lt()) / max(1 - self.lt(), 0.1), 0, 1))
        self.sc = getattr(self, "sc", 0.0) + (sc_t - getattr(self, "sc", 0.0)) * (1 - np.exp(-dt / 120.0))
        P_W = P_W * (1 + self.sc)
        target = min(P_W + resynth + la_ox, cap)
        tau_up, tau_dn = self.tau(), self.tau() * 1.3
        tau = tau_up if target > self.ox else tau_dn
        self.ox += (target - self.ox) * (1 - np.exp(-dt / tau))
        # 산화 '요구' (혈류 상한 없이 VO2max 까지): 혈관 확장 신호용. 실제 산화(ox)는 혈류로 온 산소에 묶여 있어
        # 그걸로 확장시키면 혈류↔산화가 서로를 제한하는 순환 고리가 생김 (VO2max 테스트 33.6 → 28.8)
        dmd = min(P_W + resynth, vo2max_W)
        tau_d = tau_up if dmd > getattr(self, "ox_demand", 0.0) else tau_dn
        self.ox_demand = getattr(self, "ox_demand", 0.0) + (dmd - getattr(self, "ox_demand", 0.0)) * (1 - np.exp(-dt / tau_d))
        # 젖산 역치 위 넘침 해당 (산소가 있어도)
        frac = self.ox / max(vo2max_W, 1.0)
        over_W = 1500.0 * max(0.0, frac - self.lt()) ** 2 * self.glyc_cap
        gap = P_W - min(self.ox, P_W)
        # PCr
        act_kg = 0.5 * self.muscle_kg()                                    # 전신 운동 시 동원 근육 ~절반
        pcr_rate = 2.1 * act_kg * KJ_PER_ATP * np.sqrt(max(self.pcr, 0.0))   # PCr 최대 ATP ~2.1 mmol/kg ww/s (Hultman 1983, Gaitanos 1993)
        self.pcr_W = min(gap, pcr_rate)
        gap -= self.pcr_W
        # 해당과정
        glyco = float(np.mean(h.phys.glyco)) if h.phys is not None else 1.0
        ph_inhib = float(_clip((self.muscle_ph() - 6.4) / 0.3, 0.05, 1.0))     # 근육 pH 6.4–6.5 에서 해당 효소(PFK) 강하게 억제
        glyc_max = 1.45 * act_kg * KJ_PER_ATP * self.glyc_cap * float(_clip(glyco / 0.3, 0.2, 1.0)) * ph_inhib   # 해당 최대 1.2–1.7 mmol ATP/kg ww/s
        self.glyc_W = min(gap, glyc_max)
        gap -= self.glyc_W
        self.unmet_W = gap
        # 상태 갱신
        surplus = max(0.0, self.ox - P_W)
        self.pcr = float(_clip(self.pcr + (surplus * min(1.0, resynth / max(surplus, 1e-9)) - self.pcr_W) * dt / E, 0.0, 1.0))
        lac_prod = (self.glyc_W + over_W) / KJ_PER_ATP / 1.5        # mmol/s (W = J/s → mmol ATP/s ÷ 1.5)
        cm = self.muscle_la_conc()
        self.lac_flux = max(0.0, cm - bl.lactate) * (0.75 * 0.5 * self.muscle_kg()) / 150.0
        musc_ox_la = 0.002 * self.m_la * min(1.0, self.ox / max(vo2max_W, 1))   # 일하는 근육이 젖산을 직접 산화
        self.m_la = max(0.0, self.m_la + (lac_prod - self.lac_flux - musc_ox_la) * dt)
        self.deficit_kJ += (self.pcr_W + self.glyc_W) * dt / 1000
        if self.ox > P_W + 1:
            self.epoc_l += (self.ox - P_W) / W_PER_MLO2 * dt / 1000
        if self.glyc_W + over_W > 800:
            self.anaer_stim += dt / 3600 * (self.glyc_W + over_W) / 2000
        return self.lac_flux

    def vo2_ml_s(self):
        return self.ox / W_PER_MLO2

    def fatigue_factor(self):
        """근육 피로 가속 (PCr 고갈 + 근육 산증 + 요구를 못 냄)."""
        return (1 + 1.2 * (1 - self.pcr)) * (1 + 2.0 * float(_clip((6.95 - self.muscle_ph()) / 0.35, 0, 1))) \
            * (1 + 3.0 * float(_clip(self.unmet_W / 500, 0, 1)))

    def adapt(self, dt_h: float, time_scale: float, responder: float):
        """휴식 중 훈련 적응."""
        g = min(self.anaer_stim, self.anaer_stim * dt_h / 24)
        self.anaer_stim -= g
        k = g * 4 * time_scale * responder
        self.buffer = min(1.35, self.buffer + k * (1.35 - self.buffer))
        self.glyc_cap = min(1.3, self.glyc_cap + k * (1.3 - self.glyc_cap))
        aero = self.h.aero_stim
        self.lt_train = min(0.15, self.lt_train + 0.02 * aero * dt_h / 24 * time_scale)
        decay = dt_h * 0.0003 * time_scale
        self.buffer -= decay * (self.buffer - 1.0)
        self.glyc_cap -= decay * (self.glyc_cap - 1.0)
        self.lt_train -= decay * self.lt_train
        # 안정 시 PCr·근육 젖산 회복
        self.pcr += (1 - self.pcr) * (1 - np.exp(-dt_h * 3600 / 40))
        self.m_la *= np.exp(-dt_h * 3600 / 300)
        self.ox = 100.0

    KEYS = ("pcr", "m_la", "buffer", "glyc_cap", "lt_train", "anaer_stim")

    def to_dict(self):
        return {k: float(getattr(self, k)) for k in self.KEYS}

    def from_dict(self, d):
        for k, v in d.items():
            if k in self.KEYS:
                setattr(self, k, float(v))
