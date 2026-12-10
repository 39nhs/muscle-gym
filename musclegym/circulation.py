"""박동 단위 순환 모델 (0차원 집중 정수 모델, lumped-parameter).

[구조]  폐정맥 → 좌심방 →(승모판)→ 좌심실 →(대동맥판)→ 대동맥 → 8개 장기 혈관층 → 대정맥 → 우심방 →(삼첨판)→
        우심실 →(폐동맥판)→ 폐동맥 → 폐 → 폐정맥.    관상동맥은 대동맥에서 받아 우심방(관상정맥동)으로.
  장기 혈관층: 뇌, 관상동맥(심장 근육), 팔, 다리, 몸통 근육, 내장(위·장·간), 신장, 기타(피부·뼈 등)
[심장]  시변 탄성(time-varying elastance): P = e(t)·Ees·(V−V0) + (1−e(t))·P0·(exp(λ(V−V0))−1)
  e(t): 심실 수축 활성 (QT 처럼 심박이 빠르면 짧아짐), 심방은 PR 간격만큼 먼저 수축.
  수축력 Ees ← 교감·아드레날린·체력,  심박(주기) ← 자율신경 (박동마다 갱신 → 호흡성 부정맥 포함)
[판막]  Mynard(2012) 판막 모델:  개방도 ζ 는 압력차로 열리고 닫힘 (dζ/dt = (1−ζ)Kvo·Δp  또는 ζ·Kvc·Δp),
  유효 면적 A = A_min + (A_max−A_min)·ζ,   Δp = B·Q|Q| + L·dQ/dt   (B = ρ/2A² 베르누이,  L = ρℓ/A 관성)
  → 판막이 닫히는 순간 약간의 역류, 이첨(dicrotic) 노치, 심음(S1 = 방실판 닫힘, S2 = 반월판 닫힘).
  판막 질환: 협착(A_max↓ → 압력차·유속↑, 4v² 법칙), 역류(A_min↑ → 닫혀도 새는 혈류).
[중력·가속도]  장기 높이 × 겉보기 중력(중력 − 심장 가속도) → 정수압 (mmHg = 0.078 × 높이 mm × g배율)
  동맥압(그 높이) = 대동맥압 − 정수압,  정맥은 대기압 아래로 내려가면 찌그러짐(뇌는 두개내압),
  팔다리 정맥판막 + 근육 펌프(근육이 움직이면 정맥 혈액을 짜 올림) → 가만히 서 있으면 다리에 피가 고임.
[흉강 내압]  들숨 −6, 날숨 −3 mmHg (정맥 환류 호흡 변동),  발살바(숨 참고 힘주기) +40 mmHg 이상 → 정맥 환류↓
[혈관 저항]  근육: 대사 요구에 비례해 확장 ÷ 강한 정적 수축은 근내압으로 혈관을 눌러 막음
  교감 수축(노르아드레날린, 일하는 근육은 덜 받음), 내장·신장은 교감이면 수축, 피부는 체온,
  뇌: 자동조절(관류압이 바뀌어도 혈류 유지, 수 초 지연) + CO2 반응(과호흡 → 혈관 수축) + 저산소 확장,
  관상동맥: 수축기엔 심근이 눌러 주로 확장기에 흐름, 심장 일에 비례해 확장.
단위: 부피 ml, 압력 mmHg, 유량 ml/s, 시간 s.
"""
from __future__ import annotations

import math
import numpy as np

BEDS = ["brain", "coronary", "arms", "legs", "trunk", "splanchnic", "kidney", "other"]
BED_KO = {"brain": "뇌", "coronary": "관상동맥(심장)", "arms": "팔", "legs": "다리", "trunk": "몸통 근육",
          "splanchnic": "내장(위·장·간)", "kidney": "신장", "other": "피부·뼈·기타"}
REST_FRAC = np.array([0.14, 0.04, 0.04, 0.07, 0.04, 0.27, 0.22, 0.18])     # 안정 시 심박출 분배 (Guyton & Hall 표: 뇌14 심장4 근육15 내장27 신장22)
BED_C = np.array([3.0, 1.0, 7.0, 12.0, 8.0, 50.0, 4.0, 25.0])               # 정맥 컴플라이언스 ml/mmHg (내장이 최대 저장소)
BED_V0 = np.array([100.0, 30.0, 220.0, 450.0, 280.0, 850.0, 110.0, 450.0])     # 무부하 부피 ml
BED_VREST_O2 = np.array([50.0, 25.0, 6.0, 12.0, 8.0, 55.0, 18.0, 36.0]) / 60  # 안정 산소 소비 ml/s
VALVES = ["승모판", "대동맥판", "삼첨판", "폐동맥판"]
LA, LV, AO, VC, RA, RV, PA, PV = range(8)
NB = len(BEDS)
B0 = 8
RHO_G = 1060 * 9.81 / 133.322 / 1000    # mmHg/mm (×g 배율)
VALVE_DISEASES = {
    "정상": {},
    "대동맥판 협착 (중증)": {1: dict(Amax=0.8)},
    "대동맥판 역류": {1: dict(Amin=0.35)},
    "승모판 역류": {0: dict(Amin=0.35)},
    "승모판 협착": {0: dict(Amax=1.2)},
    "삼첨판 역류": {2: dict(Amin=0.5)},
}


def _rc(t, T):
    """올림 코사인 활성 (0 → 1 → 0)."""
    return 0.5 * (1 - np.cos(2 * np.pi * t / T)) if 0 <= t < T else 0.0


def _vent(t, Tp, Tr):
    """심실 활성: 천천히 올라 수축 말기에 정점(Tp), 빠르게 이완(Tr)."""
    if t < 0:
        return 0.0
    if t < Tp:
        return 0.5 * (1 - np.cos(np.pi * t / Tp))
    if t < Tp + Tr:
        return 0.5 * (1 + np.cos(np.pi * (t - Tp) / Tr))
    return 0.0


# 최대 운동 1회 박출 보정 (점증 부하 검사): 둘 다 없으면 190 bpm 에서 확장기말 부피 ~120 ml (안정과 같음) → 1회 박출 ~88 ml,
# VO2peak 33 ml/kg/분 (설정 40). 사람은 운동 중 확장기말 부피 140–160, 1회 박출 110–130 ml.
#  - 이완 촉진(LUSITROPY): 수축·이완 시간 × contract^−0.4 (교감 최대 contract ~2.2 → ×0.73) — 확장기 충만 시간 0.06 → ~0.1 s
#  - 교감 정맥 수축 ×2.5 (내장 0.6 → 0.8 상한, 다리·팔 0.10 → 0.25): 내장·피부·근육 정맥 혈액을 중심 순환으로 동원
#  → 최대 1회 박출 ~108 ml, 확장기말 ~147 ml, VO2peak ~38 ml/kg/분, 평균 혈압 ~99. 안정 값은 그대로 (교감 낮음)
VENO_GAIN = 2.5   # 교감 정맥 수축(무부하 부피 감소) 배율 (regulate)
LUSITROPY = 0.4   # 수축력 신호(contract)에 따른 수축·이완 시간 단축 지수 (_act)


class Circulation:
    def __init__(self, blood_ml: float = 5200.0):
        self.dt = 0.001                                      # 1 ms: 0.5 ms 와 1회 박출·혈압·역류율 차이 < 0.3 % (판막 질환 포함), 두 배 빠름
        n = B0 + NB
        self.V = np.zeros(n)
        self.P = np.zeros(n)
        # 선형 구획: 컴플라이언스·무부하 부피
        self.C = np.ones(n)
        self.V0 = np.zeros(n)
        self.C[AO], self.V0[AO] = 2.0, 600.0
        self.C[VC], self.V0[VC] = 15.0, 250.0
        self.C[PA], self.V0[PA] = 5.0, 90.0     # 폐동맥 RC ≈ 0.4–0.5 s (Tedford 2012) → C≈5
        self.C[PV], self.V0[PV] = 12.0, 200.0
        self.C[B0:] = BED_C
        self.V0[B0:] = BED_V0
        self.V0_base = self.V0.copy()
        self.Pmax = 40.0              # 정맥 용량 포화 (팽팽해지면 더 안 늘어남) mmHg
        # 팔다리는 조직압·근막이 정맥을 일부 받쳐 줌 → 정수압의 일부만 벽에 걸림 (복강은 액체 기둥이라 거의 0)
        self.H_TRANSMURAL = np.array([1.0, 1.0, 0.7, 0.8, 0.5, 0.05, 0.05, 0.3])   # 정수압이 혈관벽 안팎 압력차로 걸리는 비율
        # 심장 (Ees, V0, P0, λ)
        self.heart = {LV: [2.3, 10.0, 0.15, 0.028], RV: [0.55, 10.0, 0.15, 0.023],
                      LA: [0.30, 10.0, 0.15, 0.06], RA: [0.20, 10.0, 0.15, 0.05]}
        # 저항
        self.R_tot, self.R_ven = 0.95, 0.06   # 전신 저항 (93−3)/83 ml/s ≈ 1.08 (Smith 2004 1.09) — 누운 혈압 기준으로 약간 낮춤
        self.R_pv_la, self.R_vc_ra, self.R_pulm0 = 0.01, 0.006, 0.08
        self.Ra0 = self.R_tot / REST_FRAC
        self.Rv = self.R_ven / REST_FRAC
        self.Ra = self.Ra0.copy()
        self.Rv_eff = self.Rv.copy()
        self.R_pulm = self.R_pulm0
        # 판막: [Amax, Amin, 길이 cm, Kvo, Kvc]  (Kvo·Kvc: 1/(mmHg·s))
        # 면적: 승모 4–6, 대동맥 3–4, 삼첨 7–9, 폐동맥 3–4 cm² (Baumgartner 2017).  유효 길이 0.5 cm → 관성 L≈ρℓ/A 가
        # Smith 2004 값(대동맥 1.2e-4, 승모 7.7e-5 mmHg·s²/ml)과 맞음.  Kvo·Kvc 0.02 cm²/(dyn·s) ≈ 27/(mmHg·s) (Mynard 2012)
        self.valve0 = np.array([[5.0, 1e-4, 0.5, 27.0, 40.0], [3.5, 1e-4, 0.5, 27.0, 27.0],
                                [7.0, 1e-4, 0.5, 27.0, 40.0], [3.5, 1e-4, 0.5, 27.0, 27.0]])
        self.valve = self.valve0.copy()
        self.Zc = np.array([0.0, 0.045, 0.0, 0.015])    # 대동맥·폐동맥 특성 임피던스 (3요소 윈드케셀)
        self.zeta = np.zeros(4)
        self.Qv = np.zeros(4)
        self.disease = "정상"
        # 박동 타이밍
        self.t_beat, self.RR = 0.0, 60 / 70
        self.hr = 70.0
        self.contract = 1.0
        # 외부 입력
        self.H = np.zeros(NB)         # 장기 높이 정수압 (mmHg, 심장보다 위 +)
        self.H_car, self.H_eye = 19.0, 27.0
        self.pump = np.zeros(NB)      # 근육 펌프 0~1 (팔·다리·몸통)
        self.P_it_extra = 0.0         # 발살바 등 흉강 내압 추가
        self.P_abd_extra = 0.0
        self.breath = 0.0             # 0 날숨 끝 ~ 1 들숨 끝
        self.icp = 10.0
        # 기록
        self._comp, self._floor, self._dV = np.zeros(NB), np.zeros(NB), None
        self.n_hist = 3000
        self.hist = np.zeros((self.n_hist, 12))
        self.hk = 0
        self._sub = 0
        self.beat = dict(EDV=120.0, ESV=50.0, SV=70.0, EF=0.58, sys=120.0, dia=80.0, MAP=93.0, CO=4.9,
                         pa_sys=25.0, pa_dia=10.0, la=8.0, ra=4.0, lvedp=8.0, regurg=[0, 0, 0, 0], vmax=[0, 0, 0, 0],
                         grad=[0, 0, 0, 0], carotid=74.0, eye=66.0)
        self._acc = None
        self._reset_acc()
        self.bed_flow = REST_FRAC * 82.0       # ml/s, 박동 평균
        self.bed_P = np.zeros(NB)
        self.sounds = []                        # (시간, "S1"/"S2")
        self.time = 0.0
        self._size_base = None
        self.size_f = 1.0
        self.fill(blood_ml)

    def scale_body(self, f: float):
        """체구(혈액량 비율 f = 혈액량 ÷ 5.2 L)에 맞춰 혈관 구획 무부하 부피·컴플라이언스, 심장 크기, 저항을 조정.
        작은 몸(여성 ~4.2 L, f≈0.8)은 혈관 용량이 작고 저항이 큼 — 남성 크기 혈관에 적은 피를 채우면 평균 혈압이 26 mmHg 로 떨어졌음.
        심실 무부하 부피 ×f, 탄성(Ees·λ) ÷f, 저항 ÷f (심박출량 ∝ 체구, 혈압은 비슷). 바꾼 뒤 지금 혈액량으로 다시 채움."""
        f = float(np.clip(f, 0.5, 1.6))
        if self._size_base is None:
            self._size_base = dict(C=self.C.copy(), V0=self.V0.copy(), V0b=self.V0_base.copy(),
                                   heart={k: list(v) for k, v in self.heart.items()},
                                   R=(self.R_tot, self.R_ven, self.R_pv_la, self.R_vc_ra, self.R_pulm0), Ra0=self.Ra0.copy(), Rv=self.Rv.copy())
        b = self._size_base
        self.C[:] = b["C"] * f
        self.V0[:] = b["V0"] * f
        self.V0_base[:] = b["V0b"] * f
        for k, (Ees, v0, p0, lam) in b["heart"].items():
            self.heart[k] = [Ees / f, v0 * f, p0, lam / f]
        self.R_tot, self.R_ven, self.R_pv_la, self.R_vc_ra, self.R_pulm0 = (r / f for r in b["R"])
        self.Ra0 = b["Ra0"] / f
        self.Rv = b["Rv"] / f
        self.Ra = self.Ra0.copy()
        self.Rv_eff = self.Rv.copy()
        self.R_pulm = self.R_pulm0
        self.size_f = f
        self.fill(self.total())

    # ------------------------------------------------------------------ 부피
    def total(self):
        return float(self.V.sum())

    def fill(self, blood_ml: float):
        """모든 구획을 대략 안정 상태로 채움."""
        self.V[LA], self.V[LV], self.V[RA], self.V[RV] = 55.0, 120.0, 60.0, 120.0
        self.V[AO] = self.V0[AO] + self.C[AO] * 95
        self.V[VC] = self.V0[VC] + self.C[VC] * 5
        self.V[PA] = self.V0[PA] + self.C[PA] * 16
        self.V[PV] = self.V0[PV] + self.C[PV] * 9
        self.V[B0:] = self.V0[B0:] + self.C[B0:] * 8
        self.set_volume(blood_ml)

    def set_volume(self, blood_ml: float):
        """총 혈액량 맞추기 (차이는 정맥·장기층에 컴플라이언스 비례로)."""
        diff = blood_ml - self.total()
        w = np.zeros_like(self.V)
        w[B0:] = self.C[B0:]
        w[VC] = self.C[VC]
        self.V += diff * w / w.sum()

    def set_disease(self, name: str):
        self.disease = name
        self.valve = self.valve0.copy()
        for i, kv in VALVE_DISEASES.get(name, {}).items():
            if "Amax" in kv:
                self.valve[i, 0] = kv["Amax"]
            if "Amin" in kv:
                self.valve[i, 1] = kv["Amin"]

    # ------------------------------------------------------------------ 한 스텝
    def _act(self):
        RR = self.RR
        # 교감·아드레날린은 수축을 빠르게, 이완도 빠르게 함 (β1: 칼슘 재흡수↑, 이완 촉진). 심박만으로 줄이면 190 bpm 에서
        # 수축+이완이 주기의 80 % (확장기 충만 0.06 s) → 확장기말 부피가 안정 때(~120 ml)에서 못 늘어 1회 박출 ~88 ml
        f = float(self.contract) ** -LUSITROPY
        ev = _vent(self.t_beat, 0.3 * RR ** 0.5 * f, 0.15 * RR ** 0.5 * f)
        PR, Ta = 0.16 * RR ** 0.3, 0.18 * RR ** 0.6
        ta = (self.t_beat - (RR - PR)) % RR
        ea = _rc(ta, Ta)
        return ev, ea

    def _pressures(self, ev, ea, p_it, p_abd):
        V, P = self.V, self.P
        lin = [AO, VC, PA, PV]
        P[lin] = (V[lin] - self.V0[lin]) / self.C[lin]
        # 정맥: 적게 차면 유연, 가득 차면 뻣뻣 (P = Pm·atanh(x)),  비면 찌그러져 급히 뻣뻣
        x = (V[B0:] - self.V0[B0:]) / (self.C[B0:] * self.Pmax)
        P[B0:] = np.where(x >= 0, self.Pmax * np.arctanh(np.minimum(x, 0.995)), 10 * self.Pmax * x)
        for ch, e in ((LV, ev), (RV, ev), (LA, ea), (RA, ea)):
            Ees, v0, p0, lam = self.heart[ch]
            if ch in (LV, RV):
                Ees = Ees * self.contract
            x = float(V[ch] - v0)
            ped = p0 * (math.exp(lam * x) - 1)
            P[ch] = e * Ees * x + (1 - e) * ped
        # 흉강 안 구획은 흉강 내압, 복강 장기는 복강 내압
        P[[LA, LV, RA, RV, PA, PV, AO]] += p_it
        P[VC] += 0.5 * p_it + 0.5 * (p_abd - 2.0)                # 대정맥: 흉강 부분 + 복강 부분 (하대정맥)
        P[B0 + 5] += p_abd
        P[B0 + 6] += 0.5 * p_abd
        # 근육 펌프: 리듬 수축이 근육 속 정맥을 짜냄 (근내압 평균 ~30–40 mmHg, 정맥판막이 역류를 막아 심장으로)
        P[B0 + 2:B0 + 5] += 40.0 * self.pump[2:5]
        return P

    def substep(self):
        dt = self.dt
        V, P = self.V, self.P
        ev, ea = self._act()
        p_it = -3.0 - 3.0 * self.breath + self.P_it_extra
        p_abd = 2.0 + 4.0 * self.breath + self.P_abd_extra
        self._pressures(ev, ea, p_it, p_abd)
        # 판막 (Mynard): 압력차로 개방도, 베르누이 + 관성은 암시적으로
        up = np.array([P[LA], P[LV], P[RA], P[RV]])
        dn = np.array([P[LV], P[AO], P[RV], P[PA]])
        dp = up - dn
        vp = self.valve
        z = self.zeta
        z = np.where(dp > 0, 1 - (1 - z) * np.exp(-vp[:, 3] * dp * dt), z * np.exp(vp[:, 4] * dp * dt))
        self.zeta = z
        A = vp[:, 1] + (vp[:, 0] - vp[:, 1]) * z
        B = 3.976e-4 / A ** 2
        L = 7.5e-4 * 1.06 * vp[:, 2] / A
        c = L / dt + self.Zc
        r = (L / dt) * self.Qv + dp
        q = (-c + np.sqrt(c * c + 4 * B * np.abs(r))) / (2 * B)
        Q = np.sign(r) * q
        self.Qv = Q
        # 장기층 (정수압, 정맥 찌그러짐, 판막·근육 펌프)
        Pb = P[B0:]
        # 복강(내장·신장)은 장기 자체가 액체 기둥이라 정수압이 혈관 안팎에 같이 걸림 → 고임 거의 없음
        H = self.H * self.H_TRANSMURAL
        Hv = H * (1 - self.pump)
        comp = self._comp
        comp[1] = 0.0
        comp[1] = 0.75 * ev * max(P[LV] - p_it, 0.0)          # 수축기 심근 압박 → 관상 혈류는 주로 확장기
        Qa = np.maximum(0.0, P[AO] - H - Pb - comp) / self.Ra
        down = np.full(NB, P[VC]) - Hv
        down[1] = P[RA]                                        # 관상정맥동 → 우심방
        floor = self._floor
        # 두개내압: 누우면 ~10, 서면 ~0 (뇌척수액도 같은 정수압 기둥, Gisolf 2004) → 뇌정맥은 그 아래로 못 내려감
        self.icp_eff = float(np.clip(self.icp - 0.4 * self.H[0], -5.0, 25.0))
        floor[0] = self.icp_eff
        floor[5] = p_abd
        down = np.maximum(down, floor)
        down[1] = P[RA]
        Qb = np.maximum(0.0, Pb - down) / self.Rv_eff
        q_pv_la = (P[PV] - P[LA]) / self.R_pv_la
        q_vc_ra = max(0.0, P[VC] - P[RA]) / self.R_vc_ra
        q_pa_pv = (P[PA] - P[PV]) / self.R_pulm
        dV = self._dV
        if dV is None or dV.shape != V.shape:
            dV = self._dV = np.zeros_like(V)
        dV[LA] = q_pv_la - Q[0]
        dV[LV] = Q[0] - Q[1]
        dV[AO] = Q[1] - Qa.sum()
        dV[B0:] = Qa - Qb
        dV[VC] = Qb.sum() - Qb[1] - q_vc_ra
        dV[RA] = q_vc_ra + Qb[1] - Q[2]
        dV[RV] = Q[2] - Q[3]
        dV[PA] = Q[3] - q_pa_pv
        dV[PV] = q_pa_pv - q_pv_la
        V += dV * dt
        # 누적 (박동 통계)
        a = self._acc
        a["n"] += 1
        p_root = P[AO] + self.Zc[1] * Q[1]                     # 대동맥 근위부 압력 (측정되는 혈압)
        p_pa = P[PA] + self.Zc[3] * Q[3]
        a["ao"] += p_root; a["pa"] += p_pa; a["la"] += P[LA]; a["ra"] += P[RA]
        a["sys"] = max(a["sys"], p_root); a["dia"] = min(a["dia"], p_root)
        a["pa_sys"] = max(a["pa_sys"], p_pa); a["pa_dia"] = min(a["pa_dia"], p_pa)
        a["vmax_lv"] = max(a["vmax_lv"], V[LV]); a["vmin_lv"] = min(a["vmin_lv"], V[LV])
        a["Qa"] += Qa; a["Pb"] += Pb
        a["fwd"] += np.maximum(Q, 0) * dt; a["back"] += np.maximum(-Q, 0) * dt
        a["vmax"] = np.maximum(a["vmax"], np.where(z > 0.5, np.abs(Q) / (A * 100), 0.0))   # 열린 판막을 지나는 최대 유속 m/s
        a["lvedp"] = P[LV] if ev == 0 and Q[0] > 0 else a["lvedp"]
        # 심음
        if self._zprev is not None:
            for i, s in ((0, "S1"), (1, "S2")):
                if self._zprev[i] > 0.5 >= z[i]:
                    self.sounds.append((self.time, s))
        self._zprev = z.copy()
        # 기록 (Wiggers 도표용)
        h = self.hist[self.hk]
        h[0], h[1], h[2], h[3], h[4], h[5], h[6] = self.time, P[LV], p_root, P[LA], V[LV], P[RA], p_pa
        h[7:11] = z
        h[11] = Q[1]
        self.hk = (self.hk + 1) % self.n_hist
        # 박동 진행
        self.time += dt
        self.t_beat += dt
        if self.t_beat >= self.RR:
            self._end_beat()

    def _reset_acc(self):
        self._acc = dict(n=0, ao=0.0, pa=0.0, la=0.0, ra=0.0, sys=-1e9, dia=1e9, pa_sys=-1e9, pa_dia=1e9,
                         vmax_lv=-1e9, vmin_lv=1e9, Qa=np.zeros(NB), Pb=np.zeros(NB), fwd=np.zeros(4), back=np.zeros(4),
                         vmax=np.zeros(4), lvedp=8.0)
        self._zprev = None if not hasattr(self, "_zprev") else self._zprev

    def _end_beat(self):
        a = self._acc
        n = max(a["n"], 1)
        T = n * self.dt
        b = self.beat
        b["MAP"] = a["ao"] / n
        b["sys"], b["dia"] = a["sys"], a["dia"]
        b["pa_sys"], b["pa_dia"] = a["pa_sys"], a["pa_dia"]
        b["la"], b["ra"] = a["la"] / n, a["ra"] / n
        b["EDV"], b["ESV"] = a["vmax_lv"], a["vmin_lv"]
        fwd, back = a["fwd"], a["back"]
        b["SV"] = float(fwd[1] - back[1])                     # 실제 순 박출량 (역류 제외)
        b["EF"] = (b["EDV"] - b["ESV"]) / max(b["EDV"], 1)
        b["CO"] = b["SV"] * 60 / T / 1000
        b["regurg"] = [float(back[i] / max(fwd[i], 1e-6)) for i in range(4)]
        b["vmax"] = [float(v) for v in a["vmax"]]
        b["grad"] = [4 * v * v for v in b["vmax"]]          # 단순 베르누이 4v²
        b["lvedp"] = a["lvedp"]
        b["carotid"] = b["MAP"] - self.H_car
        b["eye"] = b["MAP"] - self.H_eye
        self.bed_flow = a["Qa"] / n
        self.bed_P = a["Pb"] / n
        self.t_beat -= self.RR
        self.RR = 60.0 / max(self.hr, 20.0)
        self._reset_acc()
        if len(self.sounds) > 40:
            self.sounds = self.sounds[-40:]

    def run(self, seconds: float):
        n = int(round(seconds / self.dt))
        for _ in range(n):
            self.substep()

    # ------------------------------------------------------------------ 조절 입력
    def regulate(self, *, hr, contract, nor, muscle_vo2_ratio, static_act, digest, splanchnic, renal, skin_vaso,
                 cardiac_work, paco2, sao2, dt):
        """자율신경·대사 → 혈관 저항·수축력·심박."""
        self.hr = hr
        self.contract = contract
        # 교감 혈관 수축: 최대 시 말초저항 2~3배 (피부·내장·신장 강하게, 근육은 중간)
        symp = 1 + 1.1 * max(nor - 0.2, -0.1)
        # 교감 정맥 수축: 내장·피부·다리 정맥의 무부하 부피↓ → 혈액을 심장 쪽으로 동원
        vc = np.minimum(np.array([0.0, 0.0, 0.10, 0.10, 0.05, 0.60, 0.05, 0.30]) * VENO_GAIN, 0.8) * float(np.clip(nor - 0.2, -0.2, 0.8))
        self.V0[B0:] = self.V0_base[B0:] * (1 - vc)
        R = self.Ra0.copy()
        self.Rv_eff = self.Rv.copy()
        # 근육 (팔·다리·몸통): 대사 확장, 교감 수축(일하면 덜), 정적 수축 압박
        for k, i in ((0, 2), (1, 3), (2, 4)):
            r = muscle_vo2_ratio[k]
            occl = float(np.clip((static_act[k] - 0.2) / 0.4, 0, 1))          # 근내압: 최대 수축의 50–60%에서 완전 폐쇄 (Sjøgaard 1988)
            # 대사성 확장: Fick — 산소 1 ml 당 혈액 ~6 ml (최대 동정맥 산소차 ~16 ml/dl) → 최대 운동 다리 ~20 L/분 (Andersen & Saltin 1985)
            # 교감 억제(sympathetic restraint)가 일하는 근육에도 일부 남아 혈압을 지킴 (기능적 교감 차단은 부분적)
            R[i] = R[i] * (1 + (symp - 1) / (1 + 0.03 * r)) / (1 + 0.2 * r) / max(1 - occl ** 2, 0.04)
            self.Rv_eff[i] = self.Rv[i] / (1 + 0.15 * r)          # 일하는 근육의 정맥도 확장·동원 (20 L/분에서도 압력차 10–15 mmHg)
        R[5] = R[5] * symp / (max(splanchnic, 0.1) * (1 + 0.6 * digest))
        R[6] = R[6] * symp / max(renal, 0.2)
        R[7] = R[7] * symp / max(skin_vaso, 0.1)
        R[1] = R[1] / max(cardiac_work, 0.3)
        # 뇌 자동조절: 목표 혈류를 유지하도록 저항 조정 (지연 τ≈6s), 한계 내에서만
        # 목표 혈류 ~750 ml/min (12.5 ml/s) 가 되도록 저항을 조정 — 혈관이 최대로 넓어지거나 좁아지면 더는 못 막음
        cpp = self.beat["MAP"] - self.H[0] - max(self.bed_P[0], getattr(self, "icp_eff", self.icp))
        # CO2 반응성 비대칭 (Willie 2014): 고탄산 +3–6 %/mmHg (PaCO2 80 에서 약 2배), 저탄산 −1–3 %/mmHg (바닥 −40~50%)
        co2 = float(np.clip(np.exp(0.045 * (paco2 - 40)) if paco2 > 40 else np.exp(0.02 * (paco2 - 40)), 0.55, 2.0))
        hyp = 1 + 1.5 * max(0.0, 0.9 - sao2)                 # 저산소 → 확장
        target = max(cpp, 1.0) / 12.5 / co2 / hyp
        lo, hi = 0.45 * self.Ra0[0], 2.5 * self.Ra0[0]
        self._ar = getattr(self, "_ar", self.Ra0[0])
        self._ar += (np.clip(target, lo, hi) - self._ar) * (1 - np.exp(-dt / 4.0))   # 자동조절 τ 3–5 s (Aaslid 1989)
        R[0] = self._ar
        self.Ra = R
        # 저산소성 폐혈관 수축
        self.R_pulm = self.R_pulm0 * (1 + 1.5 * max(0.0, 0.92 - sao2))

    def flows_ml_min(self):
        return self.bed_flow * 60
