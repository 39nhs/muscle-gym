"""운동 생리 실험실 — 유산소·무산소·인터벌·G 내성·숨 참기·고도 프로토콜.

몸(MuJoCo)은 움직이지 않고, 자세(정수압)와 운동 종류(어느 부위 근육이 일하는지)만 정해
박동 순환 모델 + 에너지 시스템 + 폐·혈액 + 자율신경 + 체온을 그대로 돌립니다.
현재 캐릭터 상태(근육량·체력·질병·영양)를 세이브 파일로 넘겨받아 별도 프로세스에서 실행합니다.

  python -m musclegym.lab "<프로토콜>" <세이브.json> <결과.json> [--fast]
  --fast: 박동 모델 대신 평균 모델 (긴 프로토콜을 빨리 볼 때. 판막·박동 단위 파형은 없음)
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

# 자세: 장기층 높이(심장 기준, m) — 뇌, 관상, 팔, 다리, 몸통, 내장, 신장, 기타 / 경동맥 / 눈
POSTURES = {
    "서기": ([0.29, 0, -0.20, -0.80, -0.15, -0.20, -0.15, -0.30], 0.17, 0.29),
    "앉기 (자전거·조종석)": ([0.29, 0, -0.15, -0.45, -0.10, -0.15, -0.10, -0.25], 0.17, 0.29),
    "누움": ([0.0] * 8, 0.0, 0.0),
    "물구나무": ([-0.29, 0, 0.30, 0.80, 0.15, 0.20, 0.15, 0.30], -0.17, -0.29),
}
# 운동 종류: (팔, 다리, 몸통) 대사 비율, 평균 활성도 기준, 자세
MODALITY = {
    "달리기": ((0.12, 0.75, 0.13), (0.1, 0.35, 0.15), "서기"),
    "자전거": ((0.05, 0.85, 0.10), (0.05, 0.45, 0.1), "앉기 (자전거·조종석)"),
    "로잉": ((0.30, 0.50, 0.20), (0.3, 0.35, 0.25), "앉기 (자전거·조종석)"),
    "스쿼트 세트": ((0.05, 0.60, 0.35), (0.05, 0.6, 0.45), "서기"),
    "휴식": ((0.3, 0.4, 0.3), (0.0, 0.0, 0.0), "서기"),
}


def _seg(dur, kind, val=0.0, **kw):
    return dict(dur=dur, kind=kind, val=val, **kw)


PROTOCOLS = {
    "점증 부하 VO2max 테스트 (자전거)": dict(mod="자전거", segs=[_seg(120, "pct", 0.3)] + [_seg(60, "pct", 0.35 + 0.06 * i) for i in range(16)],
                                     stop_on_exhaustion=True, desc="2분 준비 후 1분마다 강도↑, 탈진까지. VO2max·HRmax·젖산 역치(LT1/LT2)"),
    "윈게이트 30초 전력 (자전거)": dict(mod="자전거", segs=[_seg(180, "pct", 0.3), _seg(30, "allout"), _seg(420, "pct", 0.15)],
                                 desc="30초 전력: 최고·평균 파워, 피로 지수, PCr 고갈, 혈중 젖산 최고 시점, EPOC"),
    "타바타 (20초 전력/10초 휴식 ×8)": dict(mod="자전거", segs=[_seg(180, "pct", 0.3)] + [s for _ in range(8) for s in (_seg(20, "allout"), _seg(10, "pct", 0.05))] + [_seg(300, "pct", 0.15)],
                                      desc="무산소 인터벌: 회차마다 PCr 회복 부족 → 파워 감소, 젖산 누적"),
    "HIIT 4×4분 (90%/3분 60%)": dict(mod="달리기", segs=[_seg(300, "pct", 0.5)] + [s for _ in range(4) for s in (_seg(240, "pct", 0.9), _seg(180, "pct", 0.6))] + [_seg(180, "pct", 0.3)],
                                   desc="노르웨이식 4×4 — 심박 90% 근처 유지, 심박출 최대 자극"),
    "존2 지속 20분 (60%)": dict(mod="달리기", segs=[_seg(1200, "pct", 0.6)], desc="젖산 역치 아래 유산소: 젖산 안정, 심박 표류(체온·탈수)"),
    "스쿼트 고중량 5세트 (30초/2분 휴식)": dict(mod="스쿼트 세트", segs=[_seg(60, "pct", 0.1)] + [s for _ in range(5) for s in (_seg(30, "pct", 1.6, strain=True), _seg(120, "pct", 0.08))],
                                         desc="근력 운동: 발살바 힘주기 → 혈압 급등, 무산소(PCr·해당) 위주"),
    "원심분리기 G 내성 (앉은 조종사, 1→7G)": dict(mod="휴식", posture="앉기 (자전거·조종석)", segs=[_seg(60, "rest")] + [_seg(15, "rest", gz=g) for g in (2, 3, 4, 4.5, 5, 5.5, 6, 6.5, 7)] + [_seg(30, "rest", gz=1)],
                                            stop_on_loc=True, desc="+Gz 단계 상승: 그레이아웃(시야) → 의식 소실(G-LOC)"),
    "원심분리기 G 내성 + 힘주기 호흡(AGSM)": dict(mod="휴식", posture="앉기 (자전거·조종석)", segs=[_seg(60, "rest")] + [_seg(15, "rest", gz=g, strain=True) for g in (2, 3, 4, 4.5, 5, 5.5, 6, 6.5, 7, 7.5, 8)] + [_seg(30, "rest", gz=1)],
                                         stop_on_loc=True, desc="하체·복부 힘주기 + 짧은 발살바 → G 내성 +1~2G"),
    "숨 참기 (안정)": dict(mod="휴식", segs=[_seg(120, "rest"), _seg(240, "rest", breath="숨 참기"), _seg(60, "rest")],
                        desc="CO2 가 올라 참기 한계(보통 1분 전후)"),
    "과호흡 후 숨 참기 강행 (얕은 물 블랙아웃)": dict(mod="휴식", segs=[_seg(60, "rest"), _seg(60, "rest", breath="과호흡"), _seg(300, "rest", breath="숨 참기", force=True)],
                                          stop_on_loc=True, desc="과호흡으로 CO2 를 낮추면 숨이 덜 차서 산소가 먼저 바닥 → 경고 없이 의식 소실"),
    "고도 노출 (0 → 5500 → 8848 m)": dict(mod="휴식", segs=[_seg(60, "rest", alt=0), _seg(240, "rest", alt=5500), _seg(240, "rest", alt=8848)],
                                       stop_on_loc=True, desc="급성 저산소: SpO2·뇌 산소·의식 (적응 없이)"),
    "기립 경사 (누움 → 서기 10분)": dict(mod="휴식", segs=[_seg(120, "rest", posture="누움"), _seg(600, "rest", posture="서기")],
                                   desc="기립성 반응: 다리 혈액 고임, 1회 박출↓, 심박↑, 압수용체"),
}


class Lab:
    def __init__(self, world, fast=False):
        self.w = world
        self.h = world.h
        self.fast = fast
        self.rows = []

    def _posture(self, name, gz=1.0):
        Hm, car, eye = POSTURES[name]
        c = self.h.circ
        k = 1060 * 9.81 * gz / 133.322
        c.H = np.array(Hm) * k
        c.H_car, c.H_eye = car * k, eye * k
        self.h.Gz = gz

    def run(self, name, progress=None):
        h, w = self.h, self.w
        P = PROTOCOLS[name]
        mod = MODALITY[P["mod"]]
        share, act_base, post = mod
        post = P.get("posture", post)
        bl, ans, en, ph = h.blood, h.ans, h.energy, h.phys
        vo2max_W = h.vo2max_eff() * h.mass / 60 * 20.9
        dt = 0.01 if not self.fast else 1.0
        t = 0.0
        total = sum(s["dur"] for s in P["segs"])
        rec_every = 0.5 if not self.fast else 5.0
        nxt = 0.0
        self.events = []
        loc_t = None
        delivered_hist = []
        for si, sg in enumerate(P["segs"]):
            self._posture(sg.get("posture", post), sg.get("gz", 1.0))
            bl.altitude = sg.get("alt", bl.altitude)
            bl.breath_mode = sg.get("breath", "보통")
            bl.force_hold = sg.get("force", False)
            seg_t = 0.0
            while seg_t < sg["dur"] - 1e-9:
                kind = sg["kind"]
                if kind == "pct":
                    Pw = sg["val"] * vo2max_W
                elif kind == "allout":
                    Pw = 4000.0 + 0.0 * vo2max_W
                else:
                    Pw = 0.0
                intensity = Pw / max(vo2max_W, 1)
                act = np.array(act_base) * min(2.0, max(intensity, 0.0)) / 0.7 if kind != "rest" else np.zeros(3)
                strain = sg.get("strain", False)
                rhythmic = P["mod"] in ("달리기", "자전거", "로잉")       # 리듬 수축: 이완기에 혈류가 들어옴 → 평균 폐쇄 약함
                region = dict(share=share, act=np.clip(act, 0, 1), static=np.clip(act, 0, 1) * (0.35 if rhythmic else 1.0), rate=3.0 * float(act.mean()) if kind != "rest" else 0.0,
                              top=0.9 if (strain or kind == "allout") else float(np.clip(act.max(), 0, 1)),
                              trunk=0.5 if strain else float(act[2]))
                if not bl.conscious:
                    Pw, region["act"], region["top"] = 0.0, np.zeros(3), 0.0
                bl.auto_valsalva = True
                demand = min(Pw / max(vo2max_W, 1), 3.0)
                h.demand = demand
                if self.fast:
                    self._fast_step(dt, Pw, demand, region)
                else:
                    ans.step(dt, demand=demand, central=float(region["top"]) * (1 if Pw > 0 else 0), metabo=float(np.clip(1 - en.pcr + (7.0 - en.muscle_ph()) * 2, 0, 1)),
                             perf=min(1.0, intensity), carotid=h.circ.beat["carotid"], power_W=Pw, clock_h=ph.clock_h,
                             fatigue=float(1 - en.pcr) * 0.5)
                    h.hr += (ans.hr_target - h.hr) * (1 - np.exp(-dt / 2.0))
                    self._k = getattr(self, "_k", 0) + 1
                    if self._k % 100 == 0:
                        h._heat_step(1.0, (en.ox + en.pcr_W + en.glyc_W) * 0.78 + 20, 0.8 * ph.bmr() * 4184 / 86400, min(1.0, intensity))
                        h._gut_step(1 / 3600)
                    h.air_speed = 3.0 if P["mod"] == "달리기" and Pw > 0 else 0.3
                    h.met.step(dt, E_kcal_h=ph.bmr() / 24, exercise_W=max(0.0, en.ox - 100.0), demand=demand)
                    h._circ_step(dt, None, None, Pw, min(1.0, intensity), 0.0, region=region)
                    while bl.events:
                        self.events.append((round(t, 1), bl.events.pop(0)))
                delivered = en.ox + en.pcr_W + en.glyc_W if Pw > 0 else 0.0
                delivered_hist.append(delivered)
                if t >= nxt:
                    c = h.circ.beat
                    self.rows.append(dict(t=round(t, 2), seg=si, power=delivered, demand=Pw, mech=delivered * 0.23, hr=h.hr, sys=c["sys"], dia=c["dia"],
                                          map=c["MAP"], sv=c["SV"], co=c["CO"], vo2=en.ox / 20.9 * 60 / 1000 + 0.25, vco2=h.vco2 / 1000,
                                          ve=bl.VE, sao2=bl.SaO2 * 100, pao2=bl.PaO2, paco2=bl.PaCO2, ph=bl.ph(), lac=bl.lactate,
                                          mph=en.muscle_ph(), pcr=en.pcr * 100, glu=ans.G, ins=25 * ans.insulin, brainq=float(h.circ.bed_flow[0] * 60),
                                          brain=bl.brain_o2, vision=bl.vision, conscious=int(bl.conscious), gz=h.Gz, tcore=h.T_core,
                                          S=ans.S, P=ans.P, ox=en.ox, glyc=en.glyc_W, pcrW=en.pcr_W))
                    nxt += rec_every
                    if progress and len(self.rows) % 20 == 0:
                        progress(t / total, self.rows)
                if not bl.conscious and loc_t is None:
                    loc_t = t
                    self.events.append((round(t, 1), f"의식 소실: {bl.cause}"))
                if P.get("stop_on_loc") and loc_t is not None and t - loc_t > 20:
                    return self.summary(name, P, stopped="의식 소실")
                if P.get("stop_on_exhaustion") and Pw > 0 and seg_t > 10 and (en.unmet_W > 0.15 * Pw or en.muscle_ph() < 6.62):
                    self.events.append((round(t, 1), f"탈진: 요구 {Pw:.0f} W 를 낼 수 없음"))
                    return self.summary(name, P, stopped="탈진")
                seg_t += dt
                t += dt
        return self.summary(name, P)

    def _fast_step(self, dt, Pw, demand, region):
        h = self.h
        h.ans.step(dt, demand=demand, central=float(region["top"]), perf=min(1.0, demand), power_W=Pw, clock_h=h.phys.clock_h)
        h.hr = h.ans.hr_target
        h._heat_step(dt, Pw * 0.78 + 20, 0.8 * h.phys.bmr() * 4184 / 86400, min(1.0, demand))
        h._gut_step(dt / 3600)
        h._mean_blood_step(dt, Pw, demand, False)

    def summary(self, name, P, stopped=""):
        R = self.rows
        if not R:
            return dict(name=name, rows=[], summary={}, events=self.events)
        a = {k: np.array([r[k] for r in R]) for k in R[0]}
        s = dict(최고심박=float(a["hr"].max()), 최고VO2_L=float(a["vo2"].max()), 최고VO2_mlkg=float(a["vo2"].max() * 1000 / self.h.mass),
                 최고혈중젖산=float(a["lac"].max()), 젖산최고시점_s=float(a["t"][a["lac"].argmax()]), 최저근육pH=float(a["mph"].min()),
                 최저PCr=float(a["pcr"].min()), 최고수축기혈압=float(a["sys"].max()), 최저SpO2=float(a["sao2"].min()),
                 최저뇌산소=float(a["brain"].min()), 최고파워_대사W=float(a["power"].max()), EPOC_L=float(self.h.energy.epoc_l))
        if "윈게이트" in name or "타바타" in name:
            ao = a["demand"] > 3000
            if ao.any():
                p = a["mech"][ao]
                s.update(최고기계파워W=float(p.max()), 평균기계파워W=float(p.mean()), 피로지수=float((p.max() - p.min()) / max(p.max(), 1)))
        if "점증" in name:
            lac = a["lac"]
            base = float(lac[: max(1, int(60 / 0.5))].mean())
            i1 = np.argmax(lac > base + 1.0) if (lac > base + 1.0).any() else None
            i2 = np.argmax(lac > 4.0) if (lac > 4.0).any() else None
            vmax = a["vo2"].max()
            if i1 is not None:
                s["LT1_VO2비율"] = float(a["vo2"][i1] / vmax)
            if i2 is not None:
                s["LT2_OBLA_VO2비율"] = float(a["vo2"][i2] / vmax)
        if "G 내성" in name:
            vis = a["vision"] < 0.3
            s["그레이아웃_G"] = float(a["gz"][np.argmax(vis)]) if vis.any() else None
            loc = a["conscious"] == 0
            s["G-LOC_G"] = float(a["gz"][np.argmax(loc)]) if loc.any() else None
        s["중단"] = stopped
        return dict(name=name, desc=P.get("desc", ""), rows=R, summary=s, events=self.events)


def main():
    name, save, out = sys.argv[1], sys.argv[2], sys.argv[3]
    fast = "--fast" in sys.argv
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    from .world import World
    w = World()
    if os.path.exists(save):
        w.phys.load(save)
    w.start("stand")
    lab = Lab(w, fast)
    t0 = time.time()

    def prog(f, rows):
        with open(out + ".part", "w", encoding="utf-8") as fp:
            json.dump(dict(progress=f, rows=rows[-1200:], elapsed=time.time() - t0), fp, ensure_ascii=False)

    res = lab.run(name, prog)
    res["elapsed"] = time.time() - t0
    with open(out, "w", encoding="utf-8") as fp:
        json.dump(res, fp, ensure_ascii=False, default=float)


if __name__ == "__main__":
    main()
