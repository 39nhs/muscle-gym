"""컨트롤 패널 확장: 순환·혈액 탭, 실험(운동 생리 실험실 + 자동 학습) 탭, 관절 탭."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import tkinter as tk
from tkinter import ttk

import numpy as np

from .blood import DISEASE_PRESETS, REF
from .circulation import BED_KO, BEDS, VALVE_DISEASES, VALVES
from .joints import JKEYS, JOINTS
from .lab import PROTOCOLS
from .learn import OUT_DIR, FORM_JOINTS, MLP, apply_form, observe

BG, FG, DIM = "#1e1f24", "#e8e8e8", "#8a8d96"


class PhysioTabs:
    # ================================================================== 순환·혈액
    def _tab_circ(self, nb):
        t = self._scroll_tab(nb, "순환")
        w = self.w
        ttk.Label(t, text="심장 (박동 모델: 4개 방·4개 판막)", style="Big.TLabel").pack(anchor="w")
        self.cv_wig = tk.Canvas(t, height=190, bg="#15161a", highlightthickness=0)
        self.cv_wig.pack(fill="x", pady=2)
        row = ttk.Frame(t); row.pack(fill="x")
        self.cv_pv = tk.Canvas(row, width=210, height=190, bg="#15161a", highlightthickness=0)
        self.cv_pv.pack(side="left")
        self.lbl_heart = ttk.Label(row, text="", font=("Consolas", 9), justify="left")
        self.lbl_heart.pack(side="left", padx=6, anchor="n")
        r = ttk.Frame(t); r.pack(fill="x", pady=2)
        ttk.Label(r, text="판막 질환").pack(side="left")
        self.cb_valve = ttk.Combobox(r, values=list(VALVE_DISEASES), state="readonly", width=20)
        self.cb_valve.set(w.h.circ.disease)
        self.cb_valve.pack(side="left", padx=4)
        self.cb_valve.bind("<<ComboboxSelected>>", lambda e: w.h.circ.set_disease(self.cb_valve.get()))
        ttk.Label(t, text="장기별 혈류 (중력·가속도 정수압 반영)", style="Big.TLabel").pack(anchor="w", pady=(6, 0))
        tv = ttk.Treeview(t, columns=("flow", "pct", "H", "P", "sv"), height=8)
        for c, txt, wd in (("#0", "장기", 120), ("flow", "혈류 ml/분", 80), ("pct", "%", 50), ("H", "정수압", 60), ("P", "정맥압", 60), ("sv", "정맥 SO2", 70)):
            tv.heading(c, text=txt); tv.column(c, width=wd, anchor="e" if c != "#0" else "w")
        tv.pack(fill="x")
        for i, b in enumerate(BEDS):
            tv.insert("", "end", iid=b, text=BED_KO[b], values=("", "", "", "", ""))
        self.tv_bed = tv
        ttk.Label(t, text="호흡·산소·의식", style="Big.TLabel").pack(anchor="w", pady=(6, 0))
        self.lbl_o2 = ttk.Label(t, text="", font=("Consolas", 9), justify="left")
        self.lbl_o2.pack(anchor="w")
        bl = w.h.blood
        rb = ttk.Frame(t); rb.pack(fill="x")
        self.v_breath = tk.StringVar(value=bl.breath_mode)
        for k in ("보통", "숨 참기", "과호흡", "발살바"):
            ttk.Radiobutton(rb, text=k, value=k, variable=self.v_breath, command=lambda: setattr(bl, "breath_mode", self.v_breath.get())).pack(side="left")
        rb2 = ttk.Frame(t); rb2.pack(fill="x")
        self.v_force = tk.BooleanVar(value=False)
        ttk.Checkbutton(rb2, text="숨 참기 강행 (한계 무시)", variable=self.v_force, command=lambda: setattr(bl, "force_hold", self.v_force.get())).pack(side="left")
        self.v_autoval = tk.BooleanVar(value=bl.auto_valsalva)
        ttk.Checkbutton(rb2, text="최대 힘에서 자동 발살바", variable=self.v_autoval, command=lambda: setattr(bl, "auto_valsalva", self.v_autoval.get())).pack(side="left")
        self.v_noblack = tk.BooleanVar(value=bl.no_blackout)
        ttk.Checkbutton(rb2, text="블랙아웃 없음 (디버그)", variable=self.v_noblack, command=lambda: setattr(bl, "no_blackout", self.v_noblack.get())).pack(side="left")
        self.v_alt = tk.DoubleVar(value=bl.altitude)
        self._scale(t, "고도 m", self.v_alt, 0, 9000, 100, lambda: setattr(bl, "altitude", self.v_alt.get()), "{:.0f}")
        self.v_fio2 = tk.DoubleVar(value=bl.fio2)
        self._scale(t, "흡입 산소 농도", self.v_fio2, 0.1, 1.0, 0.01, lambda: setattr(bl, "fio2", self.v_fio2.get()), "{:.0%}")
        ttk.Label(t, text="혈액 검사·대사 질환", style="Big.TLabel").pack(anchor="w", pady=(6, 0))
        rd = ttk.Frame(t); rd.pack(fill="x")
        ttk.Label(rd, text="건강 상태").pack(side="left")
        self.cb_dis = ttk.Combobox(rd, values=list(DISEASE_PRESETS), state="readonly", width=26)
        self.cb_dis.set(bl.preset)
        self.cb_dis.pack(side="left", padx=4)
        ttk.Button(rd, text="적용", command=self._apply_disease).pack(side="left")
        ri = ttk.Frame(t); ri.pack(fill="x", pady=2)
        ttk.Label(ri, text="인슐린 주사").pack(side="left")
        for u in (2, 6, 10):
            ttk.Button(ri, text=f"속효성 {u}U", command=lambda u=u: self._inject(u, "속효성")).pack(side="left")
        ttk.Button(ri, text="지속형 14U", command=lambda: self._inject(14, "지속형")).pack(side="left")
        rt = ttk.Frame(t); rt.pack(fill="x", pady=2)
        ttk.Button(rt, text="🩸 지금 혈액 검사", command=lambda: self._labs(False)).pack(side="left")
        ttk.Button(rt, text="공복 10시간 후 검진", command=lambda: self._labs(True)).pack(side="left")
        ttk.Button(rt, text="경구 포도당 부하 2시간", command=self._ogtt).pack(side="left")
        ttk.Button(rt, text="인슐린 클램프 (M값)", command=self._clamp).pack(side="left")
        ttk.Label(t, text="대사 (호르몬이 정하는 연료·저장)", style="Big.TLabel").pack(anchor="w", pady=(6, 0))
        self.lbl_met = ttk.Label(t, text="", font=("Consolas", 9), justify="left")
        self.lbl_met.pack(anchor="w")
        self.v_dscale = tk.DoubleVar(value=bl.disease_scale)
        self._scale(t, "만성 변화 압축", self.v_dscale, 1, 100, 1, lambda: setattr(bl, "disease_scale", self.v_dscale.get()), "{:.0f}x")
        self.v_salt = tk.DoubleVar(value=bl.salt_g_day)
        self._scale(t, "하루 소금 g", self.v_salt, 2, 20, 0.5, lambda: setattr(bl, "salt_g_day", self.v_salt.get()), "{:.1f}")
        tl = ttk.Treeview(t, columns=("val", "ref", "flag"), height=14)
        for c, txt, wd in (("#0", "항목", 110), ("val", "값", 80), ("ref", "참고 범위", 140), ("flag", "", 40)):
            tl.heading(c, text=txt); tl.column(c, width=wd, anchor="e" if c in ("val",) else "w")
        tl.pack(fill="x", pady=2)
        self.tv_lab = tl
        self.lbl_dx = ttk.Label(t, text="", justify="left", wraplength=560)
        self.lbl_dx.pack(anchor="w")
        self.lbl_health = ttk.Label(t, text="", font=("Consolas", 9), justify="left")
        self.lbl_health.pack(anchor="w")

    def _apply_disease(self):
        with self.viewer.lock():
            self.w.h.blood.apply_preset(self.cb_dis.get())

    def _inject(self, u, kind):
        with self.viewer.lock():
            self.w.h.blood.inject(u, kind)

    def _labs(self, fasting):
        w = self.w
        with self.viewer.lock():
            if fasting:
                auto = w.h.auto_meals
                w.h.auto_meals = False
                w.phys.pass_time(10)
                w.h.auto_meals = auto
                w.start(w.act.key)
            self._fill_labs(fasting)

    def _fill_labs(self, fasting):
        bl = self.w.h.blood
        L = bl.labs()
        tv = self.tv_lab
        for i in tv.get_children():
            tv.delete(i)
        for k, v in L.items():
            unit, lo, hi = REF[k]
            flag = "H" if v > hi else ("L" if v < lo else "")
            tv.insert("", "end", text=k, values=(f"{v:.2f}" if abs(v) < 10 else f"{v:.0f}", f"{lo}–{hi} {unit}", flag))
        self.lbl_dx.configure(text=("공복 검사" if fasting else "비공복(현재 상태)") + " 판정: " + " / ".join(bl.diagnose(fasting)))

    def _ogtt(self):
        w = self.w
        h = w.h
        with self.viewer.lock():
            auto = h.auto_meals
            h.auto_meals = False
            w.phys.pass_time(10)
            g = [h.ans.G * 18]
            ins = [h.met.ins_uU()]
            h.eat_food("포도당 음료 (검사용)", 395, "75 g 포도당 부하")
            for _ in range(4):
                w.phys.pass_time(0.5)
                g.append(h.ans.G * 18)
                ins.append(h.met.ins_uU())
            h.auto_meals = auto
            w.start(w.act.key)
        mi = h.met.matsuda(np.array(g), np.array(ins))
        h.met.ogtt_last = (g, ins, mi)
        dx = "당뇨병" if (g[0] >= 126 or g[-1] >= 200) else "내당능장애" if g[-1] >= 140 else "공복혈당장애" if g[0] >= 100 else "정상"
        self.lbl_dx.configure(text=f"경구 포도당 부하: 0/30/60/90/120분 = {', '.join(f'{x:.0f}' for x in g)} mg/dL → {dx}\n"
                                   f"인슐린 {', '.join(f'{x:.0f}' for x in ins)} µU/mL   Matsuda 지수 {mi:.1f} (<2.5 인슐린 저항, Matsuda & DeFronzo 1999)\n"
                                   f"(공복 ≥126 또는 2시간 ≥200 당뇨, 2시간 140–199 내당능장애 — ADA/대한당뇨병학회)")

    def _clamp(self):
        w = self.w
        with self.viewer.lock():
            auto = w.h.auto_meals
            w.h.auto_meals = False
            w.phys.pass_time(10)
            M = w.h.met.clamp()
            w.h.auto_meals = auto
            w.start(w.act.key)
        self.lbl_dx.configure(text=f"고인슐린 정상혈당 클램프: M = {M:.1f} mg/kg/분  (정상 ~6–10, 인슐린 저항 < 4 — DeFronzo 1979)")

    def _update_circ(self):
        w = self.w
        h, c, bl, a = w.h, w.h.circ, w.h.blood, w.h.ans
        b = c.beat
        # Wiggers 도표 (마지막 ~2박)
        cv = self.cv_wig
        cv.delete("all")
        W = cv.winfo_width() or 560
        Hh = 190
        hist = np.roll(c.hist, -c.hk, axis=0)
        n = int(min(len(hist), 2.2 * c.RR / c.dt))
        hh = hist[-n:]
        if n > 10 and hh[0, 0] > 0:
            x = np.linspace(0, W, n)
            def line(col_i, lo, hi, color, y0=0, y1=130):
                v = np.clip((hh[:, col_i] - lo) / (hi - lo), 0, 1)
                pts = np.column_stack([x, y1 - v * (y1 - y0)]).ravel()
                cv.create_line(*pts.tolist(), fill=color)
            line(2, 0, 160, "#ff5a4f")      # 대동맥압
            line(1, 0, 160, "#ffd166")      # 좌심실압
            line(3, 0, 160, "#52c7ff")      # 좌심방압
            line(4, 20, 200, "#7be07b", 135, 185)   # 좌심실 부피
            for i, (nm, col) in enumerate((("승모", "#52c7ff"), ("대동맥", "#ff5a4f"))):
                z = hh[:, 7 + (0 if i == 0 else 1)]
                for k in range(0, n, 4):
                    if z[k] > 0.5:
                        cv.create_line(x[k], 186 + i * 2, x[min(k + 4, n - 1)], 186 + i * 2, fill=col, width=2)
            for k, (lab, col) in enumerate((("대동맥압", "#ff5a4f"), ("좌심실압", "#ffd166"), ("좌심방압", "#52c7ff"), ("좌심실 부피", "#7be07b"))):
                cv.create_text(6 + k * 80, 8, text=lab, anchor="w", fill=col, font=("Malgun Gothic", 8))
            for t_s, s in c.sounds[-6:]:
                if hh[0, 0] <= t_s <= hh[-1, 0]:
                    xs = (t_s - hh[0, 0]) / max(hh[-1, 0] - hh[0, 0], 1e-6) * W
                    cv.create_text(xs, 120, text=s, fill="white", font=("Consolas", 8))
            # 압력-용적 고리
            pv = self.cv_pv
            pv.delete("all")
            vv, pp = hh[:, 4], hh[:, 1]
            xs = 10 + (np.clip(vv, 20, 220) - 20) / 200 * 190
            ys = 180 - np.clip(pp, 0, 180) / 180 * 170
            pv.create_line(*np.column_stack([xs, ys]).ravel().tolist(), fill="#ffd166")
            pv.create_text(6, 6, text="좌심실 압력-용적 고리", anchor="w", fill=FG, font=("Malgun Gothic", 8))
            pv.create_text(200, 182, text="ml", anchor="e", fill=DIM, font=("Consolas", 7))
        rg = b["regurg"]
        self.lbl_heart.configure(text=(
            f"심박 {h.hr:.0f}  혈압 {b['sys']:.0f}/{b['dia']:.0f} (평균 {b['MAP']:.0f})\n"
            f"1회 박출 {b['SV']:.0f} ml  박출률 {b['EF']*100:.0f}%\n이완기말 {b['EDV']:.0f} / 수축기말 {b['ESV']:.0f} ml\n"
            f"심박출 {b['CO']:.1f} L/분\n폐동맥 {b['pa_sys']:.0f}/{b['pa_dia']:.0f}  좌심방 {b['la']:.0f}  우심방 {b['ra']:.0f}\n"
            f"대동맥판 최고유속 {b['vmax'][1]:.1f} m/s (4v² {b['grad'][1]:.0f} mmHg)\n"
            f"승모판 유속 {b['vmax'][0]:.1f} m/s\n역류율 " + " ".join(f"{VALVES[i][:2]} {rg[i]*100:.0f}%" for i in range(4)) +
            f"\n수축력 ×{c.contract:.2f}  흉강압 +{c.P_it_extra:.0f}\n총 혈액 {c.total():.0f} ml"))
        Q = c.bed_flow * 60
        sv = bl.o2.get("bed_sv", np.zeros(len(BEDS)))
        for i, bn in enumerate(BEDS):
            self.tv_bed.item(bn, values=(f"{Q[i]:.0f}", f"{Q[i]/max(Q.sum(),1)*100:.0f}", f"{c.H[i]:+.0f}", f"{c.bed_P[i]:.0f}", f"{sv[i]*100:.0f}%"))
        en = h.energy
        self.lbl_o2.configure(text=(
            f"기압 {bl.patm():.0f} mmHg  흡입 PO2 {bl.pio2():.0f}  폐포 PO2 {bl.PAO2:.0f}  PaO2 {bl.PaO2:.0f}  PaCO2 {bl.PaCO2:.0f}  SpO2 {bl.SaO2*100:.1f}%\n"
            f"분당환기 {bl.VE:.1f} L (폐포 {bl.VA:.1f})  호흡 {a.rr:.0f}회  모드 {bl.breath_mode} {bl.hold_s:.0f}s  발살바 {bl.valsalva:.2f}\n"
            f"Hb {bl.hb():.1f}  CaO2 {bl.cao2():.1f} ml/dl  산소 전달 {bl.o2.get('DO2',0):.0f} / 소비 {bl.o2.get('VO2',0):.0f} ml/분  혼합정맥 {bl.o2.get('SvO2',0)*100:.0f}%\n"
            f"뇌: 경정맥 SO2 {bl.sjvo2*100:.0f}%  산소 지수 {bl.brain_o2:.2f}  시야 {bl.vision:.0%}  의식 {'있음' if bl.conscious else '소실 — ' + bl.cause}  겉보기 Gz {h.Gz:.1f}\n"
            f"에너지: PCr {en.pcr*100:.0f}%  산화 {en.ox:.0f} W  해당 {en.glyc_W:.0f} W  근육 pH {en.muscle_ph():.2f}  혈중 젖산 {bl.lactate:.1f}  "
            f"젖산역치 {en.lt()*100:.0f}% VO2max  VO2 τ {en.tau():.0f}s\n"
            f"pH {bl.ph():.2f}  HCO3 {bl.hco3():.1f}  K {bl.K:.1f}  Na {bl.Na:.0f}  케톤 {bl.ketone:.2f}  혈당 {a.G:.1f}  혈중알코올 {bl.bac_pct():.3f}%"))
        M = h.met
        hm = M.homa()
        self.lbl_met.configure(text=(
            f"에너지 소비 {M.E:.0f} kcal/h  산화: 탄수 {M.cho_ox:.1f}  지방 {M.fat_ox:.1f}  단백 {M.prot_ox:.1f} g/h  RQ {M.rq:.2f}\n"
            f"지방 분해 {M.lipolysis:.1f} g/h  식이 지방 저장 {M.fat_store:.1f} g/h  탄수→지방(DNL) {M.dnl:.2f} g/h  유리지방산 {bl.ffa:.2f} mmol/L\n"
            f"인슐린 {M.ins_uU():.1f} µU/mL (내인성 {25*a.ins_endo:.1f})  C-펩타이드 {hm['C_peptide']:.2f}  HOMA-IR {hm['HOMA_IR']:.2f}  HOMA-β {hm['HOMA_B']:.0f}%\n"
            f"글루카곤 ×{a.glucagon:.2f}  인크레틴 {M.incretin:.2f}  GLP-1 {M.glp1:.2f}  1상 분비 {M.first_phase:.2f}  실효 감수성 {M.sens_eff():.2f}\n"
            f"당 처리 능력 ×{M.disposal_factor():.2f} (근육량 ×{M.muscle_factor():.2f} · GLUT4 ×{M.glut4:.2f} · 운동 후 +{M.post_ex:.2f})\n"
            f"갑상선 T3 ×{M.t3:.2f} (기초대사 ×{M.bmr_factor():.2f})  렙틴 {M.leptin:.1f} ng/mL  그렐린 ×{M.ghrelin:.2f}  배고픔 {M.hunger_drive():.0%}\n"
            f"실제 에너지 수지 {M.eb_24h:+.0f} kcal/일 (흡수 {M.intake_24h:.0f})"
            + (f"\n최근 경구 포도당 Matsuda {M.ogtt_last[2]:.1f}" if M.ogtt_last else "") + (f"  클램프 M {M.clamp_last:.1f}" if M.clamp_last else "")))
        self.lbl_health.configure(text=(
            f"인슐린 감수성 {bl.insulin_sens:.2f}  베타세포 {bl.beta_cell:.2f}  간 지방 {bl.liver_fat:.1f}%  혈관 경직 {bl.art_stiff:.2f}  고혈압 경향 {bl.htn:.2f}\n"
            f"적혈구량 ×{bl.rbc:.2f}  철 저장 {bl.iron_store:.0f} mg  주사 인슐린 혈중 유입 {bl.exo_rate:.1f} U/h  HbA1c {bl.a1c:.1f}%"))

    # ================================================================== 실험실 + 학습
    def _tab_lab(self, nb):
        t = self._scroll_tab(nb, "실험")
        ttk.Label(t, text="운동 생리 실험실 (현재 몸 상태로 별도 프로세스에서 실행)", style="Big.TLabel").pack(anchor="w")
        r = ttk.Frame(t); r.pack(fill="x")
        self.cb_proto = ttk.Combobox(r, values=list(PROTOCOLS), state="readonly", width=40)
        self.cb_proto.set(list(PROTOCOLS)[1])
        self.cb_proto.pack(side="left")
        self.cb_proto.bind("<<ComboboxSelected>>", lambda e: self.lbl_pdesc.configure(text=PROTOCOLS[self.cb_proto.get()].get("desc", "")))
        self.v_fast = tk.BooleanVar(value=False)
        ttk.Checkbutton(r, text="빠른 계산(평균 모델)", variable=self.v_fast).pack(side="left", padx=4)
        ttk.Button(r, text="▶ 실행", command=self._run_lab).pack(side="left")
        self.lbl_pdesc = ttk.Label(t, text=PROTOCOLS[self.cb_proto.get()].get("desc", ""), style="Dim.TLabel", wraplength=560)
        self.lbl_pdesc.pack(anchor="w")
        rv = ttk.Frame(t); rv.pack(fill="x")
        self.lab_vars = {}
        for k, lab in (("hr", "심박"), ("power", "파워"), ("vo2", "VO2"), ("lac", "젖산"), ("pcr", "PCr"), ("mph", "근육pH"), ("sao2", "SpO2"),
                       ("sys", "수축기압"), ("brain", "뇌산소"), ("vision", "시야"), ("ve", "환기"), ("paco2", "PaCO2")):
            v = tk.BooleanVar(value=k in ("hr", "power", "lac", "pcr"))
            self.lab_vars[k] = v
            ttk.Checkbutton(rv, text=lab, variable=v, command=self._draw_lab).pack(side="left")
        self.cv_lab = tk.Canvas(t, height=240, bg="#15161a", highlightthickness=0)
        self.cv_lab.pack(fill="x", pady=3)
        self.lbl_lab = ttk.Label(t, text="", font=("Consolas", 9), justify="left", wraplength=560)
        self.lbl_lab.pack(anchor="w")
        self.lab_proc = None
        self.lab_res = None
        ttk.Separator(t).pack(fill="x", pady=6)
        self._build_gym(t)
        ttk.Separator(t).pack(fill="x", pady=6)
        ttk.Label(t, text="자동 학습 (진화 전략, CPU 병렬)", style="Big.TLabel").pack(anchor="w")
        ttk.Label(t, text=("· 기법 최적화 (스쿼트·데드리프트·자전거): 스탠스·발 각도·정강이 기울기·템포 / 안장 높이·앞뒤·케이던스를 바꿔\n"
                           "  같은 과제(무게·깊이·반복, 자전거는 출력)를 가장 적은 근육 대사로 하는 기법 탐색 (관절 부하는 기준 +10 % 이내)\n"
                           "· 자세 탐색: 키프레임 목표 관절각(±15°)을 바꿔 성공·노력·관절 부하·힘줄 변형률·균형이 가장 좋은 폼을 찾음\n"
                           "· 근육 정책: 신경망(관측 ~880 → 256 → 256 → 근육 416, 약 0.4 M 파라미터)이 운동 신경을 직접 출력.\n"
                           "  자율신경·순환·호르몬은 신경망 밖(몸)에서 그대로 돌아감. 제어기를 먼저 흉내(행동 복제) → 진화 전략으로 개선"),
                  style="Dim.TLabel", justify="left").pack(anchor="w")
        rl = ttk.Frame(t); rl.pack(fill="x", pady=2)
        self.cb_lmode = ttk.Combobox(rl, values=["기법 최적화", "생리 회귀 시험", "1RM 측정", "개인 보고서", "자세 탐색", "근육 정책"],
                                     state="readonly", width=12)
        self.cb_lmode.set("기법 최적화")
        self.cb_lmode.pack(side="left")
        self.v_gens = tk.IntVar(value=10)
        self.v_pop = tk.IntVar(value=10)
        ttk.Label(rl, text=" 세대").pack(side="left")
        ttk.Spinbox(rl, from_=1, to=200, textvariable=self.v_gens, width=4).pack(side="left")
        ttk.Label(rl, text=" 집단").pack(side="left")
        ttk.Spinbox(rl, from_=4, to=40, increment=2, textvariable=self.v_pop, width=4).pack(side="left")
        ttk.Button(rl, text="▶ 현재 동작 학습 시작", command=self._run_learn).pack(side="left", padx=4)
        ttk.Button(rl, text="■ 중지", command=self._stop_learn).pack(side="left")
        rl2 = ttk.Frame(t); rl2.pack(fill="x", pady=2)
        ttk.Button(rl2, text="학습한 폼 적용", command=self._apply_learned_form).pack(side="left")
        self.v_usepol = tk.BooleanVar(value=False)
        ttk.Checkbutton(rl2, text="학습한 근육 정책으로 움직이기", variable=self.v_usepol, command=self._toggle_policy).pack(side="left", padx=4)
        self.txt_learn = tk.Text(t, height=10, bg="#15161a", fg=FG, font=("Consolas", 8))
        self.txt_learn.pack(fill="x")
        self.learn_proc = None
        self._learn_log = None

    # ================================================================== 기구 훈련 세션
    def _build_gym(self, t):
        from .poses import ACTIVITIES
        ttk.Label(t, text="기구 훈련 세션 (바벨·덤벨·케틀벨 — 무게가 실제로 손/등에 실림, 속도 기반 1RM)", style="Big.TLabel").pack(anchor="w")
        self.gym_acts = [a for a in ACTIVITIES if getattr(a, "equip", "")]
        r = ttk.Frame(t); r.pack(fill="x")
        self.cb_gym = ttk.Combobox(r, values=[a.name for a in self.gym_acts], state="readonly", width=24)
        self.cb_gym.set(self.gym_acts[0].name)
        self.cb_gym.pack(side="left")
        self.v_gload = tk.DoubleVar(value=40.0)
        self.v_gsets = tk.IntVar(value=3)
        self.v_greps = tk.IntVar(value=5)
        self.v_grest = tk.IntVar(value=120)
        for lab, var, lo, hi, inc in (("무게 kg", self.v_gload, 1, 300, 2.5), ("세트", self.v_gsets, 1, 10, 1), ("반복", self.v_greps, 1, 30, 1),
                                       ("휴식 s", self.v_grest, 10, 600, 10)):
            ttk.Label(r, text=" " + lab).pack(side="left")
            ttk.Spinbox(r, from_=lo, to=hi, increment=inc, textvariable=var, width=5).pack(side="left")
        r2 = ttk.Frame(t); r2.pack(fill="x", pady=2)
        self.v_gwarm = tk.BooleanVar(value=True)
        ttk.Checkbutton(r2, text="워밍업 세트 (40·60·80 %)", variable=self.v_gwarm).pack(side="left")
        ttk.Button(r2, text="▶ 세션 시작", command=lambda: self._gym_start(False)).pack(side="left", padx=4)
        ttk.Button(r2, text="부하-속도 1RM 테스트", command=lambda: self._gym_start(True)).pack(side="left")
        ttk.Button(r2, text="■ 중지", command=self._gym_stop).pack(side="left", padx=4)
        tv = ttk.Treeview(t, columns=("load", "reps", "v1", "vl", "rir", "rpe", "e1", "hr", "lac", "pcr"), height=7)
        for c, txt, wd in (("#0", "세트", 60), ("load", "kg", 50), ("reps", "반복", 50), ("v1", "첫 속도", 60), ("vl", "속도손실", 60), ("rir", "RIR", 40),
                           ("rpe", "RPE", 40), ("e1", "추정1RM", 60), ("hr", "심박", 45), ("lac", "젖산", 45), ("pcr", "PCr", 45)):
            tv.heading(c, text=txt); tv.column(c, width=wd, anchor="e" if c != "#0" else "w")
        tv.pack(fill="x")
        self.tv_gym = tv
        self.lbl_gym = ttk.Label(t, text="", font=("Consolas", 9), justify="left", wraplength=560)
        self.lbl_gym.pack(anchor="w")
        self._gym_n = 0

    def _gym_start(self, lv):
        from .equipment import TrainingSession
        act = self.gym_acts[[a.name for a in self.gym_acts].index(self.cb_gym.get())]
        with self.viewer.lock():
            s = TrainingSession(act.key, float(self.v_gload.get()), sets=int(self.v_gsets.get()), reps=int(self.v_greps.get()),
                                rest_s=int(self.v_grest.get()), warmup=self.v_gwarm.get(), lv_test=lv)
            self.w.session = s
            s.start(self.w)
        for i in self.tv_gym.get_children():
            self.tv_gym.delete(i)
        self._gym_n = 0

    def _gym_stop(self):
        if self.w.session is not None:
            self.w.session.done = True
            self.w.log("훈련 세션 중지")

    def _update_gym(self):
        s = self.w.session
        if s is None:
            return
        for r in s.results[self._gym_n:]:
            self.tv_gym.insert("", "end", text=f"{r['set']}{' 워밍업' if r['warm'] else ''}",
                               values=(f"{r['load']:.1f}", f"{r['reps']}/{r['target']}", f"{r['v1']:.2f}", f"{r['vloss']:.0%}", f"{r['rir']:.0f}",
                                       f"{r['rpe']:.0f}", f"{r['e1rm']:.0f}", f"{r['hr']:.0f}", f"{r['lac']:.1f}", f"{r['pcr']:.0%}"))
        self._gym_n = len(s.results)
        eq = self.w.equipment
        from .equipment import plates_for
        txt = (f"상태: {s.state}  세트 {max(s.i, 0) + 1}/{len(s.plan)}   바벨 {eq.load_kg:.1f} kg (한쪽 원판 {plates_for(eq.load_kg, eq.bar_kg)})  "
               f"덤벨 {eq.db_kg:.1f} kg  케틀벨 {eq.kb_kg:.1f} kg  케이블 {eq.cable_kg:.1f} kg (장력 {eq.cable_T:.0f} N)   악력 " +
               " ".join(f"{k}:{self.w.grip_load.get(k, 0):.0f}/{self.w.grip_cap.get(k, 0):.0f}N" for k in ("eq_r", "eq_l") if k in self.w.grip_load))
        if s.done and s.summary:
            sm = s.summary
            txt += (f"\n세션 끝: 추정 1RM {sm['e1rm_epley']:.1f} kg (Epley)" + (f", {sm['e1rm_lv']:.1f} kg (부하-속도)" if sm['e1rm_lv'] else "") +
                    f"  볼륨 {sm['volume']:.0f} kg  → 다음 세션 권장 {sm['next_load']:.1f} kg")
        hist = self.w.phys.train_log.get(s.key, [])[-5:]
        if hist:
            txt += "\n기록: " + "  ".join(f"{h['day']}일 {h['load']:.0f}kg×{h['reps']} 1RM~{h['e1rm']:.0f}" for h in hist)
        self.lbl_gym.configure(text=txt)

    def _run_lab(self):
        if self.lab_proc and self.lab_proc.poll() is None:
            return
        save = os.path.join(tempfile.gettempdir(), "musclegym_lab_state.json")
        self.lab_out = os.path.join(tempfile.gettempdir(), "musclegym_lab_out.json")
        with self.viewer.lock():
            self.w.phys.save(save)
        for f in (self.lab_out, self.lab_out + ".part"):
            if os.path.exists(f):
                os.remove(f)
        cmd = [sys.executable, "-m", "musclegym.lab", self.cb_proto.get(), save, self.lab_out] + (["--fast"] if self.v_fast.get() else [])
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1", PYTHONIOENCODING="utf-8")
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.lab_proc = subprocess.Popen(cmd, cwd=root, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.lbl_lab.configure(text="실행 중… (박동 모델은 실시간의 약 1/4 속도. 긴 프로토콜은 '빠른 계산' 권장)")

    def _update_lab(self):
        self._update_gym()
        if self.lab_proc is not None:
            done = self.lab_proc.poll() is not None
            path = self.lab_out if done and os.path.exists(self.lab_out) else self.lab_out + ".part"
            if os.path.exists(path):
                try:
                    with open(path, encoding="utf-8") as f:
                        res = json.load(f)
                    self.lab_res = res
                    self._draw_lab()
                    if done:
                        s = res.get("summary", {})
                        ev = "  ".join(f"[{t:.0f}s] {e}" for t, e in res.get("events", [])[:6])
                        self.lbl_lab.configure(text="결과: " + ", ".join(f"{k} {v:.2f}" if isinstance(v, float) else f"{k} {v}" for k, v in s.items()
                                                                     if v not in (None, "")) + f"\n{ev}\n(계산 {res.get('elapsed', 0):.0f}초)")
                    else:
                        self.lbl_lab.configure(text=f"실행 중 {res.get('progress', 0)*100:.0f}%  ({res.get('elapsed', 0):.0f}초)")
                except (OSError, json.JSONDecodeError):
                    pass
            if done:
                self.lab_proc = None
        if self.learn_proc is not None and self._learn_log:
            try:
                with open(self._learn_log, encoding="utf-8", errors="replace") as f:
                    txt = f.read()[-4000:]
                self.txt_learn.delete("1.0", "end")
                self.txt_learn.insert("end", txt)
                self.txt_learn.see("end")
            except OSError:
                pass
            if self.learn_proc.poll() is not None:
                self.learn_proc = None

    def _draw_lab(self):
        res = self.lab_res
        cv = self.cv_lab
        cv.delete("all")
        if not res or not res.get("rows"):
            return
        R = res["rows"]
        W = cv.winfo_width() or 560
        H = 240
        t = np.array([r["t"] for r in R])
        cols = ["#ff5a4f", "#ffd166", "#52c7ff", "#7be07b", "#c77dff", "#ff9f1c", "#2ec4b6", "#e71d36", "#f4f1de", "#9ef01a", "#bdb2ff", "#ffadad"]
        k = 0
        for key, v in self.lab_vars.items():
            if not v.get():
                continue
            y = np.array([r.get(key, 0.0) for r in R], float)
            lo, hi = float(np.nanmin(y)), float(np.nanmax(y))
            if hi - lo < 1e-6:
                hi = lo + 1
            xs = (t - t[0]) / max(t[-1] - t[0], 1e-6) * (W - 10) + 5
            ys = H - 20 - (y - lo) / (hi - lo) * (H - 40)
            col = cols[k % len(cols)]
            cv.create_line(*np.column_stack([xs, ys]).ravel().tolist(), fill=col)
            cv.create_text(6 + k * 92, 8, text=f"{key} {lo:.3g}–{hi:.3g}", anchor="w", fill=col, font=("Consolas", 8))
            k += 1
        cv.create_text(W - 4, H - 6, text=f"{t[-1]:.0f} s", anchor="e", fill=DIM, font=("Consolas", 8))

    def _run_learn(self):
        if self.learn_proc and self.learn_proc.poll() is None:
            return
        save = os.path.join(tempfile.gettempdir(), "musclegym_learn_state.json")
        with self.viewer.lock():
            self.w.phys.save(save)
        workers = max(1, (os.cpu_count() or 2) - 1)
        mode_ = self.cb_lmode.get()
        if mode_ == "생리 회귀 시험":
            cmd = [sys.executable, "-m", "musclegym.validate", "--workers", str(workers), "--save", save]
        elif mode_ == "1RM 측정":
            cmd = [sys.executable, "-m", "musclegym.technique", "onerm", "back_squat", "front_squat", "deadlift", "bench_press",
                   "--workers", str(workers)]
        elif mode_ == "개인 보고서":
            cmd = [sys.executable, "-m", "musclegym.report"]
        if mode_ in ("생리 회귀 시험", "1RM 측정", "개인 보고서"):
            env = dict(os.environ, OPENBLAS_NUM_THREADS="1", PYTHONIOENCODING="utf-8")
            root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            self._learn_log = os.path.join(tempfile.gettempdir(), "musclegym_learn.log")
            self._learn_fp = open(self._learn_log, "w", encoding="utf-8")
            self.learn_proc = subprocess.Popen(cmd, cwd=root, env=env, stdout=self._learn_fp, stderr=subprocess.STDOUT)
            self.w.log(f"{mode_} 시작 (결과: ~/.muscle_gym)")
            return
        if self.cb_lmode.get() == "기법 최적화":
            from .technique import knobs_for
            a = self.w.act
            if not knobs_for(a.key):
                self.w.log(f"기법 최적화: {a.name} 은 아직 손잡이가 없음 (스쿼트·백스쿼트·고블릿·데드리프트·자전거)")
                return
            eq = self.w.equipment
            kg = eq.kb_kg if a.key == "goblet_squat" else eq.load_kg
            b = self.w.bike_dev
            cmd = [sys.executable, "-m", "musclegym.technique", a.key, "--kg", str(kg), "--power", str(b.power_W),
                   "--cadence", str(b.cadence_rpm), "--workers", str(workers), "--save", save]
        else:
            mode = "form" if self.cb_lmode.get() == "자세 탐색" else "policy"
            cmd = [sys.executable, "-m", "musclegym.learn", mode, self.w.act.key, "--gens", str(self.v_gens.get()), "--pop", str(self.v_pop.get()),
                   "--workers", str(workers), "--save", save]
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1", PYTHONIOENCODING="utf-8")
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self._learn_log = os.path.join(tempfile.gettempdir(), "musclegym_learn.log")
        self._learn_fp = open(self._learn_log, "w", encoding="utf-8")
        self.learn_proc = subprocess.Popen(cmd, cwd=root, env=env, stdout=self._learn_fp, stderr=subprocess.STDOUT)
        self.w.log(f"학습 시작: {self.cb_lmode.get()} — {self.w.act.name} (프로세스 {workers}개)")

    def _stop_learn(self):
        if self.learn_proc and self.learn_proc.poll() is None:
            self.learn_proc.terminate()
            self.w.log("학습 중지")

    def _apply_learned_form(self):
        tpath = os.path.join(OUT_DIR, f"tech_{self.w.act.key}.json")
        if self.cb_lmode.get() == "기법 최적화" and os.path.exists(tpath):
            with open(tpath, encoding="utf-8") as f:
                res = json.load(f)
            p = res.get("best_params")
            if not p:
                self.w.log("기법 최적화 결과가 아직 없음")
                return
            with self.viewer.lock():
                self.w.technique[self.w.act.key] = p
                self.w.start(self.w.act.key)
            self.w.log("최적 기법 적용: " + ", ".join(f"{k['label']} {p[k['key']]:.3g} {k['unit']}" for k in res["knobs"]))
            return
        if self.cb_lmode.get() == "기법 최적화" and self.w.act.key in self.w.technique:
            with self.viewer.lock():
                self.w.technique.pop(self.w.act.key)
                self.w.start(self.w.act.key)
            self.w.log("기법 최적화 결과 없음 → 기본 기법으로")
            return
        path = os.path.join(OUT_DIR, f"form_{self.w.act.key}.json")
        if not os.path.exists(path):
            self.w.log("학습한 폼이 없음 (먼저 자세 탐색)")
            return
        with open(path, encoding="utf-8") as f:
            res = json.load(f)
        with self.viewer.lock():
            self.w.start(self.w.act.key)
            apply_form(self.w, res["best_offsets"])
        self.w.log("학습한 폼 적용: " + ", ".join(f"{j} {o:+.0f}°" for j, o in zip(FORM_JOINTS, res["best_offsets"]) if abs(o) > 0.5))

    def _toggle_policy(self):
        w = self.w
        if not self.v_usepol.get():
            w.policy = None
            return
        path = os.path.join(OUT_DIR, f"policy_{w.act.key}.npz")
        if not os.path.exists(path):
            w.log("학습한 근육 정책이 없음 (먼저 근육 정책 학습)")
            self.v_usepol.set(False)
            return
        net = MLP.load(path)
        if net.W[-1].shape[1] != len(w.ctrl.mus) or net.W[0].shape[0] != len(observe(w)):
            # 근육 목록이 바뀐 뒤(예: 견갑흉곽 근육 6개 추가 전 416개) 학습한 정책은 입출력 크기가 맞지 않음
            w.log(f"정책 크기가 지금 모델과 다름 (근육 {net.W[-1].shape[1]} vs {len(w.ctrl.mus)}) — 다시 학습하세요")
            self.v_usepol.set(False)
            return
        w.policy = lambda ww: net.forward(observe(ww)[None])[0]
        w.log(f"근육 정책 사용 ({net.n_params()/1e6:.2f} M 파라미터)")

    # ================================================================== 관절
    def _tab_joints(self, nb):
        t = self._scroll_tab(nb, "관절")
        J = self.w.h.joints
        ttk.Label(t, text="관절 부하·손상 (체중 배수 BW)", style="Big.TLabel").pack(anchor="w")
        tv = ttk.Treeview(t, columns=("L", "pk", "comp", "cart", "lig", "eff", "pain"), height=13)
        for c, txt, wd in (("#0", "관절", 110), ("L", "지금", 50), ("pk", "최근 최대", 60), ("comp", "연골 압축", 60), ("cart", "연골 손상", 60),
                           ("lig", "인대 느슨/염좌", 85), ("eff", "부종 ml", 55), ("pain", "억제", 45)):
            tv.heading(c, text=txt); tv.column(c, width=wd, anchor="e" if c != "#0" else "w")
        tv.pack(fill="x")
        for k in JKEYS:
            tv.insert("", "end", iid=k, text=JOINTS[k][2], values=[""] * 7)
        self.tv_joint = tv
        ttk.Label(t, text="힘줄 (근력 성장 대비 힘줄 강성 — 힘줄은 12주 이상 걸려 적응)", style="Big.TLabel").pack(anchor="w", pady=(6, 0))
        tt = ttk.Treeview(t, columns=("st", "cap", "gro", "dam"), height=8)
        for c, txt, wd in (("#0", "근육군", 130), ("st", "변형률 %", 70), ("cap", "힘줄 강성", 70), ("gro", "근력", 60), ("dam", "미세손상", 70)):
            tt.heading(c, text=txt); tt.column(c, width=wd, anchor="e" if c != "#0" else "w")
        tt.pack(fill="x")
        self.tv_tendon = tt
        self.lbl_jstate = ttk.Label(t, text="", font=("Consolas", 9), justify="left")
        self.lbl_jstate.pack(anchor="w", pady=4)
        ttk.Label(t, text="어깨 관절와상완 (상완골두 앞 미끄럼 · 탈구 · 정복) — glenohumeral.py", style="Big.TLabel").pack(anchor="w", pady=(6, 0))
        self.lbl_gh = ttk.Label(t, text="", font=("Consolas", 9), justify="left")
        self.lbl_gh.pack(anchor="w")
        r = ttk.Frame(t); r.pack(fill="x", pady=2)
        for side, lab in ((0, "오른"), (1, "왼")):
            ttk.Button(r, text=f"🩺 {lab} 어깨 정복 (힘 빼고 당기기)", command=lambda s_=side: self._gh_reduce(s_)).pack(side="left", padx=2)
        ttk.Label(t, text=("· 각도로 막지 않음: 가동범위 끝을 넘으면 인대·관절낭 저항이 지수로 커짐 (ligament.py). 뼈끼리 닿는 곳은 +25°.\n"
                           "· 상완골두는 근육이 눌러 붙인 얕은 접시 안에 있음. 팔을 벌린 채 뒤로 꺾이면(외회전 끝 지렛대) 테두리를 넘어 빠지고,\n"
                           "  빠지면 같은 근육 압박이 바깥에 붙잡아 혼자 안 들어감. 관절순이 찢어져 다음 탈구가 쉬워짐."),
                  style="Dim.TLabel", justify="left").pack(anchor="w")
        self._lesion_panel(t)
        ttk.Label(t, text="개인 형질", style="Big.TLabel").pack(anchor="w")
        self.v_flex = tk.DoubleVar(value=J.flex)
        self._scale(t, "유연성 (가동범위)", self.v_flex, 0.7, 1.3, 0.01, lambda: setattr(J, "flex", self.v_flex.get()), "{:.2f}")
        self.v_beig = tk.IntVar(value=J.beighton)
        self._scale(t, "과유연성 (Beighton)", self.v_beig, 0, 9, 1, lambda: setattr(J, "beighton", int(self.v_beig.get())), "{:.0f}/9")
        self.v_rib = tk.DoubleVar(value=J.rib_gap)
        self._scale(t, "갈비뼈–골반 간격 cm", self.v_rib, 0.5, 6, 0.1, lambda: setattr(J, "rib_gap", self.v_rib.get()), "{:.1f}")
        self.v_cramp = tk.DoubleVar(value=J.cramp_trait)
        self._scale(t, "경련 체질", self.v_cramp, 0.3, 3, 0.1, lambda: setattr(J, "cramp_trait", self.v_cramp.get()), "{:.1f}")
        r = ttk.Frame(t); r.pack(fill="x", pady=3)
        ttk.Button(r, text="🧘 스트레칭 15분", command=self._stretch).pack(side="left")
        ttk.Label(t, text=("· 갈비뼈가 골반에 닿는 것은 유연성 문제가 아니라 해부학(간격이 좁아진 경우: 골다공증성 키 감소·척추후만·측만)입니다.\n"
                           "  건강한 사람은 정상 측굴(~35°)로 닿지 않고, 갈비뼈가 장기를 손상시킨다는 근거는 없습니다.\n"
                           "· 유연성(가동범위)은 인대 끝범위 부하·염좌·담 결림(크리프)에 관여합니다. 스트레칭 효과는 2주 이상, 안 하면 서서히 감소."),
                  style="Dim.TLabel", justify="left").pack(anchor="w")

    def _gh_reduce(self, side):
        if self.w.gh is None or not self.w.gh.reduce(side):
            self.w.log("빠진 어깨가 없음")

    def _lesion_panel(self, t):
        """근육 손실 (파열·마비·부분) — lesion.py. 영구 손상이라 '부상 치료'로 낫지 않음, 여기서 해제."""
        from . import lesion
        an = self.w.anat
        ttk.Label(t, text="근육 손실 (파열 · 마비 · 부분 손실)", style="Big.TLabel").pack(anchor="w", pady=(6, 0))
        sides = {"오른쪽": "r", "왼쪽": "l", "양쪽": "both"}
        kinds = {"파열 (능동·수동 0)": "rupture", "마비 (능동 0, 수동 남음)": "paralysis", "부분 손실": "partial"}
        r = ttk.Frame(t); r.pack(fill="x", pady=2)
        ttk.Label(r, text="흔한 손상").pack(side="left")
        pl = {v[0]: k for k, v in lesion.PRESETS.items()}
        cb_p = ttk.Combobox(r, values=list(pl), width=30, state="readonly"); cb_p.current(0); cb_p.pack(side="left", padx=3)
        cb_ps = ttk.Combobox(r, values=list(sides), width=6, state="readonly"); cb_ps.current(0); cb_ps.pack(side="left", padx=3)
        r2 = ttk.Frame(t); r2.pack(fill="x", pady=2)
        ttk.Label(r2, text="근육군").pack(side="left")
        cb_g = ttk.Combobox(r2, values=[f"{k} · {lab}" for k, lab in zip(an.keys, an.labels)], width=22, state="readonly")
        cb_g.current(0); cb_g.pack(side="left", padx=3)
        cb_gs = ttk.Combobox(r2, values=list(sides), width=6, state="readonly"); cb_gs.current(0); cb_gs.pack(side="left", padx=3)
        cb_k = ttk.Combobox(r2, values=list(kinds), width=20, state="readonly"); cb_k.current(0); cb_k.pack(side="left", padx=3)
        ttk.Label(r2, text="남은 %").pack(side="left")
        v_frac = tk.IntVar(value=50)
        ttk.Spinbox(r2, from_=0, to=100, increment=5, textvariable=v_frac, width=5).pack(side="left", padx=3)
        lbl = ttk.Label(t, text="", style="Dim.TLabel", justify="left")

        def show():
            lbl.configure(text="\n".join("· " + d for d in self.w.phys.lesion_desc) or "· 없음")

        def do(spec):
            try:
                with self.viewer.lock():
                    for d in lesion.apply(self.w.phys, spec):
                        self.w.log("근육 손실: " + d)
                    self.w.start(self.w.act.key)
            except ValueError as e:
                self.w.log(f"근육 손실 적용 못 함: {e}")
            show()

        def clear():
            with self.viewer.lock():
                lesion.clear(self.w.phys)
                self.w.start(self.w.act.key)
            self.w.log("근육 손실 모두 해제")
            show()
        ttk.Button(r, text="적용", command=lambda: do(dict(preset=pl[cb_p.get()], side=sides[cb_ps.get()]))).pack(side="left", padx=3)
        ttk.Button(r2, text="적용", command=lambda: do(dict(group=cb_g.get().split(" · ")[0], side=sides[cb_gs.get()],
                                                         kind=kinds[cb_k.get()], frac=v_frac.get() / 100))).pack(side="left", padx=3)
        r3 = ttk.Frame(t); r3.pack(fill="x", pady=2)
        ttk.Button(r3, text="모두 해제", command=clear).pack(side="left")
        ttk.Label(r3, text="파열·마비 근육은 쓰지 못해 위축 (6주 −20 %, 24주 −45 %). 다른 근육이 알아서 대신함.",
                  style="Dim.TLabel").pack(side="left", padx=6)
        lbl.pack(anchor="w")
        show()

    def _stretch(self):
        with self.viewer.lock():
            self.w.h.joints.stretch_session(15)
            self.w.phys.pass_time(0.25, activity=1)

    def _update_joints(self):
        w = self.w
        J = w.h.joints
        if not J.ready:
            return
        inh = J.inhibition(len(w.ctrl.mus))
        for gi, k in enumerate(JKEYS):
            self.tv_joint.item(k, values=(f"{J.load[gi]:.1f}", f"{J.peak[gi]:.1f}", f"{J.comp[gi]:.2f}", f"{J.cart[gi]*100:.2f}%",
                                          f"{J.lax[gi]:.3f}/{J.sprain[gi]:.0%}", f"{J.effusion[gi]:.0f}",
                                          f"{(1 - inh[J.cross[gi]].mean())*100:.0f}%" if J.cross[gi].any() else "-"))
        an = w.anat
        tv = self.tv_tendon
        if not tv.get_children():
            for i, lab in enumerate(an.labels):
                tv.insert("", "end", iid=str(i), text=lab, values=[""] * 4)
        g = w.phys.growth
        for i in range(len(an.labels)):
            st = J.tendon_strain[i] if J.tendon_strain is not None else 0
            tv.item(str(i), values=(f"{st:.1f}", f"×{J.tendon_cap[i]:.2f}", f"×{g[an.members[i]].mean():.2f}", f"{J.tendon_dam[i]:.3f}"))
        cramps = [an.names[i] for i in np.nonzero(J.cramp > 0)[0]] if J.cramp is not None else []
        self.lbl_jstate.configure(text=(
            f"쥐: {', '.join(cramps) or '없음'}   담 결림: " + ", ".join(f"{k} {v:.0%}" for k, v in J.guard.items()) +
            f"   옆구리 결림 {J.stitch:.0%} (몸통 흔들림 {J.jolt:.1f} m/s²)\n"
            f"갈비뼈–골반 간격 지금 {getattr(J, 'rib_gap_now', J.rib_gap):.1f} cm  닿음 통증 {J.rib_pain:.0%}   허리 크리프 {J.creep:.0f}\n"
            f"급성/만성 부하 비율 {J.acwr():.2f} (1.5 넘으면 부상 위험↑)   가동범위 ×{J.rom():.2f}   관절 통증 {J.pain():.0%}"))
        if getattr(w, "gh", None) is not None:
            lt, ln, lr = w.lig.worst() if w.lig is not None else (0.0, "", 0.0)
            self.lbl_gh.configure(text=w.gh.status() + f"\n가장 큰 인대 저항: {ln} {lt:.0f} Nm (근육 최대 토크 합의 {lr:.0%})")
