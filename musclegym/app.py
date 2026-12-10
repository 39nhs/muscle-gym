"""게임 앱: MuJoCo 3D 뷰어 + Tk 컨트롤 패널 (한글 UI).

메인 스레드에서 Tk 이벤트 루프가 돌고, after() 타이머로 물리를 진행시킨 뒤 viewer.sync() 한다.
"""
from __future__ import annotations

import time
import tkinter as tk
from tkinter import messagebox, ttk

import mujoco
import mujoco.viewer
import numpy as np

from . import debugtools
from .overlay import COLOR_MODES, Overlay
from .poses import ACTIVITIES, ALIAS
from .world import World
from .app_physio import PhysioTabs

BG = "#1e1f24"
FG = "#e8e8ea"
ACC = "#ff5a4f"
DIM = "#8a8d96"


class App(PhysioTabs):
    def __init__(self):
        print("모델 불러오는 중 (MyoSuite MyoFullBody, 근육 416개)...")
        self.w = World()
        self.ov = Overlay(self.w)
        self.rec = debugtools.Recorder(self.w)
        self.snap = None
        self.last = time.perf_counter()
        self.frame = 0
        self.track_cam = True

        self.root = tk.Tk()
        self.root.title("Muscle Gym — 근육 물리 트레이닝")
        self.root.geometry("600x960+10+10")
        self.root.configure(bg=BG)
        self._style()
        self._build()
        self.root.protocol("WM_DELETE_WINDOW", self.quit)
        self._bind_keys()

        self.viewer = mujoco.viewer.launch_passive(self.w.m, self.w.d, show_left_ui=False, show_right_ui=False,
                                                   key_callback=self._viewer_key)
        with self.viewer.lock():
            self.viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_ACTIVATION] = 0
            self.viewer.cam.distance = 3.4
            self.viewer.cam.azimuth = 135
            self.viewer.cam.elevation = -15
        self.root.after(30, self._tick)

    # ------------------------------------------------------------------ 스타일
    def _style(self):
        st = ttk.Style(self.root)
        try:
            st.theme_use("clam")
        except tk.TclError:
            pass
        st.configure(".", background=BG, foreground=FG, fieldbackground="#2a2c33", font=("Malgun Gothic", 9))
        st.configure("TNotebook.Tab", padding=(3, 2))
        st.map("TNotebook.Tab", background=[("selected", "#33363f")])
        st.configure("Title.TLabel", font=("Malgun Gothic", 13, "bold"), foreground=ACC)
        st.configure("Big.TLabel", font=("Malgun Gothic", 11, "bold"))
        st.configure("Dim.TLabel", foreground=DIM)
        st.configure("TButton", padding=4)
        st.configure("Accent.TButton", foreground="white", background="#b8332b")
        st.configure("Treeview", background="#2a2c33", fieldbackground="#2a2c33", foreground=FG, rowheight=20)

    # ------------------------------------------------------------------ 레이아웃
    def _build(self):
        top = ttk.Frame(self.root, padding=6)
        top.pack(fill="x")
        ttk.Label(top, text="MUSCLE GYM", style="Title.TLabel").pack(side="left")
        self.lbl_day = ttk.Label(top, text="", style="Big.TLabel")
        self.lbl_day.pack(side="right")

        status = ttk.Frame(self.root, padding=(6, 0))
        status.pack(fill="x")
        self.lbl_act = ttk.Label(status, text="", style="Big.TLabel")
        self.lbl_act.pack(anchor="w")
        self.lbl_state = ttk.Label(status, text="")
        self.lbl_state.pack(anchor="w")
        self.bar = tk.Canvas(status, height=14, bg="#2a2c33", highlightthickness=0)
        self.bar.pack(fill="x", pady=2)

        nb = ttk.Notebook(self.root)
        nb.pack(fill="both", expand=True, padx=4, pady=4)
        self.nb = nb
        self._tab_train(nb)
        self._tab_muscles(nb)
        self._tab_life(nb)
        self._tab_vitals(nb)
        self._tab_circ(nb)
        self._tab_lab(nb)
        self._tab_joints(nb)
        self._tab_bodymass(nb)
        self._tab_genes(nb)
        self._tab_vis(nb)
        self._tab_phys(nb)
        self._tab_inspect(nb)
        self._tab_manual(nb)
        self._tab_pose(nb)
        self._tab_log(nb)

    def _scroll_tab(self, nb, title):
        """스크롤 되는 탭 (슬라이더가 많은 탭용)."""
        outer = ttk.Frame(nb)
        nb.add(outer, text=title)
        cv = tk.Canvas(outer, bg=BG, highlightthickness=0)
        sb = ttk.Scrollbar(outer, orient="vertical", command=cv.yview)
        inner = ttk.Frame(cv, padding=6)
        inner.bind("<Configure>", lambda e: cv.configure(scrollregion=cv.bbox("all")))
        win = cv.create_window((0, 0), window=inner, anchor="nw")
        cv.bind("<Configure>", lambda e: cv.itemconfigure(win, width=e.width))
        cv.configure(yscrollcommand=sb.set)
        cv.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        cv.bind("<Enter>", lambda e: cv.bind_all("<MouseWheel>", lambda ev: cv.yview_scroll(int(-ev.delta / 120), "units")))
        cv.bind("<Leave>", lambda e: cv.unbind_all("<MouseWheel>"))
        return inner

    def _scale(self, parent, text, var, lo, hi, res, cmd=None, fmt="{:.2f}"):
        f = ttk.Frame(parent)
        f.pack(fill="x", pady=1)
        ttk.Label(f, text=text, width=16).pack(side="left")
        val = ttk.Label(f, text=fmt.format(var.get()), width=7)
        val.pack(side="right")

        def on(_=None):
            val.configure(text=fmt.format(var.get()))
            if cmd:
                cmd()
        s = tk.Scale(f, variable=var, from_=lo, to=hi, resolution=res, orient="horizontal", showvalue=False,
                     bg=BG, fg=FG, troughcolor="#33363f", highlightthickness=0, command=on)
        s.pack(side="left", fill="x", expand=True)
        return s

    # ---- 훈련 탭
    def _tab_train(self, nb):
        t = ttk.Frame(nb, padding=6)
        nb.add(t, text="훈련")
        cols = ("kind", "stars", "rec")
        tv = ttk.Treeview(t, columns=cols, height=14, selectmode="browse")
        tv.heading("#0", text="동작"); tv.column("#0", width=190)
        tv.heading("kind", text="종류"); tv.column("kind", width=60, anchor="center")
        tv.heading("stars", text="난이도"); tv.column("stars", width=70, anchor="center")
        tv.heading("rec", text="기록"); tv.column("rec", width=110, anchor="center")
        tv.pack(fill="x")
        tv.bind("<Double-1>", lambda e: self.start_selected())
        self.tv = tv
        self._fill_activities()
        self.lbl_desc = ttk.Label(t, text="", style="Dim.TLabel", wraplength=520)
        self.lbl_desc.pack(anchor="w", pady=2)
        tv.bind("<<TreeviewSelect>>", lambda e: self._show_desc())

        row = ttk.Frame(t); row.pack(fill="x", pady=4)
        ttk.Button(row, text="▶ 시작 / 다시", command=self.start_selected).pack(side="left", padx=2)
        ttk.Button(row, text="⏸ 일시정지 (Space)", command=self.toggle_pause).pack(side="left", padx=2)
        ttk.Button(row, text="🛌 휴식 (하루 끝)", command=self.rest).pack(side="left", padx=2)

        self.v_assist = tk.DoubleVar(value=0.0)
        self.v_effort = tk.DoubleVar(value=1.0)
        self.v_tempo = tk.DoubleVar(value=1.0)
        self._scale(t, "보조 밴드 (체중 %)", self.v_assist, 0, 1, 0.05, lambda: setattr(self.w, "assist", self.v_assist.get()), "{:.0%}")
        self._scale(t, "최대 노력", self.v_effort, 0.1, 1, 0.05, lambda: setattr(self.w, "effort", self.v_effort.get()), "{:.0%}")
        self._scale(t, "템포 (반복 속도)", self.v_tempo, 0.3, 2, 0.05, lambda: setattr(self.w, "tempo", self.v_tempo.get()), "{:.2f}x")

        row2 = ttk.Frame(t); row2.pack(fill="x", pady=4)
        ttk.Button(row2, text="💾 저장", command=lambda: (self.w.phys.save(), self.w.log("저장됨"))).pack(side="left", padx=2)
        ttk.Button(row2, text="📂 불러오기", command=self._load).pack(side="left", padx=2)
        ttk.Button(row2, text="♻ 처음부터", command=self._reset_progress).pack(side="left", padx=2)
        help_ = ("목표: 운동으로 근육을 키워(휴식 시 성장) 어려운 기술을 보조 없이 버티기.\n"
                 "· 근육 색 = 활성도. 빨강→노랑일수록 힘을 많이 씀.  · 근육 두께 = 근비대.\n"
                 "· 기술은 목표 시간 동안 자세 오차 < 허용치 + 균형 유지하면 성공 (보조 0%일 때만 기록).\n"
                 "· 힘이 모자라면 실제 물리로 관절이 처지고, 악력이 모자라면 봉을 놓친다.")
        ttk.Label(t, text=help_, style="Dim.TLabel", wraplength=520, justify="left").pack(anchor="w", pady=6)

    def _fill_activities(self):
        tv = self.tv
        for i in tv.get_children():
            tv.delete(i)
        for a in ACTIVITIES:
            unlocked = self.w.unlocked(a)
            kind = "운동" if a.kind == "exercise" else "기술"
            if a.kind == "skill":
                best = self.w.phys.cleared.get(a.key)
                rec = f"✔ {best:.1f}s" if best else (f"목표 {a.hold:.0f}s" if unlocked else f"🔒 {a.unlock}")
            else:
                rec = f"최고 {self.w.phys.best_reps.get(a.key, 0)}회"
            name = a.name if unlocked else f"🔒 {a.name}"
            tv.insert("", "end", iid=a.key, text=name, values=(kind, "★" * a.stars, rec))

    def _show_desc(self):
        sel = self.tv.selection()
        if not sel:
            return
        a = next(x for x in ACTIVITIES if x.key == sel[0])
        sup = ", ".join(a.supports) or "없음"
        self.lbl_desc.configure(text=f"{a.name}: {a.desc}  | 지지: {sup} | 소품: {a.prop}"
                                     + (f" | 목표 {a.hold:.0f}초 버티기" if a.kind == "skill" else f" | 1회 {a.period:.1f}초"))

    # ---- 근육 탭
    def _tab_muscles(self, nb):
        t = ttk.Frame(nb, padding=6)
        nb.add(t, text="근육")
        ttk.Label(t, text="근육군별 상태 (평균). 흰 눈금 = 유전적 상한, ⚠ = 부상", style="Dim.TLabel").pack(anchor="w")
        self.mcanvas = tk.Canvas(t, height=690, bg=BG, highlightthickness=0)
        self.mcanvas.pack(fill="both", expand=True)
        leg = ttk.Frame(t); leg.pack(fill="x")
        for col, txt in (("#e0463c", "근력 배율"), ("#e9b13a", "급성 피로"), ("#c07bff", "근손상"), ("#ff7fbf", "근육통"),
                         ("#d9c27a", "글리코겐"), ("#52c7ff", "활성도")):
            tk.Label(leg, text="■ " + txt, fg=col, bg=BG).pack(side="left", padx=3)

    def _draw_muscles(self):
        c = self.mcanvas
        c.delete("all")
        w = self.w
        an, ph = w.anat, w.phys
        gro = an.group_mean(ph.growth)
        pot = an.group_mean(w.body.fiber_count * w.body.genome.size_max)
        rows = [(gro, "#e0463c", None), (an.group_mean(ph.fatigue), "#e9b13a", 0.6), (an.group_mean(ph.damage), "#c07bff", 0.5),
                (an.group_mean(ph.soreness), "#ff7fbf", 0.5), (an.group_mean(ph.glyco), "#d9c27a", 1.0),
                (an.group_mean(w.d.act[w.ctrl.actadr]), "#52c7ff", 1.0)]
        inj = an.group_mean(ph.injury)
        gmax = max(float(pot.max()), 1.5)
        W = c.winfo_width() or 520
        x0 = 130
        bw = (W - x0 - 60)
        for i, lab in enumerate(an.labels):
            y = 4 + i * 31
            c.create_text(4, y + 12, text=("⚠ " if inj[i] > 0.02 else "") + lab, anchor="w",
                          fill="#ff5a4f" if inj[i] > 0.02 else FG, font=("Malgun Gothic", 9))
            c.create_rectangle(x0, y, x0 + bw, y + 26, fill="#2a2c33", outline="")
            for k, (vals, col, sc) in enumerate(rows):
                v = (vals[i] / gmax) if sc is None else min(1, vals[i] / sc)
                c.create_rectangle(x0, y + k * 4 + 1, x0 + bw * max(0, v), y + k * 4 + 4, fill=col, outline="")
            xp = x0 + bw * pot[i] / gmax
            c.create_line(xp, y, xp, y + 26, fill="white")
            c.create_text(x0 + bw + 4, y + 12, text=f"x{gro[i]:.2f}" + (f" 부상{inj[i]:.0%}" if inj[i] > 0.02 else ""),
                          anchor="w", fill=FG, font=("Consolas", 8))

    # ---- 생활·회복 탭
    def _tab_life(self, nb):
        from .physiology import ACTIVITY_LEVELS, CARB_LEVELS
        t = self._scroll_tab(nb, "생활")
        ph = self.w.phys
        self.lbl_clock = ttk.Label(t, text="", style="Big.TLabel")
        self.lbl_clock.pack(anchor="w")
        ttk.Label(t, text="식단 (하루)", style="Big.TLabel").pack(anchor="w", pady=(6, 0))
        self.v_kcal = tk.DoubleVar(value=ph.kcal)
        self.v_prot = tk.DoubleVar(value=ph.protein)
        self.v_sleep = tk.DoubleVar(value=ph.sleep_h)
        self._scale(t, "섭취 열량 kcal", self.v_kcal, 1200, 4500, 50, lambda: setattr(ph, "kcal", self.v_kcal.get()), "{:.0f}")
        self._scale(t, "단백질 g/kg", self.v_prot, 0.4, 3.0, 0.1, lambda: setattr(ph, "protein", self.v_prot.get()), "{:.1f}")
        rc = ttk.Frame(t); rc.pack(fill="x")
        ttk.Label(rc, text="탄수화물").pack(side="left")
        self.v_carb = tk.StringVar(value=ph.carbs)
        for k in CARB_LEVELS:
            ttk.Radiobutton(rc, text=k, value=k, variable=self.v_carb, command=lambda: setattr(ph, "carbs", self.v_carb.get())).pack(side="left")
        ttk.Label(t, text="수면·회복 중 활동", style="Big.TLabel").pack(anchor="w", pady=(6, 0))
        self._scale(t, "수면 시간", self.v_sleep, 3, 11, 0.5, lambda: setattr(ph, "sleep_h", self.v_sleep.get()), "{:.1f}h")
        self.v_tscale = tk.DoubleVar(value=ph.time_scale)
        self._scale(t, "성장 시간 압축", self.v_tscale, 1, 20, 0.5, lambda: setattr(ph, "time_scale", self.v_tscale.get()), "{:.1f}x")
        self.v_actlvl = tk.IntVar(value=ph.activity)
        for k, lab in enumerate(ACTIVITY_LEVELS):
            ttk.Radiobutton(t, text=lab, value=k, variable=self.v_actlvl,
                            command=lambda: setattr(ph, "activity", self.v_actlvl.get())).pack(anchor="w")
        ttk.Label(t, text="시간 보내기 (훈련 동작은 그 자세로 다시 시작)", style="Big.TLabel").pack(anchor="w", pady=(6, 0))
        r = ttk.Frame(t); r.pack(fill="x")
        ttk.Button(r, text="세트 휴식 2분", command=lambda: self._pass(2 / 60)).pack(side="left")
        ttk.Button(r, text="+1시간", command=lambda: self._pass(1)).pack(side="left")
        ttk.Button(r, text="+4시간", command=lambda: self._pass(4)).pack(side="left")
        ttk.Button(r, text="잠자기", command=lambda: self._pass(ph.sleep_h, asleep=True)).pack(side="left")
        ttk.Button(r, text="🛌 하루 마무리", command=self.rest).pack(side="left")
        r2 = ttk.Frame(t); r2.pack(fill="x", pady=2)
        ttk.Button(r2, text="+1주 (생활 반복, 운동 없음)", command=self._week).pack(side="left")
        ttk.Button(r2, text="🏃 러닝 30분", command=lambda: self._cardio(30)).pack(side="left", padx=4)
        h = self.w.h
        from .nutrition import MENU, PORTION_G
        ttk.Label(t, text="먹고 마시기 (과식 = 한 번에 먹는 양, 질량이 실제 배 안에 생김)", style="Big.TLabel").pack(anchor="w", pady=(6, 0))
        rf = ttk.Frame(t); rf.pack(fill="x")
        ttk.Label(rf, text="음식").pack(side="left")
        self.cb_food = ttk.Combobox(rf, values=MENU, state="readonly", width=16)
        self.cb_food.set("쌀밥")
        self.cb_food.pack(side="left", padx=4)
        self.cb_food.bind("<<ComboboxSelected>>", lambda e: (self.v_meal.set(PORTION_G.get(self.cb_food.get(), 200)), self._meal_preview()))
        ttk.Button(rf, text="1인분", command=lambda: (self.v_meal.set(PORTION_G.get(self.cb_food.get(), 200)), self._meal_preview())).pack(side="left")
        self.v_meal = tk.DoubleVar(value=PORTION_G["쌀밥"])
        self._scale(t, "먹는 양 g (ml)", self.v_meal, 10, 2000, 10, self._meal_preview, "{:.0f}")
        r3 = ttk.Frame(t); r3.pack(fill="x")
        ttk.Button(r3, text="🍚 먹기", command=lambda: self._eat(self.v_meal.get(), "먹기")).pack(side="left")
        ttk.Button(r3, text="물 250ml", command=lambda: self._drink(0.25)).pack(side="left")
        ttk.Button(r3, text="물 500ml", command=lambda: self._drink(0.5)).pack(side="left")
        ttk.Button(r3, text="☕ 커피", command=self._coffee).pack(side="left")
        ttk.Button(r3, text="🚻 화장실", command=self._toilet).pack(side="left")
        self.lbl_meal = ttk.Label(t, text="", style="Dim.TLabel")
        self.lbl_meal.pack(anchor="w")
        self.v_nmeals = tk.IntVar(value=h.meals_per_day)
        self._scale(t, "하루 끼니 수 (자동)", self.v_nmeals, 1, 6, 1,
                    lambda: (setattr(h, "meals_per_day", int(self.v_nmeals.get())), self._meal_preview()), "{:.0f}끼")
        r4 = ttk.Frame(t); r4.pack(fill="x")
        self.v_automeal = tk.BooleanVar(value=h.auto_meals)
        self.v_autotoilet = tk.BooleanVar(value=h.auto_toilet)
        ttk.Checkbutton(r4, text="자동 식사 (하루 열량 ÷ 끼니 수, 7:30~20시 고르게)", variable=self.v_automeal,
                        command=lambda: setattr(h, "auto_meals", self.v_automeal.get())).pack(side="left")
        self.v_appetite = tk.BooleanVar(value=h.met.appetite_mode)
        ttk.Checkbutton(r4, text="식욕대로 (렙틴·그렐린)", variable=self.v_appetite,
                        command=lambda: setattr(h.met, "appetite_mode", self.v_appetite.get())).pack(side="left")
        ttk.Checkbutton(r4, text="자동 화장실", variable=self.v_autotoilet,
                        command=lambda: setattr(h, "auto_toilet", self.v_autotoilet.get())).pack(side="left")
        self.v_water = tk.DoubleVar(value=h.water_per_day)
        self._scale(t, "하루 마시는 물 L", self.v_water, 0, 6, 0.1, lambda: setattr(h, "water_per_day", self.v_water.get()), "{:.1f}")
        ttk.Label(t, text="환경 (체온 조절: 물 비열 4186 J/kg·K)", style="Big.TLabel").pack(anchor="w", pady=(6, 0))
        self.v_amb = tk.DoubleVar(value=h.ambient)
        self.v_hum = tk.DoubleVar(value=h.humidity)
        self.v_wind = tk.DoubleVar(value=h.wind)
        self._scale(t, "주변 온도 ℃", self.v_amb, -15, 45, 0.5, lambda: setattr(h, "ambient", self.v_amb.get()), "{:.1f}")
        self._scale(t, "습도", self.v_hum, 0.05, 1.0, 0.05, lambda: setattr(h, "humidity", self.v_hum.get()), "{:.0%}")
        self._scale(t, "바람 m/s", self.v_wind, 0, 10, 0.1, lambda: setattr(h, "wind", self.v_wind.get()), "{:.1f}")
        from .homeostasis import CLOTHES
        rc2 = ttk.Frame(t); rc2.pack(fill="x", pady=2)
        ttk.Label(rc2, text="옷").pack(side="left")
        self.cb_clothes = ttk.Combobox(rc2, values=list(CLOTHES), state="readonly", width=22)
        self.cb_clothes.set(h.clothes)
        self.cb_clothes.pack(side="left", padx=4)
        self.cb_clothes.bind("<<ComboboxSelected>>", lambda e: self._set_clothes())
        self.lbl_life = ttk.Label(t, text="", font=("Consolas", 9), justify="left")
        self.lbl_life.pack(anchor="w", pady=4)
        ttk.Label(t, text=("· 근비대는 운동 직후가 아니라 휴식하는 동안(근단백질 합성, ~30시간)에 일어납니다.\n"
                           "· 단백질 1.6g/kg 이상, 열량 흑자, 충분한 수면이면 성장 효율↑. 적자+저단백이면 근손실.\n"
                           "· 늘어나며 버티는(신장성) 동작과 지친 상태의 고강도는 근손상↑ → 다음날 근육통, 심하면 부상.\n"
                           "· 같은 운동을 반복하면 손상이 줄어듭니다(반복 운동 효과). 3일 넘게 안 쓰면 서서히 위축.\n"
                           "· 하루 열량이 같아도 끼니 수를 줄이면 한 끼가 커져 과식이 됩니다. 과식 직후 거꾸로 서거나 달리면 구역·구토.\n"
                           "· 탄수화물 → 혈당 → 인슐린 → 근 글리코겐. 저탄수면 글리코겐이 덜 차서 지구력·근력이 떨어집니다."),
                  style="Dim.TLabel", justify="left").pack(anchor="w", pady=4)
        self._meal_preview()

    @staticmethod
    def _fl(f):
        from .homeostasis import fullness_label
        return fullness_label(f)

    def _pass(self, hours, asleep=False):
        with self.viewer.lock():
            self.w.pass_time(hours, asleep=asleep)

    def _meal_preview(self):
        from .homeostasis import fullness_label
        from .nutrition import FOODS, mixed_meal
        h, ph = self.w.h, self.w.phys
        food = self.cb_food.get()
        f = FOODS[food]
        g = self.v_meal.get()
        cap = h.stomach_cap * (0.85 + 0.3 * h.ans.P_rest())     # 식사할 때는 쉬는 상태 기준
        f_now = (h.stomach_volume() + g / 1000) / cap
        per = ph.kcal / max(1, h.meals_per_day)
        items = mixed_meal(per, 0.5, 0.25 * per / 4, h.blood.salt_g_day / max(1, h.meals_per_day))
        f_auto = (sum(gg for _, gg in items) / 1000 + 0.3) / cap
        kc = f["kcal"] * g / 100
        self.lbl_meal.configure(text=(
            f"{food} {g:.0f} g = {kc:.0f} kcal (탄 {f['carb']*g/100:.0f} · 단 {f['protein']*g/100:.0f} · 지 {f['fat']*g/100:.0f} g, Na {f['na']*g/100:.0f} mg)\n"
            f"흡수: 당 τ {f['carb_tau']:.1f}h · 단백질 소화율 {f['prot_dig']:.0%}(질 DIAAS {f['diaas']:.2f}) · 지방 {f['fat_avail']:.0%} · 철 {'헴 ~25%' if f['heme'] else '비헴 ~8%'}"
            f"{' · 알코올 ' + format(f['ethanol']*g/100, '.0f') + ' g' if f['ethanol'] else ''}{' · 카페인 ' + format(f['caffeine']*g/100, '.0f') + ' mg' if f['caffeine'] else ''}\n"
            f"지금 먹으면 → 포만도 {f_now:.0%} ({fullness_label(f_now)})  | 자동 식사: 한 끼 {per:.0f} kcal → 약 {f_auto:.0%} ({fullness_label(f_auto)})"))

    def _eat(self, grams, label):
        with self.viewer.lock():
            self.w.h.eat_food(self.cb_food.get(), grams, label)
            self.w.phys.apply()
        self._meal_preview()

    def _coffee(self):
        with self.viewer.lock():
            self.w.h.coffee()
            self.w.phys.apply()

    def _drink(self, kg):
        with self.viewer.lock():
            self.w.h.drink(kg)
            self.w.phys.apply()

    def _toilet(self):
        with self.viewer.lock():
            self.w.h.toilet()
            self.w.phys.apply()

    def _cardio(self, minutes):
        with self.viewer.lock():
            kc = self.w.h.cardio_session(minutes, 0.7)
            self.w.phys.pass_time(0.01)
            self.w.start(self.w.act.key)
        self.w.log(f"러닝 {minutes}분: {kc:.0f} kcal, 심부 {self.w.h.T_core:.1f}℃, 탈수 {self.w.h.dehydration_pct():.1f}%")

    def _set_clothes(self):
        with self.viewer.lock():
            self.w.h.clothes = self.cb_clothes.get()
            self.w.phys.apply()

    def _week(self):
        with self.viewer.lock():
            for _ in range(7):
                self.w.phys.rest()
            self.w.start(self.w.act.key)
        self.w.log(f"1주 경과 → {self.w.phys.clock_str()}")

    def _update_life(self):
        w, ph, b = self.w, self.w.phys, self.w.body
        self.lbl_clock.configure(text=f"🕒 {ph.clock_str()}   체중 {b.total_kg - b.load_kg:.1f} kg   체지방 {b.fat_pct():.1f}%")
        sore = w.anat.group_mean(ph.soreness)
        inj = w.anat.group_mean(ph.injury)
        sore_txt = ", ".join(f"{w.anat.labels[i]} {sore[i]:.0%}" for i in np.argsort(-sore)[:4] if sore[i] > 0.03) or "없음"
        inj_txt = ", ".join(f"{w.anat.labels[i]} {inj[i]:.0%}" for i in np.argsort(-inj)[:4] if inj[i] > 0.02) or "없음"
        self.lbl_life.configure(text=(
            f"기초대사 {ph.bmr():.0f} kcal  하루 소비(활동 포함) {ph.tdee():.0f} kcal  에너지 수지 {ph.energy_balance():+.0f} kcal/일\n"
            f"오늘 섭취 {ph.today_kcal_in:.0f} / 소비 {ph.today_kcal_out:.0f} kcal   미정산 운동 소모 {ph.train_kcal:.0f} kcal\n"
            f"근 글리코겐 {ph.glyco.mean():.0%} ({ph.glycogen_g():.0f} g)  간 글리코겐 {w.h.ans.liver_gly:.0f} g  혈당 {w.h.ans.G:.1f} mmol/L   "
            f"중추 피로 {ph.cns:.0%}   수면 부채 {ph.sleep_debt:.1f} h\n"
            f"포만도 {w.h.fullness():.0%} ({self._fl(w.h.fullness())})  배고픔 {w.h.ans.hunger():.0%}  구역 {w.h.nausea:.0%}  "
            f"위 수용 용량 {w.h.stomach_cap:.2f} L  카페인 {w.h.ans.caffeine:.0f} mg\n"
            f"회복 계수: 단백질 {ph.protein_factor():.2f}  에너지 {ph.energy_factor():.2f}  수면 {ph.sleep_factor():.2f}\n"
            f"근육통: {sore_txt}\n부상: {inj_txt}"))

    # ---- 생체 탭
    def _tab_vitals(self, nb):
        t = self._scroll_tab(nb, "생체")
        self.lbl_vit = ttk.Label(t, text="", font=("Consolas", 9), justify="left")
        self.lbl_vit.pack(anchor="w")
        self.vgraph = tk.Canvas(t, height=150, bg="#15161a", highlightthickness=0)
        self.vgraph.pack(fill="x", pady=4)
        cols = ("mass",)
        tv = ttk.Treeview(t, columns=cols, height=9)
        tv.heading("#0", text="장기"); tv.column("#0", width=180)
        tv.heading("mass", text="질량 kg"); tv.column("mass", width=100, anchor="e")
        tv.pack(fill="x", pady=4)
        self.tv_org = tv
        r = ttk.Frame(t); r.pack(fill="x")
        self.v_brainctrl = tk.BooleanVar(value=True)
        ttk.Checkbutton(r, text="뇌 상태가 자세 제어 정밀도에 영향", variable=self.v_brainctrl,
                        command=lambda: setattr(self.w, "brain_ctrl", self.v_brainctrl.get())).pack(side="left")
        self.v_jig = tk.DoubleVar(value=self.w.body.jiggle)
        self._scale(t, "출렁이는 지방 비율", self.v_jig, 0, 1, 0.05, self._apply_jiggle, "{:.0%}")
        ttk.Label(t, text="자율신경 (교감 = 싸움·도망 / 부교감 = 휴식·소화)", style="Big.TLabel").pack(anchor="w", pady=(8, 0))
        self.ans_bar = tk.Canvas(t, height=150, bg="#15161a", highlightthickness=0)
        self.ans_bar.pack(fill="x", pady=2)
        self.lbl_ans = ttk.Label(t, text="", font=("Consolas", 9), justify="left")
        self.lbl_ans.pack(anchor="w")
        tv2 = ttk.Treeview(t, columns=("sym", "para", "now"), height=10)
        tv2.heading("#0", text="장기"); tv2.column("#0", width=80)
        tv2.heading("sym", text="교감이면"); tv2.column("sym", width=150)
        tv2.heading("para", text="부교감이면"); tv2.column("para", width=150)
        tv2.heading("now", text="지금"); tv2.column("now", width=120, anchor="e")
        tv2.pack(fill="x", pady=4)
        self.tv_ans = tv2
        r2 = ttk.Frame(t); r2.pack(fill="x")
        self.v_tremor = tk.BooleanVar(value=self.w.tremor_on)
        self.v_breath = tk.BooleanVar(value=self.w.breath_on)
        ttk.Checkbutton(r2, text="생리적 떨림 (근육 명령 노이즈)", variable=self.v_tremor,
                        command=lambda: setattr(self.w, "tremor_on", self.v_tremor.get())).pack(side="left")
        ttk.Checkbutton(r2, text="호흡 장기 이동", variable=self.v_breath,
                        command=lambda: setattr(self.w, "breath_on", self.v_breath.get())).pack(side="left")

    def _apply_jiggle(self):
        with self.viewer.lock():
            self.w.body.jiggle = self.v_jig.get()
            self.w.phys.apply()

    def _update_vitals(self):
        w, h, b = self.w, self.w.h, self.w.body
        hx = h.heat
        js = b.jiggle_com_shift(w.d) * 1000
        bs = b.blood_com_shift(w.d) * 1000
        beat = "♥" if np.sin(2 * np.pi * h.hr_phase) > 0.6 else "♡"
        self.lbl_vit.configure(text=(
            f"{beat} 심박 {h.hr:5.1f} bpm  (안정 {h.hr_rest():.0f} / 최대 {h.hr_max():.0f})   1회 박출 {h.stroke_ml():.0f} ml   심박출 {h.cardiac_output():.1f} L/min\n"
            f"산소 요구 {max(0, h.demand)*100:4.0f}% VO2max ({h.vo2max:.1f} ml/kg/min)   산소 부채 {h.o2_debt:.2f} L\n"
            f"체온  심부 {h.T_core:.2f}  근육 {h.T_muscle:.2f}  피부 {h.T_skin:.2f}  뇌 {h.T_core+0.2:.2f} ℃   (주변 {h.ambient:.1f}℃, 습도 {h.humidity:.0%})\n"
            f"열 흐름 W: 근육 생산 {hx.get('muscle',0):.0f}  심부 {hx.get('core',0):.0f}  환경 손실 {hx.get('env',0):.0f}  땀 증발 {hx.get('sweat',0):.0f}  호흡 {hx.get('resp',0):.0f}\n"
            f"열용량 kJ/K: 심부 {hx.get('C_core',0)/1000:.0f}  근육 {hx.get('C_mus',0)/1000:.0f}  피부·지방 {hx.get('C_skin',0)/1000:.0f}   땀 {h.sweat_rate:.2f} kg/h  떨림 {h.shiver:.0f} W\n"
            f"수분: 결핍 {h.water_deficit:+.2f} kg ({h.dehydration_pct():+.1f}%)   혈액 {h.blood_kg():.2f} kg   방광 {h.urine*1000:.0f} ml   "
            f"위 {h.stomach['food']+h.stomach['water']:.2f} kg  장 {h.gut['food']+h.gut['water']+h.residue:.2f} kg   마지막 식사 {h.hours_since_meal:.1f}h 전\n"
            f"뇌: 머리 가속 {h.head_acc_g:.1f} g (최근 최대 {h.head_acc_peak:.1f})  뇌 변위 {h.brain_disp_mm:.2f} mm   인지·운동조절 지수 {h.brain_index():.2f}\n"
            f"무게중심 변화: 살 출렁임 {np.linalg.norm(js):.2f} mm   혈류 재분배 {np.linalg.norm(bs):.3f} mm   근력 배율(체온·수분·위·방광) {h.performance(b.fast).mean():.2f}"))
        tv = self.tv_org
        for i in tv.get_children():
            tv.delete(i)
        for lab, kg, _ in b.organ_table():
            tv.insert("", "end", text=lab, values=(f"{kg:.3f}",))
        g = self.vgraph
        g.delete("all")
        hist = list(w.history)[-300:]
        if len(hist) > 2:
            W = g.winfo_width() or 500
            for key, lo, hi, colr, lab in (("hr", 40, 200, "#ff5a4f", "심박 40-200"), ("tcore", 35, 41, "#e9b13a", "심부 35-41℃"),
                                           ("tmus", 33, 42, "#52c7ff", "근육 33-42℃")):
                pts = []
                for i, rr in enumerate(hist):
                    pts += [i * W / (len(hist) - 1), 146 - 140 * np.clip((rr.get(key, lo) - lo) / (hi - lo), 0, 1)]
                g.create_line(*pts, fill=colr)
            for i, (colr, lab) in enumerate((("#ff5a4f", "심박"), ("#e9b13a", "심부온도"), ("#52c7ff", "근육온도"))):
                g.create_text(6 + i * 90, 8, text=lab, anchor="w", fill=colr, font=("Malgun Gothic", 8))
        self._update_ans(hist)

    ANS_ORGANS = (  # 이름, 교감, 부교감, 현재값 함수
        ("심장", "심박·수축력↑", "심박↓ (미주신경)", lambda h, a: f"{h.hr:.0f} bpm"),
        ("혈관", "수축 (혈압↑)", "-", lambda h, a: f"{a.sys:.0f}/{a.dia:.0f} mmHg"),
        ("폐", "기관지 확장", "기관지 수축", lambda h, a: f"{a.rr:.0f}회 × {a.vt:.2f} L"),
        ("위·장", "운동 억제·혈류↓", "운동·분비↑ (소화)", lambda h, a: f"운동 {a.gut_motility():.2f} 혈류 {a.splanchnic():.2f}"),
        ("간", "포도당 방출", "글리코겐 저장", lambda h, a: f"{a.liver_gly:.0f} g, 혈당 {a.G:.1f}"),
        ("췌장", "인슐린 억제", "인슐린 분비", lambda h, a: f"인슐린 {a.insulin:.2f}"),
        ("신장", "혈류↓ 소변↓", "-", lambda h, a: f"혈류 {a.renal():.2f}"),
        ("방광", "저장 (괄약근 수축)", "배뇨", lambda h, a: f"{h.urine*1000:.0f} ml {'배뇨 가능' if a.can_void() else '배뇨 억제'}"),
        ("피부", "혈관 수축·땀", "-", lambda h, a: f"혈관 {a.skin_vasoconstrict():.2f} 땀 {h.sweat_rate:.2f}"),
        ("동공", "확대", "축소", lambda h, a: f"{a.pupil:.1f} mm"),
        ("침샘", "끈적·입 마름", "묽은 침", lambda h, a: f"{a.organ.get('침', 1):.2f}"),
        ("부신", "아드레날린", "-", lambda h, a: f"아드 {a.adr:.2f} 노르 {a.nor:.2f}"),
        ("근육", "근력↑·떨림", "-", lambda h, a: f"×{a.force_factor():.3f} 떨림 {a.tremor:.3f}"),
    )

    def _update_ans(self, hist):
        h = self.w.h
        a = h.ans
        c = self.ans_bar
        c.delete("all")
        W = c.winfo_width() or 500
        for k, (lab, v, col) in enumerate((("교감", a.S, "#ff5a4f"), ("부교감", a.P, "#52c7ff"), ("아드레날린", min(1, a.adr), "#e9b13a"))):
            y = 6 + k * 16
            c.create_text(4, y + 6, text=lab, anchor="w", fill=col, font=("Malgun Gothic", 8))
            c.create_rectangle(70, y, 70 + (W - 120) * v, y + 11, fill=col, outline="")
            c.create_text(W - 46, y + 6, text=f"{v:.2f}", anchor="w", fill=col, font=("Consolas", 8))
        if len(hist) > 2:
            for key, lo, hi, col in (("S", 0, 1, "#ff5a4f"), ("P", 0, 1, "#52c7ff"), ("glu", 3, 9, "#7be07b")):
                pts = []
                for i, rr in enumerate(hist):
                    pts += [i * W / (len(hist) - 1), 146 - 90 * np.clip((rr.get(key, lo) - lo) / (hi - lo), 0, 1)]
                c.create_line(*pts, fill=col)
            c.create_text(W - 4, 58, text="혈당 3-9", anchor="e", fill="#7be07b", font=("Malgun Gothic", 8))
        dr = sorted(a.drives.items(), key=lambda kv: -abs(kv[1]))
        dtxt = "  ".join(f"{k} {v:+.2f}" for k, v in dr[:6] if abs(v) > 0.005) or "-"
        self.lbl_ans.configure(text=(
            f"교감을 움직이는 것: {dtxt}\n"
            f"혈압 {a.sys:.0f}/{a.dia:.0f} (평균 {a.map:.0f}) mmHg  말초저항 {a.tpr:.1f}  1회 박출 {a.sv:.0f} ml  심박변이도 RMSSD {a.rmssd:.0f} ms\n"
            f"호흡 {a.rr:.0f}회/분 × {a.vt:.2f} L = {a.ve:.0f} L/분  횡격막 {a.diaphragm*100:.1f} cm\n"
            f"혈당 {a.G:.1f} mmol/L  인슐린 {a.insulin:.2f}  글루카곤 {a.glucagon:.2f}  간 글리코겐 {a.liver_gly:.0f} g\n"
            f"코르티솔 {a.cortisol:.2f}  테스토스테론 {a.testo:.2f}  성장호르몬 {a.gh:.2f}  → 회복 ×{a.recovery_factor():.2f} 합성 ×{a.anabolic_factor():.2f}\n"
            f"포만도 {h.fullness():.0%} ({self._fl(h.fullness())})  배고픔 {a.hunger():.0%}  구역 {h.nausea:.0%}  카페인 {a.caffeine:.0f} mg  긴장 {a.stress_in:.2f}"))
        tv = self.tv_ans
        if not tv.get_children():
            for name, sym, para, _ in self.ANS_ORGANS:
                tv.insert("", "end", iid=name, text=name, values=(sym, para, ""))
        for name, sym, para, fn in self.ANS_ORGANS:
            tv.set(name, "now", fn(h, a))

    # ---- 몸·무게 탭
    def _tab_bodymass(self, nb):
        from .body import LOAD_SLOTS
        t = self._scroll_tab(nb, "몸")
        self.lbl_body = ttk.Label(t, text="", font=("Consolas", 9), justify="left")
        self.lbl_body.pack(anchor="w")
        cols = ("mass", "extra", "comz")
        tv = ttk.Treeview(t, columns=cols, height=15)
        tv.heading("#0", text="부위"); tv.column("#0", width=150)
        tv.heading("mass", text="질량 kg"); tv.column("mass", width=80, anchor="e")
        tv.heading("extra", text="변화 kg"); tv.column("extra", width=80, anchor="e")
        tv.heading("comz", text="질량중심 높이 m"); tv.column("comz", width=110, anchor="e")
        tv.pack(fill="x", pady=4)
        self.tv_seg = tv
        ttk.Label(t, text="외부 웨이트 장착 (물리 질량에 즉시 반영 → 무게중심·필요 토크 변화)", style="Big.TLabel").pack(anchor="w", pady=(6, 0))
        self.v_loads = {}
        for slot, (lab, _) in LOAD_SLOTS.items():
            v = tk.DoubleVar(value=self.w.body.loads.get(slot, 0.0))
            self.v_loads[slot] = v
            self._scale(t, lab, v, 0, 40, 0.5, self._apply_loads, "{:.1f} kg")
        from .homeostasis import POCKET_ITEMS, POCKET_SLOTS
        ttk.Label(t, text="주머니 (위치에 따라 무게중심이 달라짐)", style="Big.TLabel").pack(anchor="w", pady=(6, 0))
        self.lbl_pockets = {}
        for slot, lab in POCKET_SLOTS.items():
            fr = ttk.Frame(t); fr.pack(fill="x")
            ttk.Label(fr, text=lab, width=18).pack(side="left")
            cb = ttk.Combobox(fr, values=list(POCKET_ITEMS), state="readonly", width=11)
            cb.pack(side="left")
            ttk.Button(fr, text="넣기", width=4, command=lambda s=slot, c=cb: self._pocket_add(s, c.get())).pack(side="left")
            ttk.Button(fr, text="비우기", width=5, command=lambda s=slot: self._pocket_clear(s)).pack(side="left")
            lb = ttk.Label(fr, text="", style="Dim.TLabel")
            lb.pack(side="left", padx=4)
            self.lbl_pockets[slot] = lb
        ttk.Label(t, text="팁: 시각화 탭 → '부위별 질량중심'을 켜면 부위 질량이 구 크기로 보입니다.\n"
                          "    발목 웨이트를 달면 프론트 레버/플란체가 훨씬 어려워집니다 (무게중심이 멀어짐).",
                  style="Dim.TLabel", justify="left").pack(anchor="w", pady=4)

    def _pocket_add(self, slot, item):
        from .homeostasis import POCKET_ITEMS
        if item not in POCKET_ITEMS:
            return
        with self.viewer.lock():
            self.w.body.pocket_items[slot].append(item)
            self.w.body.pockets[slot] = sum(POCKET_ITEMS[i] for i in self.w.body.pocket_items[slot])
            self.w.phys.apply()

    def _pocket_clear(self, slot):
        with self.viewer.lock():
            self.w.body.pocket_items[slot] = []
            self.w.body.pockets[slot] = 0.0
            self.w.phys.apply()

    def _apply_loads(self):
        with self.viewer.lock():
            for slot, v in self.v_loads.items():
                self.w.body.loads[slot] = v.get()
            self.w.phys.apply()

    def _update_bodymass(self):
        w, b = self.w, self.w.body
        com = w.d.subtree_com[w.gm.root_body]
        self.lbl_body.configure(text=(
            f"총 질량 {b.total_kg:.1f} kg (웨이트 {b.load_kg:.1f})   제지방 {b.lean_kg():.1f}   체지방 {b.fat_kg:.1f} kg ({b.fat_pct():.1f}%)\n"
            f"추정 근육량 {getattr(b, 'muscle_kg', 0):.1f} kg   전신 무게중심 높이 {com[2]:.2f} m"))
        for slot, lb in self.lbl_pockets.items():
            items = b.pocket_items.get(slot, [])
            lb.configure(text=(", ".join(items) + f" ({b.pockets[slot]:.2f} kg)") if items else "")
        tv = self.tv_seg
        for i in tv.get_children():
            tv.delete(i)
        for label, mass, extra, c in b.segment_table(w.d):
            tv.insert("", "end", text=label, values=(f"{mass:.2f}", f"{extra:+.2f}", f"{c[2]:.2f}"))

    # ---- 체질·유전 탭
    def _tab_genes(self, nb):
        from .body import FAST_BASE, PRESETS
        t = self._scroll_tab(nb, "유전")
        g = self.w.body.genome
        ttk.Label(t, text="유전으로 정해지는 체질. 훈련으로는 바뀌지 않습니다.", style="Dim.TLabel").pack(anchor="w")
        r = ttk.Frame(t); r.pack(fill="x", pady=3)
        ttk.Label(r, text="프리셋").pack(side="left")
        self.cb_preset = ttk.Combobox(r, values=PRESETS, width=14, state="readonly")
        self.cb_preset.set(g.name if g.name in PRESETS else "평균인")
        self.cb_preset.pack(side="left", padx=3)
        ttk.Label(r, text="시드").pack(side="left")
        self.v_seed = tk.IntVar(value=g.seed)
        ttk.Spinbox(r, from_=0, to=99999, textvariable=self.v_seed, width=7).pack(side="left", padx=3)
        ttk.Button(r, text="불러오기 → 슬라이더", command=self._preset_to_sliders).pack(side="left", padx=3)
        r2 = ttk.Frame(t); r2.pack(fill="x", pady=3)
        ttk.Button(r2, text="✨ 이 체질로 새 캐릭터 (진행 초기화)", command=lambda: self._apply_genes(new=True)).pack(side="left")
        ttk.Button(r2, text="지금 몸에 바로 적용 (디버그)", command=lambda: self._apply_genes(new=False)).pack(side="left", padx=4)
        ttk.Button(r2, text="측정값 불러오기 (JSON: 키·체절·가동범위·1RM)", command=self._load_person).pack(side="left", padx=4)
        ttk.Label(t, text="전신", style="Big.TLabel").pack(anchor="w", pady=(6, 0))
        self.v_gl = {}
        for key, lab, lo, hi, res in (("responder", "훈련 반응성", 0.4, 2.0, 0.05), ("size_max", "근섬유 굵기 상한", 1.5, 3.0, 0.05),
                                      ("recovery", "회복력", 0.6, 1.5, 0.05), ("resilience", "부상 저항(내구성)", 0.6, 1.5, 0.05),
                                      ("metabolism", "기초대사", 0.8, 1.25, 0.01), ("fat_frac", "시작 체지방률", 0.05, 0.4, 0.01),
                                      ("fat_pattern", "지방 분포 (0 복부 ↔ 1 하체)", 0, 1, 0.05)):
            v = tk.DoubleVar(value=getattr(g, key))
            self.v_gl[key] = v
            self._scale(t, lab, v, lo, hi, res, None, "{:.2f}")
        ttk.Label(t, text="체형 (뼈 길이 배율) · 관절 가동범위", style="Big.TLabel").pack(anchor="w", pady=(6, 0))
        ttk.Label(t, text="같은 운동이라도 최적 자세가 사람마다 다른 주된 이유. 예: 대퇴가 길면 스쿼트에서 상체를 더 숙여야 하고,\n"
                          "발목이 뻣뻣하면 무릎이 앞으로 못 가 넓은 스탠스·발끝 벌림이 필요 (실험 탭 '기법 최적화'로 이 몸의 최적 기법 탐색)",
                  style="Dim.TLabel", justify="left").pack(anchor="w")
        for key, lab, lo, hi, res, fmt in (("seg_thigh", "대퇴 길이 (원본 40 cm)", 0.85, 1.15, 0.01, "{:.2f}x"),
                                           ("seg_shank", "정강이 길이 (원본 40 cm)", 0.85, 1.15, 0.01, "{:.2f}x"),
                                           ("seg_trunk", "몸통 길이 (골반→어깨)", 0.85, 1.15, 0.01, "{:.2f}x"),
                                           ("seg_upper_arm", "위팔 길이 (원본 29 cm)", 0.85, 1.15, 0.01, "{:.2f}x"),
                                           ("seg_forearm", "아래팔 길이 (원본 24 cm)", 0.85, 1.15, 0.01, "{:.2f}x"),
                                           ("bone_width", "뼈 굵기·관절 크기 (모멘트암·뼈 질량)", 0.9, 1.1, 0.01, "{:.2f}x"),
                                           ("rom_ankle_df", "발목 배측굴곡 한계 (정상 35–45°)", 20, 50, 1, "{:.0f}°"),
                                           ("rom_hip_flex", "고관절 굴곡 한계 (정상 120–135°)", 100, 140, 1, "{:.0f}°"),
                                           ("rom_knee_flex", "무릎 굴곡 한계 (수동 135–150°)", 110, 150, 1, "{:.0f}°"),
                                           ("rom_shoulder_elv", "어깨 거상 한계", 140, 185, 1, "{:.0f}°"),
                                           ("age", "나이 (근감소·키·골밀도·가동범위·회복·VO2max)", 18, 90, 1, "{:.0f}세")):
            v = tk.DoubleVar(value=getattr(g, key))
            self.v_gl[key] = v
            self._scale(t, lab, v, lo, hi, res, None, fmt)
        ttk.Label(t, text="근육군별: 근섬유 수 / 속근 비율 / 힘줄 부착점(모멘트암)", style="Big.TLabel").pack(anchor="w", pady=(6, 0))
        ttk.Label(t, text="부착점이 관절에서 멀수록 같은 힘으로 큰 토크(유리), 대신 수축 속도 손해.", style="Dim.TLabel").pack(anchor="w")
        self.v_gene_grp = {}
        an = self.w.anat
        for k, lab in zip(an.keys, an.labels):
            ttk.Label(t, text=lab).pack(anchor="w", pady=(3, 0))
            fc = tk.DoubleVar(value=g.get("fiber_count", k, 1.0))
            ff = tk.DoubleVar(value=g.get("fast_frac", k, FAST_BASE.get(k, 0.5)))
            ins = tk.DoubleVar(value=g.get("insertion", k, 1.0))
            self.v_gene_grp[k] = (fc, ff, ins)
            self._scale(t, "  근섬유 수", fc, 0.6, 1.5, 0.01, None, "{:.2f}x")
            self._scale(t, "  속근 비율", ff, 0.1, 0.9, 0.01, None, "{:.0%}")
            self._scale(t, "  부착점 거리", ins, 0.85, 1.15, 0.01, None, "{:.2f}x")

    def _preset_to_sliders(self):
        from .body import FAST_BASE, preset
        g = preset(self.cb_preset.get(), self.w.anat.keys, int(self.v_seed.get()))
        for k, v in self.v_gl.items():
            v.set(getattr(g, k))
        for k, (fc, ff, ins) in self.v_gene_grp.items():
            fc.set(g.get("fiber_count", k, 1.0)); ff.set(g.get("fast_frac", k, FAST_BASE.get(k, 0.5))); ins.set(g.get("insertion", k, 1.0))

    def _genome_from_ui(self):
        from .body import Genome
        from .body import preset as _preset
        g = Genome(name=self.cb_preset.get(), seed=int(self.v_seed.get()))
        g.sex = _preset(self.cb_preset.get(), self.w.anat.keys, int(self.v_seed.get())).sex     # 성별은 프리셋에서 (슬라이더 없음)
        for k, v in self.v_gl.items():
            setattr(g, k, float(v.get()))
        for k, (fc, ff, ins) in self.v_gene_grp.items():
            g.fiber_count[k] = fc.get(); g.fast_frac[k] = ff.get(); g.insertion[k] = ins.get()
        return g

    def _load_person(self):
        """개인 측정값 JSON (docs/person_example.json 형식) → 지금 몸의 유전형에 반영 (훈련 기록·성장은 유지)."""
        import json
        from tkinter import filedialog
        from .body import Genome
        from .person import genome_updates
        path = filedialog.askopenfilename(title="개인 측정값 JSON", filetypes=[("JSON", "*.json")])
        if not path:
            return
        with open(path, encoding="utf-8") as f:
            prof = json.load(f)
        upd, notes = genome_updates(prof)
        g = self.w.body.genome.to_dict()
        fc = dict(g.get("fiber_count", {}))
        fc.update(upd.pop("fiber_count", {}))
        g.update(upd)
        g["fiber_count"] = fc
        with self.viewer.lock():
            self.w.body.set_genome(Genome.from_dict(g), reset_fat="fat_frac" in upd)
            self.w.phys.apply()
            self._refresh_meshes()
            if "lesions" in prof:
                from . import lesion
                lesion.clear(self.w.phys)
                notes += ["근육 손실: " + d for d in lesion.apply(self.w.phys, prof["lesions"] or [])]
            self.w.start(self.w.act.key)
        for k, v in self.v_gl.items():
            if k in g:
                v.set(g[k])
        self.w.log("측정값 적용: " + "; ".join(notes))
        self.w.log("체절 cm: " + ", ".join(f"{k} {v:.1f}" for k, v in self.w.body.segment_lengths().items()))

    def _apply_genes(self, new: bool):
        g = self._genome_from_ui()
        if new and not messagebox.askyesno("새 캐릭터", "근육 성장·기록·시간이 초기화됩니다. 계속할까요?"):
            return
        with self.viewer.lock():
            if new:
                self.w.phys.reset(g)
            else:
                self.w.body.set_genome(g, reset_fat=False)
                self.w.phys.apply()
                self._refresh_meshes()
            self.w.start(self.w.act.key)
        self.w.log(f"체질 적용: {g.name} (시드 {g.seed})" + (" — 새 캐릭터" if new else ""))
        self._fill_activities()

    def _refresh_meshes(self):
        """체형으로 늘린 뼈 메시를 화면(뷰어 GPU 버퍼)에 다시 올림."""
        v = getattr(self, "viewer", None)
        for mid in getattr(self.w.body, "mesh_dirty", ()):
            try:
                v.update_mesh(int(mid))
            except Exception:
                break

    # ---- 시각화 디버그 탭
    def _tab_vis(self, nb):
        t = self._scroll_tab(nb, "시각화")
        ttk.Label(t, text="근육 색상 모드", style="Big.TLabel").pack(anchor="w")
        self.v_cmode = tk.StringVar(value="activation")
        g = ttk.Frame(t); g.pack(fill="x")
        for i, (k, lab) in enumerate(COLOR_MODES.items()):
            ttk.Radiobutton(g, text=lab, value=k, variable=self.v_cmode,
                            command=lambda: setattr(self.ov, "mode", self.v_cmode.get())).grid(row=i // 2, column=i % 2, sticky="w")
        ttk.Label(t, text="오버레이", style="Big.TLabel").pack(anchor="w", pady=(8, 0))
        g2 = ttk.Frame(t); g2.pack(fill="x")
        names = dict(ghost="목표 자세 고스트", com="무게중심(COM)+바닥 투영", balance="지지 중심 ↔ COM",
                     support_force="실제 지지 반력 화살표", predicted_force="예측 지지 반력(최적화)",
                     deficit="토크 부족 관절 (빨간 구)", assist="보조 밴드 힘", props="소품 (봉/평행봉)",
                     labels="근육/관절 라벨", moment_arm="선택 근육 모멘트암",
                     muscle_force="근육이 뼈를 당기는 힘(부착점 화살표)", segment_com="부위별 질량중심",
                     loads="외부 웨이트", skin="가상 피부 (살집·체온 색)", organs="장기 (심장 박동, 위·방광 크기)",
                     pockets="주머니 물건", jiggle_com="살 출렁임+혈류 무게중심 이동 (x100)",
                     vision="시야 효과 (그레이아웃·블랙아웃)", blood_flow="장기별 혈류 화살표 (굵기=혈류, 색=정맥 산소)")
        self.v_show = {}
        for i, (k, lab) in enumerate(names.items()):
            v = tk.BooleanVar(value=self.ov.show[k])
            self.v_show[k] = v
            ttk.Checkbutton(g2, text=lab, variable=v, command=lambda k=k, v=v: self.ov.show.__setitem__(k, v.get())
                            ).grid(row=i // 2, column=i % 2, sticky="w")
        ttk.Label(t, text="MuJoCo 기본 시각화", style="Big.TLabel").pack(anchor="w", pady=(8, 0))
        g3 = ttk.Frame(t); g3.pack(fill="x")
        flags = [("근육(힘줄 경로)", mujoco.mjtVisFlag.mjVIS_TENDON, 1), ("접촉점", mujoco.mjtVisFlag.mjVIS_CONTACTPOINT, 0),
                 ("접촉력", mujoco.mjtVisFlag.mjVIS_CONTACTFORCE, 0), ("관절 축", mujoco.mjtVisFlag.mjVIS_JOINT, 0),
                 ("관성 상자", mujoco.mjtVisFlag.mjVIS_INERTIA, 0), ("구속(등식)", mujoco.mjtVisFlag.mjVIS_CONSTRAINT, 0),
                 ("투명 모드", mujoco.mjtVisFlag.mjVIS_TRANSPARENT, 0), ("body 프레임 COM", mujoco.mjtVisFlag.mjVIS_COM, 0)]
        self.v_flags = []
        for i, (lab, fl, dv) in enumerate(flags):
            v = tk.BooleanVar(value=bool(dv))
            self.v_flags.append((fl, v))
            ttk.Checkbutton(g3, text=lab, variable=v, command=self._apply_flags).grid(row=i // 2, column=i % 2, sticky="w")
        g4 = ttk.Frame(t); g4.pack(fill="x", pady=4)
        self.v_groups = []
        ttk.Label(g4, text="지오메트리 그룹:").pack(side="left")
        for gi in range(6):
            v = tk.BooleanVar(value=gi in (0, 1, 2))
            self.v_groups.append(v)
            ttk.Checkbutton(g4, text=str(gi), variable=v, command=self._apply_flags).pack(side="left")
        self.v_skin = tk.DoubleVar(value=self.ov.skin_alpha)
        self._scale(t, "피부 불투명도", self.v_skin, 0.05, 1.0, 0.05, lambda: setattr(self.ov, "skin_alpha", self.v_skin.get()), "{:.2f}")
        self.v_width = tk.DoubleVar(value=self.w.phys.width_scale)
        self._scale(t, "근육 두께 배율", self.v_width, 0.3, 5, 0.1, self._apply_width, "{:.1f}x")
        row = ttk.Frame(t); row.pack(fill="x", pady=4)
        self.v_track = tk.BooleanVar(value=True)
        ttk.Checkbutton(row, text="카메라 몸 추적", variable=self.v_track).pack(side="left")
        ttk.Button(row, text="📷 스크린샷", command=self._shot).pack(side="left", padx=6)
        for az, lab in ((90, "정면"), (0, "측면"), (180, "반대측"), (270, "후면")):
            ttk.Button(row, text=lab, width=5, command=lambda az=az: self._cam(az)).pack(side="left")

    def _apply_flags(self):
        with self.viewer.lock():
            for fl, v in self.v_flags:
                self.viewer.opt.flags[fl] = int(v.get())
            for gi, v in enumerate(self.v_groups):
                self.viewer.opt.geomgroup[gi] = int(v.get())

    def _apply_width(self):
        self.w.phys.width_scale = self.v_width.get()
        with self.viewer.lock():
            self.w.phys.apply()

    def _cam(self, az):
        with self.viewer.lock():
            self.viewer.cam.azimuth = az
            self.viewer.cam.elevation = -10

    def _shot(self):
        p = debugtools.screenshot(self.w, self.ov)
        self.w.log(f"스크린샷: {p}")

    # ---- 물리 디버그 탭
    def _tab_phys(self, nb):
        t = self._scroll_tab(nb, "물리")
        row = ttk.Frame(t); row.pack(fill="x")
        ttk.Button(row, text="⏸/▶", command=self.toggle_pause).pack(side="left")
        ttk.Button(row, text="1 스텝", command=lambda: self.w.single_step(1)).pack(side="left")
        ttk.Button(row, text="제어 1틱", command=lambda: self.w.single_step(self.w.ctrl_every)).pack(side="left")
        ttk.Button(row, text="0.1초", command=lambda: self.w.single_step(50)).pack(side="left")
        ttk.Button(row, text="💥 찌르기", command=self._poke).pack(side="left", padx=6)
        row2 = ttk.Frame(t); row2.pack(fill="x", pady=2)
        ttk.Button(row2, text="스냅샷 저장", command=self._snap).pack(side="left")
        ttk.Button(row2, text="스냅샷 복원", command=self._restore).pack(side="left")
        ttk.Button(row2, text="🩺 자가 진단", command=self._selftest).pack(side="left", padx=6)
        ttk.Button(row2, text="💪 근육 당김 검증", command=self._verify_pull).pack(side="left")
        ttk.Button(row2, text="✚ 완전 회복", command=lambda: self.w.phys.heal_all()).pack(side="left")
        ttk.Button(row2, text="손 놓기", command=lambda: [self.w.release(s) for s in list(self.w.active_supports) if s.startswith("hand")]).pack(side="left")

        self.v_slow = tk.DoubleVar(value=1.0)
        self.v_grav = tk.DoubleVar(value=1.0)
        self.v_kp = tk.DoubleVar(value=self.w.kp_body)
        self.v_kphand = tk.DoubleVar(value=self.w.kp_hand)
        self.v_damp = tk.DoubleVar(value=self.w.damping)
        self.v_lam = tk.DoubleVar(value=np.log10(self.w.ctrl.lam_a))
        self.v_iters = tk.IntVar(value=self.w.ctrl.iters)
        self.v_period = tk.IntVar(value=self.w.ctrl_every)
        self.v_bal = tk.DoubleVar(value=self.w.balance_gain)
        self._scale(t, "시간 배율 (슬로모)", self.v_slow, 0.02, 1, 0.02, lambda: setattr(self.w, "slowmo", self.v_slow.get()), "{:.2f}x")
        self._scale(t, "중력 배율", self.v_grav, 0, 2, 0.05, lambda: setattr(self.w, "gravity_scale", self.v_grav.get()), "{:.2f}g")
        self._scale(t, "자세 강성 kp", self.v_kp, 20, 400, 5, self._apply_gains, "{:.0f}")
        self._scale(t, "손가락 kp", self.v_kphand, 5, 150, 5, self._apply_gains, "{:.0f}")
        self._scale(t, "감쇠비", self.v_damp, 0.3, 2, 0.05, self._apply_gains, "{:.2f}")
        self._scale(t, "활성도 정규화 log10", self.v_lam, -7, -2, 0.25, lambda: setattr(self.w.ctrl, "lam_a", 10 ** self.v_lam.get()), "{:.2f}")
        self._scale(t, "QP 최대 반복", self.v_iters, 2, 100, 1, lambda: setattr(self.w.ctrl, "iters", self.v_iters.get()), "{:.0f}")
        self._scale(t, "제어 주기 (스텝)", self.v_period, 1, 20, 1, self._apply_period, "{:.0f}")
        self._scale(t, "균형 반사 게인", self.v_bal, 0, 3, 0.1, lambda: setattr(self.w, "balance_gain", self.v_bal.get()), "{:.1f}")

        g = ttk.Frame(t); g.pack(fill="x", pady=4)
        self.v_opts = {}
        opts = [("근육 제어기 ON", lambda v: setattr(self.w.ctrl, "enabled", v), True),
                ("활성화 지연 보상", lambda v: setattr(self.w.ctrl, "act_comp", v), True),
                ("균형 반사", lambda v: setattr(self.w, "balance_reflex", v), True),
                ("악력 실패 판정", lambda v: setattr(self.w, "grip_failure", v), True),
                ("루트 고정 (공중 부양)", lambda v: setattr(self.w, "freeze_root", v), False),
                ("갓 모드 (근력 x4)", self._god, False),
                ("관절 한계 반칙 판정", lambda v: setattr(self.w, "limit_check", v), True),
                ("피로 없음", lambda v: setattr(self.w.phys, "no_fatigue", v), False),
                ("부상 없음", lambda v: setattr(self.w.phys, "no_injury", v), False)]
        for i, (lab, fn, dv) in enumerate(opts):
            v = tk.BooleanVar(value=dv)
            self.v_opts[lab] = v
            ttk.Checkbutton(g, text=lab, variable=v, command=lambda fn=fn, v=v: fn(v.get())).grid(row=i // 2, column=i % 2, sticky="w")
        row3 = ttk.Frame(t); row3.pack(fill="x", pady=2)
        ttk.Button(row3, text="전체 근육 +10%", command=lambda: self._boost(1.1)).pack(side="left")
        ttk.Button(row3, text="전체 -10%", command=lambda: self._boost(1 / 1.1)).pack(side="left")
        ttk.Button(row3, text="피로 리셋", command=lambda: self.w.phys.fatigue.__setitem__(slice(None), 0)).pack(side="left")
        ttk.Label(t, text="프로파일러", style="Big.TLabel").pack(anchor="w", pady=(6, 0))
        self.lbl_prof = ttk.Label(t, text="", font=("Consolas", 9), justify="left")
        self.lbl_prof.pack(anchor="w")
        self.graph = tk.Canvas(t, height=150, bg="#15161a", highlightthickness=0)
        self.graph.pack(fill="x", pady=4)

    def _apply_gains(self):
        self.w.kp_body = self.v_kp.get()
        self.w.kp_hand = self.v_kphand.get()
        self.w.damping = self.v_damp.get()
        c = self.w.ctrl
        soft = c.kp < 41  # 순응 관절은 유지
        c.kp[:] = self.w.kp_body
        c.kp[self.w.light_dofs] = self.w.kp_hand
        c.kp[soft & (np.arange(len(c.kp)) >= 6)] = np.minimum(40.0, c.kp[soft & (np.arange(len(c.kp)) >= 6)])
        c.kd[:] = 2 * self.w.damping * np.sqrt(c.kp)

    def _apply_period(self):
        self.w.ctrl_every = int(self.v_period.get())
        self.w.ctrl.period_steps = self.w.ctrl_every

    def _god(self, v):
        self.w.phys.god_mode = v
        with self.viewer.lock():
            self.w.phys.apply()

    def _boost(self, f):
        with self.viewer.lock():
            self.w.phys.boost_all(f)
        self.w.log(f"전체 근력 x{f:.2f}")

    def _poke(self):
        d = self.w.d
        tb = self.w.gm.body("torso")
        f = np.random.randn(3); f[2] = abs(f[2]) * 0.3
        f = f / np.linalg.norm(f) * 400
        with self.viewer.lock():
            d.xfrc_applied[tb, :3] += f
            for _ in range(15):
                mujoco.mj_step(self.w.m, d)
        self.w.log(f"찌르기 {f.round(0)} N")

    def _snap(self):
        self.snap = debugtools.snapshot(self.w)
        self.w.log("스냅샷 저장")

    def _restore(self):
        if self.snap:
            with self.viewer.lock():
                debugtools.restore(self.w, self.snap)
            self.w.log("스냅샷 복원")

    def _verify_pull(self):
        with self.viewer.lock():
            rep = debugtools.verify_muscle_pull(self.w)
        self.w.log(rep)
        messagebox.showinfo("근육 당김 검증", rep)

    def _selftest(self):
        with self.viewer.lock():
            rep = debugtools.self_test(self.w)
        self.w.log("자가 진단:\n" + rep)
        messagebox.showinfo("자가 진단", rep)

    # ---- 인스펙터 탭
    def _tab_inspect(self, nb):
        t = ttk.Frame(nb, padding=6)
        nb.add(t, text="검사")
        w = self.w
        row = ttk.Frame(t); row.pack(fill="x")
        ttk.Label(row, text="근육").pack(side="left")
        self.cb_mus = ttk.Combobox(row, values=[f"{n}" for n in w.anat.names], width=22)
        self.cb_mus.pack(side="left", padx=4)
        self.cb_mus.bind("<<ComboboxSelected>>", lambda e: setattr(self.ov, "selected_muscle", self.cb_mus.current()))
        ttk.Button(row, text="최대 활성 근육", command=self._pick_top).pack(side="left")
        ttk.Button(row, text="해제", command=lambda: setattr(self.ov, "selected_muscle", -1)).pack(side="left")
        self.txt_mus = tk.Text(t, height=17, bg="#15161a", fg=FG, font=("Consolas", 9), relief="flat")
        self.txt_mus.pack(fill="x", pady=3)
        row2 = ttk.Frame(t); row2.pack(fill="x")
        ttk.Label(row2, text="관절").pack(side="left")
        jn = [mujoco.mj_id2name(w.m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(w.m.njnt)]
        self.cb_jnt = ttk.Combobox(row2, values=jn, width=26)
        self.cb_jnt.pack(side="left", padx=4)
        self.cb_jnt.bind("<<ComboboxSelected>>", lambda e: setattr(self.ov, "selected_joint", self.cb_jnt.current()))
        ttk.Button(row2, text="최대 부족 관절", command=self._pick_deficit).pack(side="left")
        self.txt_jnt = tk.Text(t, height=16, bg="#15161a", fg=FG, font=("Consolas", 9), relief="flat")
        self.txt_jnt.pack(fill="x", pady=3)

    def _pick_top(self):
        i = int(np.argmax(self.w.ctrl.a))
        self.cb_mus.current(i)
        self.ov.selected_muscle = i

    def _pick_deficit(self):
        dof = int(np.argmax(np.abs(self.w.ctrl.deficit)))
        j = int(self.w.m.dof_jntid[dof])
        self.cb_jnt.current(j)
        self.ov.selected_joint = j

    # ---- 수동 조종 탭
    def _tab_manual(self, nb):
        t = self._scroll_tab(nb, "수동")
        self.v_manual = tk.BooleanVar(value=False)
        ttk.Checkbutton(t, text="수동 모드: 근육군 활성도를 직접 조종 (제어기 끄고 QWOP처럼!)", variable=self.v_manual,
                        command=self._manual_toggle).pack(anchor="w")
        self.v_side = tk.StringVar(value="both")
        rs = ttk.Frame(t); rs.pack(fill="x")
        for k, lab in (("both", "양쪽"), ("r", "오른쪽만"), ("l", "왼쪽만")):
            ttk.Radiobutton(rs, text=lab, value=k, variable=self.v_side, command=self._manual_apply).pack(side="left")
        self.v_mg = []
        for i, lab in enumerate(self.w.anat.labels):
            v = tk.DoubleVar(value=0.0)
            self.v_mg.append(v)
            self._scale(t, lab, v, 0, 1, 0.05, self._manual_apply, "{:.0%}")
        ttk.Button(t, text="모두 0", command=lambda: [v.set(0) for v in self.v_mg] + [self._manual_apply()]).pack(anchor="w", pady=3)

    def _manual_toggle(self):
        if self.v_manual.get():
            self._manual_apply()
        else:
            self.w.ctrl.manual = None

    def _manual_apply(self):
        if not self.v_manual.get():
            return
        an = self.w.anat
        a = np.zeros(len(an.names))
        side = self.v_side.get()
        for g, v in enumerate(self.v_mg):
            mem = an.members[g]
            if side == "r":
                mem = mem[an.side[mem] == 0]
            elif side == "l":
                mem = mem[an.side[mem] == 1]
            a[mem] = v.get()
        self.w.ctrl.manual = a

    # ---- 포즈 에디터 탭
    def _tab_pose(self, nb):
        t = self._scroll_tab(nb, "포즈")
        ttk.Label(t, text="목표 자세를 슬라이더로 덮어쓰기 (도). 자기만의 동작을 만들어 시험해 보세요.", style="Dim.TLabel").pack(anchor="w")
        self.v_pose_on = tk.BooleanVar(value=False)
        ttk.Checkbutton(t, text="포즈 에디터 목표 사용", variable=self.v_pose_on, command=self._pose_apply).pack(anchor="w")
        self.v_pose = {}
        for k in ALIAS:
            names = ALIAS[k]
            j = self.w.jid[names[0]]
            lo, hi = np.degrees(self.w.m.jnt_range[j])
            v = tk.DoubleVar(value=0.0)
            self.v_pose[k] = v
            self._scale(t, k, v, float(lo), float(hi), 1, self._pose_apply, "{:.0f}°")
        row = ttk.Frame(t); row.pack(fill="x", pady=4)
        ttk.Button(row, text="현재 목표 → 슬라이더", command=self._pose_from_target).pack(side="left")
        ttk.Button(row, text="파이썬 dict 출력", command=self._pose_print).pack(side="left", padx=4)

    def _pose_apply(self):
        if not self.v_pose_on.get():
            self.w.set_pose_override(None)
            return
        q = self.w.frames_q[0].copy() if self.w.frames_q else self.w.stand_qpos.copy()
        for k, v in self.v_pose.items():
            for nm in ALIAS[k]:
                j = self.w.jid[nm]
                q[self.w.m.jnt_qposadr[j]] = np.radians(v.get())
        self.w.set_pose_override(q)                # 결합 관절 + 두 발이면 발바닥 평평·무게중심 발 중앙 보정

    def _pose_from_target(self):
        for k, v in self.v_pose.items():
            j = self.w.jid[ALIAS[k][0]]
            v.set(round(float(np.degrees(self.w.ctrl.q_target[self.w.m.jnt_qposadr[j]])), 1))
        self._pose_apply()

    def _pose_print(self):
        s = "P(" + ", ".join(f"{k}={v.get():.0f}" for k, v in self.v_pose.items() if abs(v.get()) > 0.5) + ")"
        self.w.log("포즈: " + s)
        self.root.clipboard_clear()
        self.root.clipboard_append(s)

    # ---- 로그 탭
    def _tab_log(self, nb):
        t = ttk.Frame(nb, padding=6)
        nb.add(t, text="로그")
        row = ttk.Frame(t); row.pack(fill="x")
        self.btn_rec = ttk.Button(row, text="⏺ CSV 기록 시작", command=self._rec)
        self.btn_rec.pack(side="left")
        ttk.Button(row, text="출력 폴더 열기", command=self._open_out).pack(side="left", padx=4)
        self.txt_log = tk.Text(t, height=40, bg="#15161a", fg=FG, font=("Consolas", 9), relief="flat")
        self.txt_log.pack(fill="both", expand=True, pady=3)
        self._log_n = 0

    def _rec(self):
        if self.rec.writer:
            p, n = self.rec.stop()
            self.btn_rec.configure(text="⏺ CSV 기록 시작")
            self.w.log(f"기록 저장: {p} ({n}행)")
        else:
            p = self.rec.start()
            self.btn_rec.configure(text="⏹ 기록 중지")
            self.w.log(f"기록 시작: {p}")

    def _open_out(self):
        import os
        import subprocess
        os.makedirs(debugtools.OUT_DIR, exist_ok=True)
        subprocess.Popen(["explorer", debugtools.OUT_DIR])

    # ------------------------------------------------------------------ 액션
    def start_selected(self):
        sel = self.tv.selection()
        key = sel[0] if sel else self.w.act.key
        a = next(x for x in ACTIVITIES if x.key == key)
        if not self.w.unlocked(a) and not self.w.phys.god_mode:
            messagebox.showinfo("잠김", f"먼저 '{a.unlock}' 기술을 성공하세요. (디버그: 갓 모드로 우회 가능)")
            return
        with self.viewer.lock():
            self.w.start(key)
        self._pose_apply()

    def toggle_pause(self):
        self.w.paused = not self.w.paused

    def rest(self):
        with self.viewer.lock():
            dg, dfat = self.w.rest()
        self._fill_activities()
        an = self.w.anat
        gm = an.group_mean(dg)
        top = np.argsort(-gm)[:5]
        msg = "\n".join(f"{an.labels[i]}: {gm[i]*100:+.1f}%" for i in top if gm[i] > 0.0005)
        sore = an.group_mean(self.w.phys.soreness)
        s_txt = ", ".join(an.labels[i] for i in np.argsort(-sore)[:3] if sore[i] > 0.05)
        messagebox.showinfo(self.w.phys.clock_str(),
                            "하룻밤 자고 일어났습니다.\n\n" + (msg or "성장할 만큼의 자극이 없었어요.")
                            + f"\n\n체지방 {dfat*1000:+.0f} g" + (f"\n근육통: {s_txt}" if s_txt else ""))

    def _load(self):
        with self.viewer.lock():
            ok = self.w.phys.load()
        self.w.log("불러오기 " + ("성공" if ok else "실패 (세이브 없음)"))
        self._fill_activities()

    def _reset_progress(self):
        if messagebox.askyesno("처음부터", "모든 근육 성장과 기록을 초기화할까요?"):
            with self.viewer.lock():
                self.w.phys.reset()
            self._fill_activities()

    def _bind_keys(self):
        r = self.root
        r.bind("<space>", lambda e: self.toggle_pause())
        r.bind("<Return>", lambda e: self.start_selected())
        r.bind("<period>", lambda e: self.w.single_step(self.w.ctrl_every))
        r.bind("g", lambda e: self._toggle_show("ghost"))
        r.bind("c", lambda e: self._toggle_show("com"))

    def _toggle_show(self, k):
        self.ov.show[k] = not self.ov.show[k]
        if k in self.v_show:
            self.v_show[k].set(self.ov.show[k])

    def _viewer_key(self, key):
        # 뷰어 창 키: F5 = 다시 시작, F6 = 일시정지, F7 = 고스트
        if key == 294:
            self.root.after(0, self.start_selected)
        elif key == 295:
            self.w.paused = not self.w.paused
        elif key == 296:
            self.ov.show["ghost"] = not self.ov.show["ghost"]

    def quit(self):
        try:
            self.w.phys.save()
            self.rec.stop()
            self.viewer.close()
        finally:
            self.root.destroy()

    # ------------------------------------------------------------------ 루프
    def _tick(self):
        if not self.viewer.is_running():
            self.quit()
            return
        now = time.perf_counter()
        dt = now - self.last
        self.last = now
        w = self.w
        with self.viewer.lock():
            w.step_frame(dt)
            if self.rec.writer and not w.paused:
                self.rec.tick()
            self.ov.color_muscles()
            self.ov.cam = self.viewer.cam
            self.ov.draw(self.viewer.user_scn)
            if self.v_track.get():
                com = w.d.subtree_com[w.gm.root_body]
                self.viewer.cam.lookat[:] = 0.9 * self.viewer.cam.lookat + 0.1 * com
            self._hud()
        self.viewer.sync()
        self.frame += 1
        if self.frame % 6 == 0:
            self._update_panel()
        self.root.after(1, self._tick)

    def _hud(self):
        w = self.w
        a = w.act
        if a.kind == "skill":
            main = f"{a.key.upper()}  hold {w.hold_time:4.1f}/{a.hold:.0f}s  best {w.best_hold:.1f}s"
        else:
            main = f"{a.key.upper()}  reps {w.reps}"
        st = {"버티는 중": "HOLDING", "좋음": "GOOD", "균형 상실": "LOST BALANCE", "자세 무너짐": "FORM BREAK",
              "힘 부족/자세 오차": "TOO WEAK / FORM", "관절 한계에 기댐": "CHEATING ON JOINT LIMIT"}.get(w.status, w.status)
        res = {"성공": "*** SUCCESS ***", "보조 성공": "assisted (not recorded)", "악력 실패": "GRIP FAILED"}.get(w.result, "")
        left = f"{main}\n{st}  err {w.pose_err:4.1f} deg  hand {w.hand_err:4.1f}\n{res}"
        sat = int((w.ctrl.a >= w.ctrl.amax - 1e-3).sum())
        right = (f"HR {w.h.hr:.0f}  BP {w.h.ans.sys:.0f}/{w.h.ans.dia:.0f}  core {w.h.T_core:.1f}C  water {-w.h.dehydration_pct():+.1f}%\n"
                 f"SNS {w.h.ans.S:.2f} PNS {w.h.ans.P:.2f}  glucose {w.h.ans.G:.1f}  full {w.h.fullness():.0%}\n"
                 f"day {w.phys.day} {int(w.phys.clock_h % 24):02d}h  {w.gm.total_mass:.1f}kg  assist {w.assist:.0%}\nmean act {w.ctrl.a.mean():.2f}  saturated {sat}\n"
                 f"sim x{w.rt_factor:.2f}  {'PAUSED' if w.paused else ''}")
        self.viewer.set_texts([(mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT, left, ""),
                               (None, mujoco.mjtGridPos.mjGRID_TOPRIGHT, right, "")])

    def _update_panel(self):
        w = self.w
        a = w.act
        self.lbl_day.configure(text=f"{w.phys.clock_str()}  {w.body.total_kg - w.body.load_kg:.1f}kg")
        if a.kind == "skill":
            self.lbl_act.configure(text=f"{a.name}  —  {w.hold_time:.1f} / {a.hold:.0f}초  (최고 {w.best_hold:.1f}초)")
            frac = min(1, w.hold_time / a.hold)
        else:
            self.lbl_act.configure(text=f"{a.name}  —  {w.reps}회")
            frac = float(np.clip(w.progress, 0, 1))
        col = "#4cd964" if w.status in ("좋음", "버티는 중") else ACC
        self.lbl_state.configure(text=f"상태: {w.status}   {w.result}   자세 오차 {w.pose_err:.1f}° (몸 방향 {w.body_err:.0f}°, 손 {w.hand_err:.0f}°)   "
                                      f"악력 " + " ".join(f"{s[-1]}:{w.grip_load.get(s,0):.0f}/{w.grip_cap.get(s,0):.0f}N"
                                                         for s in w.active_supports if s in w.grip_load))
        self.bar.delete("all")
        W = self.bar.winfo_width() or 500
        self.bar.create_rectangle(0, 0, W * frac, 14, fill=col, outline="")
        tab = self.nb.tab(self.nb.select(), "text")
        if tab == "생활":
            self._update_life()
        if tab == "생체":
            self._update_vitals()
        if tab == "순환" and self.frame % 3 == 0:
            self._update_circ()
        if tab == "관절" and self.frame % 6 == 0:
            self._update_joints()
        if self.frame % 20 == 0:
            self._update_lab()
        if tab == "몸" and self.frame % 18 == 0:
            self._update_bodymass()
        if tab == "훈련" and self.frame % 60 == 0:
            self._fill_activities()
        if tab == "근육":
            self._draw_muscles()
        if tab == "물리":
            c = w.ctrl
            self.lbl_prof.configure(text=(
                f"물리+제어 {w.step_ms:6.1f} ms/프레임   실시간 배율 x{w.rt_factor:.2f}\n"
                f"QP 풀이 {c.solve_ms:5.2f} ms  반복 {c.as_iters_used:3d}  관절잔차 {c.fit_rel:.4f}\n"
                f"nefc {w.d.nefc}  ncon {w.d.ncon}  지지 {','.join(w.active_supports) or '-'}\n"
                f"균형 오프셋 {w.balance_offset[0]*100:+.1f},{w.balance_offset[1]*100:+.1f} cm   "
                f"압력중심비 " + " ".join(f"{k}:{v:.2f}" for k, v in w.balance_ratio.items()) + "\n"
                f"관절 한계 반력 {w.limit_load:.0f} Nm ({w.limit_joint or '-'}) / 허용 {w.limit_max:.0f}\n"
                f"최대 부족 {c.dof_name(int(np.argmax(np.abs(c.deficit))))} {np.abs(c.deficit).max():.0f} Nm   "
                f"근육 일 {w.session_work:.0f} J"))
            self._draw_graph()
        if tab == "검사":
            with self.viewer.lock():
                if self.ov.selected_muscle >= 0:
                    self._set_text(self.txt_mus, debugtools.muscle_report(w, self.ov.selected_muscle))
                if self.ov.selected_joint >= 0:
                    self._set_text(self.txt_jnt, debugtools.joint_report(w, self.ov.selected_joint))
        if len(w.events) != self._log_n or (w.events and self._log_n == w.events.maxlen):
            self._set_text(self.txt_log, "\n".join(reversed(w.events)))
            self._log_n = len(w.events)

    def _set_text(self, widget, s):
        widget.delete("1.0", "end")
        widget.insert("1.0", s)

    def _draw_graph(self):
        g = self.graph
        g.delete("all")
        h = list(self.w.history)[-300:]
        if len(h) < 2:
            return
        W = g.winfo_width() or 500
        H = 150
        series = [("err", 60, "#ff5a4f", "자세오차(°/60)"), ("act", 1, "#52c7ff", "평균활성"), ("maxact", 1, "#2f7fb0", "최대활성"),
                  ("fat", 0.6, "#e9b13a", "피로"), ("solve", 20, "#b07bff", "QP ms/20")]
        for k, sc, col, lab in series:
            pts = []
            for i, r in enumerate(h):
                pts += [i * W / (len(h) - 1), H - 4 - (H - 8) * min(1, r[k] / sc)]
            g.create_line(*pts, fill=col)
        for i, (_, _, col, lab) in enumerate(series):
            g.create_text(6 + i * 100, 8, text=lab, anchor="w", fill=col, font=("Malgun Gothic", 8))

    def run(self):
        self.root.mainloop()


def main():
    App().run()
