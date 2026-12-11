"""자전거 에르고미터 — 크랭크(플라이휠 관성) + 페달, 발(발볼)은 페달에 볼 구속, 엉덩이는 안장, 손은 핸들.

[구조]  크랭크는 MuJoCo 경첩 관절(근육이 직접 못 움직임). 다리가 페달을 밀어 돌림 — 제어기는 발-페달 구속을
  '상대 야코비안'(발 − 페달)으로 계획에 넣고, 크랭크 가속도는 물리가 정함 (출렁임·루트처럼 자유 자유도).
[목표 자세]  크랭크 각도별 다리 관절(고관절·무릎·발목)을 역기구학으로 미리 표로 만듦 (발볼이 페달 위,
  발목은 중립 쪽으로 정규화). 목표 크랭크 각도는 케이던스로 시간에 따라 진행 → 다리가 목표를 쫓으며 페달을 밈.
[저항]  일정 토크 브레이크 (모나크식 마찰 벨트와 같은 꼴): τ = 목표 파워 / 목표 각속도. 기계 파워 = τ·ω.
[측정]  케이던스, 기계 파워(브레이크가 흡수), 회전 수(= 반복 수), 대사 파워 대비 총효율 (사람 ~18–23 %).
"""
from __future__ import annotations

import mujoco
import numpy as np

LEG = ("hip_flexion", "knee_angle", "ankle_angle", "hip_adduction", "hip_rotation", "subtalar_angle")


class Bike:
    def __init__(self, cadence_rpm: float = 70.0, power_W: float = 75.0):
        self.cadence_rpm = cadence_rpm
        self.power_W = power_W
        self.r = 0.17                      # 크랭크 길이 m (표준 170 mm)
        self.offset0 = np.array([0.0, -0.20, -0.64])  # 고관절 중심 → 크랭크 축 (앞쪽·아래), 안장 높이에 해당 (saddle_fit 이 끄면 그대로 씀)
        self.offset = self.offset0.copy()             # 기법 최적화가 안장 높이·앞뒤를 바꿈 (technique.py): offset − offset0 만큼 더함
        # 안장 맞춤 (몸 치수에서): 크랭크 축은 고관절에서 시트 튜브 각(seat_angle, 로드 기하 72–74°) 선 위,
        # 거리는 아래 사점 무릎 굴곡이 knee_bdc 가 되게 (Holmes 1994: 25–35°; 역기구학 = 발볼이 페달 위, 발목은 선호각).
        # 예전 고정값(고관절–크랭크 0.67 m)은 이 몸에서 아래 사점 무릎 44°·위 사점 121° (안장 낮음).
        # 범위 상단 35° 를 씀: 30° 이하(안장 더 높음)는 아래 사점을 지날 때 거의 편 무릎이 과신전 쪽으로 뒤집혀 고리가 잠김 (알려진 한계)
        self.saddle_fit = True
        self.seat_angle = 73.0
        self.knee_bdc = 35.0
        self.saddle_info = {}
        self.load_ramp = True
        self.theta0 = np.radians(60.0)
        self.kp = 250.0                    # 크랭크 각도·속도 추종 게인 (1/s²) — 앞섬각 0 에서는 속도 항(kd ≈ 32/s)이 케이던스를 잡음
        # 다리는 닫힌 고리(페달 위치가 정해지면 고관절·무릎이 거의 정해짐) → 다리 관절은 약하게, 과제(크랭크)만 세게 추종.
        # 다리를 서 있을 때처럼 세게(kp 150) 잡으면 앞섬각 목표와 구속이 싸워 길항근 동시수축 → 대사 2배, 효율 4 %
        # 격자 탐색: 다리 kp 40·가중치 0.1·크랭크 kp 40·활성도 정규화 1e-3 → 효율 11.5 %, 케이던스 54±2 rpm
        # (다리 kp 25 이하나 크랭크 kp 80 이상은 사점에서 멈춤)
        self.leg_kp = 40.0
        self.ankle_kp = 150.0
        self.knee_min, self.knee_max = 22.0, 130.0   # 역기구학 무릎 부드러운 한계 (관절 범위 0–140°). 예전 116° 는 낮은 안장에서 위 사점 무릎(~121°)을 막아
                                                     # 발목이 30° 안에서 −5 → +34° 로 꺾였음 → 발목·다리 급가속 (무부하 대사 +100 W)
        self.leg_w = 0.1
        # 페달 축: 발볼 안·밖 두 점(간격 2 × ball_half)을 페달에 묶어 발은 페달 축 둘레로만 돎. False 면 예전 구 관절 (점 하나)
        self.pedal_axle = True
        self.ball_half = 0.035             # 발볼 반폭 m (제1·제5 중족골두 간격 ~7 cm)
        self.ik_pos_w = 100.0              # 역기구학 위치 가중 (1/m): 위치는 사실상 등식, 자세 선호는 남는 자유도에서만 (_ik)
        self.lam_a = 1e-3
        self.met_w = 3e-4                  # 대사 비용 최소화 (길항근끼리 일을 주고받는 것 억제) — 무부하 1210 → 626 W (1e-4), 페달 버그 수정 뒤 3e-4 로 610 → 400 W
        # 제어기의 음의 일 비용 (기본 0.3 = 신장열만). 반복 운동에서는 흡수한 일을 다음 주기에 양의 일(×2.5)로 다시 메워야 하므로
        # 실제 한계 비용이 더 큼 ('그림자 가격'). 1.0: 무부하 대사 −30–60 W, 100/150 W 효율 +0.1–0.4 %p (케이던스 55·60·70·75 짝 비교 6/6).
        # 2.0 이상은 무부하에서 사점 정지 (한 스텝 앞만 보는 제어기가 사점 통과 비용을 피함)
        self.ecc_cost = 1.0
        # 안장 반력 정규화 배율 (계획): 안장은 공짜로 체중을 받음 → 페달은 크랭크를 밀 때만 누름. 1 이면 체중이 안장·페달·손에
        # 고르게 나뉘어 무부하에서도 페달을 ~350 N 로 눌러 올라가는 다리의 대퇴사두가 신장 수축 (무부하 대사 900 W)
        self.seat_reg = 0.01
        self.pedal_reg = 0.05              # 페달 반력 정규화 배율: 다리 무게를 페달에 실어 크랭크로 넘김 (1 이면 근육으로 들고 내려 무부하 +150 W)
        self.hand_reg = 20.0               # 핸들 반력 정규화 배율: 손은 가볍게 얹음 (1 이면 팔로 몸통을 버텨 광배근·가슴·회전근개 ~180 W)
        self.ramp_tau = 1.0
        # 앞섬각 = gain × ω_set + kv × (ω_set − ω) + ki × ∫(ω_set − ω), 0.05–lead_max rad.
        # 예전 0.2·0.25·0.9 는 크랭크 속도 피드포워드가 절반(0.5)이라 생긴 브레이크를 앞섬각으로 메우던 값 → 고친 뒤엔 과속(60 → 76 rpm)
        # 앞섬각 0 이 기본 (Neon): 다리 목표를 θ+앞섬각의 역기구학으로 두면 그 차이의 상당 부분이 크랭크 반지름 방향(일 안 함)이라
        # 다리끼리·페달과 싸움. 대신 다리 목표 = 실제 크랭크 각도, 케이던스는 크랭크 속도 항(kd × (ω_set − ω)) + 적분 가속도 피드포워드
        self.lead_gain, self.lead_kv, self.lead_ki, self.lead_max = 0.0, 0.0, 0.0, 0.6
        self.crank_ki = 5.0                # 케이던스 적분 → 크랭크 목표 가속도 (rad/s² per rad/s·s)
        # 발목 궤적(앵클링): 각 다리의 크랭크 각도 φ (0 = 그 페달이 맨 아래) 에서 목표 발목각 = 평균 + 진폭·cos(φ − 위상) °.
        # 기법 최적화가 실제 시뮬레이션 대사로 직접 고름 (직접 슈팅 궤적 최적화). 기본 = 예전 고정 −5°
        self.ankle_mean, self.ankle_amp, self.ankle_phase = -5.0, 0.0, 0.0
        # 한 바퀴 단위 제어 (기본): 크랭크 속도를 매 순간 목표에 붙잡지 않음. 크랭크+다리 고리 방향의 가속도는 계획의 자유 변수
        # (물리가 정함), 근육은 '크랭크를 미는 값'(price) 만큼 보상받으며 밂 → 지렛대가 좋은 내리밟기에서 밀고 사점은 관성(플라이휠)으로 지남.
        # 값은 반 바퀴 평균 케이던스 오차로 PI 조정. 다리 기준 속도는 실제 크랭크 속도로 (고리 밖 오차만 추종).
        # False 면 예전 방식: 크랭크 속도 PD(kd≈32/s)로 매 순간 케이던스를 붙잡음 → 사점에서도 같은 토크를 요구해
        # 계획이 고관절에 ±200 Nm 결손을 허용 (1단계에 대사 비용을 섞어야 했음) → 효율 12 %
        self.cycle_ctrl = True
        # 값 = (브레이크 토크 + 관성 × cad_kp × 속도 오차) / k_price + 적분 (값 공간: 다리 끌림·자세에 따른 차이를 흡수).
        # 속도 = 반 바퀴(목표 케이던스 기준) 이동 평균 — 두 다리가 한 번씩 밟는 구간이라 페달질 출렁임이 빠짐.
        # k_price = 값 1 당 다리가 실제로 내는 평균 크랭크 토크 (Nm, 페달 정규화 단위로 잰 값 ~150–250) — 비례 이득 단위 환산만, 정상 상태는 적분이 맞춤
        self.cad_kp, self.cad_ki = 1.5, 0.6       # 1/s, 1/s²
        self.k_price = 150.0
        self.price_lim = (-1.0, 3.0)
        self.brake_mode = "torque"         # "torque" = 일정 토크 (목표 케이던스에서 목표 파워) / "power" = 일정 파워 (실험실 에르고미터 모드)
        self.table = None
        self.c_rel = None
        # 다리 역기구학 표(5° 간격)를 주기 푸리에 급수(고조파 FOURIER_K 개, 최소제곱)로 맞춰 해석적으로 미분.
        # 구간 선형 표를 h = 1.15° 로 2차 차분하면 격자 안에서는 0, 격자점마다 실제 곡률의 ~4 배 충격 (60 rpm 에서 72 Hz)
        # → 다리 가속도 피드포워드가 충격열이 됨 (Neon B-01). False 면 예전 방식 (비교 실험용)
        self.smooth_ik = True
        self.fourier_k = 8
        self.reset_metrics()

    def reset_metrics(self):
        self.omega = 0.0
        self.om_int = 0.0
        self.P_mech = 0.0
        self.P_avg = 0.0
        self.rev = 0.0
        self.E_mech = 0.0
        self.E_met = 0.0
        self.t = 0.0
        self.om_lp = 0.0
        self.price_i = 0.0
        self.price = 0.0
        self.hist = []                     # (t, 크랭크 각) — 반 바퀴 이동 평균 속도

    # ------------------------------------------------------------------ 준비
    def _hip_center(self, w, d):
        return 0.5 * (d.xpos[w.gm.body("femur_r")] + d.xpos[w.gm.body("femur_l")])

    def _pedal_pos(self, c, side, th, px):
        """크랭크 축 c 기준 페달 위치 (경첩 x 축 회전, θ 증가 = 앞으로 밟기). 오른쪽은 θ=0 에서 맨 아래."""
        s = 1.0 if side == "r" else -1.0
        return np.array([px, c[1] + s * self.r * np.sin(th), c[2] - s * self.r * np.cos(th)])

    def _ik(self, w, q, s, tgt, a_pref, x):
        """한 다리 역기구학: 발볼(발가락 몸 원점)을 tgt 에. 변수 = (고관절 굴곡, 무릎, 발목, 고관절 내전).
        위치는 사실상 등식(가중 ik_pos_w — 1 mm 가 발목 선호 2 rad 와 같음), 선호(발목 a_pref·내전 0·무릎 범위)는 남는 자유도에서만.
        예전엔 위치 오차(m)와 선호(rad)를 같은 무게로 섞어 목표 발이 페달에서 옆으로 최대 18 mm 떨어져 있었음 (내전 0° 선호가 끌어당김)
        → 다리 추종이 페달 구속과 계속 싸움."""
        m = w.m
        sd = w.scratch
        adr, rng = self.adr[s], self.rng[s]
        toes = w.gm.body("toes_" + s)
        calcn = w.gm.body("calcn_" + s)

        def res(xx):
            qq = q.copy()
            for a, v in zip(adr, xx):
                qq[a] = v
            qq = w.ctrl.consistent(qq)
            sd.qpos[:] = qq
            mujoco.mj_kinematics(m, sd)
            e = sd.xpos[toes] - tgt                         # 좌우까지 3차원으로 맞춤
            # 페달 축: 발의 좌우 축(axis_local)이 크랭크 축(월드 x)과 나란 — 위치처럼 사실상 등식
            ax = sd.xmat[calcn].reshape(3, 3) @ self.axis_local[s]
            er = self.ik_pos_w * 0.1 * ax[1:3] if self.pedal_axle else np.zeros(2)
            # 발목은 중립(약간 발끝 내림) 선호, 무릎은 knee_max 넘지 않게·knee_min 아래로 펴지 않게
            # → 무릎이 막히면 발목을 써서(앵클링) 페달을 따라감
            return np.concatenate([self.ik_pos_w * e, er, [0.05 * (xx[2] - a_pref), 0.2 * xx[3], 0.05 * xx[4], 0.05 * xx[5],
                                   0.5 * max(0.0, xx[1] - np.radians(self.knee_max)), 0.5 * max(0.0, np.radians(self.knee_min) - xx[1])]])
        nx = len(x)
        for _ in range(30):
            e = res(x)
            if np.abs(e[:3]).max() < 1e-4 * self.ik_pos_w and _ > 2:
                break
            J = np.zeros((len(e), nx))
            for j in range(nx):
                xp = x.copy(); xp[j] += 1e-4
                J[:, j] = (res(xp) - e) / 1e-4
            dx = -np.linalg.solve(J.T @ J + 1e-6 * np.eye(nx), J.T @ e)
            x = x + np.clip(dx, -0.2, 0.2)
            for j in range(nx):
                x[j] = np.clip(x[j], rng[j][0] + 0.02, rng[j][1] - 0.02)
        return x

    def _fit_saddle(self, w, q, hip, x0):
        """고관절 → 크랭크 축 오프셋: 시트 튜브 각 선 위에서 오른발 아래 사점(θ=0) 무릎 굴곡 = knee_bdc 인 거리 (이분법).
        거리가 멀수록 무릎이 펴짐."""
        a = np.radians(self.seat_angle)
        u = np.array([0.0, -np.cos(a), -np.sin(a)])            # 앞(−y)·아래
        a_pref = np.radians(self.ankle_mean + self.ankle_amp * np.cos(-np.radians(self.ankle_phase)))
        kb = np.radians(self.knee_bdc)

        def knee(dist):
            c = hip + dist * u
            x = np.array([1.2, 1.8] + [0.0] * (len(x0) - 2))        # 굽힌 다리에서 시작해 위 사점 → 아래 사점으로 이어 풂 (같은 가지)
            for th in np.radians(np.arange(180.0, -1.0, -30.0)):
                x = self._ik(w, q, "r", self._pedal_pos(c, "r", th, self.px["r"]), a_pref, x)
            return float(x[1])

        lo, hi = 0.55, 0.85
        for _ in range(16):
            mid = 0.5 * (lo + hi)
            if knee(mid) > kb:
                lo = mid
            else:
                hi = mid
        dist = 0.5 * (lo + hi)
        self.saddle_info = dict(dist=dist, knee_bdc=np.degrees(knee(dist)))
        return dist * u

    def setup_pre(self, w, q0):
        """배치 전: 시작 자세의 루트 기준으로 크랭크 위치와 각도별 다리 역기구학 표를 만듦. 다리 관절을 넣은 q 반환."""
        m = w.m
        sd = w.scratch
        sd.qpos[:] = q0
        mujoco.mj_kinematics(m, sd)
        hip = self._hip_center(w, sd)
        root0 = sd.xpos[w.gm.root_body].copy()
        # 페달 좌우 간격: 발 사이 ~24 cm (Q-factor 포함). 서 있을 때 발 간격 그대로면 올라오는 허벅지끼리 부딪힘
        mid_x = float(root0[0])
        self.px = {s: mid_x + (-1 if s == "r" else 1) * max(0.12, abs(float(sd.xpos[w.gm.body("toes_" + s)][0]) - mid_x)) for s in ("r", "l")}
        adr = {s: [m.jnt_qposadr[w.jid[n + "_" + s]] for n in LEG] for s in ("r", "l")}
        rng = {s: [w.body.anat_range[w.jid[n + "_" + s]] for n in LEG] for s in ("r", "l")}
        self.adr, self.rng = adr, rng
        self.dadr = {s: [m.jnt_dofadr[w.jid[n + "_" + s]] for n in LEG] for s in ("r", "l")}
        q = q0.copy()
        x0 = {s: np.array([q[a] for a in adr[s]]) for s in ("r", "l")}
        for s in ("r", "l"):
            if np.allclose(x0[s][:3], 0):
                x0[s] = np.array([0.6, 0.9, 0.0, 0.0, 0.0, 0.0])
        # 발 좌우 축 (종골 좌표) = 시작 자세(선 자세 발)에서 월드 x 방향 — 서 있을 때의 발끝 벌림 그대로 페달에 올림
        self.axis_local = {s: sd.xmat[w.gm.body("calcn_" + s)].reshape(3, 3).T @ np.array([1.0, 0.0, 0.0]) for s in ("r", "l")}
        base = self._fit_saddle(w, q, hip, x0["r"]) if self.saddle_fit else self.offset0
        c = hip + base + (self.offset - self.offset0)          # 기법 최적화의 안장 조정은 맞춘 위치 위에 더함
        self.c_rel = c - root0
        self.c0x = float(c[0])            # 이 순간의 크랭크 x — 페달 위치는 크랭크 기준으로 저장해야 배치(루트를 x=0 으로 옮김) 뒤에도 맞음
        ths = np.radians(np.arange(0, 360, 5))
        table = {s: np.zeros((len(ths), len(LEG))) for s in ("r", "l")}
        for s in ("r", "l"):
            x = x0[s].copy()
            for k, th in enumerate(list(ths) + list(ths)):       # 두 바퀴: 첫 바퀴는 수렴용 웜업
                tgt = self._pedal_pos(c, s, th, self.px[s])
                phi = th + (0.0 if s == "r" else np.pi)
                a_pref = np.radians(self.ankle_mean + self.ankle_amp * np.cos(phi - np.radians(self.ankle_phase)))
                x = self._ik(w, q, s, tgt, a_pref, x)
                if k >= len(ths):
                    table[s][k - len(ths)] = x
        self.ths = ths
        self.table = table
        # 푸리에 적합: q(θ) = a0 + Σ_k (a_k cos kθ + b_k sin kθ)
        K = self.fourier_k
        ks = np.arange(1, K + 1)
        B = np.hstack([np.ones((len(ths), 1)), np.cos(np.outer(ths, ks)), np.sin(np.outer(ths, ks))])
        self.fcoef = {s_: np.linalg.lstsq(B, table[s_], rcond=None)[0] for s_ in ("r", "l")}     # (1+2K) x 4
        self.fit_err = max(float(np.abs(B @ self.fcoef[s_] - table[s_]).max()) for s_ in ("r", "l"))
        return self.legs(q0, self.theta0)

    def _fourier(self, th, order=0):
        """다리 관절 (측별 4개) 의 θ 에 대한 order 차 도함수."""
        K = self.fourier_k
        ks = np.arange(1, K + 1)
        c, s_ = np.cos(ks * th), np.sin(ks * th)
        if order == 0:
            row = np.concatenate([[1.0], c, s_])
        elif order == 1:
            row = np.concatenate([[0.0], -ks * s_, ks * c])
        else:
            row = np.concatenate([[0.0], -ks ** 2 * c, -ks ** 2 * s_])
        return {side: row @ self.fcoef[side] for side in ("r", "l")}

    def legs(self, q, th):
        """크랭크 각도 th 의 다리 관절을 표에서 보간해 넣은 q."""
        q = q.copy()
        if self.smooth_ik and getattr(self, "fcoef", None) is not None:
            v = self._fourier(th)
            for s in ("r", "l"):
                q[self.adr[s]] = v[s]
            return q
        n = len(self.ths)
        u = (th % (2 * np.pi)) / (2 * np.pi) * n
        i = int(u) % n
        f = u - int(u)
        for s in ("r", "l"):
            a, b = self.table[s][i], self.table[s][(i + 1) % n]
            for adr, va, vb in zip(self.adr[s], a, b):
                q[adr] = (1 - f) * va + f * vb
        return q

    def setup_post(self, w):
        """배치 후: 크랭크를 실제 위치에 놓고, 페달 위치를 발 간격에 맞추고, 발-페달 구속 켬."""
        m, d, g = w.m, w.d, w.gm
        c = d.xpos[g.root_body] + self.c_rel
        m.body_pos[g.bike_crank] = c
        for s in ("r", "l"):
            # 크랭크 기준 페달 x (예전 버그: 절대 x 에서 배치 뒤 크랭크 x 를 빼서, 몸이 2.5 cm 옆에 있던 만큼 두 페달이 한쪽으로 밀림
            #  → 오른발이 시작부터 페달에서 3.4 cm 떨어지고 두 다리가 고관절 회전 ±15–28° 로 비틀린 채 서로 싸움)
            m.body_pos[g.bike_pedal[s]] = [self.px[s] - self.c0x, 0.0, -self.r if s == "r" else self.r]
        d.qpos[m.jnt_qposadr[w.jid["bike_crank"]]] = self.theta0
        d.qvel[g.bike_dof] = 0.0
        mujoco.mj_forward(m, d)
        for s in ("r", "l"):
            for e, k in zip(self.pedal_points(w, s), (g.pedal_eq[s], g.pedal_eq2[s])):
                m.eq_data[k, 0:6] = 0.0
                m.eq_data[k, 0:3] = e[0]           # 발 좌표계 점 (발볼 MTP ± 좌우 반폭)
                m.eq_data[k, 3:6] = e[1]           # 페달 좌표계 점 (페달 축 위, 페달 x 축 = 크랭크 축)
                d.eq_active[k] = 1
            if not self.pedal_axle:
                d.eq_active[g.pedal_eq2[s]] = 0
        mujoco.mj_forward(m, d)
        self.reset_metrics()

    def pedal_points(self, w, s):
        """발-페달 구속 점 [(발 좌표, 페달 좌표)] 두 개: 발볼(MTP) 점에서 발 좌우 축으로 ∓ball_half.
        pedal_axle 이 꺼져 있으면 둘 다 발볼 점 (두 번째 구속은 꺼짐)."""
        ball = w.m.body_pos[w.gm.body("toes_" + s)].copy()
        h = self.ball_half if self.pedal_axle else 0.0
        a = self.axis_local[s] / np.linalg.norm(self.axis_local[s])
        return [(ball - h * a, np.array([-h, 0.0, 0.0])), (ball + h * a, np.array([h, 0.0, 0.0]))]

    def shutdown(self, w):
        m, d, g = w.m, w.d, w.gm
        for s in ("r", "l"):
            d.eq_active[g.pedal_eq[s]] = 0
            d.eq_active[g.pedal_eq2[s]] = 0
        m.body_pos[g.bike_crank] = [0, 0, -3]
        d.qfrc_applied[g.bike_dof] = 0.0

    # ------------------------------------------------------------------ 진행
    @property
    def omega_set(self):
        return self.cadence_rpm * 2 * np.pi / 60

    def theta_target(self, t):
        """부드러운 출발: 목표 각속도에 τ 로 접근."""
        tau = self.ramp_tau
        return self.theta0 + self.omega_set * (t - tau * (1 - np.exp(-t / tau)))

    def crank_angle(self, w):
        return float(w.d.qpos[w.m.jnt_qposadr[w.jid["bike_crank"]]])

    def lead(self, w):
        """다리 목표는 '지금 페달 위치 + 앞섬각'. 실제 사람도 페달이 있는 곳에서 앞으로 밀어냄.
        앞섬각 = 목표 각속도로 0.2초 + 속도가 모자라면 더 (출발·사점 통과), 0.1–0.9 rad."""
        om = float(w.d.qvel[w.gm.bike_dof])
        ramp = 1 - np.exp(-self.t / self.ramp_tau)
        om_set = self.omega_set * ramp
        return float(np.clip(self.lead_gain * om_set + self.lead_kv * (om_set - om) + self.lead_ki * self.om_int, 0.0, self.lead_max)), om_set

    def target(self, w, t):
        ld, _ = self.lead(w)
        th = self.crank_angle(w) + ld
        q = self.legs(w.frames_q[0], th)
        q[w.m.jnt_qposadr[w.jid["bike_crank"]]] = th
        return q

    def free_dir(self, w):
        """크랭크+다리 고리 방향 (전체 자유도): 크랭크 1 rad/s² 일 때 다리 관절 가속 = 역기구학 표의 dq/dθ.
        반환 (t, 고칠 수 있는 자유도 = 다리 관절)."""
        t = np.zeros(w.m.nv)
        t[w.gm.bike_dof] = 1.0
        d1 = self._fourier(self.crank_angle(w), 1)
        for s in ("r", "l"):
            t[self.dadr[s]] = d1[s]
        return t, self.dadr["r"] + self.dadr["l"]

    def ref_derivs(self, w):
        """다리 관절 기준 속도·가속도 = (표의 크랭크 각도 미분) × 목표 각속도."""
        ld, om_set = self.lead(w)
        th = self.crank_angle(w) + ld
        q0 = w.frames_q[0]
        qa = w.m.jnt_qposadr[w.jid["bike_crank"]]
        alpha = self.crank_ki * self.om_int           # 크랭크 목표 가속도: 부하에서 처지는 케이던스 보정 (적분)
        if self.cycle_ctrl:
            # 다리는 실제 크랭크 속도로 고리를 따라감 (고리 위 가속은 자유 방향이 정함)
            om_set = float(w.d.qvel[w.gm.bike_dof])
            alpha = 0.0
        if self.smooth_ik and getattr(self, "fcoef", None) is not None:
            # 연쇄 법칙: q̇ = q'(θ)·ω,  q̈ = q''(θ)·ω² + q'(θ)·α  (ω = 목표 각속도 — 다리 속도 오차가 케이던스를 밀어 줌)
            vq = np.zeros_like(q0)
            aq = np.zeros_like(q0)
            d1, d2 = self._fourier(th, 1), self._fourier(th, 2)
            for s in ("r", "l"):
                vq[self.adr[s]] = d1[s] * om_set
                aq[self.adr[s]] = d2[s] * om_set ** 2 + d1[s] * alpha
        else:
            h = 0.02
            qp, qc, qm = self.legs(q0, th + h), self.legs(q0, th), self.legs(q0, th - h)
            vq = (qp - qm) / (2 * h) * om_set
            aq = (qp - 2 * qc + qm) / (h * h) * om_set ** 2
        vq[qa] = om_set
        aq[qa] = alpha
        return vq, aq

    def brake_torque(self, om):
        """브레이크 토크 크기. torque 모드 = 목표 케이던스에서 목표 파워가 되는 일정 토크.
        power 모드 = 실제 각속도에서 목표 파워 (실험실 에르고미터의 일정 파워 모드; 느려지면 토크가 커짐 — 아주 느릴 때는
        목표 각속도의 절반 기준으로 상한, 출발 때 멈추지 않게)."""
        # 부하는 케이던스 출발 램프와 함께 걸림 (에르고미터 시험은 무부하로 돌리기 시작한 뒤 부하를 검 — 측정은 5 초 뒤부터).
        # 정지 상태에서 일정 파워 모드는 토크가 2 배 (P / 0.5ω) 라, 안장을 문헌 높이로 올리면 아래 사점에서 거의 편 다리를 세게 밀다
        # 무릎이 0° 를 넘어 과신전 쪽으로 뒤집혀 고리가 잠김 (아래 '알려진 한계')
        lr = (1.0 - np.exp(-self.t / self.ramp_tau)) if self.load_ramp else 1.0
        if self.brake_mode == "power":
            return lr * self.power_W / max(abs(om), 0.5 * self.omega_set, 0.5)
        return lr * self.power_W / max(self.omega_set, 0.5)

    def brake(self, w):
        """브레이크 토크 적용. 거꾸로 돌리면 반대 방향."""
        d, g = w.d, w.gm
        om = float(d.qvel[g.bike_dof])
        d.qfrc_applied[g.bike_dof] = -self.brake_torque(om) * np.tanh(om / 0.5)

    def update(self, w, dt):
        d, g = w.d, w.gm
        self.t += dt
        self.omega = float(d.qvel[g.bike_dof])
        tau = self.brake_torque(self.omega)
        self.P_mech = tau * np.tanh(self.omega / 0.5) * self.omega
        ramp = 1 - np.exp(-self.t / self.ramp_tau)
        self.om_int = float(np.clip(self.om_int + (self.omega_set * ramp - self.omega) * dt, -1.0, 2.0))   # 케이던스 적분 (부하에서 처짐 보정)
        k = dt / (dt + 3.0)
        self.P_avg += k * (self.P_mech - self.P_avg)
        if self.cycle_ctrl:
            th_now = float(d.qpos[w.m.jnt_qposadr[w.jid["bike_crank"]]])
            self.hist.append((self.t, th_now))
            Tw = np.pi / max(self.omega_set, 0.5)
            while len(self.hist) > 2 and self.hist[1][0] <= self.t - Tw:
                self.hist.pop(0)
            t0_, th0_ = self.hist[0]
            self.om_lp = (th_now - th0_) / (self.t - t0_) if self.t - t0_ > 1e-3 else self.omega
            om_ref = self.omega_set * ramp
            I = float(w.m.dof_armature[w.gm.bike_dof])
            err = om_ref - self.om_lp
            lo, hi = self.price_lim
            if abs(err) < 0.25 * self.omega_set:          # 출발 가속 중에는 적분 안 함 (적분이 쌓여 넘침)
                self.price_i = float(np.clip(self.price_i + I * self.cad_ki * err / self.k_price * dt, lo, hi))
            tq_ff = self.brake_torque(self.om_lp) + I * self.cad_kp * err
            self.price = float(np.clip(tq_ff / self.k_price + self.price_i, lo, hi))
        th = float(d.qpos[w.m.jnt_qposadr[w.jid["bike_crank"]]])
        self.rev = (th - self.theta0) / (2 * np.pi)
        self.E_mech += self.P_mech * dt
        self.E_met += w.phys.last_met_W * dt if hasattr(w.phys, "last_met_W") else 0.0

    @property
    def cadence(self):
        return self.omega * 60 / (2 * np.pi)

    def efficiency(self):
        return self.E_mech / self.E_met if self.E_met > 1 else 0.0
