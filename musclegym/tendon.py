"""탄성 힘줄 (근섬유 길이를 상태로 적분).

MuJoCo 근육은 강체 힘줄: 근섬유 길이 = 근육-힘줄 길이 − 고정 힘줄 길이. 실제 힘줄은 힘을 받으면 늘어나(최대 근력에서 ~3.3 %)
근섬유는 그만큼 짧고 느리게 움직임 → 신장-단축 주기에서 힘줄이 에너지를 저장했다 돌려주고, 근섬유는 등척성에 가깝게 일함.

모델:
  힘줄 기준 길이 l_ts = MuJoCo 가 암묵적으로 쓰는 강체 힘줄 길이 (lengthrange[0] − range[0]·L0). 다리 근육은 OpenSim 값과 맞음
  (가자미근 0.28, 내측 비복근 0.37, 전경골근 0.24, 반막양근 0.29 m). l_ts < 2 cm 인 근육은 강체 그대로.
  힘줄 힘 f_t(ε): Thelen 2003 (ε₀ = 0.033 에서 최대 근력, 발끝 구간 지수 → 직선).
  근섬유 힘 = F0·(a·FL·FV + FP) + 감쇠 β·F0·V (Millard 2013 감쇠 평형 모델: 활성 0 에서도 해가 하나).
  매 물리 스텝 음해법(implicit Euler)으로 f_t(ε(x)) = 근섬유 힘(x, (x − x_prev)/dt) 을 근섬유 정규 길이 x 에 대해 뉴턴 풀이.

물리 연결: MuJoCo 는 여전히 강체 힘줄 힘을 계산하므로 차이(참 힘 − MuJoCo 힘)를 모멘트암으로 관절 힘(qfrc_applied)에 더함.
제어기·대사·관절 부하는 muscle_gain_vec 훅으로 근섬유 상태의 FL·FV·수동력을 봄 (같은 힘).
"""
from __future__ import annotations

import mujoco
import numpy as np

from .muscle_curves import MINVAL, TENDON_HOOK, muscle_curves

EPS0 = 0.033                 # 최대 근력에서 힘줄 변형률 (Zajac 1989; Thelen 2003)
F_TOE, K_TOE = 0.333, 3.0
EPS_TOE = 0.609 * EPS0
K_LIN = 1.712 / EPS0
BETA = 0.1                   # 근섬유 감쇠 (F0 / 정규 속도)
MIN_LTS = 0.02               # 이보다 짧은 힘줄은 강체


def tendon_force(eps):
    """힘줄 힘 / F0 (Thelen 2003)."""
    e = np.maximum(eps, 0.0)
    toe = F_TOE / (np.exp(K_TOE) - 1.0) * (np.exp(K_TOE * e / EPS_TOE) - 1.0)
    lin = K_LIN * (e - EPS_TOE) + F_TOE
    return np.where(e <= EPS_TOE, toe, lin)


class ElasticTendon:
    def __init__(self, m: mujoco.MjModel, mus: np.ndarray, actadr: np.ndarray):
        self.m, self.mus, self.actadr = m, np.asarray(mus), np.asarray(actadr)
        self.x = None                 # 근섬유 정규 길이 (강체 근육은 MuJoCo 값)
        self.d_id = None
        self.F = np.zeros(len(mus))   # 참 근육-힘줄 힘 (당김, N)
        self.v = np.zeros(len(mus))   # 근섬유 속도 m/s (+ 늘어남)
        self.qcorr = None             # 관절 힘 보정 (qfrc_applied 에 들어 있는 몫)
        self._cache = None
        self._R = None
        self.min_ratio = 0.0          # 힘줄/근섬유 길이 비가 이보다 작으면 강체 (실험용)
        self.beta = BETA

    # ------------------------------------------------------------------
    def _geom(self):
        m, i = self.m, self.mus
        prm, lr = m.actuator_gainprm[i], m.actuator_lengthrange[i]
        L0 = (lr[:, 1] - lr[:, 0]) / np.maximum(MINVAL, prm[:, 1] - prm[:, 0])
        rng0 = prm[:, 0]
        lts = lr[:, 0] - rng0 * L0
        F0 = prm[:, 2].copy()
        neg = F0 < 0
        if neg.any():
            F0[neg] = prm[neg, 3] / np.maximum(MINVAL, m.actuator_acc0[i][neg])
        return L0, rng0, lr[:, 0], lts, F0, prm[:, 6]

    def reset(self):
        self.x = None
        self._cache = None

    def ready(self, d) -> bool:
        return self.x is not None and id(d) == self.d_id

    def _fiber(self, idx, x, xp, dt, a, L0, rng0, lr0, vmax, F0):
        """근섬유 정규 길이 x 에서의 근섬유 힘(당김 N)과 곡선."""
        leq = lr0 + (x - rng0) * L0                      # 그 근섬유 길이에 해당하는 강체 근육-힘줄 길이
        v = (x - xp) * L0 / dt
        g, FL, FV, b = muscle_curves(self.m, idx, leq, v)
        Vn = v / np.maximum(MINVAL, L0 * vmax)
        Fm = -(g * a + b) + self.beta * F0 * Vn
        return Fm, g, FL, FV, b, v, Vn

    def step(self, d, dt: float):
        """한 물리 스텝: 근섬유 상태 갱신 + 관절 힘 보정을 qfrc_applied 에 (직전 보정은 빼고)."""
        m = self.m
        L0, rng0, lr0, lts, F0, vmax = self._geom()
        ln = d.actuator_length[self.mus]
        Lr = rng0 + (ln - lr0) / np.maximum(MINVAL, L0)
        a = d.act[self.actadr]
        el = (lts > MIN_LTS) & (lts > self.min_ratio * L0)
        first = self.x is None or self.x.shape != Lr.shape
        if first:
            self.x = Lr.copy()
        self.d_id = id(d)
        x = np.where(el, self.x, Lr)
        e = np.nonzero(el)[0]
        idx = self.mus[e]
        xp = self.x[e]
        args = (L0[e], rng0[e], lr0[e], vmax[e], F0[e])
        dte = 1.0 if first else dt                      # 처음: 준정적 평형에서 출발
        xe = x[e].copy()
        if first:
            xe = Lr[e] - 0.5 * EPS0 * lts[e] / L0[e] * np.clip(a[e], 0, 1)
            xp = xe.copy()

        def res(xx):
            Fm = self._fiber(idx, xx, xp, dte, a[e], *args)[0]
            eps = (Lr[e] - xx) * L0[e] / lts[e]
            return F0[e] * tendon_force(eps) - Fm
        lo = Lr[e] - 0.15 * lts[e] / L0[e]               # 힘줄 15 % 이상 늘어나지 않음
        hi = Lr[e] + 0.5
        for _ in range(6 if first else 4):
            r = res(xe)
            h = 1e-5
            dr = (res(xe + h) - r) / h
            dr = np.where(dr < -1e-6, dr, -1e-6)
            xe = np.clip(xe - np.clip(r / dr, -0.05, 0.05), lo, hi)
        Fm, g, FL, FV, b, v, Vn = self._fiber(idx, xe, xp, dte, a[e], *args)
        eps = (Lr[e] - xe) * L0[e] / lts[e]
        Ft = F0[e] * tendon_force(eps)
        if first:
            v[:] = 0.0
            Vn[:] = 0.0
        # 강체 근육 + MuJoCo 가 이번 스텝에 낼 강체 힘
        gr, FLr, FVr, br = muscle_curves(m, self.mus, ln, d.actuator_velocity[self.mus])
        F_mj = -(gr * a + br)
        F = F_mj.copy()
        F[e] = Ft
        self.x[:] = Lr
        self.x[e] = xe
        self.F = F
        self.v = d.actuator_velocity[self.mus].copy()
        self.v[e] = v
        # 제어기·대사용 곡선 (근섬유 상태; 감쇠는 수동 항에)
        G, FLc, FVc, B = gr.copy(), FLr.copy(), FVr.copy(), br.copy()
        G[e], FLc[e], FVc[e] = g, FL, FV
        B[e] = b - self.beta * F0[e] * Vn
        self._cache = (G, FLc, FVc, B)
        # 관절 힘 보정 = 모멘트암ᵀ · (참 힘 − MuJoCo 힘)   (actuator_force 부호: 당김 음수)
        if self._R is None or self._R.shape != (m.nu, m.nv):
            self._R = np.zeros((m.nu, m.nv))
        mujoco.mju_sparse2dense(self._R, d.actuator_moment, d.moment_rownnz, d.moment_rowadr, d.moment_colind)
        q = self._R[self.mus].T @ (-(F - F_mj))
        if self.qcorr is None or self.qcorr.shape != q.shape:
            self.qcorr = np.zeros_like(q)
        d.qfrc_applied += q - self.qcorr
        self.qcorr[:] = q
        TENDON_HOOK[id(m)] = self

    def remove(self, d):
        """보정을 빼고 훅 해제 (강체로 돌아감)."""
        if self.qcorr is not None and id(d) == self.d_id:
            d.qfrc_applied -= self.qcorr
            self.qcorr[:] = 0.0
        TENDON_HOOK.pop(id(self.m), None)
        self.reset()

    def gain_vec(self, m, d, idx):
        G, FL, FV, B = self._cache
        if len(idx) == len(self.mus) and np.array_equal(idx, self.mus):
            return G, FL, FV, B
        return muscle_curves(m, idx, d.actuator_length[idx], d.actuator_velocity[idx])
