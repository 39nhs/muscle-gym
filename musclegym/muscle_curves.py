"""MuJoCo 근육 곡선(힘-길이, 힘-속도, 수동력) 벡터화."""
import mujoco
import numpy as np

MINVAL = 1e-15


def muscle_gain_vec(m: mujoco.MjModel, d: mujoco.MjData, idx: np.ndarray):
    """mju_muscleGain / mju_muscleBias 의 벡터화 버전. (gain, FL, FV, bias) 반환. 음수 = 당기는 힘.
    탄성 힘줄을 켜면 (World.tendon) 근육-힘줄 길이·속도 대신 근섬유 상태로 계산한 값 (제어기·대사가 같은 힘을 봄)."""
    te = TENDON_HOOK.get(id(m))
    if te is not None and te.ready(d):
        return te.gain_vec(m, d, idx)
    return muscle_curves(m, idx, d.actuator_length[idx], d.actuator_velocity[idx])


TENDON_HOOK = {}      # id(MjModel) → ElasticTendon (켜져 있을 때만)


def muscle_curves(m: mujoco.MjModel, idx: np.ndarray, length: np.ndarray, velocity: np.ndarray):
    """근육 곡선: 근육-힘줄 길이·속도(강체 힘줄이면 MuJoCo 와 같음)를 직접 받음. (gain, FL, FV, bias)."""
    prm = m.actuator_gainprm[idx]
    lr = m.actuator_lengthrange[idx]
    rng0, rng1, force, scale = prm[:, 0], prm[:, 1], prm[:, 2].copy(), prm[:, 3]
    lmin, lmax, vmax, fvmax = prm[:, 4], prm[:, 5], prm[:, 6], prm[:, 8]
    neg = force < 0
    if neg.any():
        force[neg] = scale[neg] / np.maximum(MINVAL, m.actuator_acc0[idx][neg])
    L0 = (lr[:, 1] - lr[:, 0]) / np.maximum(MINVAL, rng1 - rng0)
    L = rng0 + (length - lr[:, 0]) / np.maximum(MINVAL, L0)
    V = velocity / np.maximum(MINVAL, L0 * vmax)
    # 힘-길이
    a = 0.5 * (lmin + 1)
    b = 0.5 * (1 + lmax)
    FL = np.zeros_like(L)
    c1 = (L >= lmin) & (L <= a)
    c2 = (L > a) & (L <= 1)
    c3 = (L > 1) & (L <= b)
    c4 = (L > b) & (L <= lmax)
    x = (L - lmin) / np.maximum(MINVAL, a - lmin); FL[c1] = 0.5 * x[c1] ** 2
    x = (1 - L) / np.maximum(MINVAL, 1 - a); FL[c2] = 1 - 0.5 * x[c2] ** 2
    x = (L - 1) / np.maximum(MINVAL, b - 1); FL[c3] = 1 - 0.5 * x[c3] ** 2
    x = (lmax - L) / np.maximum(MINVAL, lmax - b); FL[c4] = 0.5 * x[c4] ** 2
    # 힘-속도
    y = fvmax - 1
    FV = np.where(V <= -1, 0.0,
         np.where(V <= 0, (V + 1) ** 2,
         np.where(V <= y, fvmax - (y - V) ** 2 / np.maximum(MINVAL, y), fvmax)))
    # 수동(passive) 힘 = mju_muscleBias (biasprm 은 gainprm 과 값이 다를 수 있음)
    bp = m.actuator_biasprm[idx]
    bforce = bp[:, 2].copy()
    negb = bforce < 0
    if negb.any():
        bforce[negb] = bp[negb, 3] / np.maximum(MINVAL, m.actuator_acc0[idx][negb])
    bL0 = (lr[:, 1] - lr[:, 0]) / np.maximum(MINVAL, bp[:, 1] - bp[:, 0])
    bLn = bp[:, 0] + (length - lr[:, 0]) / np.maximum(MINVAL, bL0)
    bb_ = 0.5 * (1 + bp[:, 5])
    bb = np.maximum(MINVAL, bb_ - 1)
    FP = np.where(bLn <= 1, 0.0,
         np.where(bLn <= bb_, 0.5 * ((bLn - 1) / bb) ** 2, 0.5 + (bLn - bb_) / bb))
    bias = -bforce * bp[:, 7] * FP
    return -force * FL * FV, FL, FV, bias
