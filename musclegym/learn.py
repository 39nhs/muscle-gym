"""운동 동작 자동 학습 — 진화 전략(ES), numpy 만 사용, 여러 프로세스 병렬.

[모드 1] 자세 탐색 (form):  동작의 키프레임 목표 관절각에 오프셋(±15°)을 더해 '더 좋은 폼'을 찾음.
  실행은 기존 근육 제어기(정적 최적화)가 하고, 학습은 무엇을 목표로 할지만 고름.
  보상 = 성공(유지 시간·반복) − 노력(활성도²) − 관절 부하(체중 배수 초과) − 힘줄 변형률 초과 − 균형 이탈 − 부상
[모드 2] 근육 정책 (policy):  작은 신경망이 운동 신경(근육 416개 흥분도)을 직접 출력.
  자율신경·호르몬·순환 등 의식적으로 조종할 수 없는 신경은 신경망에 넣지 않고 '환경(몸)'으로 둠.
  1) 행동 복제: 기존 제어기를 교사로 삼아 관측→근육 명령을 지도학습 (+ DAgger: 학생이 움직인 상태에 교사 라벨)
  2) 진화 전략으로 보상(자세 추종·노력·관절 부하·균형) 최대화 — 마지막 층만 섭동 (파라미터 효율)
  크기: 관측 ~880 → 256 → 256 → 416  ≈ 0.4 M 파라미터 (0.0004 B).
  병목은 모델 크기가 아니라 시뮬레이션 표본 수(CPU 한 코어 ~수백 스텝/초)라서 이 정도가 적당.

  python -m musclegym.learn form squat --gens 20 --pop 12 --workers 5
  python -m musclegym.learn policy pushup --bc-episodes 12 --gens 30
결과: ~/.muscle_gym/learn/<모드>_<동작>.json (+ 정책은 .npz)
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

OUT_DIR = os.path.join(os.path.expanduser("~"), ".muscle_gym", "learn")
FORM_JOINTS = ["hip_flexion_r", "hip_flexion_l", "knee_angle_r", "knee_angle_l", "ankle_angle_r", "ankle_angle_l",
               "shoulder_elv_r", "shoulder_elv_l", "elbow_flexion_r", "elbow_flexion_l", "L2_L3_FE", "L4_L5_FE"]

_W = None   # 작업 프로세스마다 하나의 World


def _init_worker(save_path):
    global _W
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    import warnings
    warnings.filterwarnings("ignore")
    from .world import World
    _W = World()
    if save_path and os.path.exists(save_path):
        _W.phys.load(save_path)
    _W.phys.no_injury = True


def _reset_state(w):
    w.phys.heal_all()
    w.h.blood.conscious = True


# ------------------------------------------------------------------ 평가 (공통)
def _score(w, T, extra=None):
    J = w.h.joints
    eff = 0.0
    load_pen = 0.0
    strain_pen = 0.0
    bal = 0.0
    n = 0
    err = 0.0
    alive = 0.0
    while w.t_act < T and w.result not in ("부상", "악력 실패") and not w.result.startswith("블랙아웃"):
        w._run_steps(25)
        a = w.d.act[w.ctrl.actadr]
        eff += float((a ** 2).mean())
        load_pen += float(np.maximum(0, J.load - 3.0).sum())
        if J.tendon_strain is not None:
            strain_pen += float(np.maximum(0, J.tendon_strain - 6.0).sum())
        br = max(w.balance_ratio.values()) if w.balance_ratio else 0.0
        bal += max(0.0, br - 1.0)
        err += w.pose_err
        alive += 1
        n += 1
        if extra:
            extra(w)
    n = max(n, 1)
    act = w.act
    progress = (w.reps / max(act.target_reps, 1)) if act.kind != "skill" else w.best_hold / max(act.hold, 1e-3)
    success = 1.0 if w.result in ("성공",) else 0.0
    comp = dict(progress=float(progress), success=success, effort=eff / n, joint=load_pen / n, tendon=strain_pen / n,
                balance=bal / n, pose_err=err / n, time=w.t_act / T, result=w.result)
    R = 3.0 * min(progress, 1.5) + 2.0 * success - 4.0 * comp["effort"] - 0.3 * comp["joint"] - 0.3 * comp["tendon"] \
        - 1.0 * comp["balance"] - 0.01 * comp["pose_err"] + 1.0 * comp["time"]
    comp["R"] = float(R)
    return comp


def _eval_form(args):
    key, offsets_deg, T = args
    w = _W
    _reset_state(w)
    w.start(key)
    apply_form(w, offsets_deg)
    return _score(w, T)


def apply_form(w, offsets_deg):
    import mujoco
    for jn, off in zip(FORM_JOINTS, offsets_deg):
        j = mujoco.mj_name2id(w.m, mujoco.mjtObj.mjOBJ_JOINT, jn)
        if j < 0:
            continue
        lo, hi = w.body.anat_range[j]
        adr = w.m.jnt_qposadr[j]
        for q in w.frames_q:
            q[adr] = float(np.clip(q[adr] + np.radians(off), lo, hi))


# ------------------------------------------------------------------ 신경망 (numpy)
class MLP:
    def __init__(self, sizes, seed=0):
        rng = np.random.default_rng(seed)
        self.W = [rng.normal(0, 1 / np.sqrt(a), (a, b)).astype(np.float32) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b, np.float32) for b in sizes[1:]]
        self.mu = np.zeros(sizes[0], np.float32)
        self.sd = np.ones(sizes[0], np.float32)

    def n_params(self):
        return sum(w.size for w in self.W) + sum(b.size for b in self.b)

    def forward(self, x, cache=False):
        h = (x - self.mu) / self.sd
        hs = [h]
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = h @ W + b
            h = np.tanh(z) if i < len(self.W) - 1 else z
            hs.append(h)
        y = 1 / (1 + np.exp(-h))
        return (y, hs) if cache else y

    def train(self, X, Y, steps=1500, lr=1e-3, batch=256, log=None):
        """행동 복제: 근육 명령(0~1)의 로짓 공간 MSE, Adam."""
        self.mu = X.mean(0).astype(np.float32)
        self.sd = (X.std(0) + 1e-3).astype(np.float32)
        Yl = np.log(np.clip(Y, 1e-3, 1 - 1e-3) / (1 - np.clip(Y, 1e-3, 1 - 1e-3))).astype(np.float32)
        params = self.W + self.b
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        rng = np.random.default_rng(1)
        for t in range(1, steps + 1):
            idx = rng.integers(0, len(X), batch)
            x, yt = X[idx], Yl[idx]
            _, hs = self.forward(x, cache=True)
            g = 2 * (hs[-1] - yt) / len(idx)
            gW, gb = [], []
            for i in range(len(self.W) - 1, -1, -1):
                gW.insert(0, hs[i].T @ g)
                gb.insert(0, g.sum(0))
                if i > 0:
                    g = (g @ self.W[i].T) * (1 - hs[i] ** 2)
            for k, (p, gp) in enumerate(zip(params, gW + gb)):
                m[k] = 0.9 * m[k] + 0.1 * gp
                v[k] = 0.999 * v[k] + 0.001 * gp * gp
                p -= lr * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v[k] / (1 - 0.999 ** t)) + 1e-8)
            if log and t % 300 == 0:
                log(f"  행동 복제 {t}/{steps}: 손실 {float(((hs[-1] - yt) ** 2).mean()):.4f}")

    def save(self, path):
        np.savez(path, *self.W, *self.b, mu=self.mu, sd=self.sd)

    @staticmethod
    def load(path):
        z = np.load(path)
        arrs = [z[f"arr_{i}"] for i in range(len([k for k in z.files if k.startswith("arr_")]))]
        n = len(arrs) // 2
        net = MLP([arrs[0].shape[0]] + [a.shape[1] for a in arrs[:n]])
        net.W, net.b = arrs[:n], arrs[n:]
        net.mu, net.sd = z["mu"], z["sd"]
        return net


def observe(w):
    """관측: 몸 관절 각·속도(연조직 제외), 몸통 자세·속도, 목표 자세와의 차이, 현재 근활성, 동작 위상."""
    m, d = w.m, w.d
    if not hasattr(w, "_obs_idx"):
        passive = set(w.gm.passive_dofs)
        qi, vi = [], []
        for j in range(1, m.njnt):
            if m.jnt_type[j] in (2, 3) and int(m.jnt_dofadr[j]) not in passive:
                qi.append(int(m.jnt_qposadr[j]))
                vi.append(int(m.jnt_dofadr[j]))
        w._obs_idx = (np.array(qi), np.array(vi))
    qi, vi = w._obs_idx
    tgt = w.ctrl.q_target
    ph = 2 * np.pi * (w.t_act / 4.0)
    return np.concatenate([d.qpos[qi], np.clip(d.qvel[vi], -20, 20) * 0.1, d.qpos[2:7], d.qvel[:6] * 0.1,
                           tgt[qi] - d.qpos[qi], d.act[w.ctrl.actadr], [np.sin(ph), np.cos(ph)]]).astype(np.float32)


def _collect(args):
    """교사(제어기) 시연 + DAgger: beta 확률로 학생 행동을 실행하지만 라벨은 항상 교사."""
    key, T, beta, net_path, seed = args
    w = _W
    _reset_state(w)
    w.start(key)
    rng = np.random.default_rng(seed)
    net = MLP.load(net_path) if (net_path and beta > 0) else None
    X, Y = [], []
    w.policy = None

    def hook(ww):
        pass
    w._teacher_log = (X, Y, net, beta, rng)
    w.record_teacher = True
    while w.t_act < T and not w.result:
        w._run_steps(25)
    w.record_teacher = False
    return np.array(X, np.float32), np.array(Y, np.float32)


def _eval_policy(args):
    key, T, net_path, noise_seed, sigma = args
    w = _W
    _reset_state(w)
    net = MLP.load(net_path)
    if noise_seed is not None:
        rng = np.random.default_rng(abs(noise_seed))
        eps = rng.standard_normal(net.W[-1].shape).astype(np.float32) * sigma * (1 if noise_seed > 0 else -1)
        net.W[-1] = net.W[-1] + eps
    w.start(key)
    w.policy = lambda ww: net.forward(observe(ww)[None])[0]
    try:
        r = _score(w, T)
    finally:
        w.policy = None
    return r


# ------------------------------------------------------------------ 메인 루프
def run_form(key, gens=15, pop=10, workers=5, T=4.0, sigma=6.0, save_path=None, log=print):
    from multiprocessing import get_context
    ctx = get_context("spawn")
    os.makedirs(OUT_DIR, exist_ok=True)
    k = len(FORM_JOINTS)
    mean = np.zeros(k)
    best = (-1e9, mean.copy(), None)
    hist = []
    with ctx.Pool(workers, initializer=_init_worker, initargs=(save_path,)) as pool:
        base = pool.map(_eval_form, [(key, mean, T)])[0]
        log(f"기준 폼: 보상 {base['R']:.2f}  진행 {base['progress']:.2f} 노력 {base['effort']:.3f} 관절 {base['joint']:.2f} 결과 {base['result']}")
        best = (base["R"], mean.copy(), base)
        rng = np.random.default_rng(0)
        for g in range(gens):
            eps = rng.standard_normal((pop // 2, k))
            cands = np.concatenate([mean + sigma * eps, mean - sigma * eps])
            cands = np.clip(cands, -15, 15)
            res = pool.map(_eval_form, [(key, c, T) for c in cands])
            R = np.array([r["R"] for r in res])
            rank = (np.argsort(np.argsort(R)) / (len(R) - 1) - 0.5)
            grad = (rank[: pop // 2] - rank[pop // 2:]) @ eps / (pop // 2)
            mean = np.clip(mean + 0.6 * sigma * grad, -15, 15)
            sigma = max(1.5, sigma * 0.95)
            i = int(np.argmax(R))
            if R[i] > best[0]:
                best = (float(R[i]), cands[i].copy(), res[i])
            hist.append(dict(gen=g, mean_R=float(R.mean()), best_R=float(R.max()), best=res[i]))
            log(f"세대 {g+1}/{gens}: 평균 {R.mean():.2f} 최고 {R.max():.2f} (진행 {res[i]['progress']:.2f}, 노력 {res[i]['effort']:.3f}, "
                f"관절 {res[i]['joint']:.2f}, {res[i]['result'] or '-'})")
            _dump(f"form_{key}", dict(mode="form", key=key, joints=FORM_JOINTS, best_R=best[0], best_offsets=best[1].tolist(),
                                     best=best[2], baseline=base, history=hist, done=False))
    out = dict(mode="form", key=key, joints=FORM_JOINTS, best_R=best[0], best_offsets=best[1].tolist(), best=best[2], baseline=base,
               history=hist, done=True)
    _dump(f"form_{key}", out)
    log("가장 좋은 폼 (기준 대비 각도 변화°): " + ", ".join(f"{j} {o:+.1f}" for j, o in zip(FORM_JOINTS, best[1]) if abs(o) > 0.5))
    return out


def run_policy(key, bc_episodes=10, dagger=2, gens=20, pop=12, workers=5, T=4.0, sigma=0.02, save_path=None, log=print):
    from multiprocessing import get_context
    ctx = get_context("spawn")
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"policy_{key}.npz")
    hist = []
    with ctx.Pool(workers, initializer=_init_worker, initargs=(save_path,)) as pool:
        log(f"교사 시연 {bc_episodes}회 수집…")
        data = pool.map(_collect, [(key, T, 0.0, None, s) for s in range(bc_episodes)])
        X = np.concatenate([x for x, _ in data])
        Y = np.concatenate([y for _, y in data])
        net = MLP([X.shape[1], 256, 256, Y.shape[1]])
        log(f"관측 {X.shape[1]} → 256 → 256 → 근육 {Y.shape[1]}  (파라미터 {net.n_params()/1e6:.2f} M), 표본 {len(X)}")
        net.train(X, Y, log=log)
        net.save(path)
        for it in range(dagger):
            data = pool.map(_collect, [(key, T, 0.5, path, 100 + it * 50 + s) for s in range(bc_episodes)])
            X = np.concatenate([X] + [x for x, _ in data])
            Y = np.concatenate([Y] + [y for _, y in data])
            net.train(X, Y, steps=800, log=log)
            net.save(path)
            log(f"DAgger {it+1}/{dagger}: 표본 {len(X)}")
        teacher = pool.map(_eval_form, [(key, np.zeros(len(FORM_JOINTS)), T)])[0]
        base = pool.map(_eval_policy, [(key, T, path, None, 0)])[0]
        log(f"교사(제어기) 보상 {teacher['R']:.2f} / 학생(복제 직후) 보상 {base['R']:.2f} ({base['result'] or '-'})")
        best = base["R"]
        for g in range(gens):
            seeds = list(range(1 + g * 1000, 1 + g * 1000 + pop // 2))
            res = pool.map(_eval_policy, [(key, T, path, s, sigma) for s in seeds] + [(key, T, path, -s, sigma) for s in seeds])
            R = np.array([r["R"] for r in res])
            rank = (np.argsort(np.argsort(R)) / (len(R) - 1) - 0.5)
            grad = np.zeros_like(net.W[-1])
            for j, s in enumerate(seeds):
                eps = np.random.default_rng(s).standard_normal(net.W[-1].shape).astype(np.float32)
                grad += (rank[j] - rank[j + len(seeds)]) * eps
            net.W[-1] += 0.02 * grad / len(seeds)
            net.save(path)
            cur = pool.map(_eval_policy, [(key, T, path, None, 0)])[0]
            best = max(best, cur["R"])
            hist.append(dict(gen=g, mean_R=float(R.mean()), cur=cur))
            log(f"세대 {g+1}/{gens}: 탐색 평균 {R.mean():.2f} 현재 {cur['R']:.2f} (진행 {cur['progress']:.2f} 노력 {cur['effort']:.3f} {cur['result'] or '-'})")
            _dump(f"policy_{key}", dict(mode="policy", key=key, params=net.n_params(), teacher=teacher, history=hist, done=False))
    out = dict(mode="policy", key=key, params=net.n_params(), teacher=teacher, history=hist, done=True, path=path)
    _dump(f"policy_{key}", out)
    return out


def _dump(name, obj):
    with open(os.path.join(OUT_DIR, name + ".json"), "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, default=float)


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["form", "policy"])
    p.add_argument("activity")
    p.add_argument("--gens", type=int, default=15)
    p.add_argument("--pop", type=int, default=10)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--T", type=float, default=4.0)
    p.add_argument("--bc-episodes", type=int, default=10)
    p.add_argument("--save", default=os.path.join(os.path.expanduser("~"), ".muscle_gym_save.json"))
    a = p.parse_args()
    t0 = time.time()

    def log(s):
        print(f"[{time.time()-t0:6.0f}s] {s}", flush=True)
    if a.mode == "form":
        run_form(a.activity, a.gens, a.pop, a.workers, a.T, save_path=a.save, log=log)
    else:
        run_policy(a.activity, a.bc_episodes, 2, a.gens, a.pop, a.workers, a.T, save_path=a.save, log=log)


if __name__ == "__main__":
    main()
