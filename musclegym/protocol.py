"""세트·반복·휴식 프로토콜 평가 — 같은 운동·무게에서 휴식 시간·세트 수·반복 수에 따라
실제 해낸 반복, 근육군별 누적 자극(기계적 긴장 × 시간), 끝난 뒤 피로, 에너지가 어떻게 달라지는지.

  python -m musclegym.protocol back_squat --kg 30 --sets 3 --reps 10 --rest 60 120 180 300

각 세트는 실패(반복이 안 올라감·붕괴)할 때까지 또는 목표 반복까지. 휴식은 생리 모델 빨리 감기(PCr·젖산·심박·피로 회복).
자극 = 근육군 평균 능동 힘 비율(활성 × 힘-길이 × 힘-속도, 최대 근력 가중) × 시간 (s) — 근비대 자극의 대리 지표(기계적 긴장).
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np


def _init():
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    import warnings
    warnings.filterwarnings("ignore")


def run_protocol(args):
    key, kg, sets, reps, rest_s, save = args
    from .equipment import TrainingSession
    from .world import World
    t_wall = time.time()
    w = World()
    if save and os.path.exists(save):
        w.phys.load(save)
    w.phys.no_injury = True
    an = w.anat
    sess = TrainingSession(key, kg, sets=sets, reps=reps, rest_s=rest_s, warmup=False)
    w.session = sess
    sess.start(w)
    F0 = w.m.actuator_gainprm[w.ctrl.mus, 2]
    stim = np.zeros(len(an.keys))
    E = 0.0
    dt = 5 * w.m.opt.timestep
    t_set = 0.0
    while not sess.done and t_set < sets * (reps * w.act.period * 3 + 8):
        w._run_steps(5)                # 세션 틱은 _run_steps 안에서 (w.session) — 여기서 또 부르면 세트 시계가 2배로 감
        t_set += dt
        if getattr(w.ctrl, "FL", None) is not None:
            stim += an.group_mean(w.d.act[w.ctrl.actadr] * w.ctrl.FL * w.ctrl.FV, F0) * dt
        E += w.phys.last_met_W * dt
    res = sess.results
    fat = {k: float(v) for k, v in zip(an.keys, an.group_mean(w.phys.fatigue))}
    return dict(key=key, kg=kg, sets=sets, reps=reps, rest_s=rest_s, per_set=[r["reps"] for r in res],
                total_reps=int(sum(r["reps"] for r in res)), stim={k: float(v) for k, v in zip(an.keys, stim)},
                E_kJ=E / 1000, fatigue=fat, session_min=(t_set + rest_s * max(len(res) - 1, 0)) / 60, wall=time.time() - t_wall,
                lactate=float(w.h.blood.lactate))


def main():
    import argparse
    from multiprocessing import get_context
    p = argparse.ArgumentParser()
    p.add_argument("activity")
    p.add_argument("--kg", type=float, default=30.0)
    p.add_argument("--sets", type=int, default=3)
    p.add_argument("--reps", type=int, nargs="+", default=[10])
    p.add_argument("--rest", type=float, nargs="+", default=[60, 120, 180, 300])
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--save", default=None)
    a = p.parse_args()
    jobs = [(a.activity, a.kg, a.sets, r, rs, a.save) for r in a.reps for rs in a.rest]
    with get_context("spawn").Pool(min(a.workers, len(jobs)), initializer=_init) as pool:
        res = pool.map(run_protocol, jobs, chunksize=1)
    groups = ("quads", "glutes", "erector")
    print(f"{a.activity} {a.kg} kg × {a.sets} 세트")
    print(f"{'목표 반복':>8s} {'휴식 s':>7s} {'세트별 반복':>14s} {'총 반복':>6s} " + " ".join(f"{g + ' 자극':>12s}" for g in groups)
          + f" {'에너지 kJ':>9s} {'젖산':>5s} {'끝 피로(대퇴사두)':>16s} {'세션 분':>7s}")
    for r in res:
        print(f"{r['reps']:8d} {r['rest_s']:7.0f} {str(r['per_set']):>14s} {r['total_reps']:6d} "
              + " ".join(f"{r['stim'][g]:12.2f}" for g in groups)
              + f" {r['E_kJ']:9.1f} {r['lactate']:5.1f} {r['fatigue']['quads']:16.2f} {r['session_min']:7.1f}")


if __name__ == "__main__":
    main()
