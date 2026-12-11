"""생리 회귀 시험 — 모델을 고칠 때마다 문헌 기준 범위와 자동 비교 (통과 / 경고 / 실패 표).

  python -m musclegym.validate            # 전부 (5 프로세스, ~5 분)
  python -m musclegym.validate stand bike_0   # 일부만

각 항목: 측정값, 기준 범위(문헌), 판정. 범위 밖이지만 '알려진 한계'(README)인 항목은 경고로 표시.
결과: ~/.muscle_gym/validate.json
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

OUT = os.path.join(os.path.expanduser("~"), ".muscle_gym", "validate.json")


def _world(save=None):
    import warnings
    warnings.filterwarnings("ignore")
    from .world import World
    w = World()
    if save and os.path.exists(save):
        w.phys.load(save)
    w.phys.no_injury = True
    return w


def _set(key, kg=0.0, T=10.0, save=None, **kw):
    """한 세트: 반복 수, 평균 근육 대사, 심박·혈압, 최대 무릎·요추 부하."""
    w = _world(save)
    w.equipment.load_kg = max(kg, 20.0)
    w.equipment.kb_kg = w.equipment.db_kg = w.equipment.cable_kg = kg
    w.start(key)
    from .joints import JKEYS
    J = w.h.joints
    ik, il = JKEYS.index("knee_r"), JKEYS.index("lumbar")
    met, knee, lum = [], [], []
    while w.t_act < T:
        w._run_steps(25)
        if w.t_act > 2.0:
            met.append(w.phys.last_met_W)
            knee.append(J.load[ik])
            lum.append(J.load[il])
    return dict(reps=int(w.reps), result=w.result or "", met_W=float(np.mean(met)), hr=float(w.h.hr), map=float(w.h.ans.map),
                knee_BW=float(np.percentile(knee, 95)), lumbar_N=float(np.percentile(lum, 95) * w.h.body.mass_kg * 9.81))


def _bike(power, cadence=60.0, save=None):
    w = _world(save)
    b = w.bike_dev
    b.power_W, b.cadence_rpm, b.brake_mode = power, cadence, "power"
    w.start("bike")
    t0, rev9 = None, None
    while w.t_act < 30.0:
        w._run_steps(25)
        if w.t_act >= 5.0 and t0 is None:
            t0 = (w.t_act, w.bike.E_mech, w.bike.E_met, w.bike.crank_angle(w))
        if t0 is not None and w.t_act >= 14.0:
            rev = np.floor((w.bike.crank_angle(w) - t0[3]) / (2 * np.pi))
            if rev9 is None:
                rev9 = rev
            elif rev > rev9:
                break                              # 정수 회전에서 끝냄 (반 바퀴 위상 치우침 없게, technique 과 같은 방식)
    dT = w.t_act - t0[0]
    P = (w.bike.E_mech - t0[1]) / dT
    M = (w.bike.E_met - t0[2]) / dT
    cad = (w.bike.crank_angle(w) - t0[3]) / (2 * np.pi) / dT * 60
    return dict(P_W=float(P), met_W=float(M), cadence=float(cad), eff=float(P / max(M, 1e-6)), result=w.result or "")


def _endurance(save=None):
    """대퇴사두 등척성 버티기 시간: 시작 최대치의 f 배로 버티다 최대치가 그 아래로 떨어지면 실패."""
    import copy
    w0 = _world(save)
    ph0 = w0.phys
    mem = w0.anat.members[w0.anat.group_index("quads")]
    out = {}
    for f in (0.3, 0.5, 0.8):
        ph = copy.deepcopy(ph0)
        a = np.zeros(len(w0.ctrl.mus))
        cap0 = float(ph.amax()[mem].mean())
        t, dt, et = 0.0, 0.05, 900.0
        while t < 900:
            if ph.amax()[mem].mean() < f * cap0:
                et = t
                break
            a[:] = 0
            a[mem] = f * cap0
            ph.update(a, dt, None, None)
            t += dt
        out[f"et{int(f * 100)}"] = et
    return out


def _torque(save=None):
    """관절 최대 등척성 토크: 그 방향으로 당기는 근육을 모두 최대 활성(amax)으로, 속도 0 (모멘트암 × 최대 근력 × 힘-길이)."""
    import mujoco
    from .muscle_curves import muscle_gain_vec
    w = _world(save)
    m, mus = w.m, w.ctrl.mus
    sd = mujoco.MjData(m)
    R = np.zeros((m.nu, m.nv))
    amax = w.phys.amax()

    def tq(joint, deg, sign, setup=None):
        q = m.key_qpos[0].copy()
        for jn, v in (setup or {}).items():
            q[m.jnt_qposadr[w.jid[jn]]] = np.radians(v)
        q[m.jnt_qposadr[w.jid[joint]]] = np.radians(deg)
        sd.qpos[:] = w.ctrl.consistent(q)
        sd.qvel[:] = 0
        mujoco.mj_forward(m, sd)
        mujoco.mju_sparse2dense(R, sd.actuator_moment, sd.moment_rownnz, sd.moment_rowadr, sd.moment_colind)
        gain, _, _, _ = muscle_gain_vec(m, sd, mus)
        r = -R[mus, m.jnt_dofadr[w.jid[joint]]] * sign      # 당김 1 N 이 그 방향으로 내는 토크
        return float((np.maximum(r, 0) * -(gain * amax)).sum())
    sit = dict(hip_flexion_r=90)
    return dict(knee_ext65=tq("knee_angle_r", 65, -1, sit), knee_flex20=tq("knee_angle_r", 20, +1, sit),
                hip_ext75=tq("hip_flexion_r", 75, -1), plantar0=tq("ankle_angle_r", 0, -1, dict(knee_angle_r=0)),
                elbow_flex90=tq("elbow_flexion_r", 90, +1), trunk_ext=tq("flex_extension", -20, +1))


# 항목: 이름 → (함수, 인자, 측정 꺼내기, (하한, 상한), 단위, 출처, 알려진 한계면 True)
# 근력 한계를 재는 시험: 목표 반복 범위를 채운 뒤의 실패는 정상 (실패가 '틀린 무게'에서 나면 반복 수 항목이 잡음)
LIMIT_TESTS = {"back_squat_heavy"}


def _checks():
    return {
        "stand": (_set, dict(key="stand", T=8.0), [
            ("선 자세 근육 대사", lambda r: r["met_W"], (15, 35), "W", "누운 안정 대비 +20–30 W (Levine 2000)", False),
            ("선 자세 심박", lambda r: r["hr"], (55, 90), "bpm", "정상 안정 심박", False),
            ("선 자세 평균 혈압", lambda r: r["map"], (80, 105), "mmHg", "정상 MAP", False)]),
        "endurance": (_endurance, dict(), [
            ("대퇴사두 30 % MVC 버티기", lambda r: r["et30"], (95, 190), "s", "Frey-Law & Avin 2010: 135 s (±~40 %)", False),
            ("대퇴사두 50 % MVC 버티기", lambda r: r["et50"], (37, 75), "s", "53 s", False),
            ("대퇴사두 80 % MVC 버티기", lambda r: r["et80"], (14, 32), "s", "22 s", False)]),
        "torque": (_torque, dict(), [
            ("무릎 신전 최대 토크 (65°)", lambda r: r["knee_ext65"], (200, 320), "Nm", "비훈련 남성 230–300 (Knapik 1983)", False),
            ("무릎 굴곡 최대 토크 (20°)", lambda r: r["knee_flex20"], (100, 180), "Nm", "120–160", False),
            ("고관절 신전 최대 토크 (굴곡 75°)", lambda r: r["hip_ext75"], (220, 380), "Nm", "250–350", False),
            ("발목 저측굴곡 최대 토크 (0°)", lambda r: r["plantar0"], (100, 200), "Nm", "~140", False),
            ("팔꿈치 굴곡 최대 토크 (90°)", lambda r: r["elbow_flex90"], (55, 90), "Nm", "65–80", False),
            ("몸통 신전 최대 토크", lambda r: r["trunk_ext"], (180, 320), "Nm", "200–300", False)]),
        "squat": (_set, dict(key="squat"), [
            ("맨몸 스쿼트 10 초 반복", lambda r: r["reps"], (3, 4), "회", "1회 3초", False),
            ("맨몸 스쿼트 무릎 접촉력", lambda r: r["knee_BW"], (2.0, 3.5), "BW", "인공관절 계측 스쿼트 ~2.5–3 BW (Kutzner 2010)", True)]),
        "back_squat": (_set, dict(key="back_squat", kg=30.0), [
            ("백스쿼트 30 kg 반복", lambda r: r["reps"], (3, 4), "회", "비훈련 남성 1RM ~체중", False)]),
        "back_squat_heavy": (_set, dict(key="back_squat", kg=50.0), [
            ("백스쿼트 50 kg 반복 (무거운 무게)", lambda r: r["reps"], (2, 4), "회", "비훈련 남성 1RM 60–85 kg → 50 kg 여러 회 가능. 바닥 무릎 요구가 최대의 81 % → 힘이 모자라면 느려지며(계획 시계) 2회, 3회째 피로로 엉덩이가 먼저 솟아 무너짐", False)]),
        "deadlift": (_set, dict(key="deadlift", kg=40.0), [
            ("데드리프트 40 kg 반복", lambda r: r["reps"], (3, 4), "회", "", False)]),
        "deadlift_floor": (_set, dict(key="deadlift_floor", kg=20.0, T=14.0), [
            ("바닥 데드리프트 20 kg 반복", lambda r: r["reps"], (3, 4), "회", "원판 22.5 cm 높이에서, 1회 4.6초 (바닥에 멈췄다가)", False)]),
        "bench": (_set, dict(key="bench_press", kg=40.0), [
            ("벤치프레스 40 kg 반복", lambda r: r["reps"], (3, 4), "회", "비훈련 남성 1RM 50–60 kg", False)]),
        "curl": (_set, dict(key="db_curl", kg=6.0), [
            ("덤벨 컬 6 kg 반복", lambda r: r["reps"], (2, 3), "회", "1회 3.6초", False)]),
        "bike_0": (_bike, dict(power=0.0), [
            ("무부하 페달링 근육 대사 (60 rpm)", lambda r: r["met_W"], (60, 180), "W", "안정 대비 ~100–150 W (Hansen 2004)", True)]),
        "bike_100": (_bike, dict(power=100.0), [
            ("100 W 순효율 (출력 ÷ 근육 대사)", lambda r: r["eff"] * 100, (20, 27), "%", "안정 제외 순효율 ~22–25 % (Ettema & Lorås 2009)", True),
            ("100 W 케이던스 (목표 60)", lambda r: r["cadence"], (52, 66), "rpm", "", False)]),
        "bike_150": (_bike, dict(power=150.0), [
            ("150 W 순효율", lambda r: r["eff"] * 100, (20, 27), "%", "", True)]),
    }


def _run_one(args):
    name, save = args
    t = time.time()
    fn, kw, _ = _checks()[name]
    try:
        r = fn(save=save, **kw)
    except Exception as e:     # 시험 하나가 죽어도 나머지는 계속
        r = dict(error=repr(e))
    r["wall"] = time.time() - t
    return name, r


def run(names=None, workers=5, save=None, log=print):
    from multiprocessing import get_context
    checks = _checks()
    names = names or list(checks)
    with get_context("spawn").Pool(min(workers, len(names)), initializer=_init) as pool:
        res = dict(pool.map(_run_one, [(n, save) for n in names], chunksize=1))
    rows, n_fail, n_warn = [], 0, 0
    for n in names:
        r = res[n]
        if "error" in r:
            rows.append((n, "오류", r["error"], "", "", "실패"))
            n_fail += 1
            continue
        reps_ok = all(lo <= float(get(r)) <= hi for _, get, (lo, hi), *_ in checks[n][2])
        if n in LIMIT_TESTS and reps_ok and res[n].get("result", "").startswith("실패"):
            # 한계 무게 시험: 목표 반복을 채운 뒤 다음 반복에서 실패(못 올림·균형 잃음)는 근력 한계에서의 정상 실패 (예: 백스쿼트 50 kg 3회째)
            rows.append((f"{n} 동작 완료", "한계에서 실패", "목표 반복 뒤", "", r["result"], "통과"))
        elif res[n].get("result", "").startswith(("실패", "블랙아웃")) or res[n].get("result") in ("부상", "악력 실패"):
            if all(c[-1] for c in checks[n][2]):         # 항목이 모두 알려진 한계면 중단도 경고 (예: 백스쿼트 50 kg)
                rows.append((f"{n} 동작 완료", "중단", "끝까지 수행", "", r["result"], "경고 (알려진 한계)"))
                n_warn += 1
            else:
                rows.append((f"{n} 동작 완료", "중단", "끝까지 수행", "", r["result"], "실패"))   # 목표 반복을 채웠어도 무너짐·블랙아웃은 실패
                n_fail += 1
        for label, get, (lo, hi), unit, src, known in checks[n][2]:
            v = float(get(r))
            ok = lo <= v <= hi
            verdict = "통과" if ok else ("경고 (알려진 한계)" if known else "실패")
            n_fail += verdict == "실패"
            n_warn += verdict.startswith("경고")
            rows.append((label, f"{v:.1f} {unit}", f"{lo}–{hi} {unit}", src, r.get("result", ""), verdict))
    w = max(len(r[0]) for r in rows) + 2
    log(f"{'항목':{w}s} {'측정':>12s}  {'기준':>14s}  판정")
    for label, val, ref, src, res_, verdict in rows:
        log(f"{label:{w}s} {val:>12s}  {ref:>14s}  {verdict}" + (f"  [{res_}]" if res_ else "") + (f"  — {src}" if src else ""))
    log(f"통과 {len(rows) - n_fail - n_warn} · 경고 {n_warn} · 실패 {n_fail}")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    old = {}
    try:
        with open(OUT, encoding="utf-8") as f:
            old = json.load(f)
    except (OSError, json.JSONDecodeError):
        pass
    raw = dict(old.get("raw", {}), **res)                       # 일부만 돌려도 다른 항목 결과는 유지
    labels = {r[0] for r in rows}
    merged = [r for r in old.get("rows", []) if r[0] not in labels] + [list(r) for r in rows]
    order = [lab for n in checks for lab, *_ in checks[n][2]]
    merged.sort(key=lambda r: order.index(r[0]) if r[0] in order else 999)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(dict(time=time.time(), raw=raw, rows=merged), f, ensure_ascii=False, default=float)
    return n_fail


def _init():
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    import warnings
    warnings.filterwarnings("ignore")


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="*")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--save", default=None)
    a = p.parse_args()
    sys.exit(1 if run(a.names or None, a.workers, a.save) else 0)


if __name__ == "__main__":
    main()
