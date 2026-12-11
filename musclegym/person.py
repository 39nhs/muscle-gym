"""개인 측정값 → 유전형(체형·가동범위·근력) — '한 사람 단위' 시뮬레이션의 입력.

  python -m musclegym.person docs/person_example.json            # 무엇이 바뀌는지 보기
  python -m musclegym.person docs/person_example.json --apply    # 저장된 몸(~/.muscle_gym_save.json)에 적용

측정값 (모두 선택; 없는 값은 모델 기본):
  height_cm                 키 — 체절 길이를 따로 안 주면 모든 체절을 키 비율로
  thigh_cm, shank_cm        대퇴 (고관절 중심 → 무릎 관절선), 정강이 (무릎 관절선 → 안쪽 복사뼈)
  trunk_cm                  골반 → 어깨 (고관절 높이 → 어깨 봉우리, 세로)
  upper_arm_cm, forearm_cm  위팔 (어깨 → 팔꿈치), 아래팔 (팔꿈치 → 손목)
  body_fat_pct              체지방률 %
  rom_deg                   {ankle_df, hip_flex, knee_flex, shoulder_elv} 관절 한계 ° (런지 테스트·수동 굴곡 등)
  one_rm_kg                 {back_squat, deadlift, bench_press, db_curl} 1RM kg (덤벨은 한 손)
근력 보정 (기본, 역동역학): 막히는 자세에서 '사용자 몸 + 1RM' 요구 관절 토크 ÷ '모델 몸 + 모델 1RM' 토크 → 그 관절 근육군의 근섬유 수
(체중·체절 길이 반영, 여러 운동이 같은 근육군을 쓰면 기하평균). --kg-ratio = 예전 방식 (1RM ÷ 모델 1RM).
모델 기준 1RM 은 회귀 시험 값 (백스쿼트 ~70, 데드리프트 ~60, 벤치 ~50, 덤벨 컬 ~8 kg) — 근사.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

# 모델(원본 체형)의 관절 중심 간 길이 cm — body.segment_lengths() 기본값
MODEL_SEG = dict(thigh=40.4, shank=40.0, trunk=41.0, upper_arm=29.1, forearm=24.4)
MODEL_HEIGHT = 175.0
MODEL_1RM = dict(back_squat=70.0, deadlift=60.0, bench_press=50.0, db_curl=8.0)
LIFT_GROUPS = dict(
    back_squat=("quads", "glutes", "adductor"),
    deadlift=("glutes", "hams", "erector", "ql", "grip"),
    bench_press=("chest", "triceps", "delt_f"),
    db_curl=("biceps", "forearm"),
)
ROM_KEYS = dict(ankle_df="rom_ankle_df", hip_flex="rom_hip_flex", knee_flex="rom_knee_flex", shoulder_elv="rom_shoulder_elv")


def genome_updates(profile: dict) -> tuple[dict, list]:
    """측정값 → Genome 필드 덮어쓰기 dict, 설명 줄 목록."""
    upd, notes = {}, []
    h = profile.get("height_cm")
    hs = (h / MODEL_HEIGHT) if h else 1.0
    for seg, base in MODEL_SEG.items():
        v = profile.get(f"{seg}_cm")
        k = (v / base) if v else hs
        k = float(np.clip(k, 0.8, 1.2))
        if abs(k - 1) > 1e-3:
            upd[f"seg_{seg}"] = round(k, 3)
            notes.append(f"{seg}: {'측정 ' + str(v) + ' cm' if v else '키 비율'} → ×{k:.3f}")
    for k, field in ROM_KEYS.items():
        v = (profile.get("rom_deg") or {}).get(k)
        if v is not None:
            upd[field] = float(v)
            notes.append(f"{k} 한계 {v}°")
    if profile.get("age") is not None:
        upd["age"] = float(profile["age"])
        notes.append(f"나이 {profile['age']}")
    if profile.get("sex") in ("male", "female"):
        upd["sex"] = profile["sex"]
        notes.append(f"성별 {profile['sex']}")
    if profile.get("body_fat_pct") is not None:
        upd["fat_frac"] = float(np.clip(float(profile["body_fat_pct"]) / 100.0, 0.03, 0.6))
        notes.append(f"체지방 {profile['body_fat_pct']} %")
    ratios = {}
    for lift, kg in (profile.get("one_rm_kg") or {}).items():
        if lift in MODEL_1RM and kg is not None and float(kg) > 0:
            r = float(kg) / MODEL_1RM[lift]
            notes.append(f"{lift} 1RM {kg} kg ÷ 모델 {MODEL_1RM[lift]:.0f} kg = ×{r:.2f}")
            for g in LIFT_GROUPS[lift]:
                ratios.setdefault(g, []).append(r)
    if ratios:
        upd["fiber_count"] = {g: round(float(np.clip(np.exp(np.mean(np.log(v))), 0.5, 2.0)), 3) for g, v in ratios.items()}
        notes.append("근섬유 수(최대 근력) 배율: " + ", ".join(f"{g} ×{v}" for g, v in upd["fiber_count"].items()))
    return upd, notes


# 역동역학 근력 보정 (Neon 4단계): 1RM 을 kg 비율로 곱하면 체중(스쿼트는 몸도 듦)·체절 길이(모멘트암)가 다른 사람에게 틀림.
# 대신 그 운동의 막히는 자세(바닥·팔꿈치 90°)에서 '사용자 몸 + 사용자 1RM' 이 요구하는 관절 토크 ÷ '모델 몸 + 모델 1RM' 의 토크
# = 관절별 근력 배율 → 그 관절을 신전/굴곡하는 근육군의 근섬유 수에 곱함. 악력은 자세와 무관하니 kg 비율 그대로.
LIFT_JOINTS = dict(
    back_squat=(("knee", ("quads",)), ("hip", ("glutes", "adductor"))),
    deadlift=(("hip", ("glutes", "hams")), ("lumbar", ("erector", "ql"))),
    bench_press=(("shoulder", ("chest", "delt_f")), ("elbow", ("triceps",))),
    db_curl=(("elbow", ("biceps", "forearm")),),
)
KG_ONLY = dict(deadlift=("grip",))


def static_torques(w, lift: str, kg: float) -> dict:
    """그 운동의 막히는 자세에서 정적 평형에 필요한 관절 토크 Nm (좌우 합, 크기). 근력을 10 배로 올려 포화 없이 제어기로 풂."""
    import mujoco
    from .muscle_curves import muscle_gain_vec
    m, d, c = w.m, w.d, w.ctrl
    w.equipment.load_kg = max(kg, 20.0)
    w.equipment.db_kg = kg
    # 스쿼트 바닥 자세를 지금 근력에 맞춰 고르지 않음 (World.reserve_bottom): 보정은 '근력과 무관한 자세의 토크 비율'로 근력을 구하는데,
    # 근력에 맞춘 자세를 쓰면 순환 — 약한 근육군을 덜 쓰는 자세를 골라 더 센 근력이 필요하다는 걸 못 봄 (대퇴 +10 % 몸·같은 1RM: 둔근 ×1.21 → ×1.01)
    rb = getattr(w, "reserve_bottom", False)
    w.reserve_bottom = False
    try:
        w.start(lift)
    finally:
        w.reserve_bottom = rb
    adr = lambda n: m.jnt_qposadr[w.jid[n]]
    fq = w.frames_q
    if lift == "db_curl":                                   # 팔꿈치 90° (모멘트암 최대 = 막히는 곳)
        e0, e1 = fq[0][adr("elbow_flexion_r")], fq[-1][adr("elbow_flexion_r")]
        u = float(np.clip((np.radians(90) - e0) / (e1 - e0), 0, 1))
        q = (1 - u) * fq[0] + u * fq[-1]
        q[3:7] /= np.linalg.norm(q[3:7])
        q = c.consistent(q)
    elif lift == "bench_press":
        q = max(fq, key=lambda qq: qq[adr("elbow_flexion_r")])
    else:
        q = max(fq, key=lambda qq: qq[adr("knee_angle_r")])
    d.qpos[:] = q
    d.qvel[:] = 0.0
    mujoco.mj_forward(m, d)
    c.set_target(q)
    c.qvel_ref[:] = 0.0
    c.qacc_ref[:] = 0.0
    F0 = m.actuator_gainprm[c.mus, 2].copy()
    m.actuator_gainprm[c.mus, 2] = F0 * 10.0
    amax0 = c.amax
    try:
        c.amax = np.ones(len(c.mus))
        for _ in range(3):
            c.compute(d)
        G, _, _, B = muscle_gain_vec(m, d, c.mus)
        T = c._T(d)
        tau = T.T @ (c.R[c.mus].T @ (G * c.a + B))
    finally:
        m.actuator_gainprm[c.mus, 2] = F0
        c.amax = amax0
    ind = list(c.ind)
    t = lambda n: abs(float(tau[ind.index(int(m.jnt_dofadr[w.jid[n]]))]))
    both = lambda n: t(n + "_r") + t(n + "_l")
    return dict(knee=both("knee_angle"), hip=both("hip_flexion"), lumbar=t("flex_extension"), elbow=both("elbow_flexion"),
                shoulder=both("shoulder_elv") + both("elv_angle"))


def _world_for(upd: dict, save_path=None):
    """측정 체형(체절·체지방·나이·성별)만 넣은 몸 (근섬유 수는 그대로)."""
    import warnings
    warnings.filterwarnings("ignore")
    from .body import Genome
    from .world import World
    w = World()
    if save_path and os.path.exists(save_path):
        w.phys.load(save_path)
    g = w.body.genome.to_dict()
    g.update({k: v for k, v in upd.items() if k != "fiber_count"})
    w.body.set_genome(Genome.from_dict(g), reset_fat="fat_frac" in upd)
    w.phys.apply()
    w.phys.no_injury = True
    return w


def torque_fiber_counts(profile: dict, save_path=None, log=print) -> dict:
    """1RM → 근육군별 근섬유 수 배율 (역동역학). 같은 근육군이 여러 운동에 나오면 기하평균."""
    upd, _ = genome_updates(dict(profile, one_rm_kg={}))
    lifts = {k: float(v) for k, v in (profile.get("one_rm_kg") or {}).items() if k in MODEL_1RM and v}
    if not lifts:
        return {}
    wu, wm = _world_for(upd, save_path), _world_for({}, save_path)
    # 손상(파열·마비·부분)을 가진 채 잰 1RM: 그 근육군의 남은 몫만으로 든 무게 → 남은 근육 근력 = 비율 ÷ 남은 몫.
    # (예전엔 손상 없는 모델과 비교해, 이두 파열로 컬이 약한 사람의 상완근·상완요골근까지 약하게 잡았음)
    avail = {}
    les = profile.get("lesions") or []
    if les:
        from . import lesion
        lesion.clear(wu.phys)
        lesion.apply(wu.phys, les)
        ph = wu.phys
        F0 = ph.F0_gain * ph.lesion_fib
        ok = np.where(ph.lesion_kind >= lesion.PARALYSIS, 0.0, 1.0)
        for gi, key in enumerate(ph.anat.keys):
            mem = ph.anat.members[gi]
            if len(mem):
                avail[key] = float((F0[mem] * ok[mem]).sum() / max(ph.F0_gain[mem].sum(), 1e-9))
        lesion.clear(wu.phys)
    ratios = {}
    for lift, kg in lifts.items():
        tu, tm = static_torques(wu, lift, kg), static_torques(wm, lift, MODEL_1RM[lift])
        for j, groups in LIFT_JOINTS[lift]:
            r = tu[j] / max(tm[j], 1e-6)
            log(f"  {lift} {j}: 사용자 {kg:.0f} kg {tu[j]:.0f} Nm ÷ 모델 {MODEL_1RM[lift]:.0f} kg {tm[j]:.0f} Nm = ×{r:.2f}  (kg 비율 ×{kg / MODEL_1RM[lift]:.2f})")
            for g in groups:
                a = avail.get(g, 1.0)
                if a < 0.999:
                    log(f"    {g}: 손상으로 남은 몫 {a:.0%} → 남은 근육 ×{r / max(a, 0.2):.2f}")
                ratios.setdefault(g, []).append(r / max(a, 0.2))
        for g in KG_ONLY.get(lift, ()):
            ratios.setdefault(g, []).append(kg / MODEL_1RM[lift])
    return {g: round(float(np.clip(np.exp(np.mean(np.log(v))), 0.5, 2.0)), 3) for g, v in ratios.items()}


def apply_to_save(profile: dict, save_path=None, log=print, method="torque"):
    """저장된 몸에 적용 (훈련 기록·성장은 그대로, 유전형만 바꿈)."""
    import warnings
    warnings.filterwarnings("ignore")
    from .body import Genome
    from .world import World
    upd, notes = genome_updates(profile)
    if method == "torque" and profile.get("one_rm_kg"):
        fc = torque_fiber_counts(profile, save_path, log)
        if fc:
            upd["fiber_count"] = fc
            notes = [n for n in notes if not n.startswith("근섬유 수")] + ["근섬유 수 배율 (역동역학): " + ", ".join(f"{g} ×{v}" for g, v in fc.items())]
    w = World()
    if save_path and os.path.exists(save_path):
        w.phys.load(save_path)
    g = w.body.genome.to_dict()
    fc = dict(g.get("fiber_count", {}))
    fc.update(upd.pop("fiber_count", {}))
    g.update(upd)
    g["fiber_count"] = fc
    w.body.set_genome(Genome.from_dict(g), reset_fat="fat_frac" in upd)
    w.phys.apply()
    if "lesions" in profile:
        # 근육 손실 (파열·마비·부분): 측정값 파일의 목록으로 바꿈 (빈 목록 = 모두 해제)
        from . import lesion
        lesion.clear(w.phys)
        notes += ["근육 손실: " + d for d in lesion.apply(w.phys, profile["lesions"])] if profile["lesions"] else ["근육 손실 없음 (해제)"]
    w.phys.save(save_path) if save_path else w.phys.save()
    for n in notes:
        log("  " + n)
    log("체절 길이 cm: " + ", ".join(f"{k} {v:.1f}" for k, v in w.body.segment_lengths().items()) + f"   몸무게 {w.body.mass_kg:.1f} kg")
    return w


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("profile")
    p.add_argument("--apply", action="store_true")
    p.add_argument("--save", default=None)
    p.add_argument("--kg-ratio", action="store_true", help="예전 방식: 1RM kg 비율로 근력 보정 (역동역학 대신)")
    a = p.parse_args()
    with open(a.profile, encoding="utf-8") as f:
        prof = json.load(f)
    if a.apply:
        apply_to_save(prof, a.save, method="kg" if a.kg_ratio else "torque")
    else:
        upd, notes = genome_updates(prof)
        if not a.kg_ratio and prof.get("one_rm_kg"):
            fc = torque_fiber_counts(prof, a.save)
            if fc:
                upd["fiber_count"] = fc
                notes.append("근섬유 수 배율 (역동역학): " + ", ".join(f"{g} ×{v}" for g, v in fc.items()))
        for n in notes:
            print("  " + n)
        print(json.dumps(upd, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
