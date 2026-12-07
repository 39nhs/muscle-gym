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
근력 보정: 1RM ÷ 모델 기준 1RM 비율로 관련 근육군의 근섬유 수(최대 근력)를 곱함 (여러 운동이 같은 근육군을 쓰면 기하평균).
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


def apply_to_save(profile: dict, save_path=None, log=print):
    """저장된 몸에 적용 (훈련 기록·성장은 그대로, 유전형만 바꿈)."""
    import warnings
    warnings.filterwarnings("ignore")
    from .body import Genome
    from .world import World
    upd, notes = genome_updates(profile)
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
    w.phys.save(save_path) if save_path else w.phys.save()
    for n in notes:
        log("  " + n)
    log("체절 길이 cm: " + ", ".join(f"{k} {v:.1f}" for k, v in w.body.segment_lengths().items()) + f"   몸무게 {w.body.total_kg:.1f} kg")
    return w


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("profile")
    p.add_argument("--apply", action="store_true")
    p.add_argument("--save", default=None)
    a = p.parse_args()
    with open(a.profile, encoding="utf-8") as f:
        prof = json.load(f)
    if a.apply:
        apply_to_save(prof, a.save)
    else:
        upd, notes = genome_updates(prof)
        for n in notes:
            print("  " + n)
        print(json.dumps(upd, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
