"""개인 결과 보고서 — 측정값·몸·생리 회귀 시험·운동별 최적 기법(검증)·파레토 선택지를 한 장(마크다운)으로.

  python -m musclegym.report                       # ~/.muscle_gym 의 결과로 보고서
  python -m musclegym.report --profile docs/person_example.json --out report.md

먼저 결과를 만들어 둠: python -m musclegym.validate,  python -m musclegym.technique <동작> ... (tech_*.json)
"""
from __future__ import annotations

import glob
import json
import os
import time

HOME = os.path.join(os.path.expanduser("~"), ".muscle_gym")


def _load(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def build(profile=None, out=None):
    L = [f"# 개인 운동 시뮬레이션 보고서", "", f"작성: {time.strftime('%Y-%m-%d %H:%M')} · Muscle Gym (MuJoCo MyoFullBody 416 근육)", ""]
    if profile:
        from .person import genome_updates
        upd, notes = genome_updates(profile)
        L += ["## 측정값 → 몸", ""] + [f"- {n}" for n in notes] + [""]
    try:
        import warnings
        warnings.filterwarnings("ignore")
        from .world import World
        w = World()
        seg = w.body.segment_lengths()
        L += ["## 현재 몸 (저장 상태)", "",
              f"- 체절 길이 cm: " + ", ".join(f"{k} {v:.1f}" for k, v in seg.items()),
              f"- 몸무게 {w.body.mass_kg:.1f} kg, 체지방 {w.body.fat_pct():.1f} %, 근육량 {getattr(w.body, 'muscle_kg', 0.0):.1f} kg"]
        L += [f"- 근육 손실: {d}" for d in w.phys.lesion_desc] + [""]
    except Exception as e:      # 보고서는 몸 없이도 만듦
        L += [f"(몸 정보 못 읽음: {e!r})", ""]
    v = _load(os.path.join(HOME, "validate.json"))
    if v:
        L += ["## 생리 회귀 시험 (모델 신뢰 범위)", "", "| 항목 | 측정 | 기준 | 판정 |", "|---|---|---|---|"]
        for label, val, ref, src, res_, verdict in v["rows"]:
            L.append(f"| {label} | {val} | {ref} | {verdict} |")
        L += ["", "경고(알려진 한계) 항목이 걸린 결과는 해석에 주의.", ""]
    techs = sorted(glob.glob(os.path.join(HOME, "learn", "tech_*.json")))
    if techs:
        L += ["## 운동별 최적 기법 (같은 과제를 가장 적은 근육 대사로)", ""]
    for t in techs:
        r = _load(t)
        if not r or not r.get("best"):
            continue
        knobs = r["knobs"]
        name = os.path.basename(t)[5:-5]
        bike = r["key"] == "bike"
        unit = "W/W" if bike else "J/회"
        L += [f"### {name} — {r['opts'].get('kg', '')}{' kg' if not bike else ''}{' · 유전형 ' + json.dumps(r['opts'].get('genome'), ensure_ascii=False) if r['opts'].get('genome') else ''}", ""]
        bp = r["best_params"]
        L.append("- **찾은 기법**: " + ", ".join(f"{k['label']} {bp[k['key']]:.3g} {k['unit']}" for k in knobs))
        if r.get("verify"):
            L += ["", "| 후보 | 평균 ± 표준편차 | 실패 |", "|---|---|---|"]
            for vv in r["verify"]:
                tag = " (기준)" if vv["is_base"] else ""
                m = f"{vv['mean']:.{2 if bike else 0}f} ± {vv['sd']:.{2 if bike else 0}f} {unit}" if vv["mean"] is not None else "실패"
                ps = ", ".join(f"{k}={v:.3g}" for k, v in vv["params"].items())     # (중첩 따옴표 f-string 은 3.12+ 전용)
                L.append(f"| {ps}{tag} | {m} | {vv['fails']}/3 |")
        if r.get("pareto"):
            objs = [k for k in r["pareto"][0] if k != "params"]
            L += ["", f"파레토 선택지 (상위 5, {' · '.join(objs)}):", "", "| 기법 | " + " | ".join(objs) + " |", "|---|" + "---|" * len(objs)]
            for pp in r["pareto"][:5]:
                L.append("| " + ", ".join(f"{k}={pp['params'][k]:.3g}" for k in pp["params"]) + " | "
                         + " | ".join(f"{pp[k]:.{0 if k == 'lumbar_N' else 2}f}" for k in objs) + " |")
        L.append("")
    L += ["## 주의", "", "- 모델 결과입니다. 의학·훈련 처방이 아니며, 회귀 시험의 경고 항목(예: 자전거 효율, 무릎·발목 최대 토크)은 알려진 한계입니다.",
          "- 같은 기법 반복 평가의 잡음은 ±0.3–0.8 % — 1.5 % 보다 작은 차이는 같은 것으로 보세요.", ""]
    text = "\n".join(L)
    out = out or os.path.join(HOME, "report.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write(text)
    return out


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--profile", default=None)
    p.add_argument("--out", default=None)
    a = p.parse_args()
    prof = _load(a.profile) if a.profile else None
    print("보고서:", build(prof, a.out))


if __name__ == "__main__":
    main()
