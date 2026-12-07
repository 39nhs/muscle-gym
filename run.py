"""Muscle Gym 실행:  python run.py

환경변수 MUSCLEGYM_AUTOTEST=초  → 여러 동작/디버그 기능을 자동으로 돌려보고 종료 (스모크 테스트).
"""
import os
import sys
import traceback
import warnings

warnings.filterwarnings("ignore")
# 작은 행렬(수백 x 수백)이라 BLAS 멀티스레드는 오히려 느림
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from musclegym.app import App  # noqa: E402


def autotest(app: App, seconds: float):
    import time
    from musclegym import debugtools
    from musclegym.overlay import COLOR_MODES
    keys = ["pushup", "pullup", "front_lever", "planche", "human_flag", "squat"]
    modes = list(COLOR_MODES)
    t0 = time.time()
    state = {"i": -1}
    app.w.phys.god_mode = True  # 잠긴 기술도 열기 (잠김 대화상자 방지)
    errors = []

    def step():
        try:
            el = time.time() - t0
            i = int(el / (seconds / len(keys)))
            if i >= len(keys):
                print("AUTOTEST 진단:\n" + debugtools.self_test(app.w))
                print("AUTOTEST OK" if not errors else f"AUTOTEST 오류 {errors}")
                app.quit()
                return
            if i != state["i"]:
                state["i"] = i
                app.tv.selection_set(keys[i])
                app.start_selected()
                app.ov.mode = modes[i % len(modes)]
                for k in app.ov.show:
                    app.ov.show[k] = True
                app.nb.select(i % len(app.nb.tabs()))
                print(f"[autotest] {keys[i]} mode={app.ov.mode} rt=x{app.w.rt_factor:.2f} err={app.w.pose_err:.1f}")
            app.root.after(200, step)
        except Exception:
            errors.append(traceback.format_exc())
            print(traceback.format_exc())
            app.root.after(200, step)

    app.root.after(500, step)


if __name__ == "__main__":
    app = App()
    if os.environ.get("MUSCLEGYM_AUTOTEST"):
        autotest(app, float(os.environ["MUSCLEGYM_AUTOTEST"]))
    app.run()
