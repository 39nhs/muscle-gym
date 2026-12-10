"""빠른 회귀 단위 시험 (~30 s): 예전에 있었던 버그가 다시 생기지 않게.

  python -m unittest discover -s tests -v

저장 파일은 임시 폴더에만 씀 (사용자 저장 ~/.muscle_gym_save.json 은 건드리지 않음).
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_HOME = tempfile.mkdtemp(prefix="mg_test_")              # 홈을 임시 폴더로 → 사용자 저장을 읽거나 덮어쓰지 않음
os.environ["USERPROFILE"] = os.environ["HOME"] = _HOME
warnings.filterwarnings("ignore")


class QuickTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from musclegym.world import World
        cls.w = World()
        cls.w.phys.no_injury = True

    # 몸 질량에 자전거 크랭크·페달이 섞이지 않음 (B-05)
    def test_human_excludes_bike(self):
        w = self.w
        m = w.m
        rid = m.body_rootid[w.gm.root_body]
        self.assertTrue(all(m.body_rootid[b] == rid for b in w.body.human))
        names = {m.body(b).name for b in w.body.human}
        self.assertFalse({"bike_crank", "bike_pedal_r", "bike_pedal_l"} & names)

    # 요추 관절 목록에 L5/S1 주 자유도, 순 토크는 L5/S1 3축만 (B-03)
    def test_lumbar_dofs(self):
        from musclegym.joints import JOINTS
        self.assertIn("flex_extension", JOINTS["lumbar"][0])
        J = self.w.h.joints
        if not J.ready:
            J.setup(self.w.m, self.w.d, self.w.ctrl.mus, self.w.anat)
        m = self.w.m
        fe = int(m.jnt_dofadr[m.joint("flex_extension").id])
        self.assertIn(fe, J.dofs["lumbar"])
        self.assertEqual(len(J.tdofs["lumbar"]), 3)
        self.assertIn(fe, J.tdofs["lumbar"])

    # 저장·불러오기 뒤 첫 갱신에서 피로가 지워지지 않음 (B-09)
    def test_fatigue_survives_save_load(self):
        from musclegym.world import World
        ph = self.w.phys
        ph.fatigue[:] = 0.4
        ph.fat_fast, ph.fat_slow = 0.28 * np.ones_like(ph.fatigue), 0.12 * np.ones_like(ph.fatigue)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "save.json")
            ph.save(path)
            w2 = World()
            self.assertTrue(w2.phys.load(path))
        w2.phys.pass_time(10 / 3600)                     # 10 초 휴식
        f = float(w2.phys.fatigue.mean())
        self.assertGreater(f, 0.3)                       # 0.28·e^(−10/40) + 0.12·e^(−10/240) ≈ 0.33
        self.assertLess(f, 0.4)
        ph.fatigue[:] = 0
        ph.fat_fast[:] = 0
        ph.fat_slow[:] = 0

    # 세트 시계가 실제 시간과 같이 감 (B-08: 세션 틱은 _run_steps 안에서 한 번만)
    def test_session_clock(self):
        from musclegym.equipment import TrainingSession
        w = self.w
        sess = TrainingSession("squat", 0.0, sets=1, reps=3, rest_s=10, warmup=False)
        w.session = sess
        sess.start(w)
        t0 = w.t_act
        for _ in range(40):
            w._run_steps(5)
        w.session = None
        self.assertAlmostEqual(sess.t, w.t_act - t0, delta=0.02)

    # 빈 봉보다 가벼운 워밍업 → 계획 무게를 실제 봉 무게로 (B-12)
    def test_warmup_load_sync(self):
        from musclegym.equipment import TrainingSession
        w = self.w
        sess = TrainingSession("back_squat", 40.0, sets=1, reps=3, rest_s=10, warmup=True)
        sess.start(w)
        self.assertEqual(sess.plan[0]["load"], w.equipment.load_kg)
        self.assertGreaterEqual(sess.plan[0]["load"], w.equipment.bar_kg)

    # 키프레임 보간: 키프레임을 지나고, 2장이면 선형 그대로, t=0 의 기준 속도 0 (B-07)
    def test_keyframe_interp(self):
        w = self.w
        w.start("squat")
        f0, f1 = [q.copy() for q in w.frames_q]
        mid = 0.5 * (f0 + f1)
        mid[3:7] /= np.linalg.norm(mid[3:7])
        w.frames_q = [f0, mid, f1]
        T = w.act.period * w.period_scale / w.tempo
        w.t_plan = 0.0                  # 목표는 계획 시계를 따름 (근력이 모자라면 느려짐)
        np.testing.assert_allclose(w._target(), f0, atol=1e-9)
        w.t_plan = 0.5 * T
        np.testing.assert_allclose(w._target(), f1, atol=1e-9)
        w.t_plan = 0.0
        w._ref_derivs()
        self.assertLess(float(np.abs(w.ctrl.qvel_ref).max()), 1e-6)
        w.start("squat")

    # 바닥 데드리프트: 봉은 손가락 고리(손뼈 원점보다 아래), 시작 때 바닥이 봉 무게를 받음, 시작 가속도 ≈ 0 (3단계)
    def test_floor_deadlift_setup(self):
        import mujoco
        w = self.w
        m, g = w.m, w.gm
        kg0 = w.equipment.load_kg
        w.equipment.load_kg = 40.0
        w.start("deadlift_floor")
        sd = w.scratch
        sd.qpos[:] = w.frames_q[-1]                      # 선 자세 (팔 늘어뜨림)
        mujoco.mj_kinematics(m, sd)
        dz = sd.xpos[g.body("thirdmc_r")][2] - sd.xpos[g.body("att_eq_hand_r")][2]
        self.assertGreater(dz, 0.025)
        self.assertLess(dz, 0.05)
        self.assertAlmostEqual(w.equipment.floor_F, 40.0 * 9.81, delta=5.0)
        b = w.h.body                                     # 관절 부하 BW 기준 = 바 무게를 뺀 몸무게
        self.assertGreater(b.load_kg, 40.0 - 0.1)
        self.assertAlmostEqual(b.mass_kg, b.total_kg - b.load_kg, places=6)
        self.assertLess(b.mass_kg, b.total_kg - 39.9)
        acc = {}
        for ease in ("quintic", "cos"):
            w.act.ease = ease
            w.t_act = 0.0
            w._ref_derivs()
            acc[ease] = float(np.abs(w.ctrl.qacc_ref).max())
        w.act.ease = "quintic"
        self.assertLess(acc["quintic"], 0.2 * acc["cos"])
        w.equipment.load_kg = kg0
        w.start("squat")
        self.assertEqual(float(np.abs(m.body_pos[g.body("att_eq_hand_r")]).sum()), 0.0)   # 당기기 아닌 동작 = 손바닥
        self.assertIsNone(w.equipment.floor_z)

    # 탄성 힘줄 (실험): 켜면 발산 없이 돌고, 끄면 관절 힘 보정이 남지 않음 (4단계)
    def test_elastic_tendon_toggle(self):
        w = self.w
        w.tendon_elastic = True
        w.start("squat")
        while w.t_act < 0.3:
            w._run_steps(5)
        te = w.tendon
        self.assertTrue(np.all(np.isfinite(w.d.qpos)))
        self.assertTrue(np.all(np.isfinite(te.F)))
        self.assertGreater(float(np.abs(te.qcorr).max()), 0.0)
        w.tendon_elastic = False
        w._run_steps(5)
        self.assertEqual(float(np.abs(te.qcorr).max()), 0.0)
        w.start("squat")

    # 역동역학 1RM 보정: 같은 몸·같은 1RM = 배율 1, 대퇴가 길면 같은 1RM 에도 고관절 근력이 더 필요 (4단계)
    def test_person_torque_calibration(self):
        from musclegym.person import torque_fiber_counts
        same = torque_fiber_counts({"one_rm_kg": {"back_squat": 70}}, log=lambda *_: None)
        self.assertAlmostEqual(same["glutes"], 1.0, delta=0.01)
        long = torque_fiber_counts({"thigh_cm": 44.44, "one_rm_kg": {"back_squat": 70}}, log=lambda *_: None)
        self.assertGreater(long["glutes"], 1.1)
        self.assertLess(abs(long["quads"] - 1.0), 0.1)

    # 자전거: 다리 역기구학 푸리에 미분이 유한 차분과 맞고, 페달 구속 편향 가속도 ≈ 원심 rω² 크기 (B-01, B-02)
    def test_bike_ik_and_bias(self):
        w = self.w
        w.bike_dev.power_W, w.bike_dev.cadence_rpm = 100.0, 60.0
        w.start("bike")
        b = w.bike
        self.assertLess(np.degrees(b.fit_err), 1.5)
        th, h = 1.0, 1e-5
        d1 = b._fourier(th, 1)["r"]
        fd = (b._fourier(th + h)["r"] - b._fourier(th - h)["r"]) / (2 * h)
        np.testing.assert_allclose(d1, fd, atol=1e-5)
        while w.t_act < 2.5:
            w._run_steps(5)
        c = w.ctrl
        bias = c._bias_acc(w.d, c._T(w.d))
        om = float(w.d.qvel[w.gm.bike_dof])
        ped = np.linalg.norm(bias[-3:])
        self.assertGreater(ped, 0.3 * b.r * om ** 2)
        self.assertLess(ped, 3.0 * b.r * om ** 2 + 2.0)
        w.start("squat")

    # 근육 손실: 파열 = 능동·수동 0, 마비 = 능동 0·수동 남음, 부분 = 비율만큼; 좌우 따로; 저장·불러오기; 해제
    def test_muscle_lesion(self):
        from musclegym import lesion
        from musclegym.world import World
        w = self.w
        ph, m, nm = w.phys, w.m, w.phys.anat.names
        mus = ph.mus
        i = {n: nm.index(n) for n in ("BIClong", "BIClong_l", "soleus_r", "soleus_l", "tibant_r")}
        g0, b0 = m.actuator_gainprm[mus, 2].copy(), m.actuator_biasprm[mus, 2].copy()
        lesion.apply(ph, [dict(preset="distal_biceps", side="r"), dict(muscles=["soleus"], side="l", kind="partial", frac=0.5),
                          dict(preset="peroneal_nerve", side="r")])
        g, b, a = m.actuator_gainprm[mus, 2], m.actuator_biasprm[mus, 2], ph.amax()
        self.assertLess(g[i["BIClong"]], 1e-3 * g0[i["BIClong"]])          # 파열: 능동
        self.assertLess(b[i["BIClong"]], 1e-3 * b0[i["BIClong"]])          #        수동
        self.assertEqual(a[i["BIClong"]], 0.0)
        self.assertAlmostEqual(g[i["BIClong_l"]], g0[i["BIClong_l"]])       # 반대쪽 그대로
        self.assertAlmostEqual(g[i["soleus_l"]] / g0[i["soleus_l"]], 0.5)   # 부분 50 %
        self.assertAlmostEqual(g[i["soleus_r"]], g0[i["soleus_r"]])
        self.assertLess(g[i["tibant_r"]], 1e-3 * g0[i["tibant_r"]])         # 마비: 능동 0
        self.assertAlmostEqual(b[i["tibant_r"]], b0[i["tibant_r"]])         #        수동 남음
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "save.json")
            ph.save(path)
            w2 = World()
            self.assertTrue(w2.phys.load(path))
            w2.phys.apply()
        self.assertEqual(int(w2.phys.lesion_kind[i["BIClong"]]), lesion.RUPTURE)
        self.assertEqual(len(w2.phys.lesion_desc), 3)
        self.assertLess(w2.m.actuator_gainprm[mus[i["BIClong"]], 2], 1e-3 * g0[i["BIClong"]])
        with self.assertRaises(ValueError):
            lesion.apply(ph, dict(preset="no_such"))
        lesion.clear(ph)
        np.testing.assert_allclose(m.actuator_gainprm[mus, 2], g0)
        np.testing.assert_allclose(m.actuator_biasprm[mus, 2], b0)
        self.assertGreater(float(ph.amax()[i["BIClong"]]), 0.0)


if __name__ == "__main__":
    unittest.main()
