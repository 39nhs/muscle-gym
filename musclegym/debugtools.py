"""디버그 도구: CSV 기록, 상태 스냅샷, 자가 진단, 스크린샷, 근육/관절 리포트."""
from __future__ import annotations

import csv
import os
import time

import mujoco
import numpy as np

from .muscle_curves import muscle_gain_vec

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "debug_output")


def _out(name: str) -> str:
    os.makedirs(OUT_DIR, exist_ok=True)
    return os.path.join(OUT_DIR, name)


class Recorder:
    """매 제어 틱마다 시간, 자세 오차, 근육 활성도, 관절 각도를 CSV 로."""

    def __init__(self, world):
        self.w = world
        self.f = None
        self.writer = None
        self.path = ""
        self.rows = 0

    def start(self):
        w = self.w
        self.path = _out(time.strftime("record_%Y%m%d_%H%M%S.csv"))
        self.f = open(self.path, "w", newline="", encoding="utf-8")
        self.writer = csv.writer(self.f)
        jn = [mujoco.mj_id2name(w.m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(1, w.m.njnt)]
        self.writer.writerow(["time", "activity", "pose_err", "hold", "reps"] + [f"act:{n}" for n in w.anat.names]
                             + [f"q:{n}" for n in jn])
        self.rows = 0
        return self.path

    def tick(self):
        if not self.writer:
            return
        w = self.w
        m, d = w.m, w.d
        q = [d.qpos[m.jnt_qposadr[j]] for j in range(1, m.njnt)]
        self.writer.writerow([f"{d.time:.4f}", w.act.key, f"{w.pose_err:.3f}", f"{w.hold_time:.3f}", w.reps]
                             + [f"{v:.4f}" for v in d.act[w.ctrl.actadr]] + [f"{v:.5f}" for v in q])
        self.rows += 1

    def stop(self):
        if self.f:
            self.f.close()
        self.f = None
        self.writer = None
        return self.path, self.rows


def snapshot(world) -> dict:
    d = world.d
    return dict(qpos=d.qpos.copy(), qvel=d.qvel.copy(), act=d.act.copy(), time=d.time,
                mocap_pos=d.mocap_pos.copy(), mocap_quat=d.mocap_quat.copy(), eq_active=d.eq_active.copy(),
                act_key=world.act.key, supports=list(world.active_supports), t_act=world.t_act,
                t_plan=world.t_plan, plan_rate=world.plan_rate)


def restore(world, snap: dict):
    d = world.d
    if world.act.key != snap["act_key"]:
        world.start(snap["act_key"])
    d.qpos[:] = snap["qpos"]; d.qvel[:] = snap["qvel"]; d.act[:] = snap["act"]; d.time = snap["time"]
    d.mocap_pos[:] = snap["mocap_pos"]; d.mocap_quat[:] = snap["mocap_quat"]; d.eq_active[:] = snap["eq_active"]
    world.active_supports = list(snap["supports"])
    world._sync_supports()
    world.t_act = snap["t_act"]
    world.t_plan = snap.get("t_plan", snap["t_act"])
    world.plan_rate = snap.get("plan_rate", 1.0)
    mujoco.mj_forward(world.m, d)


def self_test(world) -> str:
    """모델/제어기 무결성 검사."""
    m, d = world.m, world.d
    lines = []
    ctrl = world.ctrl
    # 1) 근육 곡선 벡터화 vs MuJoCo 원본
    g, FL, FV, b = muscle_gain_vec(m, d, ctrl.mus)
    g2 = np.array([mujoco.mju_muscleGain(d.actuator_length[i], d.actuator_velocity[i], m.actuator_lengthrange[i],
                                         m.actuator_acc0[i], m.actuator_gainprm[i][:9]) for i in ctrl.mus])
    b2 = np.array([mujoco.mju_muscleBias(d.actuator_length[i], m.actuator_lengthrange[i], m.actuator_acc0[i],
                                         m.actuator_biasprm[i][:9]) for i in ctrl.mus])
    lines.append(f"[근육 곡선] gain 최대오차 {np.abs(g - g2).max():.2e}, bias 최대오차 {np.abs(b - b2).max():.2e}  "
                 + ("OK" if np.abs(g - g2).max() < 1e-6 and np.abs(b - b2).max() < 1e-6 else "불일치!"))
    # 2) 예측 근육 토크 vs 실제 qfrc_actuator
    T = ctrl._T(d)
    pred = ctrl.tau_mus
    real = T.T @ d.qfrc_actuator
    err = np.abs(pred - real)[6:]
    lines.append(f"[근육 토크 예측] 최대 오차 {err.max():.1f} Nm (활성화 지연 때문에 0 은 아님)")
    # 3) 등식 구속 위반
    viol = 0.0
    for dp in ctrl.dep:
        if dp["q2"] < 0:
            continue
        x = d.qpos[dp["q2"]] - m.qpos0[dp["q2"]]
        c = dp["c"]
        target = m.qpos0[dp["q1"]] + c[0] + c[1] * x + c[2] * x**2 + c[3] * x**3 + c[4] * x**4
        viol = max(viol, abs(d.qpos[dp["q1"]] - target))
    lines.append(f"[종속 관절 구속] 최대 위반 {np.degrees(viol):.2f}°  " + ("OK" if viol < 0.05 else "큼"))
    # 4) 지지점 드리프트
    for s in world.active_supports:
        p = d.xpos[world.gm.support_body[s]]
        g_ = d.mocap_pos[world.gm.support_mocap[s]]
        lines.append(f"[지지 {s}] 손잡이와 거리 {np.linalg.norm(p - g_) * 1000:.1f} mm")
    # 5) 근육군 미배정
    lines.append(f"[근육군] 근육 {len(world.anat.names)}개, 미배정 {len(world.anat.unassigned)}개 {world.anat.unassigned[:5]}")
    # 6) 수치
    lines.append(f"[수치] qpos 유한: {np.all(np.isfinite(d.qpos))}, 최대 |qvel| {np.abs(d.qvel).max():.1f}, "
                 f"nefc {d.nefc}, ncon {d.ncon}, 제어 풀이 {ctrl.solve_ms:.2f} ms ({ctrl.as_iters_used} 반복)")
    lines.append(f"[QP] 관절 잔차(정규화) {ctrl.fit_rel:.4f}, 루트 잔차 {np.abs(ctrl.root_residual).max():.1f}")
    return "\n".join(lines)


def screenshot(world, overlay, cam=None, w=1280, h=720) -> str:
    m = world.m
    r = mujoco.Renderer(m, h, w)
    if cam is None:
        cam = mujoco.MjvCamera()
        cam.lookat[:] = world.d.subtree_com[world.gm.root_body]
        cam.distance = 3.2
        cam.azimuth = 120
        cam.elevation = -15
    r.update_scene(world.d, cam)
    overlay.draw(r.scene, reset=False)  # 모델 위에 소품/디버그 오버레이 추가
    img = r.render()
    path = _out(time.strftime("shot_%Y%m%d_%H%M%S.png"))
    try:
        from PIL import Image
        Image.fromarray(img).save(path)
    except ImportError:
        path = path.replace(".png", ".npy")
        np.save(path, img)
    r.close()
    return path


def muscle_report(world, i: int) -> str:
    w = world
    m, d = w.m, w.d
    c = w.ctrl
    a_id = c.mus[i]
    F0 = m.actuator_gainprm[a_id, 2]
    g = w.anat.group_of[i]
    lines = [
        f"근육: {w.anat.names[i]}   (그룹: {w.anat.labels[g] if g >= 0 else '-'})",
        f"최대 등척력 F0 = {F0:.0f} N   (기본 {w.phys.F0_gain[i]:.0f} N × 성장 {w.phys.growth[i]:.2f})",
        f"활성도 act = {d.act[c.actadr[i]]:.3f}   명령 ctrl = {d.ctrl[a_id]:.3f}   최적해 a = {c.a[i]:.3f}   상한 a_max = {c.amax[i]:.3f}",
        f"힘 = {d.actuator_force[a_id]:.1f} N   (능동 {c.gain[i] * d.act[c.actadr[i]]:.1f}, 수동 {c.passive[i]:.1f})",
        f"길이 = {d.actuator_length[a_id]*100:.2f} cm   속도 = {d.actuator_velocity[a_id]*100:.1f} cm/s   "
        f"범위 [{m.actuator_lengthrange[a_id,0]*100:.1f}, {m.actuator_lengthrange[a_id,1]*100:.1f}] cm",
        f"FL = {c.FL[i]:.3f}   FV = {c.FV[i]:.3f}",
        f"유전: 근섬유 수 x{w.body.fiber_count[i]:.2f}  속근 {w.body.fast[i]:.0%}  부착점 x{w.body.insertion[i]:.2f}  "
        f"굵기 x{w.phys.size[i]:.2f} (상한 {w.body.genome.size_max:.2f})",
        f"급성피로 {w.phys.fatigue[i]:.2f}  글리코겐 {w.phys.glyco[i]:.0%}  손상 {w.phys.damage[i]:.2f}  "
        f"근육통 {w.phys.soreness[i]:.2f}  부상 {w.phys.injury[i]:.2f}  반복적응 {w.phys.rbe[i]:.2f}  신경적응 {w.phys.neural[i]:.0%}",
        f"오늘 자극 = {w.phys.stimulus[i]:.4f}   대기 중 합성 신호 = {w.phys.anabolic[i]:.4f}   추정 근육 질량 {w.body.muscle_mass0[i]*w.phys.growth[i]*1000:.0f} g",
        "모멘트암 (cm, 관절별):",
    ]
    row = c.R[a_id]
    for dof in np.argsort(-np.abs(row))[:8]:
        if abs(row[dof]) < 1e-5:
            break
        lines.append(f"   {c.dof_name(dof):28s} {row[dof]*100:+.2f}")
    return "\n".join(lines)


def joint_report(world, j: int) -> str:
    w = world
    m, d = w.m, w.d
    c = w.ctrl
    qa, dv = m.jnt_qposadr[j], m.jnt_dofadr[j]
    nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
    col = c.col[dv]
    lines = [
        f"관절: {nm}  ({'종속' if col < 0 else '독립'})",
        f"각도 = {np.degrees(d.qpos[qa]):.1f}°   목표 = {np.degrees(c.q_target[qa]):.1f}°   "
        f"범위 [{np.degrees(m.jnt_range[j,0]):.0f}, {np.degrees(m.jnt_range[j,1]):.0f}]°",
        f"속도 = {np.degrees(d.qvel[dv]):.1f}°/s   목표가속 = {c.qacc_des[dv]:.1f} rad/s²",
        f"kp = {c.kp[dv]:.0f}   kd = {c.kd[dv]:.1f}   순응가중 = {c.track_w[dv]:.2f}",
    ]
    if col >= 0:
        lines.append(f"필요 토크 h = {c.h[col]:.1f} Nm   근육 토크 = {c.tau_mus[col]:.1f} Nm   부족 = {c.deficit[dv]:.1f} Nm")
        R = c.R[c.mus][:, dv]
        contrib = R * c.gain * c.a
        lines.append("기여 근육 Top 8 (Nm):")
        for i in np.argsort(-np.abs(contrib))[:8]:
            if abs(contrib[i]) < 0.05:
                break
            lines.append(f"   {w.anat.names[i]:18s} {contrib[i]:+8.1f}   (a={c.a[i]:.2f})")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 근육이 실제로 뼈를 '당기는지' 검증
# (근육 이름, 관절, 기대 부호: + 는 그 관절 좌표가 커지는 방향, 해부학적 기능)
PULL_EXPECT = [
    ("BIClong", "elbow_flexion_r", +1, "이두 → 팔꿈치 굽힘"),
    ("BRA", "elbow_flexion_r", +1, "상완근 → 팔꿈치 굽힘"),
    ("TRIlat", "elbow_flexion_r", -1, "삼두 → 팔꿈치 폄"),
    ("BIClong_l", "elbow_flexion_l", +1, "왼 이두 → 팔꿈치 굽힘"),
    ("DELT1", "shoulder_elv_r", +1, "전면 삼각근 → 팔 들기"),
    ("vasint_r", "knee_angle_r", -1, "중간광근 → 무릎 폄"),
    ("semiten_r", "knee_angle_r", +1, "반건양근 → 무릎 굽힘"),
    ("recfem_r", "hip_flexion_r", +1, "대퇴직근 → 고관절 굽힘"),
    ("glmax2_r", "hip_flexion_r", -1, "대둔근 → 고관절 폄"),
    ("iliacus_r", "hip_flexion_r", +1, "장골근 → 고관절 굽힘"),
    ("soleus_r", "ankle_angle_r", -1, "가자미근 → 발목 저측굴곡"),
    ("tibant_r", "ankle_angle_r", +1, "전경골근 → 발목 배측굴곡"),
    ("gasmed_r", "knee_angle_r", +1, "비복근 → 무릎 굽힘(이관절근)"),
    ("rect_abd_r", "flex_extension", -1, "복직근 → 몸통 굽힘"),
    ("IL_L1_r", "flex_extension", +1, "장늑근 → 몸통 폄"),
    ("FDP3", "mcp3_flexion_r", +1, "심지굴근 → 손가락 굽힘"),
    ("EDC3", "mcp3_flexion_r", -1, "총지신근 → 손가락 폄"),
]


def _site_path(m, a):
    """순수 경유점(사이트)만으로 된 근육이면 사이트 목록, 아니면 None."""
    t = m.actuator_trnid[a, 0]
    adr, num = m.tendon_adr[t], m.tendon_num[t]
    types = m.wrap_type[adr:adr + num]
    if np.any(types != mujoco.mjtWrap.mjWRAP_SITE):
        return None
    return [int(m.wrap_objid[k]) for k in range(adr, adr + num)]


def verify_muscle_pull(world) -> str:
    m = world.m
    c = world.ctrl
    d = mujoco.MjData(m)
    base_q = m.key_qpos[0].copy() if m.nkey else m.qpos0.copy()
    # 근육이 일하는 중간 범위 자세 (끝 범위에선 일부 근육 모멘트암이 0 근처라 방향 판정이 애매)
    for jn, deg in (("elbow_flexion_r", 60), ("elbow_flexion_l", 60), ("shoulder_elv_r", 35), ("shoulder_elv_l", 35),
                    ("elv_angle_r", 60), ("elv_angle_l", 60), ("hip_flexion_r", 30), ("knee_angle_r", 30),
                    ("flex_extension", -10), ("mcp3_flexion_r", 30)):
        jj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)
        base_q[m.jnt_qposadr[jj]] = np.radians(deg)
    base_q = c.consistent(base_q)
    lines = ["== 근육이 뼈를 당기는 로직 검증 (별도 시뮬레이션 사본, 중간 범위 자세) =="]
    R = np.zeros((m.nu, m.nv))

    def setup(act_id=None, level=1.0):
        mujoco.mj_resetData(m, d)
        d.qpos[:] = base_q
        d.act[:] = 0
        d.ctrl[:] = 0
        if act_id is not None:
            d.act[m.actuator_actadr[act_id]] = level
            d.ctrl[act_id] = level
        mujoco.mj_forward(m, d)

    # 1) 전체 근육: 당기기만 / 경유점 힘 재구성 / 내력(운동량 보존)
    push, recon_err, root_err, n_recon = 0, 0.0, 0.0, 0
    for k, a in enumerate(c.mus):
        setup(a)
        F = d.actuator_force[a]
        if F > 1e-9:
            push += 1
        mujoco.mju_sparse2dense(R, d.actuator_moment, d.moment_rownnz, d.moment_rowadr, d.moment_colind)
        own = R[a] * F                      # 이 근육 하나가 만드는 일반화력
        # 내력: 근육 하나가 몸 전체에 주는 알짜 일반화력(루트 6자유도)은 0
        root_err = max(root_err, float(np.abs(own[:6]).max()) / max(abs(F), 1e-6))
        sites = _site_path(m, a)
        if sites is None or abs(F) < 1e-6:
            continue
        # 경유점에서 이웃 점을 향해 |F| 로 당기는 힘을 뼈에 직접 가해 합산
        qf = np.zeros(m.nv)
        for s0, s1 in zip(sites[:-1], sites[1:]):
            b0, b1 = m.site_bodyid[s0], m.site_bodyid[s1]
            if b0 == b1:
                continue
            p0, p1 = d.site_xpos[s0], d.site_xpos[s1]
            u = (p1 - p0) / max(np.linalg.norm(p1 - p0), 1e-12)
            f = abs(F) * u
            tmp = np.zeros(m.nv)
            mujoco.mj_applyFT(m, d, f, np.zeros(3), p0, b0, tmp); qf += tmp
            tmp[:] = 0
            mujoco.mj_applyFT(m, d, -f, np.zeros(3), p1, b1, tmp); qf += tmp
        err = np.abs(qf - own).max() / max(np.abs(own).max(), 1e-6)
        recon_err = max(recon_err, float(err))
        n_recon += 1
    lines.append(f"[당기기만 함] 미는 힘을 낸 근육 {push}/{len(c.mus)}개  " + ("OK" if push == 0 else "문제!"))
    lines.append(f"[뼈 부착점 힘 재구성] 경유점 근육 {n_recon}개: 부착점마다 다음 경유점을 향해 당기는 힘으로 계산한 관절 토크와 "
                 f"MuJoCo 근육 토크의 최대 상대오차 {recon_err:.1e}  " + ("OK" if recon_err < 1e-6 else "불일치!"))
    lines.append(f"[내력·작용반작용] 근육 하나가 몸 전체(루트)에 주는 알짜 힘/토크 ÷ 근력 최대 {root_err:.1e}  "
                 + ("OK" if root_err < 1e-6 else "불일치!"))

    # 2) 가상일: 모멘트암 = −∂(근육 길이)/∂(관절각)  (MuJoCo: qfrc = 모멘트ᵀ·힘, 힘<0 이 당김)
    vw = 0.0
    for name, jname, sgn, desc in PULL_EXPECT:
        a = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if a < 0 or j < 0:
            continue
        setup(a)
        mujoco.mju_sparse2dense(R, d.actuator_moment, d.moment_rownnz, d.moment_rowadr, d.moment_colind)
        qa, dv = m.jnt_qposadr[j], m.jnt_dofadr[j]
        eps = 1e-5
        q1 = base_q.copy(); q1[qa] += eps
        q2 = base_q.copy(); q2[qa] -= eps
        d.qpos[:] = q1; mujoco.mj_forward(m, d); L1 = d.actuator_length[a]
        d.qpos[:] = q2; mujoco.mj_forward(m, d); L2 = d.actuator_length[a]
        dLdq = (L1 - L2) / (2 * eps)
        vw = max(vw, abs(dLdq - R[a, dv]))
    lines.append(f"[가상일] 모멘트암 vs ∂길이/∂관절각 최대 차이 {vw*1000:.3f} mm  " + ("OK" if vw < 1e-4 else "확인 필요"))

    # 3) 해부학 방향: 근육 하나만 켜고(중력 0, 몸통 고정) 0.15초 → 관절이 기대 방향으로 도는지
    g0 = m.opt.gravity.copy()
    m.opt.gravity[:] = 0
    ok_all = True
    lines.append("[해부학 방향 테스트] 근육 단독 활성 (중력 0, 골반 고정), 수동 장력 효과는 '근육 끈 상태'를 빼서 제거")
    try:
        for name, jname, sgn, desc in PULL_EXPECT:
            a = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jname)
            if a < 0 or j < 0:
                lines.append(f"   {name}: 모델에 없음")
                continue
            qa, dv = m.jnt_qposadr[j], m.jnt_dofadr[j]
            res = []
            for lvl in (0.0, 1.0):
                setup(a, lvl)
                L0 = d.actuator_length[a]
                tq = d.qfrc_actuator[dv]
                for _ in range(75):
                    d.ctrl[:] = 0
                    d.ctrl[a] = lvl
                    d.qvel[:6] = 0
                    mujoco.mj_step(m, d)
                res.append((d.qpos[qa], d.actuator_length[a] - L0, tq))
            dq = res[1][0] - res[0][0]
            dL = res[1][1] - res[0][1]
            dtq = res[1][2] - res[0][2]
            biart = name.startswith("gas")      # 이관절근: 다른 관절(발목) 운동이 우세할 수 있어 토크만 판정
            ok = (np.sign(dtq) == sgn) and (biart or np.sign(dq) == sgn or abs(dq) < np.radians(1)) and dL < 0
            ok_all &= bool(ok)
            lines.append(f"   {'OK ' if ok else 'NG '} {desc:24s} 토크 {dtq:+8.1f} Nm  관절 {np.degrees(dq):+6.1f}°  "
                         f"근육 길이 {dL*1000:+6.1f} mm(짧아짐=당김)")
    finally:
        m.opt.gravity[:] = g0
    lines.append("결론: " + ("근육은 경유점을 통해 뼈를 당기기만 하고, 해부학적으로 맞는 방향으로 관절을 돌립니다."
                            if ok_all and push == 0 and recon_err < 1e-6 else "일부 항목 확인 필요 (위 NG 참고)"))
    return "\n".join(lines)
