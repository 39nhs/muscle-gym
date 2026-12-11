"""관절·힘줄 손상, 근경련(쥐), 담 결림(근육 보호성 경직), 옆구리 결림, 갈비뼈–골반 충돌.

[관절 접촉력]  = 그 관절을 건너는 근육 힘의 합 + 외부(체중·관성·지면 반력)  (Trepczynski 2018: 근육이 지배)
  MuJoCo: 외부 성분 = 자식 몸통의 내부 상호작용력(cfrc_int, mj_rnePostConstraint),  근육 성분 = 건너는 근육(모멘트암 > 3 mm)의 힘 × 0.9
  체중 배수(BW)로 표시.  참고 실측(인공관절 계측, Bergmann 2014/2016): 무릎 걷기 2.3–2.7, 계단 3.1, 조깅 ~5 BW,
  고관절 걷기 2.6, 조깅 4.2 BW, 어깨 2 kg 들기 ~1 BW, 팔굽혀펴기 손 0.64 BW (Ebben), 요추 L5/S1 NIOSH 3.4 kN 한계.
[연골]  단기 압축(체액이 빠짐, 수 시간에 회복 — 달리기 후 다음 날 아침이면 회복) 과
  구조 손상(하중^b 누적, Miner 법칙; 성인 연골 콜라겐은 거의 재생 안 됨 — Heinemeier 2016).  b 는 문헌에 확정값이 없어 6 으로 가정.
[인대]  개인 가동범위(유연성 형질) 끝에서 하중이 걸리면 미세 손상 → 느슨해짐(일부만 회복, Provenzano 2002),
  큰 끝범위 하중 → 염좌 (2도 염좌 ~6주 회복).  끝범위에 오래 머물면 크리프 → 몇 시간 뒤 반사성 근경직 (Solomonow 2003) = '담'.
[힘줄]  변형률 = 근육 힘 ÷ 힘줄 강성.  보통 3–6 %, 6 % 넘으면 미세 손상, 8–10 % 파열 (Wren 2001).
  힘줄은 근육보다 느리게 적응(12주 이상, 높은 변형률 자극에서만 — Bohm 2015) → 근력이 빨리 늘면 힘줄 변형률↑ (Mersmann 2017).
  운동 후 콜라겐 합성은 ~24h 정점, 분해가 먼저 → 1–2일 안에 또 큰 부하면 손상 누적.
[급성/만성 부하 비율]  7일 ÷ 28일 부하 > 1.5 이면 부상 위험↑ (Gabbett 2016, 논란 있음).
[관절성 근억제]  통증·부종 → 그 관절을 건너는 근육 동원 감소 (둘 중 큰 것만, 합산 안 됨 — Rice & McNair 2010), 10–40 %.
[근경련(쥐)]  신경근 피로 × 짧아진 근육 길이 × 체질(경련 이력) × 평소보다 높은 강도 (Schwellnus 2009/2011).
  탈수·전해질은 근거 약함 → 반영 안 함.  수 초~수 분, 근육을 늘리면 빨리 풀림.
[담 결림]  허리·등 근육의 보호성 경직: 갑작스런 움직임 + 차가운/지친 근육, 끝범위 굴곡 크리프, 어색한 자세로 수면.
  1–2일에 걸쳐 풀림(반감기 ~1.5일, 1주 넘으면 비정상).  경직 = 비자발 근긴장 + 통증 + 가동범위 감소.
[옆구리 결림(ETAP)]  운동 전 음식·(특히 고장성) 음료 + 몸통이 위아래로 흔들림, 젊을수록·훈련 적을수록 잦음.
  복막 자극 가설.  근육 경련이 아님 (Morton & Callister 2015).  흔들림을 멈추면 수 분 안에 사라짐.
[갈비뼈–골반 충돌]  유연성 문제가 아니라 해부학: 11–12번 갈비뼈와 장골능 사이 간격이 골다공증성 키 감소·척추후만·측만으로
  줄었을 때만 옆으로 굽힐 때 닿음.  건강한 사람은 정상 가동범위(측굴 ~35°)로 닿지 않음.  갈비뼈가 장기를 손상시킨다는 근거는 없음.
  미끄러지는 갈비뼈 증후군(8–10번, 과유연성과 연관)은 드문 형질로.
"""
from __future__ import annotations

import mujoco
import numpy as np

JOINTS = {  # 이름: (자유도 이름들, 자식 몸통 = 접촉력 측정, 표시명)
    "lumbar": (["flex_extension", "L4_L5_FE", "L4_L5_LB", "L4_L5_AR", "L3_L4_FE", "L3_L4_LB", "L2_L3_FE", "L2_L3_LB", "L1_L2_FE", "L1_L2_LB",
                "lat_bending", "axial_rotation"], "lumbar5", "허리 (요추 L5/S1)"),
    "shoulder_r": (["elv_angle_r", "shoulder_elv_r", "shoulder1_r2_r", "shoulder_rot_r"], "humerus_r", "오른 어깨"),
    "shoulder_l": (["elv_angle_l", "shoulder_elv_l", "shoulder1_r2_l", "shoulder_rot_l"], "humerus_l", "왼 어깨"),
    "elbow_r": (["elbow_flexion_r", "pro_sup_r"], "ulna_r", "오른 팔꿈치"),
    "elbow_l": (["elbow_flexion_l", "pro_sup_l"], "ulna_l", "왼 팔꿈치"),
    "wrist_r": (["deviation_r", "flexion_r"], "lunate_r", "오른 손목"),
    "wrist_l": (["deviation_l", "flexion_l"], "lunate_l", "왼 손목"),
    "hip_r": (["hip_flexion_r", "hip_adduction_r", "hip_rotation_r"], "femur_r", "오른 고관절"),
    "hip_l": (["hip_flexion_l", "hip_adduction_l", "hip_rotation_l"], "femur_l", "왼 고관절"),
    "knee_r": (["knee_angle_r"], "tibia_r", "오른 무릎"),
    "knee_l": (["knee_angle_l"], "tibia_l", "왼 무릎"),
    "ankle_r": (["ankle_angle_r", "subtalar_angle_r"], "talus_r", "오른 발목"),
    "ankle_l": (["ankle_angle_l", "subtalar_angle_l"], "talus_l", "왼 발목"),
}
JKEYS = list(JOINTS)


class JointHealth:
    def __init__(self, h):
        self.h = h
        self.ready = False
        n = len(JKEYS)
        self.load = np.zeros(n)        # 현재 접촉력 (BW)
        self.peak = np.zeros(n)
        self.comp = np.zeros(n)        # 연골 단기 압축 (0~1)
        self.cart = np.zeros(n)        # 연골 구조 손상 (누적, 거의 영구)
        self.lax = np.zeros(n)         # 인대 느슨함
        # 어깨 관절와상완 (glenohumeral.py): [오른쪽, 왼쪽]
        self.gh_labrum = np.ones(2)    # 관절순(테두리) 높이 배율: 탈구 때 찢어짐(Bankart) → 다음 탈구가 쉬워짐
        self.gh_capsule = np.ones(2)   # 앞 관절낭 강성 배율: 탈구 때 늘어나거나 찢어짐
        self.gh_disloc = np.zeros(2)   # 1 = 지금 빠져 있음
        self.gh_count = np.zeros(2)    # 탈구 횟수
        self.gh_er_tear = np.zeros(2)  # 1 = 앞 관절낭 파열 (외회전 끝 구속 약함)
        self.sprain = np.zeros(n)      # 염좌 정도
        self.effusion = np.zeros(n)    # 부종 ml
        self.creep = 0.0               # 허리 끝범위 크리프 (지연성 담)
        self.dose_today = 0.0
        self.acute, self.chronic = 0.0, 0.0
        # 형질 (사람마다)
        self.flex = 1.0                # 가동범위 배율 (유연성)
        self.flex_train = 0.0          # 스트레칭으로 늘어난 가동범위 (ES≈1, 수 주 — Konrad 2024)
        self.beighton = 2              # 과유연성 점수 0~9 (≥6 성인 ~2 %)
        self.rib_gap = 4.0             # 12번 갈비뼈–장골능 간격 cm (건강: 정상 측굴로 닿지 않음)
        self.cramp_trait = 1.0         # 경련 체질 (이력이 있으면 ↑)
        self.slipping_rib = False
        # 상태
        self.cramp = None              # 근육별 남은 경련 시간 s
        self.guard = {"허리": 0.0, "등·어깨": 0.0}   # 담 결림
        self.stitch = 0.0              # 옆구리 결림
        self.rib_pain = 0.0
        self.tendon_cap = None         # 근육군별 힘줄 강성 (근육 성장 1 기준)
        self.tendon_dam = None
        self.tendon_strain = None
        self.tendon_stim = None
        self.events = []
        self._torso_v = None
        self.jolt = 0.0
        self._lb_prev = None

    # ------------------------------------------------------------------ 준비
    def setup(self, m, d, mus, anat):
        self.m, self.mus, self.anat = m, mus, anat
        self.dofs = {}
        self.jids = {}
        for k, (names, child, _) in JOINTS.items():
            js = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in names]
            js = [j for j in js if j >= 0]
            self.jids[k] = js
            self.dofs[k] = [int(m.jnt_dofadr[j]) for j in js]
        self.child = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, JOINTS[k][1]) for k in JKEYS]
        self._mv_prev, self._macc = None, np.zeros((len(JKEYS), 3))
        # 순 관절 토크를 잴 자유도: 요추는 L5/S1 자체(굴곡-신전·측굴·회전 3축)만. 위 분절(L4/L5…L1/L2)은 결합 종속이라
        # 같이 노름하면 다른 높이의 근육 토크가 겹쳐 세어짐 (데드리프트 40 kg: 분절 합 283 Nm vs L5/S1 171 Nm)
        self.tdofs = dict(self.dofs)
        l5 = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in ("flex_extension", "lat_bending", "axial_rotation")]
        self.tdofs["lumbar"] = [int(m.jnt_dofadr[j]) for j in l5 if j >= 0]
        par = m.body_parentid
        def subtree(b):
            out = {b}
            for i in range(m.nbody):
                j = i
                while j > 0:
                    if j == b:
                        out.add(i)
                        break
                    j = par[j]
            return out
        self.sub = [subtree(b) for b in self.child]
        self.sup_sign = 1.0
        # 관절을 건너는 근육 (서 있는 자세의 모멘트암 > 3 mm)
        R = np.zeros((m.nu, m.nv))
        mujoco.mju_sparse2dense(R, d.actuator_moment, d.moment_rownnz, d.moment_rowadr, d.moment_colind)
        Rm = np.abs(R[mus])
        self.r_eff = np.array([0.05 if k == "lumbar" else 0.03 if "shoulder" in k or "elbow" in k else 0.02 if "wrist" in k
                               else 0.05 for k in JKEYS])      # 유효 모멘트암 m (근육 평균)
        self.cross = np.zeros((len(JKEYS), len(mus)), bool)
        for gi, k in enumerate(JKEYS):
            if self.dofs[k]:
                self.cross[gi] = Rm[:, self.dofs[k]].max(axis=1) > 0.003
        ng = len(anat.keys)
        self.cramp = np.zeros(len(mus))
        self.tendon_cap = np.ones(ng) if self.tendon_cap is None else self.tendon_cap
        self.tendon_dam = np.zeros(ng) if self.tendon_dam is None else self.tendon_dam
        self.tendon_strain = np.zeros(ng)
        self.tendon_stim = np.zeros(ng)
        self.F0 = m.actuator_gainprm[mus, 2].copy()            # 근육 성장 1 일 때 최대 힘 (힘줄 기준)
        self.lr = m.actuator_lengthrange[mus].copy()
        self.rng_n = m.actuator_gainprm[mus, 0:2].copy()
        self.erector = [i for i, g in enumerate(anat.group_of) if anat.keys[g] in ("erector", "ql")]
        self.upper = [i for i, g in enumerate(anat.group_of) if anat.keys[g] in ("cuff", "delt_r", "lats")]
        self.ready = True

    def rom(self):
        return float(np.clip(self.flex + self.flex_train + 0.02 * max(0, self.beighton - 3), 0.6, 1.4))

    # ------------------------------------------------------------------ 실시간
    def update(self, dt, d, a, world):
        if not self.ready:
            return
        h, ph, m = self.h, self.h.phys, self.m
        mujoco.mj_rnePostConstraint(m, d)
        BW = max(h.body.mass_kg, 1) * 9.81 * max(world.gravity_scale, 0.1)
        F = np.abs(d.actuator_force[self.mus])
        # 외부 성분 (정역학): 관절 아래 몸통 무게 − 그 부분에 걸린 지지 반력 (손·발).
        # (MuJoCo 내부 상호작용력은 무릎 슬개골 결합 등 등식 구속의 내력이 섞여 쓰지 않음)
        g = m.opt.gravity
        forces = [(world.gm.support_body[s], f) for s, f in getattr(world, "sup_force_vec", {}).items()]
        forces += list(getattr(world, "pedal_force_vec", {}).items())      # 자전거 페달 (body id → 힘)
        f6 = np.zeros(6)
        for i in range(d.ncon):                                   # 바닥·소품 접촉
            c = d.contact[i]
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            mujoco.mj_contactForce(m, d, i, f6)
            Fw = c.frame.reshape(3, 3).T @ f6[:3]                  # geom1 이 geom2 에 주는 힘 (월드)
            forces.append((b2, Fw))
            forces.append((b1, -Fw))
        self.contact_forces = forces
        ext = np.zeros(len(JKEYS))
        # 관성 성분: 관절 아래 부분의 질량중심 가속도 (부분 운동량 미분, 0.05 s 평활). 반력 R = m·a − m·g − Σ외력.
        # 예전에는 정역학(m·a 생략)이라 빠른 반복·착지에서 접촉력을 낮게 셈. 지지 구속의 '모멘트'는 Newton 법칙상
        # 관절 반력(힘)에 들어가지 않음 — 근육이 낼 모멘트를 대신 냈는지는 근육 성분(qfrc_actuator)에 이미 반영됨
        mujoco.mj_subtreeVel(m, d)
        mv = d.subtree_linvel[self.child] * m.body_subtreemass[self.child][:, None]
        if self._mv_prev is not None and dt > 0:
            acc = (mv - self._mv_prev) / dt
            self._macc += (acc - self._macc) * (1 - np.exp(-dt / 0.05))
        self._mv_prev = mv.copy()
        for gi, b in enumerate(self.child):
            Fv = -m.body_subtreemass[b] * g + self._macc[gi]
            for bb, f in forces:
                if bb in self.sub[gi]:
                    Fv = Fv - f
            ext[gi] = np.linalg.norm(Fv)
            if JKEYS[gi] == "lumbar":
                # L5/S1: 외부 힘을 디스크 축(L5 의 몸 y 축) 방향 = 압박, 수직 = 전단으로 나눔.
                # 전단 한계 ~1000 N (반복 작업 500 N, McGill 2002) — 압박보다 먼저 다치는 경우가 많음
                u = d.xmat[b].reshape(3, 3)[:, 1]
                fa = float(Fv @ u)
                self.lumbar_shear = float(np.linalg.norm(Fv - fa * u))
                self._lumbar_axial_ext = abs(fa)
        # 근육 성분 = 순 관절 토크 ÷ 유효 모멘트암 (최소 동시수축) + 동시수축 일부.
        # 제어기가 길항근을 실제보다 많이 같이 쓰므로, 건너는 근육 힘 전부를 더하면 문헌보다 몇 배 커짐.
        qa = d.qfrc_actuator
        te = getattr(world, "tendon", None) if getattr(world, "tendon_elastic", False) else None
        if te is not None and te.qcorr is not None:
            qa = qa + te.qcorr                     # 탄성 힘줄: 참 근육 힘 = MuJoCo(강체) + 보정
        tau = np.array([np.linalg.norm(qa[self.tdofs[k]]) if self.tdofs[k] else 0.0 for k in JKEYS])
        net = tau / self.r_eff
        co = np.maximum(0.0, self.cross.astype(float) @ F - net)
        raw = (ext + net + 0.1 * co) / BW
        li = JKEYS.index("lumbar")
        self.lumbar_comp = float(getattr(self, "_lumbar_axial_ext", 0.0) + net[li] + 0.1 * co[li])   # 근육 힘은 대부분 척추를 따라 → 압박
        self.parts = (ext / BW, net / BW, 0.1 * co / BW)
        # 0.2 s 평활 (수치 접촉 충격 제외), 자세를 막 놓은 첫 1초는 반영 안 함
        self.load += (raw - self.load) * (1 - np.exp(-dt / 0.2))
        L = self.load if world.t_act > 1.0 else np.zeros_like(raw)
        self.peak = np.maximum(self.peak * np.exp(-dt / 5), L)
        # 연골: 단기 압축(수 시간 회복) + 구조 손상 (하중^6, 가정)
        self.comp += dt * (0.004 * np.maximum(0, L - 1.5) ** 1.5 - self.comp / 5400)
        np.clip(self.comp, 0, 1.5, out=self.comp)
        age = float(getattr(world.h, "age", 25.0))
        dcart = dt * 2e-8 * (L / 3.0) ** 6 * (1.0 + 0.03 * max(0.0, age - 40))    # 나이 들수록 연골이 같은 하중에 더 손상 (기질·연골세포 감소)
        self.cart += dcart
        self.effusion += dcart * 4000 + dt * 0.02 * np.maximum(0, self.comp - 0.9)
        dose = float((L ** 2).sum()) * dt / 3600
        self.dose_today += dose
        # 끝범위 (개인 가동범위) → 인대
        rom = self.rom()
        guard_l = self.guard["허리"]
        for gi, k in enumerate(JKEYS):
            js = self.jids[k]
            if not js:
                continue
            exc = 0.0
            for j in js:
                lo, hi = getattr(world.body, "anat_range", m.jnt_range)[j]
                mid = 0.5 * (lo + hi)
                half = 0.5 * (hi - lo) * rom * (1.0 if k != "lumbar" else 1.0 - 0.35 * guard_l)
                q = d.qpos[m.jnt_qposadr[j]]
                exc = max(exc, (abs(q - mid) - 0.95 * half) / max(half, 1e-3))
            if exc > 0:
                strain = exc * (0.5 + L[gi])
                self.lax[gi] += dt * 2e-4 * strain * (1 + 0.15 * self.beighton / 3)
                acwr = self.acwr()
                p = dt * 0.003 * max(0.0, strain - 1.0) * (1 + max(0.0, acwr - 1.3) * 2)
                if np.random.random() < p and self.sprain[gi] < 0.1 and not ph.no_injury:
                    sev = float(np.clip(0.2 + 0.5 * np.random.random(), 0, 0.9))
                    self.sprain[gi] = sev
                    self.effusion[gi] += 20 * sev
                    self.events.append(f"{JOINTS[k][2]} 염좌! (가동범위 끝에서 큰 하중, 정도 {sev:.0%})")
                if k == "lumbar":
                    self.creep += dt * exc
        # 힘줄: 근육군별 변형률 (근력 성장 / 힘줄 강성)
        an = self.anat
        Fg = np.zeros(len(an.keys))
        F0g = np.zeros(len(an.keys))
        np.add.at(Fg, an.group_of, F)
        np.add.at(F0g, an.group_of, self.F0)
        strain = 4.0 * Fg / np.maximum(F0g * self.tendon_cap, 1e-6)      # 성장 1 최대 등척력 ≈ 4 % (보통 3–6 %), 신장성 ~7 %
        self.tendon_strain = strain
        self.tendon_stim += dt * np.maximum(0, strain - 4.5)             # 높은 변형률만 적응 자극
        over = np.maximum(0, strain - 6.0)
        self.tendon_dam += dt * 0.004 * over ** 2
        if not ph.no_injury:
            rup = (strain > 10.0) & (np.random.random(len(strain)) < dt * 0.05 * np.maximum(0, strain - 10))
            for gi in np.nonzero(rup)[0]:
                ph.injury[an.members[gi]] = np.maximum(ph.injury[an.members[gi]], 0.85)
                self.events.append(f"힘줄 파열! {an.labels[gi]} (변형률 {strain[gi]:.1f} %, 근력이 힘줄보다 빨리 늘었음)")
                world.result = world.result or "부상"
        # 근경련 (쥐): 피로 × 짧아진 길이 × 체질 × 강도
        ln = self.rng_n[:, 0] + (d.actuator_length[self.mus] - self.lr[:, 0]) / np.maximum(self.lr[:, 1] - self.lr[:, 0], 1e-6) \
            * (self.rng_n[:, 1] - self.rng_n[:, 0])
        short = np.clip((0.85 - ln) / 0.2, 0, 1)
        haz = 0.02 * ph.fatigue ** 3 * short * self.cramp_trait * (0.5 + a)
        new = (np.random.random(len(a)) < haz * dt) & (self.cramp <= 0)
        if new.any() and not ph.no_injury:
            for i in np.nonzero(new)[0][:2]:
                self.cramp[i] = 15 + 60 * np.random.random()
                self.events.append(f"쥐가 남! {an.names[i]} ({an.labels[an.group_of[i]]}) — 근육을 늘리면 풀림")
            self.cramp_trait = min(2.0, self.cramp_trait + 0.05)
        stretch = ln > 1.0
        self.cramp = np.maximum(0, self.cramp - dt * np.where(stretch, 6.0, 1.0))
        # 담 결림: 갑작스런 허리 움직임 + 차가운/지친 근육
        lb_dofs = self.dofs["lumbar"]
        vel = float(np.abs(d.qvel[lb_dofs]).max()) if lb_dofs else 0.0
        cold = float(np.clip((35.8 - h.T_muscle) / 1.5, 0, 1))
        fat = float(ph.fatigue[self.erector].mean()) if self.erector else 0.0
        p = dt * 0.05 * max(0.0, vel - 2.5) * (0.3 + cold + fat)
        if np.random.random() < p and not ph.no_injury and self.guard["허리"] < 0.3:
            self.guard["허리"] = 0.6
            self.events.append("허리에 담이 결림 (갑작스러운 움직임 + 굳은 근육) — 1~2일 경직·통증")
        # 옆구리 결림: 위·장 내용물(고장성 음료↑) × 몸통 상하 흔들림, 젊을수록·훈련 덜 될수록
        tb = h.body.bid["torso"]
        v = np.zeros(6)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, tb, v, 0)
        vz = v[5]
        if self._torso_v is not None:
            az = (vz - self._torso_v) / dt
            self.jolt += (min(abs(az), 60) - self.jolt) * (1 - np.exp(-dt / 2.0))
        self._torso_v = vz
        sugar = sum(b["carb"] for b in h.st_bol.values() if b["liquid"]) / 50
        fill = h.stomach_volume() + 0.3 * sugar
        age_f = float(np.clip(1.5 - h.age / 50, 0.4, 1.3))
        fit = float(np.clip(h.blood.exercise_ema / 400, 0, 1))
        drive = max(0.0, fill - 0.2) * max(0.0, self.jolt - 3) / 10 * age_f * (1 - 0.4 * fit)
        self.stitch = float(np.clip(self.stitch + dt * (drive * 0.05 - self.stitch / 180), 0, 1))
        if self.stitch > 0.4 and drive > 0 and np.random.random() < dt * 0.02:
            self.events.append("옆구리가 결림 (운동 전 음식·음료 + 몸통 흔들림) — 흔들림을 멈추면 몇 분 뒤 풀림")
        # 갈비뼈–골반 간격: 옆으로 굽힐수록 좁아짐 (측굴 1° ≈ 0.08 cm 가정), 간격이 원래 좁은 사람만 닿음
        lb = [d.qpos[m.jnt_qposadr[j]] for j in self.jids["lumbar"] if "LB" in m.joint(j).name or "lat" in m.joint(j).name]
        lat = abs(np.degrees(float(np.sum(lb)))) if lb else 0.0
        gap = self.rib_gap - 0.08 * lat
        self.rib_gap_now = gap
        self.rib_pain += ((1.0 if gap < 0 else 0.0) - self.rib_pain) * (1 - np.exp(-dt / 0.5))
        if gap < 0 and np.random.random() < dt * 0.3:
            self.events.append(f"아래 갈비뼈가 골반(장골능)에 닿음 — 측굴 {lat:.0f}°, 간격 {self.rib_gap:.1f} cm")

    # ------------------------------------------------------------------ 효과
    def pain(self):
        jp = np.maximum.reduce([self.effusion / 40, self.sprain, np.clip(self.comp - 0.8, 0, 1), np.clip(self.cart * 3, 0, 1)])
        tp = float(np.clip(self.tendon_dam * 3, 0, 1).max()) if self.tendon_dam is not None else 0.0
        cr = 0.8 if self.cramp is not None and (self.cramp > 0).any() else 0.0
        return float(max(jp.max(), tp, cr, max(self.guard.values()), self.stitch * 0.7, self.rib_pain))

    def inhibition(self, n):
        """근육별 동원 배율 (관절성 근억제: 통증·부종 중 큰 쪽)."""
        f = np.ones(n)
        if not self.ready:
            return f
        jp = np.maximum(self.effusion / 50, np.maximum(self.sprain, np.clip(self.cart * 3, 0, 1)))
        for gi in range(len(JKEYS)):
            if jp[gi] > 0.01:
                f[self.cross[gi]] *= 1 - 0.4 * min(1.0, jp[gi])
        f *= 1 - 0.5 * np.clip(self.tendon_dam * 3, 0, 1)[self.anat.group_of]
        return f

    def involuntary(self, n):
        """비자발 근활성 (쥐 + 담 경직)."""
        x = np.zeros(n)
        if not self.ready:
            return x
        x[self.cramp > 0] = 0.7
        if self.erector:
            x[self.erector] = np.maximum(x[self.erector], 0.15 * self.guard["허리"])
        if self.upper:
            x[self.upper] = np.maximum(x[self.upper], 0.12 * self.guard["등·어깨"])
        return x

    def acwr(self):
        return self.acute / max(self.chronic, 0.05) if self.chronic > 0.01 else 1.0

    # ------------------------------------------------------------------ 시간 경과
    def step_hours(self, dt_h, asleep, time_scale, sleep_debt, T_skin):
        self.comp *= np.exp(-dt_h / 1.5)                       # 연골 체액 회복 (수 시간)
        self.cart *= np.exp(-dt_h / (24 * 365 * 3))            # 구조 손상은 거의 영구
        self.effusion *= np.exp(-dt_h / 72)
        self.sprain *= np.exp(-dt_h / (24 * 14))               # 2도 염좌 ~6주
        self.sprain[self.sprain < 0.02] = 0
        self.lax *= np.exp(-dt_h / (24 * 90))                  # 느슨함은 일부만 회복
        if self.tendon_dam is not None:
            self.tendon_dam *= np.exp(-dt_h / 72)
            g = self.h.phys.growth
            gg = np.array([g[m].mean() for m in self.anat.members])
            stim = np.clip(self.tendon_stim / 600, 0, 1)        # 고변형 자극 10분이면 포화
            self.tendon_cap += dt_h / (24 * 84) * time_scale * stim * np.maximum(0, gg - self.tendon_cap)   # 12주+
            self.tendon_cap -= dt_h / (24 * 180) * time_scale * 0.2 * np.maximum(0, self.tendon_cap - gg)
            self.tendon_stim *= np.exp(-dt_h / 24)
        for k in self.guard:
            self.guard[k] *= 0.5 ** (dt_h / 36)                # 반감기 ~1.5일
        # 지연성 담: 끝범위 굴곡 크리프가 쌓였으면 몇 시간 뒤 경직 (Solomonow 2003)
        if self.creep > 60 and np.random.random() < min(1.0, dt_h * 0.15 * self.creep / 120):
            self.guard["허리"] = max(self.guard["허리"], 0.5)
            self.events.append(f"허리에 담 (끝범위 굴곡을 오래 버틴 크리프 → 지연성 반사 경직)")
            self.creep = 0.0
        self.creep *= np.exp(-dt_h / 7)
        if asleep:
            risk = 0.004 * dt_h * (1 + 0.5 * max(0.0, sleep_debt - 2)) * (1 + max(0.0, 30 - T_skin) / 3)
            if np.random.random() < risk:
                self.guard["등·어깨"] = max(self.guard["등·어깨"], 0.6)
                self.events.append("자고 일어났더니 등·어깨에 담 (어색한 수면 자세) — 1~2일, 길어도 1주")
        self.stitch *= np.exp(-dt_h * 20)
        if self.cramp is not None:
            self.cramp[:] = 0
        self.flex_train *= np.exp(-dt_h / (24 * 28))           # 스트레칭 안 하면 서서히 감소 (Konrad 2025)
        # 급성/만성 부하
        day_rate = self.dose_today / max(dt_h, 1e-9) * 24
        self.acute += (day_rate - self.acute) * (1 - np.exp(-dt_h / (24 * 7)))
        self.chronic += (day_rate - self.chronic) * (1 - np.exp(-dt_h / (24 * 28)))
        self.dose_today = 0.0

    def stretch_session(self, minutes=15):
        """정적 스트레칭: 가동범위 효과크기 ~1, 2주 이상 (Konrad 2024)."""
        self.flex_train = min(0.15, self.flex_train + 0.004 * minutes / 15)
        for k in self.guard:
            self.guard[k] *= 0.8
        self.events.append(f"스트레칭 {minutes}분 → 가동범위 +{self.flex_train*100:.1f}% (누적)")

    KEYS = ("gh_labrum", "gh_capsule", "gh_disloc", "gh_count", "gh_er_tear", "comp", "cart", "lax", "sprain", "effusion", "tendon_cap", "tendon_dam", "flex", "flex_train", "beighton", "rib_gap",
            "cramp_trait", "acute", "chronic", "creep")

    def to_dict(self):
        out = {}
        for k in self.KEYS:
            v = getattr(self, k)
            out[k] = v.tolist() if isinstance(v, np.ndarray) else v
        out["guard"] = dict(self.guard)
        return out

    def from_dict(self, dct):
        for k, v in dct.items():
            if k == "guard":
                self.guard.update(v)
            elif k in self.KEYS:
                setattr(self, k, np.array(v) if isinstance(v, list) else v)
