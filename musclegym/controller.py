"""근육 구동 자세 추종 제어기 (구속 역동역학 + 정적 최적화).

매 제어 틱마다:
 1) 독립 좌표 축소: 등식 구속으로 묶인 관절(견갑골·요추·무릎 병진 등)을 독립 관절로 표현
       qdot = T · qdot_ind
 2) 목표 자세로 가는 PD 가속도 q̈*_ind 를 정하고, 손/발 지지(weld)가 있으면
    지지 구속 J q̈ = 0 을 만족하도록 가중 투영(루트는 싸게, 관절은 비싸게 움직이게).
    지지점이 없으면(공중) 루트 가속도는 루트 운동방정식으로 결정.
 3) 필요한 일반화 힘 h = Tᵀ(M q̈ + c - passive - ext) 를
       근육  Tᵀ(A a + p)   +   지지 반력  (J T)ᵀ λ
    로 맞추는 정적 최적화를 FISTA(박스 제약 근사 경사법)로 푼다.
       a ∈ [0, a_max] (피로가 a_max 를 깎음), λ 는 자유(내력 최소화 정규화).
    A = Rᵀ·diag(gain): MuJoCo 근육의 힘-길이·힘-속도 곡선 그대로.
근육으로 낼 수 없는 토크는 '부족 토크(deficit)'로 남아 디버그에 표시되고,
실제 물리(mj_step)에서는 그 관절이 처진다 → 근육을 키워야 동작이 된다.
"""
from __future__ import annotations

import time

import mujoco
import numpy as np

from .muscle_curves import TENDON_HOOK, muscle_gain_vec


class MuscleController:
    def __init__(self, gm):
        self.gm = gm
        m = gm.m
        self.m = m
        nv = m.nv
        self.mus = np.where(m.actuator_dyntype == mujoco.mjtDyn.mjDYN_MUSCLE)[0]
        self.nmus = len(self.mus)
        self.actadr = m.actuator_actadr[self.mus]
        self.R = np.zeros((m.nu, nv))
        self.M = np.zeros((nv, nv))

        # --- 의존 관절 ---------------------------------------------------
        self.dep = []
        dep_dofs = set()
        for e in range(m.neq):
            if m.eq_type[e] != mujoco.mjtEq.mjEQ_JOINT:
                continue
            j1, j2 = m.eq_obj1id[e], m.eq_obj2id[e]
            self.dep.append(dict(
                dof1=int(m.jnt_dofadr[j1]), q1=int(m.jnt_qposadr[j1]),
                dof2=int(m.jnt_dofadr[j2]) if j2 >= 0 else -1,
                q2=int(m.jnt_qposadr[j2]) if j2 >= 0 else -1,
                c=m.eq_data[e, :5]))              # 모델 값을 그대로 봄 (체형이 무릎 결합 병진 계수를 바꾸면 계획도 따라감)
            dep_dofs.add(int(m.jnt_dofadr[j1]))
        self.dep_dofs = np.array(sorted(dep_dofs), dtype=int)
        self.ind = np.array([i for i in range(nv) if i not in dep_dofs])  # 독립 dof (루트 0..5 포함)
        self.col = -np.ones(nv, dtype=int)
        self.col[self.ind] = np.arange(len(self.ind))
        self.nind = len(self.ind)
        self.jidx = np.arange(6, self.nind)  # 축소 좌표에서 관절 부분
        # 근육이 직접 못 움직이는 연조직(살 출렁임) 자유도: 루트처럼 물리가 가속도를 정한다
        self.pdofs = np.array(sorted(getattr(gm, "passive_dofs", [])), dtype=int)
        self.free_cols = np.concatenate([np.arange(6), self.col[self.pdofs]]).astype(int) if len(self.pdofs) else np.arange(6)
        self.nfree = len(self.free_cols)

        # hinge/slide 관절 (루트 제외)
        hs = [j for j in range(m.njnt) if m.jnt_type[j] in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE)]
        self.hs_q = m.jnt_qposadr[hs]
        self.hs_v = m.jnt_dofadr[hs]

        # --- 목표/게인 -----------------------------------------------------
        self.q_target = m.key_qpos[0].copy() if m.nkey else m.qpos0.copy()
        self.kp = np.full(nv, 150.0)
        self.kd = np.full(nv, 2 * np.sqrt(150.0))
        # 기준 궤적의 속도·가속도 (피드포워드). 없으면 PD 가 '움직이는 목표'를 늘 늦게 쫓아가
        # 스쿼트 바닥 같은 방향 전환점에서 크게 지나친다 (감속 계획이 늦음)
        self.qvel_ref = np.zeros(nv)
        self.qacc_ref = np.zeros(nv)
        self.ff_gain = 0.5             # 1.0 은 맨몸 스쿼트 끝에서 균형이 흔들림, 0.5 가 가장 안정
        self.ff_dof = None             # 자유도별 피드포워드 배율 (None = ff_gain). 자전거 크랭크·다리는 1.0 — 0.5 면 속도 항이
                                       # 크랭크를 목표 속도의 절반으로 끌어당겨 브레이크처럼 작동 (케이던스 미달·앞섬각 포화)
        self.track_w = np.ones(nv)   # 지지 구속 투영 시 관절별 '버팀' 가중치(작을수록 순응)
        self.lam_a = 2e-5            # 근육 활성도 정규화 (작을수록 힘 분배가 정확)
        self.lam_z = 1e-5            # 지지 반력 정규화 (내력으로 관절 토크를 '속이는' 것 방지)
        self.iters = 40
        self.unilateral = set()           # 바닥을 밀기만 하는 지지 body (수직 반력 하한 0)
        # 발바닥 모서리 점 (body → 국소 좌표 목록): 발 반력을 모서리 점 힘들(각 수직 ≥ 0)로 → 압력중심이 발바닥 안에만 (토크 '접착' 없음)
        self.foot_corners = {}
        self.support_fmax = {}
        self.extra_ext = None            # 지지 body → 수직 하중 상한 N (없으면 무제한)
        self.friction_mu = 0.8            # 신발–바닥 마찰계수 (발 모서리 점 힘의 마찰 피라미드). 0 이면 접선은 정규화로만
        # 과제 공간 추종: 몸 무게중심(기구 포함)의 높이를 직접 추종 — 관절마다 따로 추종하면 무거울 때 하강을 제때 못 멈춰 가라앉음.
        # task = (z_ref, vz_ref, az_ref, 발 body 목록) 은 world 가 매 제어 틱 채움. None 이면 끔
        self.task = None
        self.task_kp, self.task_kd = 300.0, 34.6       # 300: 백스쿼트 45 kg 성공(관절 추종만으론 실패), 30 kg 대사 +7.5 % (600 은 더 나쁨)
        self.task_damp = 0.05             # m²/rad² (무릎 2개 × ~0.15 m/rad 기준 → 굽힌 자세에선 거의 영향 없음)
        self.task_clip = 30.0             # 보정 관절 가속 상한 rad/s²
        self.task_dofs = np.zeros(0, int)       # 보정을 나눌 독립 좌표 열 (다리·몸통)
        self.task_err = 0.0
        # 수평 무게중심 과제 (world 가 채움): (목표 무게중심−발 중앙 xy, 지금 발 중앙 xy). None 이면 끔
        self.task_h = None
        self.task_h_kp, self.task_h_kd = 40.0, 12.6
        self.task_h_dofs = np.zeros(0, int)
        self.task_h_err = np.zeros(2)
        self.mass_reg = False              # 활성 정규화를 근육 질량으로 가중 (실험)
        self.lam_da = 1e-3                # 활성도 변화 벌점 λ(a − a_prev)²: 틱마다 근육이 켜졌다 꺼지는 떨림(채터링) 억제
                                          # 백스쿼트 30 kg: 틱당 |Δa| 3.2e-3 → 0.85e-3 (−73 %), 떨림이 낭비하던 대사 724 → 627 W (−13 %), 자세 오차 +1°
        self.as_release = 0               # KKT 위반 변수 해제: 0 = 모두 한꺼번에, k > 0 = 기울기가 가장 큰 k 개만 (순환 방지)
        self.as_iters_used = 0
        self._cold = True   # 다음 풀이는 반복 상한을 크게 (활동 시작 직후)
        self.a = np.zeros(self.nmus)
        self.amax = np.ones(self.nmus)
        self.enabled = True
        self.period_steps = 5
        self.manual = None
        self.supports: list[tuple] = []  # (body id, "weld"|"ball")
        # 지지별 수평(접선) 힘 정규화 배율. 바닥에 놓인 발은 마찰로만 수평 힘을 냄(신발 μ≈0.6–0.8 × 수직력)
        # → 비싸게 해서 고관절 근육 대신 '바닥을 옆으로 미는' 내력 해를 막음
        self.support_tan: list[float] = []
        # 지지 body 별 반력 정규화 배율 (6 성분 모두). 자전거 안장: 물리에서 골반을 붙드는 용접이라 계획도 싸게 —
        # 같은 배율이면 λ² 정규화가 체중을 안장·두 페달·손에 고르게 나눠 '페달 위에 서서' 두 다리가 크랭크로 맞밂
        self.support_reg: dict = {}
        # 몸 밖 질량(케이블 스택 등)의 관성: [(body, 3x3 질량 행렬)] → 계획의 질량 행렬에 Jᵀ·M·J 로 더함
        # (외력만 주면 손을 가속할 때 장력이 같이 커지는 것을 계획이 모름)
        self.added_mass: list = []
        # 대사 비용 최소화 (에너지 최적 정적 최적화): 근육별 '활성도 1 당 대사 W' 를 선형 비용으로 더함
        #   c_i = met_w · (125 W/kg · 근육 질량 + 2.5 · 힘 · 단축 속도 + 0.3 · 힘 · 신장 속도)
        # 활성도² 만 최소화하면 길항근이 서로 일을 주고받는(한쪽은 단축, 한쪽은 신장) 해를 막지 못함
        self.met_w = 0.0
        self.mus_mass = np.zeros(self.nmus)
        self.mus_heat = None               # 근육별 '완전 활성 시 유지열 W' (질량 × 섬유형별 W/kg). None 이면 질량 × 125.5
        self.work_cost, self.ecc_cost = 2.5, 0.3
        self.lin_cost = np.zeros(self.nmus)
        # 2단계(사전식) 풀이: 1단계 = 지금처럼 추종 오차 최소 → 2단계 = 1단계가 '실제로 낸' 일반화 힘(A·x₁)을 거의 그대로
        # 유지하면서(행 가중 two_stage_k 배) 대사 비용 최소. 목표가 아니라 달성 가능한 값을 기준으로 하므로 선형 비용이
        # 추종을 끌어내리지 않음 (1단계에 선형 비용을 섞으면 일정한 '토크 부족' 쪽으로 밀려 스쿼트가 무너짐)
        self.two_stage = True
        self.two_stage_k = 30.0
        self.iters2 = 60
        self.stage2_ms = 0.0
        self.lam_rot = 2e-3            # 지지 모멘트 정규화 (손바닥/발바닥 압력중심을 가운데로)
        self.loop_weight = 10.0        # 지지 구속 행 가중치 (1/(m/s²)). 1 이면 계획이 고정된 발을 "회전"시키는 해를 골라
                                       # (발 모멘트 정규화가 더 비싸서) 실제 물리와 어긋나 앞으로 쓰러짐 → 10
        self.root_weight = 100.0       # 루트 평형 행 가중치
        self.root_residual = np.zeros(6)
        self.qacc_clip = 400.0         # 목표 가속도 상한 (rad/s²)
        # 지지 구속의 편향 가속도: g(q)=0 을 두 번 미분하면 J q̈ = −J̇ q̇ (+ 종속 자유도 변환의 Ṫ q̇).
        # 빠뜨리면 움직이는 페달(원운동 rω² = 6.7 m/s² @ 60 rpm)을 계획이 직선으로 보고, 실제 구속이 발을 반지름 쪽으로
        # 끌어당겨 그 차이를 메움 (Neon B-02). 유한 차분으로 계산: q 를 ε 만큼 속도 방향으로 진행시킨 J·T·q̇ 의 변화
        self.jdot_bias = True
        self._sd = None
        self.delta = np.zeros(0)
        self.track_short = 0.0
        self.gravity_comp = True
        self.row_scale: dict = {}             # 자유도 → 계획 행 가중 배율
        # 자유 방향 (자전거 한 바퀴 단위 제어): 크랭크와 두 다리가 함께 움직이는 고리 위 방향 t (전체 자유도 벡터).
        # 그 방향의 가속도 s̈ 는 계획 변수 — 목표로 강제하지 않고 페달 힘 − 브레이크 − 관성이 정함 (루트처럼).
        # free_dir_adj: t 를 지지 구속(J t = 0)에 맞게 최소 노름으로 고칠 때 바꿀 수 있는 자유도.
        # free_dir_price: s̈ 1 rad/s² 당 선형 보상 (1단계) — 크랭크를 미는 '값'. 근육이 지렛대가 좋은 곳에서 싸게 밀고
        # 사점에서는 덜 밂. 값 자체는 bike.py 가 한 바퀴 평균 케이던스로 천천히 조정
        self.free_dir = None
        self.free_dir_adj = None
        self.free_dir_price = 0.0
        self.free_dir_acc = 0.0
        self.hidden_applied = None          # qfrc_applied 중 계획에서 뺄 몫 (glenohumeral.py)

        # --- 진단 ----------------------------------------------------------
        self.h = np.zeros(self.nind)
        self.tau_mus = np.zeros(self.nind)
        self.deficit = np.zeros(nv)        # dof 공간(독립 dof 에만 값)
        self.support_wrench = np.zeros(0)
        self.lam_prev = np.zeros(0)
        self.act_comp = True           # 활성화 지연 보상
        self.solve_ms = 0.0
        self.gain = np.zeros(self.nmus)
        self.FL = np.ones(self.nmus)
        self.FV = np.ones(self.nmus)
        self.passive = np.zeros(self.nmus)
        self.qacc_des = np.zeros(nv)
        self.fit_rel = 0.0

    # ------------------------------------------------------------------
    def consistent(self, q: np.ndarray) -> np.ndarray:
        """종속 관절 값을 등식 구속 다항식에 맞춰 채운 qpos 사본."""
        q = q.copy()
        m = self.m
        for _ in range(2):  # 연쇄 의존 대비 2회
            for dp in self.dep:
                c = dp["c"]
                if dp["q2"] < 0:
                    q[dp["q1"]] = m.qpos0[dp["q1"]] + c[0]
                    continue
                x = q[dp["q2"]] - m.qpos0[dp["q2"]]
                q[dp["q1"]] = m.qpos0[dp["q1"]] + c[0] + c[1] * x + c[2] * x**2 + c[3] * x**3 + c[4] * x**4
        return q

    def set_target(self, qpos_target: np.ndarray):
        self.q_target[:] = self.consistent(qpos_target)

    def _T(self, d):
        m = self.m
        T = np.zeros((m.nv, self.nind))
        T[self.ind, np.arange(self.nind)] = 1.0
        for _ in range(2):
            for dp in self.dep:
                T[dp["dof1"]] = 0.0
                if dp["dof2"] < 0:
                    continue
                x = d.qpos[dp["q2"]] - m.qpos0[dp["q2"]]
                c = dp["c"]
                dfdx = c[1] + 2 * c[2] * x + 3 * c[3] * x**2 + 4 * c[4] * x**3
                T[dp["dof1"]] = dfdx * T[dp["dof2"]]
        return T

    def _support_rows(self, dd):
        """지지 구속 행 야코비안 (compute 의 Js 와 같은 순서·꼴), 전체 자유도."""
        m = self.m
        Js = []
        for sup in self.supports:
            b, kind = sup[0], sup[1]
            jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv))
            if kind == "pedal":
                pt = dd.xpos[b] + (dd.xmat[b].reshape(3, 3) @ sup[3] if len(sup) > 3 else 0.0)
                mujoco.mj_jac(m, dd, jp, None, pt, b)
                jp2 = np.zeros((3, m.nv))
                mujoco.mj_jac(m, dd, jp2, None, pt, sup[2])
                Js.append(jp - jp2)
                continue
            mujoco.mj_jacBody(m, dd, jp, jr, b)
            if kind == "ball":
                Js.append(jp)
            elif kind == "rope":
                Js.append(jp[2:3])
            else:
                Js.append(np.vstack([jp, jr]))
        return np.vstack(Js) if Js else np.zeros((0, m.nv))

    def _bias_acc(self, d, T):
        """q̈_ind = 0 일 때 지지 구속점의 가속도 = d/dt (J T q̇_ind)  (J̇q̇ + J Ṫ q̇), 중심 차분.
        (d 의 xpos 등은 mj_step 직전 qpos 의 것이라 d.qpos 와 한 스텝 어긋남 → 양쪽 다 scratch 에서 새로 계산)"""
        m = self.m
        if self._sd is None:
            self._sd = mujoco.MjData(m)
        sd = self._sd
        vi = d.qvel[self.ind]
        v = T @ vi
        eps = 1e-3
        sd.mocap_pos[:] = d.mocap_pos
        sd.mocap_quat[:] = d.mocap_quat
        out = []
        for e in (eps, -eps):
            sd.qpos[:] = d.qpos
            mujoco.mj_integratePos(m, sd.qpos, v, e)
            mujoco.mj_kinematics(m, sd)
            mujoco.mj_comPos(m, sd)
            out.append(self._support_rows(sd) @ (self._T(sd) @ vi))
        return (out[0] - out[1]) / (2 * eps)

    def compute(self, d: mujoco.MjData) -> np.ndarray:
        t0 = time.perf_counter()
        m = self.m
        T = self._T(d)
        # PD 목표 가속도 (독립 좌표)
        qd_full = np.zeros(m.nv)
        ffg = self.ff_gain if self.ff_dof is None else self.ff_dof[self.hs_v]
        qd_full[self.hs_v] = (self.kp[self.hs_v] * (self.q_target[self.hs_q] - d.qpos[self.hs_q])
                              + self.kd[self.hs_v] * (ffg * self.qvel_ref[self.hs_v] - d.qvel[self.hs_v])
                              + ffg * self.qacc_ref[self.hs_v])
        if len(self.pdofs):
            qd_full[self.pdofs] = 0.0
        qd = qd_full[self.ind]
        qd[:6] = 0.0
        qd = np.clip(qd, -self.qacc_clip, self.qacc_clip)

        mujoco.mj_fullM(m, d, self.M)
        for b, Ma in self.added_mass:
            jp = np.zeros((3, m.nv))
            mujoco.mj_jacBody(m, d, jp, None, b)
            self.M += jp.T @ Ma @ jp
        Mr = T.T @ self.M @ T
        ext = d.qfrc_applied.copy()
        if self.extra_ext is not None:
            ext += self.extra_ext             # 계획이 알아야 할 측정 외력 (stepping.py: 아직 바닥에 닿은 스윙발 접촉력 — 발바닥 감각)
        if self.hidden_applied is not None:
            ext -= self.hidden_applied        # 계획이 기대면 안 되는 외력 (어깨 관절와 테두리: 근육이 상완골두를 가운데 두도록 계획)
        te = TENDON_HOOK.get(id(m))
        if te is not None and te.ready(d) and te.qcorr is not None:
            ext -= te.qcorr               # 탄성 힘줄 보정은 외력이 아니라 근육 힘 (아래 근육 행렬이 근섬유 상태로 앎)
        nzb = np.nonzero(np.any(d.xfrc_applied != 0, axis=1))[0]
        for b in nzb:
            f = np.zeros(m.nv)
            mujoco.mj_applyFT(m, d, d.xfrc_applied[b, :3], d.xfrc_applied[b, 3:], d.xipos[b], b, f)
            ext += f
        # (관절 한계 반력은 근육 출력에 따라 달라지는 반작용이므로 계획에 넣지 않는다 — 넣으면 관절이 한계에 잠김)
        cr = T.T @ (d.qfrc_bias - d.qfrc_passive - ext)

        # 지지 구속 야코비안
        Js = []
        regz = []
        fz_idx = []                       # 한쪽 방향 지지의 수직 반력 변수 위치
        fz_body = []                      # 그 변수의 지지 body (support_fmax 상한용)
        Jf = []                           # 힘 기저 (구속 행과 다를 수 있음: 발 = 모서리 점 힘)
        tanw = self.support_tan if len(self.support_tan) == len(self.supports) else [1.0] * len(self.supports)
        for sup, tw in zip(self.supports, tanw):
            b, kind = sup[0], sup[1]
            jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv))
            mujoco.mj_jacBody(m, d, jp, jr, b)
            if kind == "pedal":
                # 움직이는 페달에 붙은 발: 상대 속도 = 0 (발 점의 야코비안 − 같은 점의 페달 야코비안). 발 점 = 몸 원점 + 국소 오프셋(발볼)
                pt = d.xpos[b] + (d.xmat[b].reshape(3, 3) @ sup[3] if len(sup) > 3 else 0.0)
                mujoco.mj_jac(m, d, jp, None, pt, b)
                jp2 = np.zeros((3, m.nv))
                mujoco.mj_jac(m, d, jp2, None, pt, sup[2])
                Js.append(jp - jp2); regz += [self.lam_z * self.support_reg.get(b, 1.0)] * 3
            elif kind == "ball":
                Js.append(jp); regz += [self.lam_z * tw] * 3     # tw: 손잡이를 '가볍게 잡기' (자전거 핸들 — 팔로 몸을 버티지 않게)
            elif kind == "rope":
                Js.append(jp[2:3]); regz += [self.lam_z]
            else:
                Js.append(np.vstack([jp, jr]))
                corners = self.foot_corners.get(b)
                if corners is not None:
                    R = d.xmat[b].reshape(3, 3)
                    for off in corners:
                        jc_ = np.zeros((3, m.nv))
                        mujoco.mj_jac(m, d, jc_, None, d.xpos[b] + R @ off, b)
                        if self.friction_mu > 0:
                            # 마찰 피라미드: 힘 = Σ β_k (수직 + μ·접선_k), β_k ≥ 0 → 미끄러지지 않는 힘만 (|Fx|,|Fy| ≤ μ Fz)
                            mu = self.friction_mu
                            for tdir in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                                dvec = np.array([mu * tdir[0], mu * tdir[1], 1.0])
                                fz_idx.append(len(regz))
                                fz_body.append(b)
                                Jf.append((dvec @ jc_)[None, :])
                                regz.append(self.lam_z)
                        else:
                            fz_idx.append(len(regz) + 2)
                            fz_body.append(b)
                            Jf.append(jc_)
                            regz += [self.lam_z * tw, self.lam_z * tw, self.lam_z]
                    continue
                if b in self.unilateral:
                    fz_idx.append(len(regz) + 2)          # 용접 지지의 [Fx, Fy, Fz, τ…] 중 Fz (월드 z)
                    fz_body.append(b)
                sr = self.support_reg.get(b, 1.0)
                Jf.append(np.vstack([jp, jr])); regz += [self.lam_z * tw * sr, self.lam_z * tw * sr, self.lam_z * sr] + [self.lam_rot * sr] * 3
                continue
            Jf.append(Js[-1])
        J = (np.vstack(Js) @ T) if Js else np.zeros((0, self.nind))
        nz = J.shape[0]
        JF = (np.vstack(Jf) @ T) if Jf else np.zeros((0, self.nind))
        nf = JF.shape[0]
        if nz:
            # 목표 가속도를 지지 구속에 맞게 가중 투영 (루트는 싸게, 순응 관절은 싸게)
            w = np.concatenate([np.full(6, 1e-3), self.track_w[self.ind[6:]]])
            if len(self.pdofs):
                w[self.free_cols] = 1e-3
            JW = J / w
            S = JW @ J.T + 1e-6 * np.eye(nz)
            bvec = -20.0 * (J @ d.qvel[self.ind])
            if self.jdot_bias:
                bvec = bvec - self._bias_acc(d, T)
            qd_pre = qd.copy()
            qd = qd - JW.T @ np.linalg.solve(S, J @ qd - bvec)
            if self.task is not None and len(self.task_dofs):
                z_ref, vz_ref, az_ref, feet = self.task
                jc = np.zeros((3, m.nv))
                mujoco.mj_jacSubtreeCom(m, d, jc, self.gm.root_body)
                Jz = (jc[2] @ T)
                fz = float(np.mean([d.xpos[b][2] for b in feet])) if feet else 0.0
                z = float(d.subtree_com[self.gm.root_body][2]) - fz
                vz = float(jc[2] @ d.qvel)
                Jz_eff = Jz - (Jz @ JW.T) @ np.linalg.solve(S, J)          # 지지 구속 투영 뒤의 무게중심 수직 야코비안
                # 관절 추종 위에 '무게중심 높이 오차' 보정만 더함 (관절 PD 의 수직 성분을 대체하지 않음)
                da = az_ref + self.task_kp * (z_ref - z) + self.task_kd * (vz_ref - vz)
                g = np.zeros_like(Jz_eff)
                g[self.task_dofs] = Jz_eff[self.task_dofs]
                den = float(Jz_eff @ g)
                if den > 1e-9:
                    # 감쇠 최소제곱: 무릎이 거의 펴지면 무게중심 높이가 관절에 둔감(야코비안 ≈ 0) → 오차 ÷ 0 으로 폭주하지 않게
                    dq = g * (da / (den + self.task_damp))
                    dq = np.clip(dq, -self.task_clip, self.task_clip)
                    qd = qd + dq - JW.T @ np.linalg.solve(S, J @ dq)          # 투영 후 무게중심 가속이 정확히 da 만큼 바뀜
                self.task_err = z_ref - z
            if self.task_h is not None and len(self.task_h_dofs):
                jc = np.zeros((3, m.nv))
                mujoco.mj_jacSubtreeCom(m, d, jc, self.gm.root_body)
                Jh = jc[:2] @ T
                Jh_eff = Jh - (Jh @ JW.T) @ np.linalg.solve(S, J)
                if len(self.task_h) == 3:
                    # 수평 무게중심 가속도를 직접 지정 (stepping.py 균형: 포착점 제어로 압력중심을 지지면 안에 둔 가속).
                    # 관절 추종이 만드는 무게중심 가속(Jh q̈)을 그 값으로 바꿈 — 자세 추종은 나머지 공간에서만
                    da = np.asarray(self.task_h[2], float) - Jh @ qd
                    e = np.zeros(2)
                else:
                    ref, sup = self.task_h
                    xy = d.subtree_com[self.gm.root_body][:2] - sup
                    vxy = jc[:2] @ d.qvel
                    e = ref - xy
                    da = self.task_h_kp * e - self.task_h_kd * vxy
                G = Jh_eff[:, self.task_h_dofs]
                sub = G.T @ np.linalg.solve(G @ G.T + self.task_damp * np.eye(2), da)
                dq = np.zeros_like(qd)
                dq[self.task_h_dofs] = np.clip(sub, -self.task_clip, self.task_clip)
                qd = qd + dq - JW.T @ np.linalg.solve(S, J @ dq)
                self.task_h_err = e
        else:
            bvec = np.zeros(0)
        h = Mr @ qd + cr
        fd = None
        if self.free_dir is not None:
            fd = np.asarray(self.free_dir, float)[self.ind].copy()
            if nz and self.free_dir_adj is not None:
                cols_adj = self.col[np.asarray(self.free_dir_adj, int)]
                cols_adj = cols_adj[cols_adj >= 0]
                fd[cols_adj] -= np.linalg.lstsq(J[:, cols_adj], J @ fd, rcond=1e-8)[0]
        nfd = 0 if fd is None else 1

        # 근육 행렬
        mujoco.mju_sparse2dense(self.R, d.actuator_moment, d.moment_rownnz, d.moment_rowadr, d.moment_colind)
        Rm = self.R[self.mus]
        gain, self.FL, self.FV, bias = muscle_gain_vec(m, d, self.mus)
        self.gain, self.passive = gain, bias
        A = T.T @ (Rm.T * gain[None, :])                 # nind x nmus
        p = T.T @ (Rm.T @ bias)

        # 변수 x = [a (근육), λ (지지 반력), δr (루트 가속도 보정 6)]
        #   A a + Jᵀλ − Mr[:, 루트] δr = h − p      (관절 행: 최대 토크로 정규화, 루트 행: 강하게)
        #   J[:, 루트] δr = b − J q̈*                (지지 구속 유지)
        # δr 덕분에 매달린 몸의 '진자 흔들림'처럼 근육으로 못 정하는 루트 운동은 물리가 정한다.
        mg = self.gm.total_mass * 9.81
        cap = np.abs(A).sum(axis=1) + 1.0
        rw = 1.0 / cap
        rw[self.free_cols] = self.root_weight / mg
        for dof_, f_ in self.row_scale.items():      # 행 가중 배율 (어깨 상완골두 미끄럼: 병진 힘 균형을 엄격하게)
            ci_ = int(self.col[int(dof_)])
            if ci_ >= 0:
                rw[ci_] *= f_
        sc_l, sc_r = mg, 10.0
        fc = self.free_cols
        tcols = [A, JF.T * sc_l, -Mr[:, fc] * sc_r] + ([(-Mr @ fd * sc_r)[:, None]] if nfd else [])
        top = np.hstack(tcols) * rw[:, None]
        rhs = (h - p) * rw
        if nz:
            bot = np.hstack([np.zeros((nz, self.nmus + nf)), J[:, fc] * sc_r] + ([(J @ fd * sc_r)[:, None]] if nfd else [])) * self.loop_weight
            Ab = np.vstack([top, bot]); bb = np.concatenate([rhs, (bvec - J @ qd) * self.loop_weight])
        else:
            Ab, bb = top, rhs
        lam_mus = np.full(self.nmus, self.lam_a)
        if self.mass_reg and self.mus_mass is not None and float(self.mus_mass.sum()) > 0:
            # 근육 부피(질량) 가중 활성 비용 Σ m_i a_i² (평균 1): 큰 근육을 쓰는 비용이 더 큼 — 같은 비용이면 작은 근육을 많이 섞음
            mm = self.mus_mass / max(float(self.mus_mass.mean()), 1e-9)
            lam_mus = self.lam_a * np.clip(mm, 0.05, 20.0)
        reg = np.concatenate([lam_mus, np.array(regz, dtype=float) * sc_l**2, np.full(self.nfree + nfd, 1e-8)])
        nvar = self.nmus + nf + self.nfree + nfd
        lo = np.full(nvar, -np.inf); hi = np.full(nvar, np.inf)
        lo[:self.nmus] = 0.0; hi[:self.nmus] = self.amax
        for i in fz_idx:
            lo[self.nmus + i] = 0.0                       # 발이 바닥을 당길 수 없음
        if self.support_fmax:
            # 발별 수직 하중 상한 N (stepping.py 체중 이동: 들어 올릴 발의 하중을 계획에서 먼저 0 으로) — 변수마다 똑같이 나눔
            for b_, fm in self.support_fmax.items():
                ii = [i for i, bb_ in zip(fz_idx, fz_body) if bb_ == b_]
                for i in ii:
                    hi[self.nmus + i] = max(fm, 0.0) / (sc_l * len(ii))
        if self.manual is not None or not self.enabled:
            a_fix = np.clip(self.manual, 0, self.amax) if self.manual is not None else np.zeros(self.nmus)
            lo[:self.nmus] = hi[:self.nmus] = a_fix
        x0 = np.concatenate([self.a, self.lam_prev / sc_l if self.lam_prev.size == nf else np.zeros(nf), np.zeros(self.nfree + nfd)])
        lin = np.zeros(nvar)
        if self.met_w > 0:
            v = d.actuator_velocity[self.mus]
            g = np.abs(gain)
            heat = self.mus_heat if self.mus_heat is not None else 125.5 * self.mus_mass
            cm = heat + self.work_cost * g * np.maximum(-v, 0.0) + self.ecc_cost * g * np.maximum(v, 0.0)
            self.lin_cost = cm
            lin[:self.nmus] = self.met_w * cm
        lin_s = None
        if self.lam_da > 0:
            reg = reg.copy()
            reg[:self.nmus] += self.lam_da
            lin_s = np.zeros(nvar)
            lin_s[:self.nmus] = -2.0 * self.lam_da * self.a              # λ(a − a_prev)² = λa² − 2λ a_prev·a + 상수
            lin = lin + lin_s
        if nfd and self.free_dir_price != 0.0:
            pr = np.zeros(nvar)
            pr[-1] = -self.free_dir_price * sc_r          # s̈ 보상 (변수 = s̈ / sc_r)
            lin = lin + pr
            lin_s = pr if lin_s is None else lin_s + pr
        if self.met_w > 0 and self.two_stage:
            x = self._active_set(Ab, bb, x0, lo, hi, reg, lin_s)                # 1단계: 추종 (+ 매끄러움)
            t2 = time.perf_counter()
            k = self.two_stage_k
            it0, self.iters = self.iters, self.iters2
            x = self._active_set(Ab * k, (Ab @ x) * k, x, lo, hi, reg, lin)     # 2단계: 같은 일반화 힘, 대사 최소
            self.iters = it0
            self.stage2_ms = (time.perf_counter() - t2) * 1000
        else:
            x = self._active_set(Ab, bb, x0, lo, hi, reg, lin if (self.met_w > 0 or lin_s is not None) else None)
        a = x[:self.nmus]
        lam = x[self.nmus:self.nmus + nf] * sc_l
        dr = x[self.nmus + nf:self.nmus + nf + self.nfree] * sc_r
        self.a = a
        self.lam_prev = lam.copy()
        self.support_wrench = lam
        qd[fc] += dr
        if nfd:
            self.free_dir_acc = float(x[-1] * sc_r)
            qd = qd + fd * self.free_dir_acc
        self.qacc_des = T @ qd
        self.h = Mr @ qd + cr
        self.tau_mus = A @ a + p
        res = self.h - self.tau_mus - (JF.T @ lam if nf else 0)
        self.deficit = np.zeros(m.nv)
        self.deficit[self.ind[6:]] = res[6:]
        if len(self.pdofs):
            self.deficit[self.pdofs] = 0.0
        self.root_residual = res[:6]
        self.fit_rel = float(np.linalg.norm(res[6:] * rw[6:]))
        self.solve_ms = (time.perf_counter() - t0) * 1000
        ctrl = np.zeros(m.nu)
        if self.act_comp and self.manual is None:
            # 근육 활성화 1차 동역학의 역: 다음 제어 주기 끝에 act 가 a 에 도달하도록 ctrl 을 앞당김
            act = d.act[self.actadr]
            dp = m.actuator_dynprm[self.mus]
            tau = np.where(a > act, dp[:, 0] * (0.5 + 1.5 * act), dp[:, 1] / (0.5 + 1.5 * act))
            dt = m.opt.timestep * self.period_steps
            k = 1.0 - np.exp(-dt / np.maximum(tau, 1e-4))
            ctrl[self.mus] = np.clip(act + (a - act) / k, 0.0, 1.0)
        else:
            ctrl[self.mus] = a
        return ctrl

    def _active_set(self, A, b, x0, lo, hi, reg, lin=None):
        """min ||Ax-b||² + Σ reg·x² + Σ lin·x,  lo ≤ x ≤ hi.
        자유 변수에 대해 push-through 항등식으로 (행 수 × 행 수) 선형계 K y = r 만 풀고 (K = I + A_F D⁻¹ A_Fᵀ),
        경계 위반 변수는 고정, KKT 위반 변수는 해제하는 active-set 반복.
        속도 (같은 해 — 정확한 산술에서 동일, Neon 제안):
          · K 를 매 반복 새로 만들지 않고 고정/해제된 변수의 열만 빼고 더함 (rank-k 갱신, O(m²k) — 예전 O(m²n))
            반올림 누적을 막으려 갱신 RESYNC 번마다 새로 만듦
          · 자유 변수 해에서 Ax − b = −y 이므로 KKT 기울기는 A ᵀ(Ax−b) 대신 −Aᵀy (고정 변수 열만)
        버그 수정: 비율 검사로 경계에 '닿은' 변수는 그 경계 값으로 정확히 맞춤 (예전엔 1e-9·|p| 만큼 안쪽에 고정된 채
        해제 검사(경계 1e-9 이내)에 안 걸려 그 틱 동안 갇힐 수 있었음)."""
        x = np.clip(x0, lo, hi)
        fixed = (x <= lo + 1e-9) | (x >= hi - 1e-9)
        x = np.where(fixed & (x <= lo + 1e-9), lo, np.where(fixed, hi, x))
        locked = hi <= lo + 1e-12
        Dinv = 1.0 / reg
        hl = 0.5 * lin if lin is not None else None
        AD = A * Dinv[None, :]
        it = 0
        max_it = self.iters if not self._cold else max(self.iters, 400)
        self._cold = False
        K = None
        n_upd = 0
        RESYNC = 25
        for it in range(max_it):
            free = ~fixed
            fidx = np.nonzero(free)[0]
            if K is None or n_upd >= RESYNC:
                K = AD[:, free] @ A[:, free].T
                K[np.diag_indices_from(K)] += 1.0
                n_upd = 0
            AF = A[:, free]
            r = b - A[:, fixed] @ x[fixed]
            if lin is not None:
                r = r + AF @ (Dinv[free] * hl[free])
            y = np.linalg.solve(K, r)
            xF = Dinv[free] * (AF.T @ y - (hl[free] if lin is not None else 0.0))
            xc = x[free]
            p = xF - xc
            lo_f, hi_f = lo[free], hi[free]
            out = (xF < lo_f - 1e-12) | (xF > hi_f + 1e-12)
            if out.any():
                with np.errstate(divide="ignore", invalid="ignore"):
                    ratio = np.where(p < 0, (lo_f - xc) / p, (hi_f - xc) / p)
                ratio = np.where(out, ratio, np.inf)
                alpha = float(np.clip(ratio.min(), 0.0, 1.0))
                xn = np.clip(xc + alpha * p, lo_f, hi_f)
                hit = out & (ratio <= alpha + 1e-9)
                xn[hit] = np.where(p[hit] < 0, lo_f[hit], hi_f[hit])     # 닿은 경계에 정확히
                x[free] = xn
                h = fidx[hit]
                K -= AD[:, h] @ A[:, h].T
                n_upd += 1
                fixed[h] = True
                continue
            x[free] = xF
            cand = fixed & ~locked
            ci = np.nonzero(cand)[0]
            g = -(A[:, ci].T @ y) + reg[ci] * x[ci] + (hl[ci] if lin is not None else 0.0)
            xc_ = x[ci]
            relc = ((xc_ <= lo[ci] + 1e-9) & (g < -1e-9)) | ((xc_ >= hi[ci] - 1e-9) & (g > 1e-9))
            if not relc.any():
                break
            rl = ci[relc]
            if self.as_release > 0 and len(rl) > self.as_release:
                gv = np.abs(g[relc])
                rl = rl[np.argsort(-gv)[:self.as_release]]      # 가장 크게 위반한 것부터 (한꺼번에 풀면 다시 걸려 순환)
            K += AD[:, rl] @ A[:, rl].T
            n_upd += 1
            fixed[rl] = False
        self.as_iters_used = it + 1
        return x

    def _active_set_ref(self, A, b, x0, lo, hi, reg, lin=None):
        """(검증용 예전 구현 — 매 반복 K 를 새로 만듦) min ||Ax-b||² + Σ reg·x²,  lo ≤ x ≤ hi.
        자유 변수에 대해 push-through 항등식으로 (행 수 × 행 수) 선형계만 풀고,
        경계 위반 변수는 고정, KKT 위반 변수는 해제하는 active-set 반복."""
        x = np.clip(x0, lo, hi)
        # warm start: 이전 해에서 경계에 붙어있던 변수는 고정으로 시작
        fixed = (x <= lo + 1e-9) | (x >= hi - 1e-9)
        locked = hi <= lo + 1e-12
        Dinv = 1.0 / reg
        hl = 0.5 * lin if lin is not None else None
        I = np.eye(A.shape[0])
        it = 0
        max_it = self.iters if not self._cold else max(self.iters, 400)
        self._cold = False
        for it in range(max_it):
            free = ~fixed
            fidx = np.nonzero(free)[0]
            AF = A[:, free]
            r = b - A[:, fixed] @ x[fixed]
            if lin is not None:
                r = r + AF @ (Dinv[free] * hl[free])          # 선형 비용: min ‖Ax−b‖² + Σreg x² + Σlin x
            K = (AF * Dinv[free]) @ AF.T + I
            y = np.linalg.solve(K, r)
            xF = Dinv[free] * (AF.T @ y - (hl[free] if lin is not None else 0.0))
            xc = x[free]
            p = xF - xc
            lo_f, hi_f = lo[free], hi[free]
            out = (xF < lo_f - 1e-12) | (xF > hi_f + 1e-12)
            if out.any():
                # 가능 영역 안에서 최대한 이동 → 처음 부딪히는 변수(들)를 고정 (목적함수 단조 감소)
                with np.errstate(divide="ignore", invalid="ignore"):
                    ratio = np.where(p < 0, (lo_f - xc) / p, (hi_f - xc) / p)
                ratio = np.where(out, ratio, np.inf)
                alpha = float(np.clip(ratio.min(), 0.0, 1.0))
                xn = xc + alpha * p
                hit = out & (ratio <= alpha + 1e-9)
                xn = np.clip(xn, lo_f, hi_f)
                x[free] = xn
                fixed[fidx[hit]] = True
                continue
            x[free] = xF
            g = A.T @ (A @ x - b) + reg * x + (hl if lin is not None else 0.0)
            rel = fixed & ~locked & (((x <= lo + 1e-9) & (g < -1e-9)) | ((x >= hi - 1e-9) & (g > 1e-9)))
            if not rel.any():
                break
            fixed[rel] = False
        self.as_iters_used = it + 1
        return x

    # 디버그용: 독립 dof 이름
    def dof_name(self, dof: int) -> str:
        j = self.m.dof_jntid[dof]
        return mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_JOINT, j) or f"dof{dof}"
