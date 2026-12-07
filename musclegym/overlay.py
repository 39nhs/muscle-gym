"""3D 디버그 시각화: 근육 색상 모드, 고스트, 무게중심, 반력/부족토크 화살표 등.

뷰어의 user_scn(또는 오프스크린 렌더러의 scene)에 그린다. 모델 값(tendon_rgba)을 바꾸므로
뷰어 lock 안에서 호출해야 한다.
"""
from __future__ import annotations

import mujoco
import numpy as np

from . import scene

COLOR_MODES = {
    "activation": "활성도 (실제 act)",
    "ctrl": "명령 (ctrl, 지연 보상 포함)",
    "force": "근력 사용률 (힘/최대힘)",
    "growth": "근비대 (성장 배율)",
    "fatigue": "피로",
    "stimulus": "훈련 자극 (오늘)",
    "fl": "힘-길이 계수 FL",
    "fv": "힘-속도 계수 FV",
    "passive": "수동(신장) 장력",
    "saturation": "포화 (a = a_max)",
    "damage": "근손상",
    "soreness": "지연성 근육통 (DOMS)",
    "injury": "부상",
    "glycogen": "근 글리코겐 (낮을수록 빨강)",
    "capacity": "현재 낼 수 있는 최대 힘 a_max (낮을수록 빨강)",
    "fiber": "속근 비율 (유전)",
    "potential": "유전적 근력 잠재력 (근섬유수×상한)",
    "insertion": "부착점 모멘트암 배율 (유전)",
    "group": "근육군 구분 색",
    "selected": "선택 근육만 강조",
    "off": "끄기 (기본 색)",
}


def _ramp(x: np.ndarray) -> np.ndarray:
    """0→회청, 0.5→빨강, 1→노랑-흰."""
    x = np.clip(x, 0, 1)[:, None]
    c0 = np.array([0.35, 0.30, 0.38]); c1 = np.array([0.85, 0.08, 0.08]); c2 = np.array([1.0, 0.95, 0.4])
    lo = c0 + (c1 - c0) * np.clip(x * 2, 0, 1)
    hi = c1 + (c2 - c1) * np.clip(x * 2 - 1, 0, 1)
    return np.where(x < 0.5, lo, hi)


GROUP_COLORS = np.array([
    [0.90, 0.20, 0.20], [0.20, 0.50, 0.95], [0.95, 0.55, 0.10], [0.95, 0.75, 0.15], [0.75, 0.45, 0.10],
    [0.55, 0.85, 0.95], [0.20, 0.85, 0.35], [0.10, 0.65, 0.55], [0.85, 0.35, 0.85], [0.60, 0.30, 0.75],
    [0.95, 0.65, 0.80], [0.95, 0.95, 0.30], [0.75, 0.90, 0.25], [0.30, 0.30, 0.95], [0.50, 0.60, 0.95],
    [0.95, 0.45, 0.45], [0.95, 0.30, 0.60], [0.30, 0.95, 0.75], [0.60, 0.95, 0.30], [0.80, 0.80, 0.80],
    [0.45, 0.75, 0.45], [0.75, 0.55, 0.35],
])


class Overlay:
    def __init__(self, world):
        self.w = world
        m = world.m
        self.mode = "activation"
        self.selected_muscle = -1
        self.selected_joint = -1
        self.show = dict(ghost=False, com=True, support_force=True, deficit=True, assist=True,
                         props=True, labels=False, predicted_force=False, balance=True, moment_arm=False,
                         muscle_force=False, segment_com=False, loads=True,
                         skin=True, organs=False, pockets=True, jiggle_com=False, vision=True, blood_flow=False)
        self.cam = None              # 앱이 뷰어 카메라를 넣어 줌 (시야 효과용)
        self.skin_alpha = 0.3
        self.ghost_data = mujoco.MjData(m)
        self.ghost_opt = mujoco.MjvOption()
        self.ghost_opt.flags[mujoco.mjtVisFlag.mjVIS_TENDON] = 0
        for g in range(6):
            self.ghost_opt.geomgroup[g] = 0
        # 뼈 메시가 들어있는 그룹만
        bone_groups = set(int(gr) for gr, t in zip(m.geom_group, m.geom_type) if t == mujoco.mjtGeom.mjGEOM_MESH)
        for g in bone_groups:
            if g < 6:
                self.ghost_opt.geomgroup[g] = 1
        self.pert = mujoco.MjvPerturb()
        self.tendon_rgba0 = m.tendon_rgba.copy()

    # ------------------------------------------------------------------
    def color_muscles(self):
        w = self.w
        m = w.m
        anat, ctrl, phys = w.anat, w.ctrl, w.phys
        tid = anat.tendon
        mode = self.mode
        if mode == "off":
            m.tendon_rgba[:] = self.tendon_rgba0
            return
        n = len(tid)
        act = w.d.act[ctrl.actadr]
        if mode == "activation":
            v = act
        elif mode == "ctrl":
            v = w.d.ctrl[ctrl.mus]
        elif mode == "force":
            F0 = m.actuator_gainprm[ctrl.mus, 2]
            v = np.abs(w.d.actuator_force[ctrl.mus]) / np.maximum(F0, 1e-6)
        elif mode == "growth":
            v = (phys.growth - 0.5) / (phys.gmax - 0.5)
        elif mode == "fatigue":
            v = phys.fatigue / 0.6
        elif mode == "stimulus":
            v = phys.stimulus / max(0.2, float(phys.stimulus.max()))
        elif mode == "fl":
            v = ctrl.FL
        elif mode == "fv":
            v = ctrl.FV / 1.4
        elif mode == "passive":
            F0 = m.actuator_gainprm[ctrl.mus, 2]
            v = np.abs(ctrl.passive) / np.maximum(F0, 1e-6) * 3
        elif mode == "saturation":
            v = np.where(ctrl.a >= ctrl.amax - 1e-3, 1.0, 0.15 * ctrl.a)
        elif mode == "damage":
            v = w.phys.damage / 0.5
        elif mode == "soreness":
            v = w.phys.soreness / 0.5
        elif mode == "injury":
            v = np.where(w.phys.injury > 0, 0.55 + w.phys.injury / 2, 0.0)
        elif mode == "glycogen":
            v = 1 - w.phys.glyco
        elif mode == "capacity":
            v = 1 - w.phys.amax()
        elif mode == "fiber":
            v = (w.body.fast - 0.2) / 0.6
        elif mode == "potential":
            pot = w.body.fiber_count * w.body.genome.size_max
            v = (pot - pot.min()) / max(pot.max() - pot.min(), 1e-6)
        elif mode == "insertion":
            v = (w.body.insertion - 0.85) / 0.3
        elif mode == "group":
            rgb = GROUP_COLORS[np.clip(anat.group_of, 0, len(GROUP_COLORS) - 1) % len(GROUP_COLORS)]
            m.tendon_rgba[tid, :3] = rgb
            m.tendon_rgba[tid, 3] = 1
            return
        elif mode == "selected":
            v = np.zeros(n)
            m.tendon_rgba[tid] = [0.5, 0.5, 0.55, 0.15]
            if 0 <= self.selected_muscle < n:
                m.tendon_rgba[tid[self.selected_muscle]] = [1, 0.9, 0.1, 1]
            return
        else:
            v = act
        m.tendon_rgba[tid, :3] = _ramp(v)
        m.tendon_rgba[tid, 3] = 1.0
        if 0 <= self.selected_muscle < n:
            m.tendon_rgba[tid[self.selected_muscle]] = [0.1, 1.0, 1.0, 1]

    # ------------------------------------------------------------------
    def _blood_flow(self, scn):
        """심장에서 각 장기로 가는 혈류 화살표 (굵기 ∝ 혈류, 색 = 정맥 산소포화도)."""
        w = self.w
        h = w.h
        c = h.circ
        pos = h._bed_pos(w.d)
        heart = pos[1]
        sv = h.blood.o2.get("bed_sv", np.full(8, 0.75))
        for i, p in enumerate(pos):
            if i == 1:
                continue
            q = float(c.bed_flow[i] * 60)
            r = 0.004 + 0.02 * np.sqrt(q / 1500)
            s = float(np.clip(sv[i], 0, 1))
            col = (0.9, 0.15 + 0.6 * (1 - s) * 0, 0.15 + 0.7 * (1 - s), 0.75)
            scene.arrow(scn, heart, heart + 0.85 * (np.asarray(p) - heart), r, col)

    def _vignette(self, scn):
        """그레이아웃(시야가 회색으로 좁아짐) → 블랙아웃 → 의식 소실: 카메라 바로 앞에 반투명 판."""
        bl = self.w.h.blood
        dim = 1.0 - bl.vision
        if bl.conscious and dim < 0.05 and bl.confusion < 0.05:
            return
        cam = self.cam
        az, el = np.radians(cam.azimuth), np.radians(cam.elevation)
        fwd = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        pos = np.asarray(cam.lookat) - cam.distance * fwd
        right = np.cross(fwd, [0, 0, 1.0])
        right /= max(np.linalg.norm(right), 1e-6)
        up = np.cross(right, fwd)
        mat = np.column_stack([right, up, fwd])
        znear = self.w.m.vis.map.znear * self.w.m.stat.extent
        c = pos + fwd * znear * 4
        if not bl.conscious:
            rgba = (0, 0, 0, 0.97)
        else:
            a = float(np.clip(0.85 * dim + 0.4 * bl.confusion, 0, 0.92))
            rgba = (0.25 * (1 - dim), 0.25 * (1 - dim), 0.25 * (1 - dim), a)
        scene.box(scn, c, [znear * 40, znear * 40, znear * 0.01], mat, rgba)

    def draw(self, scn: mujoco.MjvScene, reset: bool = True):
        w = self.w
        m, d = w.m, w.d
        if reset:
            scn.ngeom = 0
        if self.show["props"]:
            w.equipment.draw(scn, w)
            if w.act.prop == "rings":
                w._build_props()   # 링은 손을 따라 흔들림
            scene.draw_props(scn, w.props)
        if self.show["ghost"]:
            gd = self.ghost_data
            gd.qpos[:] = w.target_qpos
            gd.qpos[:7] = d.qpos[:7]
            mujoco.mj_kinematics(m, gd)
            n0 = scn.ngeom
            mujoco.mjv_addGeoms(m, gd, self.ghost_opt, self.pert, mujoco.mjtCatBit.mjCAT_DYNAMIC, scn)
            for i in range(n0, scn.ngeom):
                scn.geoms[i].rgba[:] = [0.3, 0.85, 1.0, 0.22]
        com = d.subtree_com[w.gm.root_body].copy()
        if self.show["com"]:
            scene.sphere(scn, com, 0.035, (1, 0.2, 1, 0.9))
            scene.capsule(scn, com, [com[0], com[1], 0.002], 0.004, (1, 0.2, 1, 0.5))
            scene.sphere(scn, [com[0], com[1], 0.003], 0.02, (1, 0.2, 1, 0.6))
        if self.show["balance"] and w.active_supports:
            sp = np.mean([w.support_center(s) for s in w.active_supports], axis=0)
            scene.sphere(scn, sp, 0.025, (0.2, 1, 0.3, 0.9))
            scene.capsule(scn, [sp[0], sp[1], 0.004], [com[0], com[1], 0.004], 0.006, (0.2, 1, 0.3, 0.7))
        if self.show["support_force"]:
            self._support_arrows(scn)
        if self.show["predicted_force"]:
            self._predicted_arrows(scn)
        if self.show["deficit"]:
            self._deficits(scn)
        if self.show["assist"] and w.assist > 0:
            tb = w.gm.body("torso")
            p = d.xipos[tb]
            scene.arrow(scn, p, p + [0, 0, 0.3 + 0.6 * w.assist], 0.02, (0.3, 0.6, 1, 0.8))
        if self.show["labels"]:
            self._labels(scn)
        from . import skin as skinmod
        if self.show["organs"]:
            skinmod.draw_organs(scn, w)
        if self.show["pockets"]:
            skinmod.draw_pockets(scn, w)
        if self.show["skin"]:
            skinmod.draw_skin(scn, w, self.skin_alpha)
        if self.show["blood_flow"] and w.h is not None:
            self._blood_flow(scn)
        if self.show["vision"] and self.cam is not None and w.h is not None:
            self._vignette(scn)
        if self.show["jiggle_com"]:
            js = w.body.jiggle_com_shift(d) + w.body.blood_com_shift(d)
            scene.arrow(scn, com, com + js * 100, 0.01, (0.2, 1, 1, 0.95))
            scene.label(scn, com + js * 100 + [0, 0, 0.04], f"soft tissue+blood COM shift x100: {np.linalg.norm(js)*1000:.2f}mm")
        if self.show["muscle_force"]:
            self._muscle_forces(scn)
        if self.show["segment_com"]:
            self._segment_com(scn)
        if self.show["loads"]:
            self._loads(scn)
        if self.show["moment_arm"] and self.selected_muscle >= 0:
            self._moment_arm(scn)
        if 0 <= self.selected_joint < m.njnt:
            p = d.xanchor[self.selected_joint]
            ax = d.xaxis[self.selected_joint]
            scene.arrow(scn, p, p + 0.15 * ax, 0.01, (1, 1, 0, 1))
            scene.label(scn, p + [0, 0, 0.05], mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, self.selected_joint) or "")

    def _support_arrows(self, scn):
        w = self.w
        d = w.d
        if d.nefc == 0:
            return
        eqmask = d.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY
        for s in w.active_supports:
            rows = np.where(eqmask & (d.efc_id == w.sup_eq[s]))[0]
            if len(rows) < 3:
                continue
            f = -d.efc_force[rows[:3]]
            p = d.xpos[w.gm.support_body[s]]
            scale = 0.6 / max(w.gm.total_mass * 9.81, 1)
            scene.arrow(scn, p, p + f * scale, 0.012, (0.2, 1, 0.2, 0.9))
        if w.zmp is not None:
            r = w.balance_ratio.get("ZMP", 0)
            col = (1, 0.15, 0.1, 0.9) if r > 1 else (0.2, 1, 0.3, 0.9)
            scene.sphere(scn, w.zmp + [0, 0, 0.005], 0.03, col)
            scene.label(scn, w.zmp + [0, 0, 0.05], f"ZMP {r:.2f}")

    def _predicted_arrows(self, scn):
        w = self.w
        lam = w.ctrl.support_wrench
        k = 0
        for s in w.active_supports:
            n = {"ball": 3, "rope": 1}.get(w.sup_kind[s], 6)
            if n == 1:
                k += 1
                continue
            if lam.size < k + 3:
                break
            f = lam[k:k + 3]
            k += n
            p = w.d.xpos[w.gm.support_body[s]] + [0, 0, 0.01]
            scene.arrow(scn, p, p + f * 0.6 / (w.gm.total_mass * 9.81), 0.008, (1, 0.6, 0.1, 0.9))

    def _deficits(self, scn):
        w = self.w
        m, d = w.m, w.d
        dfc = np.abs(w.ctrl.deficit)
        if not dfc.any():
            return
        top = np.argsort(-dfc)[:8]
        for dof in top:
            if dfc[dof] < 5:
                continue
            j = m.dof_jntid[dof]
            r = 0.02 + min(0.08, dfc[dof] / 2000)
            scene.sphere(scn, d.xanchor[j], r, (1, 0.1, 0.1, 0.55))
            if self.show["labels"] and dof in top[:3]:
                scene.label(scn, d.xanchor[j] + [0, 0, r], f"{w.ctrl.dof_name(dof)} -{dfc[dof]:.0f}Nm")

    def _labels(self, scn):
        w = self.w
        d = w.d
        a = w.ctrl.a
        top = np.argsort(-a)[:5]
        for i in top:
            if a[i] < 0.2:
                continue
            t = w.anat.tendon[i]
            adr = d.ten_wrapadr[t]
            num = d.ten_wrapnum[t]
            if num <= 0:
                continue
            pts = d.wrap_xpos.reshape(-1, 3)[adr:adr + num]
            p = pts.mean(axis=0)
            scene.label(scn, p, f"{w.anat.names[i]} {a[i]*100:.0f}%")

    def _muscle_forces(self, scn):
        """근육이 뼈를 당기는 힘: 기시점·정지점에서 이웃 경유점을 향하는 화살표 (길이 ∝ 힘)."""
        w = self.w
        m, d = w.m, w.d
        F = -d.actuator_force[w.ctrl.mus]
        top = np.argsort(-F)[:14]
        for i in top:
            if F[i] < 20:
                continue
            t = w.anat.tendon[i]
            adr, num = d.ten_wrapadr[t], d.ten_wrapnum[t]
            pts = d.wrap_xpos.reshape(-1, 3)[adr:adr + num]
            if len(pts) < 2:
                continue
            L = min(0.15, F[i] / 3000)
            for p, q in ((pts[0], pts[1]), (pts[-1], pts[-2])):
                u = q - p
                n = np.linalg.norm(u)
                if n < 1e-6:
                    continue
                scene.arrow(scn, p, p + u / n * L, 0.006, (1, 0.85, 0.2, 0.95))

    def _segment_com(self, scn):
        """부위별 질량중심 (구 크기 ∝ 질량, 주황 = 추가된 질량 있음)."""
        w = self.w
        for label, mass, extra, com in w.body.segment_table(w.d):
            r = 0.012 + 0.006 * np.sqrt(mass)
            col = (1, 0.55, 0.1, 0.75) if extra > 0.3 else ((0.3, 0.7, 1, 0.75) if extra < -0.3 else (0.85, 0.85, 0.85, 0.6))
            scene.sphere(scn, com, r, col)
            if self.show["labels"]:
                scene.label(scn, com + [0, 0, r + 0.01], f"{mass:.1f}kg")

    def _loads(self, scn):
        """장착한 외부 웨이트 표시."""
        w = self.w
        from .body import LOAD_SLOTS
        for slot, kg in w.body.loads.items():
            if kg <= 0:
                continue
            for bn in LOAD_SLOTS[slot][1]:
                b = w.body.bid[bn]
                p = w.d.xipos[b]
                r = 0.03 + 0.012 * np.cbrt(kg / len(LOAD_SLOTS[slot][1]))
                scene.sphere(scn, p, r, (0.15, 0.15, 0.17, 0.95))

    def _moment_arm(self, scn):
        """선택 근육의 관절별 모멘트암을 화살표로."""
        w = self.w
        m, d = w.m, w.d
        R = w.ctrl.R
        i = w.ctrl.mus[self.selected_muscle]
        row = R[i]
        for dof in np.nonzero(np.abs(row) > 1e-4)[0]:
            j = m.dof_jntid[dof]
            if m.jnt_type[j] not in (mujoco.mjtJoint.mjJNT_HINGE,):
                continue
            p = d.xanchor[j]
            ax = d.xaxis[j] * row[dof] * 3.0
            scene.arrow(scn, p, p + ax, 0.006, (0.2, 1, 1, 0.9))
