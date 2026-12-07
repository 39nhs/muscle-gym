"""가상 피부·살집·장기·주머니 시각화.

피부 두께는 '그 부위의 실제 물리 질량'에서 부피를 역산한다 (밀도 ≈ 1050 kg/m³, 지방 900):
  원통 근사 r = √(m / (ρ π L)) → 지방·근육·수분·옷 변화가 그대로 살집으로 보인다.
출렁이는 살(배·엉덩이·허벅지·팔뚝·가슴)은 출렁임 질량의 실제 위치에 그려서 흔들림이 보인다.
"""
from __future__ import annotations

import numpy as np

from . import scene

LIMBS = [  # (시작 body, 끝 body, 질량 합산 body 들, 출렁임)
    ("humerus_r", "ulna_r", ["humerus_r"], "arm_r"), ("humerus_l", "ulna_l", ["humerus_l"], "arm_l"),
    ("ulna_r", "lunate_r", ["ulna_r", "radius_r"], None), ("ulna_l", "lunate_l", ["ulna_l", "radius_l"], None),
    ("femur_r", "tibia_r", ["femur_r", "patella_r"], "thigh_r"), ("femur_l", "tibia_l", ["femur_l", "patella_l"], "thigh_l"),
    ("tibia_r", "talus_r", ["tibia_r"], None), ("tibia_l", "talus_l", ["tibia_l"], None),
    ("calcn_r", "toes_r", [], None), ("calcn_l", "toes_l", [], None),
]


_AXES = {}


def _axes(world, body_id):
    """서 있는 자세 기준으로 그 body 의 로컬 축 중 (좌우, 앞뒤, 위아래)에 해당하는 축 순서와 부호."""
    if body_id in _AXES:
        return _AXES[body_id]
    import mujoco
    m = world.m
    sd = mujoco.MjData(m)
    sd.qpos[:] = world.stand_qpos
    mujoco.mj_kinematics(m, sd)
    R = sd.xmat[body_id].reshape(3, 3)          # 열 = 로컬 축의 월드 방향
    perm = [int(np.argmax(np.abs(R[k, :]))) for k in range(3)]   # 월드 x,y,z 에 가장 가까운 로컬 축
    if len(set(perm)) < 3:
        perm = [0, 1, 2]
    _AXES[body_id] = perm
    return perm


def _oriented(world, body_id, size_lat_ap_vert):
    """(좌우, 앞뒤, 위아래) 크기를 그 body 로컬 축 순서로 재배치."""
    perm = _axes(world, body_id)
    out = np.zeros(3)
    for world_axis, local_axis in enumerate(perm):
        out[local_axis] = size_lat_ap_vert[world_axis]
    return out


def _skin_rgba(h, alpha):
    """피부색: 더우면(혈관 확장) 붉게, 추우면 창백·푸르게."""
    base = np.array([0.93, 0.74, 0.62])
    if h is not None:
        warm = np.clip((h.T_skin - 33.5) / 3.0, -1, 1)
        if warm > 0:
            base = base + warm * np.array([0.05, -0.12, -0.12])
        else:
            base = base + (-warm) * np.array([-0.15, -0.05, 0.08])
    return (*np.clip(base, 0, 1), alpha)


def draw_skin(scn, world, alpha=0.35):
    w = world
    m, d, b = w.m, w.d, w.body
    bid = b.bid
    col = _skin_rgba(w.h, alpha)
    rho = 1050.0
    # 팔다리
    for a, e, mass_bodies, wob in LIMBS:
        pa, pe = d.xpos[bid[a]], d.xpos[bid[e]]
        L = max(np.linalg.norm(pe - pa), 0.05)
        if mass_bodies:
            mass = float(sum(m.body_mass[bid[n]] for n in mass_bodies))
            if wob:
                mass += float(m.body_mass[bid[f"wob_{wob}"]])
            r = np.sqrt(mass / (rho * np.pi * L))
        else:
            r = 0.035
        scene.capsule(scn, pa, pe, r, col)
    # 손
    for s in ("_r", "_l"):
        scene.sphere(scn, d.xpos[bid["thirdmc" + s]], 0.045, col)
    # 몸통: 타원체 (해당 뼈 방향, 질량으로 크기 배율)
    def trunk_blob(body_names, center, base_size, frame_body):
        mass = float(sum(m.body_mass[bid[n]] for n in body_names))
        base_mass = float(sum(b.base[bid[n]] for n in body_names)) + 1e-6
        k = (max(mass, 0.1) / base_mass) ** (1 / 3)
        scene.ellipsoid(scn, center, _oriented(w, frame_body, np.asarray(base_size) * k), d.xmat[frame_body], col)
    tor, l3, sac, head = bid["torso"], bid["lumbar3"], bid["sacrum"], bid["head"]
    shoulders = 0.5 * (d.xpos[bid["humerus_r"]] + d.xpos[bid["humerus_l"]])
    chest_c = 0.5 * (shoulders + d.xpos[bid["lumbar1"]]) + (d.xipos[bid["att_heart"]] - shoulders) * 0.25
    trunk_blob(["torso", "att_heart", "att_lungs", "att_liver"], chest_c, [0.165, 0.115, 0.17], tor)
    trunk_blob(["lumbar1", "lumbar2", "lumbar3", "lumbar4", "lumbar5", "att_intestines", "att_kidneys", "wob_stomach"],
               0.5 * (d.xpos[bid["lumbar1"]] + d.xpos[bid["lumbar5"]]) + (d.xipos[bid["att_intestines"]] - d.xpos[l3]) * 0.6,
               [0.15, 0.11, 0.11], l3)
    trunk_blob(["sacrum", "pelvis", "att_bladder"], d.xipos[bid["pelvis"]], [0.175, 0.12, 0.11], sac)
    # 목·머리
    scene.capsule(scn, shoulders + (d.xipos[head] - shoulders) * 0.15, d.xipos[head] - (d.xipos[head] - shoulders) * 0.35, 0.055, col)
    scene.ellipsoid(scn, d.xipos[head], _oriented(w, head, [0.08, 0.1, 0.115]), d.xmat[head], col)
    # 출렁이는 살 덩어리 (지방 밀도 900, 실제 출렁임 질량 위치)
    for name, (wb, dofs, jids) in w.gm.wobble.items():
        if name in ("brain", "stomach"):
            continue
        mw = float(m.body_mass[wb])
        r = (3 * mw / (4 * np.pi * 900)) ** (1 / 3)
        pb = int(m.body_parentid[wb])
        mat = d.xmat[pb]
        R = mat.reshape(3, 3)
        perm = _axes(w, pb)
        if name == "belly":
            size = [r * 1.4, r * 0.75, r * 1.1]
        elif name == "glutes":
            lat = np.zeros(3); lat[perm[0]] = 0.07
            for sgn in (-1, 1):
                scene.ellipsoid(scn, d.xpos[wb] + R @ (sgn * lat), _oriented(w, pb, [r * 0.8, r * 0.75, r * 0.85]), mat, col)
            continue
        elif name == "chest":
            size = [r * 1.6, r * 0.6, r * 0.9]
        else:
            size = [r * 0.9, r * 0.9, r * 1.6]
        scene.ellipsoid(scn, d.xpos[wb], _oriented(w, pb, size), mat, col)


ORGAN_STYLE = {
    "wob_brain": (0.95, 0.70, 0.75), "att_csf": (0.6, 0.85, 1.0), "att_heart": (0.85, 0.05, 0.1),
    "att_lungs": (0.95, 0.6, 0.65), "att_liver": (0.45, 0.12, 0.08), "wob_stomach": (0.9, 0.65, 0.5),
    "att_intestines": (0.9, 0.55, 0.5), "att_kidneys": (0.55, 0.15, 0.12), "att_bladder": (0.95, 0.9, 0.35),
}


def draw_organs(scn, world):
    w = world
    m, d, b = w.m, w.d, w.body
    for name, rgb in ORGAN_STYLE.items():
        i = b.bid[name]
        mass = float(m.body_mass[i])
        r = (3 * mass / (4 * np.pi * 1050)) ** (1 / 3)
        if name == "att_heart" and w.h is not None:
            # 네 개의 방: 실제 박동 모델의 부피로 크기 (좌=빨강 동맥혈, 우=파랑 정맥혈), 판막이 열리면 흰 점
            c = w.h.circ
            R = d.xmat[i].reshape(3, 3)
            for idx, off, col in ((1, (0.02, -0.015, -0.015), (0.85, 0.1, 0.1)), (5, (-0.02, -0.015, -0.015), (0.3, 0.3, 0.9)),
                                  (0, (0.02, 0.005, 0.02), (0.95, 0.35, 0.35)), (4, (-0.02, 0.005, 0.02), (0.45, 0.45, 0.95))):
                rr = (3 * max(c.V[idx], 1) / (4 * np.pi) * 1e-6) ** (1 / 3)
                scene.sphere(scn, d.xpos[i] + R @ np.array(off), rr, (*col, 0.85))
            for vi, off in enumerate(((0.02, -0.002, 0.0), (0.01, -0.01, 0.025), (-0.02, -0.002, 0.0), (-0.01, -0.01, 0.025))):
                if c.zeta[vi] > 0.5:
                    scene.sphere(scn, d.xpos[i] + R @ np.array(off), 0.004, (1, 1, 1, 0.95))
            continue
        if name == "att_csf":
            r = 0.085
            scene.sphere(scn, d.xpos[i], r, (*rgb, 0.18))
            continue
        a = w.h.ans if w.h is not None else None
        if a is not None:
            if name in ("wob_stomach", "att_intestines"):   # 소화 운동 (부교감↑ = 초록빛, 교감 억제 = 회색)
                mot = min(1.0, a.gut_motility())
                rgb = tuple(0.55 * c + 0.45 * t for c, t in zip(rgb, (0.5 + 0.2 * mot, 0.5 + 0.4 * mot, 0.5)))
            if name == "att_liver" and a.G < 4.0:
                rgb = (0.75, 0.35, 0.1)
            if name == "att_bladder" and not a.can_void():
                rgb = (1.0, 0.6, 0.2)
        if name == "att_lungs":
            if a is not None:
                r *= 1 + 2.5 * a.diaphragm                 # 숨 들이쉬면 부풀어 오름
            for sgn in (-1, 1):
                scene.ellipsoid(scn, d.xpos[i] + [sgn * 0.065, 0, 0], [r * 0.55, r * 0.6, r * 1.0], d.xmat[i], (*rgb, 0.7))
            continue
        scene.sphere(scn, d.xpos[i], r, (*rgb, 0.9))


def draw_pockets(scn, world):
    w = world
    m, d, b = w.m, w.d, w.body
    for slot, kg in b.pockets.items():
        if kg <= 0.001:
            continue
        i = b.bid[f"att_{slot}"]
        k = (kg / 0.2) ** (1 / 3)
        dims = [0.035 * k, 0.008 * k, 0.07 * k] if slot != "backpack" else [0.15, 0.08, 0.2]
        pb = int(m.body_parentid[i])
        scene.box(scn, d.xpos[i], _oriented(w, pb, dims), d.xmat[pb], (0.15, 0.2, 0.35, 0.9))
