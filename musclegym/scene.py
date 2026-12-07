"""MjvScene 에 소품과 디버그 오버레이(화살표, 고스트, COM 등)를 그리는 헬퍼."""
from __future__ import annotations

import mujoco
import numpy as np

_EYE = np.eye(3).ravel()


def _add(scn: mujoco.MjvScene):
    if scn.ngeom >= scn.maxgeom:
        return None
    g = scn.geoms[scn.ngeom]
    scn.ngeom += 1
    return g


def capsule(scn, a, b, r, rgba):
    g = _add(scn)
    if g is None:
        return
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), _EYE, np.asarray(rgba, np.float32))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, r, np.asarray(a, float), np.asarray(b, float))


def arrow(scn, a, b, r, rgba):
    if np.linalg.norm(np.asarray(b) - np.asarray(a)) < 1e-4:
        return
    g = _add(scn)
    if g is None:
        return
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), _EYE, np.asarray(rgba, np.float32))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, r, np.asarray(a, float), np.asarray(b, float))


def sphere(scn, p, r, rgba):
    g = _add(scn)
    if g is None:
        return
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([r, r, r]), np.asarray(p, float), _EYE, np.asarray(rgba, np.float32))


def ring(scn, c, r, rgba, seg=12):
    pts = [np.asarray(c) + np.array([0, r * np.cos(t), r * np.sin(t)]) for t in np.linspace(0, 2 * np.pi, seg + 1)]
    for a, b in zip(pts[:-1], pts[1:]):
        capsule(scn, a, b, 0.012, rgba)


def draw_props(scn, props):
    for p in props:
        if p["kind"] == "capsule":
            capsule(scn, p["a"], p["b"], p["r"], p["rgba"])
        elif p["kind"] == "ring":
            ring(scn, p["c"], p["r"], p["rgba"])


def label(scn, p, text, rgba=(1, 1, 1, 1)):
    g = _add(scn)
    if g is None:
        return
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.004] * 3), np.asarray(p, float), _EYE, np.asarray(rgba, np.float32))
    g.label = text[:99]


def ellipsoid(scn, p, size, mat, rgba):
    g = _add(scn)
    if g is None:
        return
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ELLIPSOID, np.asarray(size, float), np.asarray(p, float),
                        np.asarray(mat, float).ravel(), np.asarray(rgba, np.float32))


def box(scn, p, size, mat, rgba):
    g = _add(scn)
    if g is None:
        return
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_BOX, np.asarray(size, float), np.asarray(p, float),
                        np.asarray(mat, float).ravel(), np.asarray(rgba, np.float32))
