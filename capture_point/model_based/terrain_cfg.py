"""Native MuJoCo CPU terrain, independent of MJLab.

Random Grid follows MJLab 1.6.1 BoxRandomGridTerrainCfg for a single
fixed-difficulty patch, with holes and height merging disabled.
"""
from __future__ import annotations

import mujoco
import numpy as np

from ..terrain_params import (
    TERRAIN_SEED, TERRAIN_SIZE, TERRAIN_BORDER_WIDTH, TERRAIN_EDGE_MARGIN,
    GRID_WIDTH, GRID_HEIGHT_RANGE, GRID_PLATFORM_WIDTH, GRID_BORDER_WIDTH,
    GROUND_FRICTION,
)

TERRAIN_MODES = ("flat", "rough")


def random_grid_boxes():
    """Return (name, center xyz, half-size xyz, rgba) and home top height."""
    sx, sy = TERRAIN_SIZE
    if sx != sy or GRID_WIDTH <= 0 or GRID_BORDER_WIDTH <= 0:
        raise ValueError("Expected a square patch and positive grid/border widths")
    h, upper = GRID_HEIGHT_RANGE
    if h < 0 or h != upper:
        raise ValueError("CPU terrain currently requires a fixed nonnegative height bound")
    n = int((sx - 2 * GRID_BORDER_WIDTH) / GRID_WIDTH)
    border = (sx - n * GRID_WIDTH) / 2
    half_platform = GRID_PLATFORM_WIDTH / 2
    # The center platform must replace a whole number of cells, without gaps.
    edges = np.linspace(-sx/2 + border, sx/2 - border, n + 1)
    if n < 1 or border <= 0 or not all(np.any(np.isclose(edges, v, atol=1e-10, rtol=0))
                                        for v in (-half_platform, half_platform)):
        raise ValueError("Center platform edges must align with grid cell edges")
    heights = np.random.default_rng(TERRAIN_SEED).uniform(-h, h, (n, n))
    boxes = []

    def box(name, x, y, wx, wy, top, color, bottom=-1.0):
        boxes.append((name, (x, y, (top + bottom)/2),
                      (wx/2, wy/2, (top-bottom)/2), color))

    border_color = (0.48, 0.49, 0.50, 1.0)
    for label, inner, outer in (("inner", sx - 2*border, sx),
                                 ("outer", sx, sx + 2*TERRAIN_BORDER_WIDTH)):
        w = (outer-inner)/2
        if w <= 0:
            continue
        center = (outer+inner)/4
        for side, sign in (("pos", 1), ("neg", -1)):
            box(f"grid_{label}_y_{side}", 0, sign*center, outer, w, 0, border_color)
            box(f"grid_{label}_x_{side}", sign*center, 0, w, inner, 0, border_color)

    for i in range(n):
        x = -sx/2 + border + (i + 0.5)*GRID_WIDTH
        for j in range(n):
            y = -sy/2 + border + (j + 0.5)*GRID_WIDTH
            if abs(x) <= half_platform and abs(y) <= half_platform:
                continue
            z = float(heights[i, j])
            a = (z+h)/(2*h) if h else 0.5
            box(f"grid_{i:02d}_{j:02d}", x, y, GRID_WIDTH, GRID_WIDTH, z,
                (0.28+0.18*a, 0.45+0.25*a, 0.35+0.16*a, 1.0))
    box("grid_home", 0, 0, GRID_PLATFORM_WIDTH, GRID_PLATFORM_WIDTH, h,
        (0.63, 0.66, 0.67, 1.0))
    return boxes, h


def load_terrain_model(xml_path, terrain_mode="flat"):
    """Keep flat scene unchanged; replace its floor with native static boxes for rough."""
    if terrain_mode == "flat":
        return mujoco.MjModel.from_xml_path(str(xml_path))
    if terrain_mode != "rough":
        raise ValueError(f"Unknown CPU terrain mode: {terrain_mode!r}")
    spec = mujoco.MjSpec.from_file(str(xml_path))
    floor = spec.geom("floor")
    body = spec.body("floor")
    if floor is None or body is None or floor.type != mujoco.mjtGeom.mjGEOM_PLANE:
        raise ValueError("Random Grid requires the original V6 flat scene")
    # Do not leave an invisible collidable plane underneath the low tiles.
    spec.delete(floor)
    boxes, home_z = random_grid_boxes()
    for name, pos, size, rgba in boxes:
        body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX,
                      pos=pos, size=size, rgba=rgba, mass=0.0,
                      contype=1, conaffinity=1, condim=3, priority=1,
                      friction=(GROUND_FRICTION, 0.005, 0.0001))
    model = spec.compile()
    # Shift only the initial home configuration, not the robot dimensions.
    home_id = model.key("home").id
    qadr = model.jnt_qposadr[model.joint("floating_base").id]
    model.key_qpos[home_id, qadr+2] += home_z
    print(f"Random Grid: {len(boxes)} boxes (including borders), seed={TERRAIN_SEED}, "
          f"home platform z={home_z*1000:g} mm")
    return model


def out_of_terrain_patch(base_xy):
    """Same finite patch threshold as MJLab, relative to patch center (0,0)."""
    bounds = np.asarray(TERRAIN_SIZE)*0.5 - TERRAIN_EDGE_MARGIN
    return bool(np.any(np.abs(base_xy) >= bounds))
