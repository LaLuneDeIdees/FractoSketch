# SPDX-License-Identifier: MIT
# Copyright (c) 2026 LaLuneDeIdees
# Full license text: LICENSE (repository root).

"""Геометрия для UI-групп узлов (заглушки проводов к свёрнутому макросу)."""
from __future__ import annotations

from typing import Tuple


def point_inside_rect(px: float, py: float, rx: float, ry: float, rw: float, rh: float) -> bool:
    return rx <= px <= rx + rw and ry <= py <= ry + rh


def ray_exit_rect_center_to_target(
    cx: float,
    cy: float,
    tx: float,
    ty: float,
    rx: float,
    ry: float,
    rw: float,
    rh: float,
) -> Tuple[float, float]:
    """
    (cx,cy) — центр компактного блока (внутри прямоугольника), (tx,ty) — другой конец провода.
    Возвращает точку на границе прямоугольника по направлению к (tx,ty).
    """
    if not point_inside_rect(cx, cy, rx, ry, rw, rh):
        return cx, cy
    lo, hi = 0.0, 1.0
    for _ in range(28):
        mid = (lo + hi) * 0.5
        px = cx + mid * (tx - cx)
        py = cy + mid * (ty - cy)
        if point_inside_rect(px, py, rx, ry, rw, rh):
            lo = mid
        else:
            hi = mid
    return cx + hi * (tx - cx), cy + hi * (ty - cy)
