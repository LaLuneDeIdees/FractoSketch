# SPDX-License-Identifier: MIT
# Copyright (c) 2026 LaLuneDeIdees
# Full license text: LICENSE (repository root).

"""CPU torch растеризация линий/рамок для буфера изображения (замена cv2.line / cv2.rectangle)."""
from __future__ import annotations

import math
from typing import Tuple

import torch


def _point_segment_dist_sq(
    X: torch.Tensor,
    Y: torch.Tensor,
    ax: float,
    ay: float,
    bx: float,
    by: float,
) -> torch.Tensor:
    abx = bx - ax
    aby = by - ay
    apx = X - ax
    apy = Y - ay
    ab2 = abx * abx + aby * aby + 1e-12
    t = torch.clamp((apx * abx + apy * aby) / ab2, 0.0, 1.0)
    cx = ax + t * abx
    cy = ay + t * aby
    dx = X - cx
    dy = Y - cy
    return dx * dx + dy * dy


def draw_line_bgr_hw(
    im: torch.Tensor,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    bgr: Tuple[int, int, int],
    line_width: int,
) -> None:
    """
    In-place. im: (H, W, 3) uint8 CPU; bgr как у OpenCV (канал 0 = B).
    """
    if im.dim() != 3 or im.size(-1) != 3:
        raise ValueError("im must be (H, W, 3)")
    if im.dtype != torch.uint8:
        raise ValueError("im must be uint8")
    H, W = int(im.shape[0]), int(im.shape[1])
    lw = max(1, int(line_width))
    half = float(lw) * 0.5
    r2 = half * half + 1e-6

    pad = int(math.ceil(half)) + 2
    j0 = int(max(0, math.floor(min(y0, y1) - pad)))
    j1 = int(min(H - 1, math.ceil(max(y0, y1) + pad)))
    i0 = int(max(0, math.floor(min(x0, x1) - pad)))
    i1 = int(min(W - 1, math.ceil(max(x0, x1) + pad)))
    if j0 > j1 or i0 > i1:
        return

    yy = torch.arange(j0, j1 + 1, dtype=torch.float32, device=im.device)
    xx = torch.arange(i0, i1 + 1, dtype=torch.float32, device=im.device)
    Y, X = torch.meshgrid(yy, xx, indexing="ij")
    d2 = _point_segment_dist_sq(X, Y, float(x0), float(y0), float(x1), float(y1))
    mask = d2 <= r2
    if not bool(mask.any()):
        return
    b, g, r = (int(bgr[0]), int(bgr[1]), int(bgr[2]))
    sub = im[j0 : j1 + 1, i0 : i1 + 1]
    m = mask
    sub[m, 0] = b
    sub[m, 1] = g
    sub[m, 2] = r


def draw_rect_outline_bgr_hw(
    im: torch.Tensor,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    bgr: Tuple[int, int, int],
    thickness: int,
) -> None:
    """Прямоугольник [x0,x1]×[y0,y1] в координатах как у OpenCV (целочисленные углы)."""
    x0i, y0i = float(x0), float(y0)
    x1i, y1i = float(x1), float(y1)
    t = max(1, int(thickness))
    draw_line_bgr_hw(im, x0i, y0i, x1i, y0i, bgr, t)
    draw_line_bgr_hw(im, x1i, y0i, x1i, y1i, bgr, t)
    draw_line_bgr_hw(im, x1i, y1i, x0i, y1i, bgr, t)
    draw_line_bgr_hw(im, x0i, y1i, x0i, y0i, bgr, t)
