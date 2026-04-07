# SPDX-License-Identifier: MIT
# Copyright (c) 2026 LaLuneDeIdees
# Full license text: LICENSE (repository root).

"""
Растровое изображение в мировых координатах (ось Y вверх, как у гистограммы).
values[iy, ix] — строка iy соответствует бину от y_range[0] вверх, столбец ix — от x_range[0] вправо.
Для режима с цветом: values — канал непрозрачности (из нормализованной гистограммы),
rgb[iy, ix, :] — цвет ячейки; при rgb is None цвет в предпросмотре берётся из values (оттенки серого).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass
class BoundGrayscaleImage:
    x_range: Tuple[float, float]
    y_range: Tuple[float, float]
    values: np.ndarray
    rgb: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        v = np.asarray(self.values, dtype=np.uint8)
        if v.ndim != 2:
            raise ValueError("BoundGrayscaleImage.values must be 2D uint8")
        self.values = v
        if self.rgb is not None:
            r = np.asarray(self.rgb, dtype=np.uint8)
            if r.ndim != 3 or r.shape[2] != 3 or r.shape[0] != v.shape[0] or r.shape[1] != v.shape[1]:
                raise ValueError("BoundGrayscaleImage.rgb must be (H, W, 3) uint8 matching values shape")
            self.rgb = r


def histogram_counts_to_u8(hist: np.ndarray) -> np.ndarray:
    """
    Тот же принцип, что предпросмотр гистограммы: log(1+count), нормализация min–max по ненулевым.
    Форма совпадает с hist (y_bins, x_bins).
    """
    h = np.asarray(hist, dtype=np.float64)
    vals = np.log1p(h)
    mask = vals > 0.0
    out = np.zeros(h.shape, dtype=np.uint8)
    if not np.any(mask):
        return out
    lo = float(vals[mask].min())
    hi = float(vals[mask].max())
    if hi <= lo:
        out[mask] = 255
    else:
        out[mask] = np.clip(
            (vals[mask] - lo) / (hi - lo) * 255.0, 0, 255
        ).astype(np.uint8)
    return out
