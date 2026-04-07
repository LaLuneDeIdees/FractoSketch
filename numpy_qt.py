# SPDX-License-Identifier: MIT
# Copyright (c) 2026 LaLuneDeIdees
# Full license text: LICENSE (repository root).

"""Convert RGB numpy buffers (x, y indexing, shape WxHx3) to Qt images."""
from __future__ import annotations

import numpy as np
from PySide6.QtGui import QImage


def numpy_rgb_xy_to_qimage(img: np.ndarray) -> QImage:
    """
    img: uint8, shape (width, height, 3), layout img[x, y, c] (same as former pygame surfarray).
    Returns Format_RGB888 QImage (owns pixel data).
    """
    if img.dtype != np.uint8 or img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("expected uint8 array (W, H, 3)")
    h, w = int(img.shape[1]), int(img.shape[0])
    row = np.ascontiguousarray(np.transpose(img, (1, 0, 2)))
    return QImage(
        row.tobytes(),
        w,
        h,
        w * 3,
        QImage.Format.Format_RGB888,
    )
