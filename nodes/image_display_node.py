# SPDX-License-Identifier: MIT
# Copyright (c) 2026 LaLuneDeIdees
# Full license text: LICENSE (repository root).

from __future__ import annotations

import threading
from typing import Optional

from i18n import tr
from .bound_image import BoundGrayscaleImage
from .node import Node


class ImageDisplayNode(Node):
    """
    Принимает BoundGrayscaleImage на вход «image» и отдаёт последний кадр в предпросмотр (get_latest).

    Аффинное отображение превью (в мировых координатах панели), как у AffineTransformNode:
    (wx, wy) = (a*px + b*py + tx, c*px + d*py + ty), где (px, py) — координаты в x_range/y_range кадра.
    Настраивается гизмо O/X/Y в превью при выбранном узле.
    """

    def __init__(self, queue_size: int = 1000, name: Optional[str] = None):
        super().__init__(
            input_ports=["image"],
            output_ports=[],
            queue_size=queue_size,
            name=name,
        )
        # Если visible=False — узел не участвует в предпросмотре.
        self.set_param("visible", True)
        self.set_param("a", 1.0)
        self.set_param("b", 0.0)
        self.set_param("c", 0.0)
        self.set_param("d", 1.0)
        self.set_param("tx", 0.0)
        self.set_param("ty", 0.0)
        self._preview_lock = threading.Lock()
        self._latest: Optional[BoundGrayscaleImage] = None

    def get_editor_hint(self) -> Optional[str]:
        return tr("node_display_hint")

    def process(self) -> None:
        while self.has_data("image"):
            raw = self.get_data("image")
            if not isinstance(raw, BoundGrayscaleImage):
                continue
            rgb = raw.rgb.copy() if raw.rgb is not None else None
            snap = BoundGrayscaleImage(
                (float(raw.x_range[0]), float(raw.x_range[1])),
                (float(raw.y_range[0]), float(raw.y_range[1])),
                raw.values.copy(),
                rgb=rgb,
            )
            with self._preview_lock:
                self._latest = snap

    def get_latest(self) -> Optional[BoundGrayscaleImage]:
        if not bool(self.get_param("visible", True)):
            return None
        with self._preview_lock:
            if self._latest is None:
                return None
            z = self._latest
            zrgb = z.rgb.copy() if z.rgb is not None else None
            return BoundGrayscaleImage(z.x_range, z.y_range, z.values.copy(), rgb=zrgb)
