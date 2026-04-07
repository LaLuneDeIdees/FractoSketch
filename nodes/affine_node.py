# SPDX-License-Identifier: MIT
# Copyright (c) 2026 LaLuneDeIdees
# Full license text: LICENSE (repository root).

from typing import Optional

import torch

from i18n import tr
from .node import Node
from .point_format import (
    COORD_DIM,
    POINT_DIM_WITH_RGB,
    RGB_END,
    RGB_START,
)
from .tensor_compat import is_point_batch, to_point_tensor


class AffineTransformNode(Node):
    """
    Аффинное преобразование x, y; при наличии столбцов RGB (k≥5) подмешивает tint_color.

    Вход / выход: torch.Tensor (n, k) float32 (как правило CPU).
    """

    def __init__(self, queue_size: int = 1000, name: Optional[str] = None) -> None:
        super().__init__(
            input_ports=["points"],
            output_ports=["output"],
            queue_size=queue_size,
            name=name,
        )
        self.set_param("a", 1.0)
        self.set_param("b", 0.0)
        self.set_param("c", 0.0)
        self.set_param("d", 1.0)
        self.set_param("tx", 0.0)
        self.set_param("ty", 0.0)
        self.set_param("tint_color", (128.0, 180.0, 255.0))
        self.set_param("color_mix", 0.12)

    def get_editor_hint(self) -> Optional[str]:
        return tr("node_affine_hint")

    def get_param_row_widget(self, name: str) -> Optional[str]:
        if name == "tint_color":
            return "rgb"
        return None

    def get_param_display_name(self, name: str) -> Optional[str]:
        if name == "tint_color":
            return tr("node_affine_param_tint_color")
        if name == "color_mix":
            return tr("node_affine_param_color_mix")
        return None

    def process(self) -> None:
        while self.has_data("points"):
            batch = self.get_data("points")
            if not is_point_batch(batch):
                self.processed_count += 1
                continue

            a = float(self.get_param("a", 1.0))
            b = float(self.get_param("b", 0.0))
            c = float(self.get_param("c", 0.0))
            d = float(self.get_param("d", 1.0))
            tx = float(self.get_param("tx", 0.0))
            ty = float(self.get_param("ty", 0.0))
            mix = float(self.get_param("color_mix", 0.0))
            mix = max(0.0, min(1.0, mix))
            tc = self.get_param("tint_color", (255.0, 255.0, 255.0))
            tint = torch.tensor(tc, dtype=torch.float32).reshape(3)

            pts = to_point_tensor(batch)
            x = pts[:, 0]
            y = pts[:, 1]
            x2 = a * x + b * y + tx
            y2 = c * x + d * y + ty
            xy = torch.stack((x2, y2), dim=1)

            k = int(pts.shape[1])
            if k >= POINT_DIM_WITH_RGB and mix > 0.0:
                rgb = pts[:, RGB_START:RGB_END].clone()
                rgb = (1.0 - mix) * rgb + mix * tint.view(1, 3)
                if k > POINT_DIM_WITH_RGB:
                    out = torch.cat([xy, rgb, pts[:, POINT_DIM_WITH_RGB:]], dim=1)
                else:
                    out = torch.cat([xy, rgb], dim=1)
            elif k > COORD_DIM:
                out = torch.cat([xy, pts[:, COORD_DIM:]], dim=1)
            else:
                out = xy

            self.send_data("output", out.contiguous())
            self.processed_count += 1
