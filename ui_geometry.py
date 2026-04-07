# SPDX-License-Identifier: MIT
# Copyright (c) 2026 LaLuneDeIdees
# Full license text: LICENSE (repository root).

"""Lightweight rectangle type (pygame.Rect–compatible subset for the node editor)."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Rect:
    x: int
    y: int
    w: int
    h: int

    @property
    def right(self) -> int:
        return self.x + self.w

    @property
    def bottom(self) -> int:
        return self.y + self.h

    def collidepoint(self, px: float | int, py: float | int) -> bool:
        return (
            self.x <= float(px) < self.x + self.w
            and self.y <= float(py) < self.y + self.h
        )
