# SPDX-License-Identifier: MIT
# Copyright (c) 2026 LaLuneDeIdees
# Full license text: LICENSE (repository root).

"""
Формат батчей точек: torch.Tensor (n, k) float32 на CPU, k >= 2 (либо np.ndarray в режиме без torch).

Столбцы:
  0, 1 — координаты x, y в «мире»;
  при k >= 5 столбцы 2, 3, 4 — R, G, B (для накопления в гистограмме и далее).

Каноническая размерность точки с цветом — COORD_DIM + 3 = 5.
"""

from __future__ import annotations

COORD_DIM = 2
POINT_DIM_WITH_RGB = 5
RGB_START = 2
RGB_END = 5  # срез [:RGB_END] для столбцов 2..4

# Короткие подсказки для панели параметров (ParamsEditor)
POINT_BATCH_HINT_RU = (
    "Батч torch (n, k) float32: столбцы 0–1 — x, y; при k≥5 столбцы 2–4 — R, G, B."
)
NOISE_SOURCE_EDITOR_HINT_RU = (
    POINT_BATCH_HINT_RU
    + " Источник шума: x, y — по выбранному распределению; остальное — белый (255)."
)
HIST_EDITOR_HINT_RU = (
    POINT_BATCH_HINT_RU + " Счётчики по x,y; цвет ячейки — среднее RGB попаданий."
)
AFFINE_EDITOR_HINT_RU = (
    POINT_BATCH_HINT_RU
    + " Аффинно: x,y; при k≥5 к цвету подмешивается tint_color (color_mix 0…1)."
)
MATH_EDITOR_HINT_RU = POINT_BATCH_HINT_RU + " Матем. режим: только x, y."
