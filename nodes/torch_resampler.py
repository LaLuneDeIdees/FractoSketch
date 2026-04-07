# SPDX-License-Identifier: MIT
# Copyright (c) 2026 LaLuneDeIdees
# Full license text: LICENSE (repository root).

from __future__ import annotations

import os
from typing import Optional, Sequence, Tuple

import numpy as np

try:
    import torch
except Exception:  # pragma: no cover
    torch = None  # type: ignore

_VERBOSE = os.getenv("FRACTALPAINTER_TORCH_RESAMPLE_VERBOSE", "").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)
_printed_device = False


def torch_available() -> bool:
    return torch is not None


def resolve_resample_device() -> Optional["torch.device"]:
    """
    Возвращает устройство для torch-ресемплинга.

    По умолчанию: CUDA при наличии, иначе CPU. FRACTALPAINTER_TORCH_RESAMPLE=0 отключает torch.
    При None — вызывающий код использует чистый numpy.
    """
    global _printed_device

    if torch is None:
        return None

    force = os.getenv("FRACTALPAINTER_TORCH_RESAMPLE", "").strip().lower()
    # FRACTALPAINTER_TORCH_RESAMPLE:
    #   "0" -> выключить полностью
    #   "1" -> использовать torch всегда (включая CPU)
    #   "cuda" -> использовать torch только на CUDA (если нет CUDA -> None)
    #   "cpu" -> использовать torch только на CPU
    if force == "0":
        return None

    prefer_cuda = True
    if force == "cpu":
        prefer_cuda = False
    if force == "cuda":
        prefer_cuda = True
    if force == "1":
        prefer_cuda = False  # "1" -> allow cpu too, but we still choose cuda if available below

    if prefer_cuda and torch.cuda.is_available():
        device = torch.device("cuda")
        if _VERBOSE and not _printed_device:
            print(f"[torch_resampler] backend=torch-cuda")
            _printed_device = True
        return device

    allow_cpu = force == "1" or (force not in ("0", "cuda"))
    if allow_cpu:
        device = torch.device("cpu")
        if _VERBOSE and not _printed_device:
            print(f"[torch_resampler] backend=torch-cpu")
            _printed_device = True
        return device
    return None


def _linear_index(ix: "torch.Tensor", iy: "torch.Tensor", width: int) -> "torch.Tensor":
    # ix,iy: int64 tensors with same shape
    return iy * int(width) + ix


def resize_nearest_u8_yup(
    values_u8: np.ndarray,
    out_h: int,
    out_w: int,
    rgb_u8: Optional[np.ndarray] = None,
    device: Optional["torch.device"] = None,
):
    """
    nearest-resize uint8 с согласованием оси Y (Y-up).

    Контракт:
    - input values_u8: (in_h, in_w) uint8, Y-up (row=0 соответствует y_range[0] снизу)
    - output: out_alpha_f32 (out_h,out_w) float32 в [0..1]
    - если rgb_u8 задан: out_rgb_u8 (out_h,out_w,3) uint8

    Семантика nearest аналогична текущей ветке AlphaChannelBrushNode на OpenCV
    (через flipud входа/выхода).
    """
    if torch is None:
        raise RuntimeError("torch is not available")
    if device is None:
        device = resolve_resample_device()
    if device is None:
        raise RuntimeError("No torch device resolved")

    in_h, in_w = int(values_u8.shape[0]), int(values_u8.shape[1])
    if in_h < 1 or in_w < 1 or out_h < 1 or out_w < 1:
        empty_alpha = np.zeros((out_h, out_w), dtype=np.float32)
        empty_rgb = None if rgb_u8 is None else np.zeros((out_h, out_w, 3), dtype=np.uint8)
        return empty_alpha, empty_rgb

    in_flat = torch.from_numpy(np.ascontiguousarray(values_u8)).to(device=device, dtype=torch.uint8).reshape(-1)
    # Индексы в X без переворота оси:
    # cv2.resize nearest при aligned-range дает: floor((x_out + 0.5) * in_w / out_w)
    ix_out = torch.arange(int(out_w), device=device, dtype=torch.float32)
    ix_in = torch.floor((ix_out + 0.5) * float(in_w) / float(out_w)).to(torch.int64)
    ix_in = torch.clamp(ix_in, 0, in_w - 1)

    # Индексы в Y: имитируем flipud -> resize -> flipud обратно из текущей OpenCV-ветки.
    jy_up = torch.arange(int(out_h), device=device, dtype=torch.float32)  # 0 снизу -> y_up
    # Переводим в y_down индекс (0 сверху) и обратно:
    # y_down_out = out_h - 1 - y_up_out
    y_down_out = (float(out_h) - 1.0) - jy_up
    iy_down_in = torch.floor((y_down_out + 0.5) * float(in_h) / float(out_h)).to(torch.int64)
    iy_down_in = torch.clamp(iy_down_in, 0, in_h - 1)
    iy_up_in = (in_h - 1) - iy_down_in
    iy_up_in = torch.clamp(iy_up_in, 0, in_h - 1)

    # linear indices для gather:
    linear = _linear_index(ix=ix_in.view(1, -1), iy=iy_up_in.view(-1, 1), width=in_w)
    # linear: (out_h,out_w)
    out_alpha_u8 = in_flat[linear.reshape(-1)].reshape(out_h, out_w)
    out_alpha_f32 = out_alpha_u8.to(dtype=torch.float32).div(255.0)

    out_rgb_u8: Optional[np.ndarray]
    if rgb_u8 is not None:
        if rgb_u8.shape[0] != values_u8.shape[0] or rgb_u8.shape[1] != values_u8.shape[1] or rgb_u8.shape[2] != 3:
            raise ValueError("rgb_u8 shape must match values_u8 and have last dim=3")
        rgb_flat = torch.from_numpy(np.ascontiguousarray(rgb_u8)).to(device=device, dtype=torch.uint8).reshape(-1, 3)
        out_rgb = rgb_flat[linear.reshape(-1)].reshape(out_h, out_w, 3)
        out_rgb_u8 = out_rgb.to(dtype=torch.uint8).cpu().numpy()
    else:
        out_rgb_u8 = None

    out_alpha = out_alpha_f32.to(dtype=torch.float32).cpu().numpy()
    return out_alpha, out_rgb_u8


def affine_nearest_sample_u8_to_float(
    values_u8: np.ndarray,
    rgb_u8: Optional[np.ndarray],
    x_range: Tuple[float, float],
    y_range: Tuple[float, float],
    aff: Tuple[float, float, float, float, float, float],
    WX: "torch.Tensor",
    WY: "torch.Tensor",
    device: Optional["torch.device"] = None,
):
    """
    nearest sampling по аффине для uint8 входов, с inside-mask вне диапазона.

    WX,WY: torch tensors float32 одинаковой формы (H,W) в world-координатах.
    Возвращает:
      - rgb_f32: (H,W,3) float32 в [0..1]
      - alpha_f32: (H,W) float32 в [0..1]
    """
    if torch is None:
        raise RuntimeError("torch is not available")
    if device is None:
        device = resolve_resample_device()
    if device is None:
        raise RuntimeError("No torch device resolved")

    a, b, c, d, tx, ty = (float(v) for v in aff)
    det = a * d - b * c
    if abs(det) < 1e-14:
        # вырожденная матрица: вернуть нули
        alpha = torch.zeros_like(WX, dtype=torch.float32, device=device)
        rgb = torch.zeros((*WX.shape, 3), dtype=torch.float32, device=device)
        return rgb, alpha

    x0, x1 = float(x_range[0]), float(x_range[1])
    y0, y1 = float(y_range[0]), float(y_range[1])
    in_h, in_w = int(values_u8.shape[0]), int(values_u8.shape[1])
    if in_h < 1 or in_w < 1 or x1 <= x0 or y1 <= y0:
        alpha = torch.zeros_like(WX, dtype=torch.float32, device=device)
        rgb = torch.zeros((*WX.shape, 3), dtype=torch.float32, device=device)
        return rgb, alpha

    # инвертирование аффинного отображения как в текущем numpy/cv2-коде
    inv_a = d / det
    inv_b = -b / det
    inv_c = -c / det
    inv_d = a / det

    dwx = WX - float(tx)
    dwy = WY - float(ty)
    px = float(inv_a) * dwx + float(inv_b) * dwy
    py = float(inv_c) * dwx + float(inv_d) * dwy

    inside = (px >= x0) & (px < x1) & (py >= y0) & (py < y1)
    if not torch.any(inside):
        alpha = torch.zeros_like(WX, dtype=torch.float32, device=device)
        rgb = torch.zeros((*WX.shape, 3), dtype=torch.float32, device=device)
        return rgb, alpha

    # nearest через floor-бининг (совместимо с существующим numpy fallback)
    nx_f = float(in_w)
    ny_f = float(in_h)
    # ix/iy float -> floor -> int64
    fx = (px - x0) / (x1 - x0) * nx_f
    fy = (py - y0) / (y1 - y0) * ny_f
    ix = torch.floor(fx).to(torch.int64)
    iy = torch.floor(fy).to(torch.int64)
    ix = torch.clamp(ix, 0, in_w - 1)
    iy = torch.clamp(iy, 0, in_h - 1)

    linear = _linear_index(ix=ix, iy=iy, width=in_w)

    in_flat = torch.from_numpy(np.ascontiguousarray(values_u8)).to(device=device, dtype=torch.uint8).reshape(-1)
    alpha_u8 = in_flat[linear.reshape(-1)].reshape(WX.shape)
    alpha_f32 = alpha_u8.to(dtype=torch.float32).div(255.0)
    alpha_f32 = alpha_f32 * inside.to(dtype=torch.float32)

    if rgb_u8 is not None and rgb_u8.shape[:2] == values_u8.shape:
        rgb_flat = torch.from_numpy(np.ascontiguousarray(rgb_u8)).to(device=device, dtype=torch.uint8).reshape(-1, 3)
        rgb_u8 = rgb_flat[linear.reshape(-1)].reshape((*WX.shape, 3))
        rgb_f32 = rgb_u8.to(dtype=torch.float32).div(255.0)
    else:
        # монохромный контракт текущего проекта: цвет = alpha
        rgb_f32 = alpha_f32.unsqueeze(-1).repeat(1, 1, 3)

    return rgb_f32, alpha_f32

