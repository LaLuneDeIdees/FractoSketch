# SPDX-License-Identifier: MIT
# Copyright (c) 2026 LaLuneDeIdees
# Full license text: LICENSE (repository root).

"""Общие проверки, приведение и склейка батчей точек (torch.Tensor (n, k) в графе)."""
from __future__ import annotations

from typing import Any, List, Optional, Tuple, TYPE_CHECKING, Union

import numpy as np

try:
    import torch
except Exception:  # pragma: no cover
    torch = None  # type: ignore

if TYPE_CHECKING:
    import torch as torch_types

TORCH_AVAILABLE = torch is not None

# dtype для координат/цвета в батчах по графу (CPU)
POINT_BATCH_DTYPE = "float32"


def is_point_batch(x: Any) -> bool:
    if TORCH_AVAILABLE and torch.is_tensor(x):
        return x.ndim == 2 and int(x.shape[1]) >= 2
    if isinstance(x, np.ndarray):
        return x.ndim == 2 and int(x.shape[1]) >= 2
    return False


def to_point_tensor(
    x: Any,
    dtype: Optional["torch_types.dtype"] = None,
    device: Optional[Union[str, "torch_types.device"]] = None,
) -> "torch_types.Tensor":
    """(n, k), k≥2 → float32 CPU по умолчанию."""
    if not TORCH_AVAILABLE:
        raise RuntimeError("PyTorch is required for point batch tensors")
    if dtype is None:
        dtype = torch.float32
    if device is None:
        device = torch.device("cpu")
    if torch.is_tensor(x):
        return x.detach().to(dtype=dtype, device=device, non_blocking=False).contiguous()
    if isinstance(x, np.ndarray):
        if x.ndim != 2 or int(x.shape[1]) < 2:
            raise ValueError("point batch must be 2D (n, k) with k >= 2")
        return torch.as_tensor(np.ascontiguousarray(x), dtype=dtype, device=device)
    raise TypeError(f"Unsupported point batch type: {type(x)}")


def as_float64_cpu(x: Any) -> Any:
    if not TORCH_AVAILABLE or torch is None:
        raise RuntimeError("PyTorch is not available")
    return x.detach().to(dtype=torch.float64, device="cpu", non_blocking=False).contiguous()


def try_merge_points_queue_items(
    items: List[Any],
) -> Tuple[Optional[Any], bool]:
    """
    Пытается склеить все элементы очереди points в один батч.

    Возвращает:
      (объединённые_данные, True) при успехе;
      (None, False) если склеивание неприменимо (нужен обычный popleft одного элемента).
    """
    if not items:
        return None, False

    if TORCH_AVAILABLE:
        try:
            ts = [to_point_tensor(x) for x in items]
        except (TypeError, ValueError):
            return None, False
        k0 = int(ts[0].shape[1])
        if not all(t.ndim == 2 and int(t.shape[1]) == k0 for t in ts):
            return None, False
        if len(ts) == 1:
            return ts[0], True
        return torch.cat(ts, dim=0), True

    # Legacy: только numpy, torch недоступен
    if all(isinstance(x, np.ndarray) for x in items):
        first = items[0]
        if first.ndim == 2:
            k = int(first.shape[1])
            if all((x.ndim == 2 and int(x.shape[1]) == k) for x in items):
                if len(items) == 1:
                    return items[0], True
                return np.concatenate(items, axis=0), True
    return None, False


def point_batch_row_count(x: Any) -> int:
    """Число строк (точек) в одном батче (n, k) или 0 если тип не похож на батч."""
    try:
        if TORCH_AVAILABLE and torch is not None and torch.is_tensor(x):
            if x.ndim >= 2:
                return int(x.shape[0])
            return 0
        if isinstance(x, np.ndarray):
            if x.ndim >= 2:
                return int(x.shape[0])
            return 0
    except Exception:
        pass
    return 0


def estimate_points_rows_from_queue_items(items: List[Any]) -> int:
    """
    Оценка суммарного числа строк точек в снимке очереди (до извлечения),
    согласованная со склейкой в Node.get_data("points").
    """
    if not items:
        return 0
    merged, ok = try_merge_points_queue_items(items)
    if ok and merged is not None:
        return point_batch_row_count(merged)
    return sum(point_batch_row_count(it) for it in items)
