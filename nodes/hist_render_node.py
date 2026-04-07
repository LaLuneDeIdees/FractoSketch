# SPDX-License-Identifier: MIT
# Copyright (c) 2026 LaLuneDeIdees
# Full license text: LICENSE (repository root).

import base64
import gzip

import numpy as np
import torch

from app_settings import get_compute_device
from i18n import tr

# Попытка импорта Numba для JIT-компиляции
try:
    import numba
except ImportError:
    numba = None

from typing import Dict, List, Any, Optional, Set, Tuple, Deque
from .bound_image import BoundGrayscaleImage
from .node import Node
from .point_format import POINT_DIM_WITH_RGB, RGB_END, RGB_START
from .tensor_compat import TORCH_AVAILABLE, is_point_batch, to_point_tensor

# Определяем Numba-функцию, если библиотека доступна
if numba is not None:
    @numba.jit(nopython=True, fastmath=True)
    def _numba_update_histogram_color(
        hist: np.ndarray,
        color_sum: np.ndarray,
        points: np.ndarray,
        colors: np.ndarray,
        x_min: float,
        x_max: float,
        y_min: float,
        y_max: float,
        x_bins: int,
        y_bins: int,
    ):
        """hist — счётчики; color_sum — (y_bins, x_bins, 3) сумма RGB по попаданиям."""
        x_scale = x_bins / (x_max - x_min)
        y_scale = y_bins / (y_max - y_min)
        n = points.shape[0]

        for i in range(n):
            x = points[i, 0]
            y = points[i, 1]
            if x >= x_min and x < x_max and y >= y_min and y < y_max:
                idx_x = int((x - x_min) * x_scale)
                idx_y = int((y - y_min) * y_scale)
                if idx_x < 0:
                    idx_x = 0
                elif idx_x >= x_bins:
                    idx_x = x_bins - 1
                if idx_y < 0:
                    idx_y = 0
                elif idx_y >= y_bins:
                    idx_y = y_bins - 1
                hist[idx_y, idx_x] += 1
                color_sum[idx_y, idx_x, 0] += colors[i, 0]
                color_sum[idx_y, idx_x, 1] += colors[i, 1]
                color_sum[idx_y, idx_x, 2] += colors[i, 2]


class HistRenderNode(Node):
    """
    Узел для построения 2D гистограммы точек. 
    
    Входы:
        points: torch.Tensor (n, k) float32 (или np.ndarray): x,y в первых столбцах;
                при k >= 5 столбцы 2..4 — R, G, B
        trigger: Триггерный вход (любые данные), при получении данных отправляет гистограмму
    
    Выходы:
        histogram: 2D массив счётчиков (float64)
        image: BoundGrayscaleImage — непрозрачность из гистограммы, rgb — усреднённый цвет по попаданиям
    
    Параметры:
        x_range: (x_min, x_max) - диапазон по оси X
        y_range: (y_min, y_max) - диапазон по оси Y
        x_bins: Количество ячеек по горизонтали
        y_bins: Количество ячеек по вертикали
        decay: Коэффициент угасания [0..1], применяемый перед каждым батчем точек
        reset_on_trigger: Флаг сброса гистограммы после отправки (по умолчанию False)
    """
    def __init__(self, queue_size: int = 1000, name: Optional[str] = None):
        super().__init__(
            input_ports=["points", "trigger"],
            output_ports=["histogram", "image"],
            queue_size=queue_size,
            name=name
        )
        # Инициализация параметров
        self.params = {
            "x_range": (0.0, 1.0),
            "y_range": (0.0, 1.0),
            "x_bins" : 10,
            "y_bins" : 10,
            "decay": 1.0,
            "reset_on_trigger": False
        }
        self._reset_histogram()

    def get_editor_hint(self) -> Optional[str]:
        return tr("node_hist_hint")

    def set_param(self, name: str, value: Any):
        if name == "decay":
            try:
                value = float(value)
            except Exception:
                value = 1.0
            value = max(0.0, min(1.0, value))
        super().set_param(name, value)
        # Сброс гистограммы при изменении параметров области/размеров
        if name in ["x_range", "y_range", "x_bins", "y_bins"]:
            self._reset_histogram()

    def _apply_decay(self) -> None:
        decay = float(self.get_param("decay", 1.0))
        if decay >= 0.999999:
            return
        if decay <= 0.0:
            self.histogram.fill(0.0)
            self.color_sum.fill(0.0)
            return
        self.histogram *= decay
        self.color_sum *= decay

    def _reset_histogram(self):
        """Сбрасывает гистограмму в нулевой массив с текущими размерами"""
        x_bins = self.get_param("x_bins")
        y_bins = self.get_param("y_bins")
        # float64: позволяет безопасно применять decay без потери дробной части.
        self.histogram = np.zeros((y_bins, x_bins), dtype=np.float64)
        self.color_sum = np.zeros((y_bins, x_bins, 3), dtype=np.float64)

    def _update_histogram_torch(self, pts: torch.Tensor) -> None:
        params = self.get_all_params()
        x_min, x_max = float(params["x_range"][0]), float(params["x_range"][1])
        y_min, y_max = float(params["y_range"][0]), float(params["y_range"][1])
        x_bins = int(params["x_bins"])
        y_bins = int(params["y_bins"])
        if x_max <= x_min or y_max <= y_min:
            return

        device = self._resolve_torch_device()
        pts = pts.detach().to(dtype=torch.float32, device=device, non_blocking=False)
        n = int(pts.shape[0])
        if int(pts.shape[1]) >= POINT_DIM_WITH_RGB:
            colors = pts[:, RGB_START:RGB_END].clone()
        else:
            colors = torch.full((n, 3), 255.0, dtype=torch.float32)
        xy = pts[:, :2]
        x = xy[:, 0]
        y = xy[:, 1]
        mask = (x >= x_min) & (x < x_max) & (y >= y_min) & (y < y_max)
        if not bool(mask.any().item()):
            return
        x_valid = x[mask]
        y_valid = y[mask]
        rgb_valid = colors[mask]
        m = int(x_valid.shape[0])
        x_scale = float(x_bins) / (x_max - x_min)
        y_scale = float(y_bins) / (y_max - y_min)
        idx_x = torch.floor((x_valid - x_min) * x_scale).long().clamp(0, x_bins - 1)
        idx_y = torch.floor((y_valid - y_min) * y_scale).long().clamp(0, y_bins - 1)
        lin = idx_y * x_bins + idx_x

        hist_flat = torch.as_tensor(
            self.histogram.reshape(-1), dtype=torch.float64, device=device
        )
        hist_flat.index_add_(
            0,
            lin,
            torch.ones(m, dtype=torch.float64, device=hist_flat.device),
        )

        cs_flat = torch.as_tensor(
            self.color_sum.reshape(-1, 3), dtype=torch.float64, device=device
        )
        rgb_d = rgb_valid.to(dtype=torch.float64)
        cs_flat.index_add_(0, lin, rgb_d)
        if str(device) != "cpu":
            self.histogram[:, :] = hist_flat.reshape(self.histogram.shape).to("cpu").numpy()
            self.color_sum[:, :, :] = cs_flat.reshape(self.color_sum.shape).to("cpu").numpy()

    def _resolve_torch_device(self) -> str:
        sel = str(get_compute_device()).strip().lower()
        if sel == "cpu":
            return "cpu"
        if sel.startswith("cuda:"):
            if torch.cuda.is_available():
                try:
                    idx = int(sel.split(":", 1)[1])
                except Exception:
                    idx = 0
                if 0 <= idx < int(torch.cuda.device_count()):
                    return f"cuda:{idx}"
            return "cpu"
        if sel.startswith("xpu:"):
            xpu = getattr(torch, "xpu", None)
            if xpu is not None and xpu.is_available():
                try:
                    idx = int(sel.split(":", 1)[1])
                except Exception:
                    idx = 0
                if 0 <= idx < int(xpu.device_count()):
                    return f"xpu:{idx}"
            return "cpu"
        # auto
        if torch.cuda.is_available():
            return "cuda:0"
        xpu = getattr(torch, "xpu", None)
        if xpu is not None and xpu.is_available():
            return "xpu:0"
        return "cpu"

    def _histogram_to_preview_u8_torch(
        self, hist: np.ndarray, cs: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Яркость (как histogram_counts_to_u8) и усреднённый RGB на torch;
        один выход на CPU numpy для BoundGrayscaleImage.
        """
        device = self._resolve_torch_device()
        with torch.inference_mode():
            h = torch.as_tensor(hist, dtype=torch.float64, device=device)
            vals = torch.log1p(h)
            pos = vals > 0
            g64 = torch.zeros(h.shape, dtype=torch.float64, device=device)
            if bool(pos.any().item()):
                pv = vals[pos]
                lo, hi = pv.min(), pv.max()
                if bool((hi > lo).item()):
                    g64[pos] = (vals[pos] - lo) / (hi - lo) * 255.0
                else:
                    g64[pos] = 255.0
            gray = g64.clamp(0, 255).to(torch.uint8)

            cs_t = torch.as_tensor(cs, dtype=torch.float64, device=device)
            mask_h = h > 0
            rgb_f = torch.zeros((*h.shape, 3), dtype=torch.float64, device=device)
            if bool(mask_h.any().item()):
                rgb_f[mask_h] = cs_t[mask_h] / h[mask_h].unsqueeze(-1)
            rgb_u8 = torch.clamp(torch.round(rgb_f), 0, 255).to(torch.uint8)

            if str(device) != "cpu":
                gray = gray.cpu()
                rgb_u8 = rgb_u8.cpu()
            return gray.numpy(), rgb_u8.numpy()

    def _update_histogram(self, batch: Any):
        """Обновляет гистограмму и накопитель цвета по батчу точек."""
        if not is_point_batch(batch):
            return
        self._apply_decay()

        params = self.get_all_params()
        x_min, x_max = params["x_range"]
        y_min, y_max = params["y_range"]
        x_bins = int(params["x_bins"])
        y_bins = int(params["y_bins"])

        if x_max <= x_min or y_max <= y_min:
            return

        if TORCH_AVAILABLE:
            self._update_histogram_torch(to_point_tensor(batch))
            return

        if not isinstance(batch, np.ndarray) or batch.ndim != 2 or batch.shape[1] < 2:
            return

        pts = np.asarray(batch, dtype=np.float64)
        n = pts.shape[0]
        if pts.shape[1] >= POINT_DIM_WITH_RGB:
            colors = pts[:, RGB_START:RGB_END].copy()
        else:
            colors = np.full((n, 3), 255.0, dtype=np.float64)
        xy = pts[:, :2]

        if numba is not None:
            _numba_update_histogram_color(
                self.histogram,
                self.color_sum,
                xy,
                colors,
                float(x_min),
                float(x_max),
                float(y_min),
                float(y_max),
                x_bins,
                y_bins,
            )
        else:
            x_scale = x_bins / (x_max - x_min)
            y_scale = y_bins / (y_max - y_min)
            x = xy[:, 0]
            y = xy[:, 1]
            mask = (x >= x_min) & (x < x_max) & (y >= y_min) & (y < y_max)
            x_valid = x[mask]
            y_valid = y[mask]
            rgb_valid = colors[mask]

            if len(x_valid) == 0:
                return

            idx_x = ((x_valid - x_min) * x_scale).astype(int)
            idx_y = ((y_valid - y_min) * y_scale).astype(int)
            idx_x = np.minimum(idx_x, x_bins - 1)
            idx_y = np.minimum(idx_y, y_bins - 1)

            np.add.at(self.histogram, (idx_y, idx_x), 1)
            lin = idx_y * x_bins + idx_x
            np.add.at(self.color_sum.reshape(-1, 3), lin, rgb_valid)

    def process(self):
        """Основной метод обработки данных"""
        # Обработка всех батчей точек
        while self.has_data("points"):
            batch = self.get_data("points")
            with self.param_lock:
                self._update_histogram(batch)
        
        # Обработка триггерных сигналов:
        # за один тик/вызов process отправляем только один выход, даже если триггеров несколько.
        triggered = False
        while self.has_data("trigger"):
            _ = self.get_data("trigger")
            triggered = True
        if not triggered:
            return

        # Копирование гистограммы и проверка флага сброса (один раз на тик).
        with self.param_lock:
            hist_copy = self.histogram.copy()
            cs_copy = self.color_sum.copy()
            reset_flag = self.get_param("reset_on_trigger", False)
            if reset_flag:
                self._reset_histogram()
            self.set_param("reset_on_trigger", False)

        xr = self.params["x_range"]
        yr = self.params["y_range"]
        gray, rgb_u8 = self._histogram_to_preview_u8_torch(hist_copy, cs_copy)
        bound = BoundGrayscaleImage(
            (float(xr[0]), float(xr[1])),
            (float(yr[0]), float(yr[1])),
            gray,
            rgb=rgb_u8,
        )
        self.send_data("histogram", hist_copy)
        self.send_data("image", bound)

    # ---- persistence for graph.json ----
    def get_save_payload(self) -> Optional[Dict[str, Any]]:
        """
        Сохраняем текущее состояние гистограммы (histogram/color_sum),
        чтобы при сохранении/загрузке графа не терялись накопленные данные.
        """
        with self.param_lock:
            hist = getattr(self, "histogram", None)
            cs = getattr(self, "color_sum", None)
            if hist is None or cs is None:
                return None
            if not isinstance(hist, np.ndarray) or hist.ndim != 2:
                return None
            if not isinstance(cs, np.ndarray) or cs.ndim != 3 or cs.shape[2] != 3:
                return None
            yb, xb = int(hist.shape[0]), int(hist.shape[1])

            # histogram: float64 (как есть)
            b_hist = hist.astype(np.float64, copy=False).tobytes()
            gz_hist = gzip.compress(b_hist, compresslevel=3)
            b64_hist = base64.b64encode(gz_hist).decode("ascii")

            # color_sum: float64 -> float32 для компактности
            cs32 = cs.astype(np.float32, copy=False)
            b_cs = cs32.tobytes()
            gz_cs = gzip.compress(b_cs, compresslevel=3)
            b64_cs = base64.b64encode(gz_cs).decode("ascii")

            return {
                "hist_f64_gz_b64": b64_hist,
                "color_sum_f32_gz_b64": b64_cs,
                "shape": [yb, xb],
                "hist_dtype": "f64",
                "color_sum_dtype": "f32",
            }

    def load_save_payload(self, payload: dict) -> None:
        """
        Восстанавливаем состояние гистограммы.
        Если shape в payload не совпадает с текущими x_bins/y_bins, копируем пересечение.
        """
        if not isinstance(payload, dict):
            return
        with self.param_lock:
            info = (
                int(self.get_param("y_bins", 10)),
                int(self.get_param("x_bins", 10)),
            )
            yb, xb = info
            stored_shape = payload.get("shape") or [yb, xb]
            if not isinstance(stored_shape, (list, tuple)) or len(stored_shape) != 2:
                stored_shape = [yb, xb]
            sy, sx = int(stored_shape[0]), int(stored_shape[1])

            b64_hist = payload.get("hist_f64_gz_b64")
            hist_dtype = "f64"
            if b64_hist is None:
                # Backward compatibility for older saves.
                b64_hist = payload.get("hist_i64_gz_b64")
                hist_dtype = "i64"
            b64_cs = payload.get("color_sum_f32_gz_b64")
            if b64_hist is None or b64_cs is None:
                return

            try:
                raw_hist = gzip.decompress(base64.b64decode(str(b64_hist)))
                raw_cs = gzip.decompress(base64.b64decode(str(b64_cs)))
            except Exception:
                return

            if hist_dtype == "i64":
                try:
                    hist_arr = np.frombuffer(raw_hist, dtype=np.int64).reshape((sy, sx))
                except Exception:
                    return
                hist_arr = hist_arr.astype(np.float64)
            else:
                try:
                    hist_arr = np.frombuffer(raw_hist, dtype=np.float64).reshape((sy, sx))
                except Exception:
                    return

            try:
                cs_arr_f32 = np.frombuffer(raw_cs, dtype=np.float32).reshape((sy, sx, 3))
            except Exception:
                return

            # Копируем пересечение, остальное остаётся нулями.
            out_hist = np.zeros((yb, xb), dtype=np.float64)
            out_cs = np.zeros((yb, xb, 3), dtype=np.float64)
            hy = min(int(sy), yb)
            wx = min(int(sx), xb)
            if hy > 0 and wx > 0:
                out_hist[:hy, :wx] = hist_arr[:hy, :wx]
                out_cs[:hy, :wx, :] = cs_arr_f32[:hy, :wx, :].astype(np.float64)

            self.histogram = out_hist
            self.color_sum = out_cs
            