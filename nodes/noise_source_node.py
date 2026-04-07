# SPDX-License-Identifier: MIT
# Copyright (c) 2026 LaLuneDeIdees
# Full license text: LICENSE (repository root).

from typing import Any, List, Optional

import torch

from i18n import tr
from .node import Node
from .point_format import POINT_DIM_WITH_RGB


class NoiseSourceNode(Node):
    """
    Узел-источник батчей точек со случайными координатами x, y.

    Параметры:
        batch_size (int): размер батча
        k (int): число столбцов в точке (по умолчанию 5); шум только в первых двух, цвет — белый
        noise_distribution (str): \"normal\" — N(mu, sigma); \"uniform\" — U[mu-sigma, mu+sigma]
        mu (float): для normal — среднее; для uniform — центр интервала
        sigma (float): для normal — ст. откл.; для uniform — полуширина интервала

    Порты:
        Входные: ['trigger']
        Выходные: ['output'] — torch.Tensor (batch_size, k) float32
    """

    graph_label_i18n_key = "node_graph_noise_source"

    def __init__(
        self,
        batch_size: int,
        k: int = 5,
        noise_distribution: str = "normal",
        mu: float = 0.0,
        sigma: float = 1.0,
        queue_size: int = 1000,
        name: Optional[str] = None,
    ):
        super().__init__(
            input_ports=["trigger"],
            output_ports=["output"],
            queue_size=queue_size,
            name=name,
        )

        self.set_param("batch_size", batch_size)
        self.set_param("k", k)
        self.set_param("noise_distribution", noise_distribution)
        self.set_param("mu", mu)
        self.set_param("sigma", sigma)

    def get_editor_hint(self) -> Optional[str]:
        return tr("node_noise_hint")

    def get_param_display_name(self, name: str) -> Optional[str]:
        names = {
            "batch_size": tr("node_noise_param_batch_size"),
            "k": tr("node_noise_param_k"),
            "noise_distribution": tr("node_noise_param_distribution"),
            "mu": tr("node_noise_param_mu"),
            "sigma": tr("node_noise_param_sigma"),
        }
        return names.get(name)

    def get_param_choices(self, name: str) -> Optional[List[Any]]:
        if name == "noise_distribution":
            return [
                ("normal", tr("node_noise_choice_normal")),
                ("uniform", tr("node_noise_choice_uniform")),
            ]
        return None

    def process(self):
        if self.has_data("trigger"):
            _ = self.get_data("trigger")

            batch_size = int(self.get_param("batch_size"))
            k = int(self.get_param("k", 5))
            k = max(2, k)
            out_dim = max(POINT_DIM_WITH_RGB, k)
            mu = float(self.get_param("mu", 0))
            sigma = float(self.get_param("sigma", 1))
            dist = str(self.get_param("noise_distribution", "normal")).strip().lower()
            if dist not in ("normal", "uniform"):
                dist = "normal"

            batch = torch.zeros((batch_size, out_dim), dtype=torch.float32)
            if dist == "normal":
                batch[:, 0:2] = torch.randn((batch_size, 2), dtype=torch.float32) * sigma + mu
            else:
                sig = max(sigma, 1e-12)
                lo = mu - sig
                hi = mu + sig
                batch[:, 0:2] = torch.rand((batch_size, 2), dtype=torch.float32) * (hi - lo) + lo
            if out_dim > 2:
                batch[:, 2:] = 255.0

            self.send_data("output", batch)
            self.processed_count += 1
