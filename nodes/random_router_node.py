# SPDX-License-Identifier: MIT
# Copyright (c) 2026 LaLuneDeIdees
# Full license text: LICENSE (repository root).

import random
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from i18n import tr
from .node import Node
from .tensor_compat import is_point_batch, to_point_tensor


ROUTER_OUTPUTS_MAX = 32


class RandomRouterNode(Node):
    """
    Один вход input.

    Для батча точек torch.Tensor (n, k), k >= 2: перемешивание и случайное распределение по out*.
    Иначе: один случайный выход для всего объекта.
    """

    def __init__(
        self,
        n_outputs: int = 3,
        queue_size: int = 1000,
        name: Optional[str] = None,
    ) -> None:
        n = max(1, min(ROUTER_OUTPUTS_MAX, int(n_outputs)))
        outs: List[str] = [f"out{i}" for i in range(n)]
        super().__init__(
            input_ports=["input"],
            output_ports=outs,
            queue_size=queue_size,
            name=name,
        )
        self.params["n_outputs"] = n_outputs
        self._resize_outputs(n)
        self._rng = np.random.default_rng()

    def _resize_outputs(self, n: Any) -> None:
        try:
            n = int(round(float(n)))
        except (TypeError, ValueError):
            n = 1
        n = max(1, min(ROUTER_OUTPUTS_MAX, n))
        new_names = [f"out{i}" for i in range(n)]
        new_set = set(new_names)
        with self.param_lock:
            if self.output_ports == new_set and int(self.params.get("n_outputs", n)) == n:
                return
            for p in list(self.output_ports):
                if p not in new_set and p in self.output_connections:
                    self.output_connections[p].clear()
            new_oc: Dict[str, List[Tuple[Node, str]]] = {
                p: list(self.output_connections.get(p, [])) for p in new_names
            }
            self.output_ports.clear()
            self.output_ports.update(new_set)
            self.output_connections.clear()
            self.output_connections.update(new_oc)
            self.params["n_outputs"] = n

    def set_param(self, name: str, value: Any) -> None:
        if name == "n_outputs":
            self._resize_outputs(value)
            return
        super().set_param(name, value)

    def get_editor_hint(self) -> Optional[str]:
        return tr("node_router_hint", n=ROUTER_OUTPUTS_MAX)

    def get_param_display_name(self, name: str) -> Optional[str]:
        if name == "n_outputs":
            return tr("node_router_param_n_outputs")
        return None

    def get_param_slider_range(self, name: str) -> Optional[Tuple[float, float]]:
        if name == "n_outputs":
            return (1.0, float(ROUTER_OUTPUTS_MAX))
        return None

    def get_param_row_widget(self, name: str) -> Optional[str]:
        if name == "n_outputs":
            return "slider"
        return None

    def process(self) -> None:
        while self.has_data("input"):
            data = self.get_data("input")
            with self.param_lock:
                out_names = sorted(self.output_ports)
            if not out_names:
                self.processed_count += 1
                continue
            if is_point_batch(data):
                pts = to_point_tensor(data)
                n = int(pts.shape[0])
                if n > 0:
                    perm = torch.from_numpy(
                        self._rng.permutation(n).astype(np.int64, copy=False)
                    )
                    pts = pts[perm]

                    m = len(out_names)
                    choice = torch.from_numpy(
                        self._rng.integers(0, m, size=n, dtype=np.int32)
                    )

                    for j, outp in enumerate(out_names):
                        mask = choice == j
                        if bool(mask.any().item()):
                            self.send_data(outp, pts[mask].contiguous())
                self.processed_count += 1
                continue

            i = random.randrange(len(out_names))
            self.send_data(out_names[i], data)
            self.processed_count += 1
