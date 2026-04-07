# SPDX-License-Identifier: MIT
# Copyright (c) 2026 LaLuneDeIdees
# Full license text: LICENSE (repository root).

from __future__ import annotations

from typing import Any, List, Optional, Tuple

import torch

from i18n import tr
from .node import Node
from .point_format import COORD_DIM
from .tensor_compat import is_point_batch, to_point_tensor


class MathTransformNode(Node):
    """
    Математические преобразования (x, y) по режиму `mode`.

    Вход / выход: torch.Tensor (n, k) float32.
    """

    _MODE_CHOICES: List[Tuple[str, str]] = [
        ("identity", "identity"),
        ("neg", "negate (-x)"),
        ("inv", "inversion (x/rho^2)"),
        ("sph", "spherical (x/rho^3)"),
        ("swirl", "swirl"),
        ("horseshoe", "horseshoe"),
        ("polar", "polar (theta/pi, rho-1)"),
        ("handkerchief", "handkerchief"),
        ("heart", "heart"),
        ("disc", "disc"),
        ("spiral", "spiral"),
        ("hyperbolic", "hyperbolic"),
        ("diamond", "diamond"),
        ("julia", "julia"),
        ("ex", "ex"),
        ("sinusoidal", "sinusoidal"),
        ("bent", "bent"),
        ("fisheye", "fisheye"),
        ("eyefish", "eyefish"),
        ("bubble", "bubble"),
        ("cylinder", "cylinder"),
        ("exponential", "exponential (flame)"),
        ("power", "power"),
        ("cosine_map", "cosine (flame)"),
        ("tangent", "tangent"),
        ("secant2", "secant2"),
        ("cross", "cross"),
        ("butterfly", "butterfly"),
        ("elliptic", "elliptic"),
        ("edisc", "edisc"),
        ("foci", "foci"),
        ("loonie", "loonie"),
        ("polar2", "polar2"),
        ("scry", "scry"),
        ("abs", "abs"),
        ("square", "square (x^2)"),
        ("sqrt", "sqrt(abs(x))"),
        ("sin", "sin(x)"),
        ("cos", "cos(x)"),
        ("tanh", "tanh(x)"),
        ("exp", "exp(x)"),
        ("log", "log(abs(x)+eps)"),
        ("recip", "1/(x+eps)"),
        ("floor", "floor(x)"),
        ("ceil", "ceil(x)"),
        ("fract", "fract(x)"),
    ]

    def __init__(
        self,
        queue_size: int = 1000,
        name: Optional[str] = None,
    ) -> None:
        super().__init__(
            input_ports=["points"],
            output_ports=["output"],
            queue_size=queue_size,
            name=name,
        )
        self.set_param("mode", "identity")
        self.set_param("eps", 1e-6)

    def get_editor_hint(self) -> Optional[str]:
        return tr("node_math_hint")

    def get_param_choices(self, name: str) -> Optional[List[Any]]:
        if name == "mode":
            return [(k, tr(f"node_math_mode_{k}")) for k, _ in self._MODE_CHOICES]
        return None

    def _apply_mode(self, v: torch.Tensor, mode: str, eps: float) -> torch.Tensor:
        if mode == "identity":
            return v
        if mode == "neg":
            return -v
        if mode == "inv":
            rho = torch.sqrt((v * v).sum(dim=1, keepdim=True).clamp(min=1e-12))
            return v / rho**2
        if mode == "sph":
            rho = torch.sqrt((v * v).sum(dim=1, keepdim=True).clamp(min=1e-12))
            return v / rho**3
        if mode == "swirl":
            x = v[:, 0]
            y = v[:, 1]
            rho = torch.sqrt((x**2 + y**2).clamp(min=1e-12))
            x_new = x * torch.sin(rho**2) - y * torch.cos(rho**2)
            y_new = y * torch.sin(rho**2) + x * torch.cos(rho**2)
            v_new = torch.stack([x_new, y_new], dim=1)
            return v_new
        if mode == "horseshoe":
            x = v[:, 0]
            y = v[:, 1]
            rho = torch.sqrt((x**2 + y**2).clamp(min=1e-12))
            x_new = (x-y)*(x+y)/rho
            y_new = 2*x*y/rho
            v_new = torch.stack([x_new, y_new], dim=1)
            return v_new
        if mode == "polar":
            rho = torch.sqrt((v * v).sum(dim=1, keepdim=False).clamp(min=1e-12))
            theta = torch.atan2(v[:, 1], v[:, 0])
            v_new = torch.stack([theta/torch.pi, rho - 1], dim=1)
            return v_new
        if mode == "handkerchief":
            x = v[:, 0]
            y = v[:, 1]
            rho = torch.sqrt((x**2 + y**2).clamp(min=1e-12))
            theta = torch.atan2(y, x)
            x_new = rho * torch.sin(rho + theta)
            y_new = rho * torch.cos(rho - theta)
            v_new = torch.stack([x_new, y_new], dim=1)
            return v_new
        if mode == "heart":
            x = v[:, 0]
            y = v[:, 1]
            rho = torch.sqrt((x**2 + y**2).clamp(min=1e-12))
            theta = torch.atan2(y, x)
            x_new = rho * torch.sin(theta*rho)
            y_new = rho * -torch.cos(theta*rho)
            v_new = torch.stack([x_new, y_new], dim=1)
            return v_new
        if mode == "disc":
            x = v[:, 0]
            y = v[:, 1]
            rho = torch.sqrt((x**2 + y**2).clamp(min=1e-12))
            theta = torch.atan2(y, x)
            x_new = theta / torch.pi * torch.sin(rho*torch.pi)
            y_new = theta / torch.pi * torch.cos(rho*torch.pi)
            v_new = torch.stack([x_new, y_new], dim=1)
            return v_new
        if mode == "spiral":
            x = v[:, 0]
            y = v[:, 1]
            rho = torch.sqrt((x**2 + y**2).clamp(min=1e-12))
            theta = torch.atan2(y, x)
            x_new = (torch.cos(theta)+torch.sin(rho))/rho
            y_new = (torch.sin(theta)-torch.cos(rho))/rho
            v_new = torch.stack([x_new, y_new], dim=1)
            return v_new
        if mode == "hyperbolic":
            x = v[:, 0]
            y = v[:, 1]
            rho = torch.sqrt((x**2 + y**2).clamp(min=1e-12))
            theta = torch.atan2(y, x)
            x_new = torch.sin(theta)/rho
            y_new = torch.cos(theta)*rho
            v_new = torch.stack([x_new, y_new], dim=1)
            return v_new
        if mode == "diamond":
            x = v[:, 0]
            y = v[:, 1]
            rho = torch.sqrt((x**2 + y**2).clamp(min=1e-12))
            theta = torch.atan2(y, x)
            x_new = torch.sin(theta)*torch.cos(rho)
            y_new = torch.cos(theta)*torch.sin(rho)
            v_new = torch.stack([x_new, y_new], dim=1)
            return v_new
        if mode == "ex":
            x = v[:, 0]
            y = v[:, 1]
            rho = torch.sqrt((x**2 + y**2).clamp(min=1e-12))
            theta = torch.atan2(y, x)
            p0 = torch.sin(theta + rho)
            p1 = torch.cos(theta - rho)
            x_new = rho*(p0**3 + p1**3)
            y_new = rho*(p0**3 - p1**3)
            v_new = torch.stack([x_new, y_new], dim=1)
            return v_new
        if mode == "julia":
            x = v[:, 0]
            y = v[:, 1]
            rho = torch.sqrt((x**2 + y**2).clamp(min=1e-12))
            theta = torch.atan2(y, x)
            x_new = torch.sqrt(rho)*torch.cos(theta/2)
            y_new = torch.sqrt(rho)*torch.sin(theta/2)
            v_new = torch.stack([x_new, y_new], dim=1)
            return v_new
        if mode == "sinusoidal":
            return torch.stack([torch.sin(v[:, 0]), torch.sin(v[:, 1])], dim=1)
        if mode == "bent":
            x = v[:, 0]
            y = v[:, 1]
            nx = torch.where(x < 0.0, x * 2.0, x)
            ny = torch.where(y < 0.0, y / 2.0, y)
            return torch.stack([nx, ny], dim=1)
        if mode == "fisheye":
            x = v[:, 0]
            y = v[:, 1]
            rho = torch.sqrt((x**2 + y**2).clamp(min=1e-12))
            r = 2.0 / (rho + 1.0)
            return torch.stack([r * y, r * x], dim=1)
        if mode == "eyefish":
            x = v[:, 0]
            y = v[:, 1]
            rho = torch.sqrt((x**2 + y**2).clamp(min=1e-12))
            r = 2.0 / (rho + 1.0)
            return torch.stack([r * x, r * y], dim=1)
        if mode == "bubble":
            x = v[:, 0]
            y = v[:, 1]
            rho_sq = x**2 + y**2
            r = 1.0 / (0.25 * rho_sq + 1.0)
            return torch.stack([r * x, r * y], dim=1)
        if mode == "cylinder":
            x = v[:, 0]
            y = v[:, 1]
            return torch.stack([torch.sin(x), y], dim=1)
        if mode == "exponential":
            x = v[:, 0]
            y = v[:, 1]
            dx = torch.exp(x - 1.0)
            dy = torch.pi * y
            return torch.stack([dx * torch.cos(dy), dx * torch.sin(dy)], dim=1)
        if mode == "power":
            x = v[:, 0]
            y = v[:, 1]
            rho_sq = x**2 + y**2
            rho = torch.sqrt(rho_sq.clamp(min=1e-12))
            sin_a = y / rho
            cos_a = x / rho
            r_mag = rho.pow(sin_a)
            return torch.stack([r_mag * cos_a, r_mag * sin_a], dim=1)
        if mode == "cosine_map":
            x = v[:, 0]
            y = v[:, 1]
            a = x * torch.pi
            return torch.stack(
                [torch.cos(a) * torch.cosh(y), -torch.sin(a) * torch.sinh(y)], dim=1
            )
        if mode == "tangent":
            x = v[:, 0]
            y = v[:, 1]
            cy = torch.cos(y)
            cy_safe = torch.where(cy >= 0.0, torch.clamp(cy, min=eps), torch.clamp(cy, max=-eps))
            return torch.stack([torch.sin(x) / cy_safe, torch.tan(y)], dim=1)
        if mode == "secant2":
            x = v[:, 0]
            y = v[:, 1]
            rho = torch.sqrt((x**2 + y**2).clamp(min=1e-12))
            cr = torch.cos(rho)
            icr = 1.0 / cr
            y_new = torch.where(cr < 0.0, icr + 1.0, icr - 1.0)
            return torch.stack([x, y_new], dim=1)
        if mode == "cross":
            x = v[:, 0]
            y = v[:, 1]
            s = x * x - y * y
            r = torch.sqrt(1.0 / (s * s + eps))
            return torch.stack([x * r, y * r], dim=1)
        if mode == "butterfly":
            x = v[:, 0]
            y = v[:, 1]
            wx = 1.3029400317411197908970256609023
            y2 = y * 2.0
            denom = eps + x * x + y2 * y2
            r = wx * torch.sqrt(torch.abs(y * x) / denom)
            return torch.stack([r * x, r * y2], dim=1)
        if mode == "elliptic":
            x = v[:, 0]
            y = v[:, 1]
            rho_sq = x**2 + y**2
            tmp = rho_sq + 1.0
            x2 = 2.0 * x
            s1 = torch.sqrt(tmp + x2)
            s2 = torch.sqrt((tmp - x2).clamp(min=0.0))
            xmax = 0.5 * (s1 + s2)
            xmax_safe = xmax.clamp(min=eps)
            a = x / xmax_safe
            b = torch.sqrt(torch.clamp(1.0 - a * a, min=0.0))
            ssx = torch.sqrt(torch.clamp(xmax - 1.0, min=0.0))
            w = 2.0 / torch.pi
            x_new = w * torch.atan2(a, b)
            log_term = w * torch.log(xmax_safe + ssx)
            y_new = torch.where(y > 0.0, log_term, -log_term)
            return torch.stack([x_new, y_new], dim=1)
        if mode == "edisc":
            x = v[:, 0]
            y = v[:, 1]
            rho_sq = x**2 + y**2
            tmp = rho_sq + 1.0
            tmp2 = 2.0 * x
            r1 = torch.sqrt(tmp + tmp2)
            r2 = torch.sqrt((tmp - tmp2).clamp(min=0.0))
            xmax = (r1 + r2) * 0.5
            xmax_safe = xmax.clamp(min=eps)
            a1 = torch.log(xmax_safe + torch.sqrt(torch.clamp(xmax - 1.0, min=0.0)))
            a2 = -torch.acos((x / xmax_safe).clamp(-1.0, 1.0))
            w = 1.0 / 11.57034632
            snv = torch.sin(a1)
            csv = torch.cos(a1)
            snv = torch.where(y > 0.0, -snv, snv)
            snhu = torch.sinh(a2)
            cshu = torch.cosh(a2)
            return torch.stack([w * cshu * csv, w * snhu * snv], dim=1)
        if mode == "foci":
            x = v[:, 0]
            y = v[:, 1]
            expx = torch.exp(x) * 0.5
            expnx = 0.25 / expx.clamp(min=eps)
            sn = torch.sin(y)
            cn = torch.cos(y)
            tmp = 1.0 / (expx + expnx - cn).clamp(min=eps)
            return torch.stack([tmp * (expx - expnx), tmp * sn], dim=1)
        if mode == "loonie":
            x = v[:, 0]
            y = v[:, 1]
            r2 = x**2 + y**2
            inside = r2 < 1.0
            r = torch.sqrt(torch.clamp(1.0 / r2.clamp(min=eps) - 1.0, min=0.0))
            ox = torch.where(inside, r * x, x)
            oy = torch.where(inside, r * y, y)
            return torch.stack([ox, oy], dim=1)
        if mode == "polar2":
            x = v[:, 0]
            y = v[:, 1]
            rho_sq = x**2 + y**2
            theta = torch.atan2(y, x)
            p2v = 1.0 / torch.pi
            x_new = p2v * theta
            y_new = (p2v * 0.5) * torch.log(rho_sq.clamp(min=eps))
            return torch.stack([x_new, y_new], dim=1)
        if mode == "scry":
            x = v[:, 0]
            y = v[:, 1]
            rho_sq = x**2 + y**2
            rho = torch.sqrt(rho_sq.clamp(min=1e-12))
            inv_w = 1.0 / (1.0 + eps)
            r = 1.0 / (rho * (rho_sq + inv_w)).clamp(min=eps)
            return torch.stack([x * r, y * r], dim=1)
        if mode == "abs":
            return torch.abs(v)
        if mode == "square":
            return v * v
        if mode == "sqrt":
            return torch.sqrt(torch.abs(v))
        if mode == "sin":
            return torch.sin(v)
        if mode == "cos":
            return torch.cos(v)
        if mode == "tanh":
            return torch.tanh(v)
        if mode == "exp":
            return torch.exp(v)
        if mode == "log":
            return torch.log(torch.abs(v) + eps)
        if mode == "recip":
            return 1.0 / (v + eps)
        if mode == "floor":
            return torch.floor(v)
        if mode == "ceil":
            return torch.ceil(v)
        if mode == "fract":
            return v - torch.floor(v)
        return v

    def process(self) -> None:
        while self.has_data("points"):
            batch = self.get_data("points")
            if not is_point_batch(batch):
                self.processed_count += 1
                continue

            mode = str(self.get_param("mode", "identity"))
            eps = float(self.get_param("eps", 1e-6))

            pts = to_point_tensor(batch)
            xy2 = self._apply_mode(pts[:, :COORD_DIM], mode, eps)
            if int(pts.shape[1]) > COORD_DIM:
                out = torch.cat([xy2, pts[:, COORD_DIM:]], dim=1)
            else:
                out = xy2
            self.send_data("output", out.contiguous())
            self.processed_count += 1
