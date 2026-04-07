# SPDX-License-Identifier: MIT
# Copyright (c) 2026 LaLuneDeIdees
# Full license text: LICENSE (repository root).

from typing import Optional

from .node import Node


class IdentityNode(Node):
    """
    Передаёт данные с входа на выход без изменений.

    Вход: input
    Выход: output
    """

    def __init__(self, queue_size: int = 1000, name: Optional[str] = None) -> None:
        super().__init__(
            input_ports=["input"],
            output_ports=["output"],
            queue_size=queue_size,
            name=name,
        )

    def process(self) -> None:
        while self.has_data("input"):
            data = self.get_data("input")
            self.send_data("output", data)
            self.processed_count += 1
