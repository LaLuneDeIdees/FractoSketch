# SPDX-License-Identifier: MIT
# Copyright (c) 2026 LaLuneDeIdees
# Full license text: LICENSE (repository root).

from __future__ import annotations

import base64
import gzip
import json
from typing import Optional

from i18n import tr
from .node import Node


class SampleOnTriggerNode(Node):
    """
    Запоминает последний вход input и выдаёт его при приходе trigger.

    Входы:
      - input: любые данные, запоминаются как последнее значение
      - trigger: любой объект; каждый элемент вызывает отправку сохранённого input
    Выход:
      - output: последнее сохранённое значение
    """

    def __init__(self, queue_size: int = 1000, name: Optional[str] = None) -> None:
        super().__init__(
            input_ports=["input", "trigger"],
            output_ports=["output"],
            queue_size=queue_size,
            name=name,
        )
        self._last_input = None

    def get_editor_hint(self) -> Optional[str]:
        return tr("node_sample_trigger_hint")

    def process(self) -> None:
        while self.has_data("input"):
            self._last_input = self.get_data("input")
            self.processed_count += 1

        triggered = False
        while self.has_data("trigger"):
            _ = self.get_data("trigger")
            self.processed_count += 1
            triggered = True
        if not triggered:
            return

        if self._last_input is not None:
            self.send_data("output", self._last_input)

    def get_save_payload(self) -> Optional[dict]:
        """
        Сохраняет последний запомненный input через json+gzip+base64.
        """
        if self._last_input is None:
            return None
        try:
            raw = json.dumps(self._last_input, ensure_ascii=False).encode("utf-8")
            packed = gzip.compress(raw, compresslevel=3)
            b64 = base64.b64encode(packed).decode("ascii")
        except Exception:
            return None
        return {"last_input_json_gz_b64": b64}

    def load_save_payload(self, payload: dict) -> None:
        if not isinstance(payload, dict):
            return
        b64 = payload.get("last_input_json_gz_b64")
        if b64 is None:
            return
        try:
            packed = base64.b64decode(str(b64))
            raw = gzip.decompress(packed)
            self._last_input = json.loads(raw.decode("utf-8"))
        except Exception:
            return
