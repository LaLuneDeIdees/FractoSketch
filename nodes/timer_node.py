# SPDX-License-Identifier: MIT
# Copyright (c) 2026 LaLuneDeIdees
# Full license text: LICENSE (repository root).

from __future__ import annotations

import time
import threading
from typing import Any, Optional, Tuple

from PySide6.QtCore import QThread

from i18n import tr
from .node import Node


class _TimerEmitThread(QThread):
    def __init__(self, node: TimerSourceNode) -> None:
        super().__init__()
        self._node = node

    def run(self) -> None:
        self._node._generate_timestamps()

class TimerSourceNode(Node):
    """
    Узел-генератор временных меток с заданной частотой.
    
    Параметры:
        frequency: Частота генерации меток (в Гц). По умолчанию 1.0.
        k: число импульсов за тик (>=1). По умолчанию 1.
        send_once: одноразовая отправка burst (работает при active=False), после отправки сбрасывается.
        active: Флаг активности таймера. По умолчанию False.
    """
    
    def __init__(self, 
                 frequency: float = 1.0, 
                 active: bool = False,
                 name: Optional[str] = None):
        """
        Инициализация таймера.
        """
        # Создаем узел с одним выходным портом
        super().__init__(
            input_ports=[], 
            output_ports=['output'],
            name=name
        )
        self._emit_lock = threading.RLock()
        
        # Устанавливаем параметры
        self.set_param('frequency', frequency)
        self.set_param('k', 1)
        self.set_param('send_once', False)
        self.set_param('active', active)
        
        # Состояние потока генерации
        self._timer_running = True
        # True: поток живёт, но не шлёт метки (копия узла в UI при движке в subprocess).
        self._ui_mirror: bool = False
        self._timer_thread = _TimerEmitThread(self)
        self._timer_thread.start()

    def set_ui_mirror_mode(self, enabled: bool) -> None:
        """Не генерировать метки в этом процессе (таймер работает в дочернем движке)."""
        self._ui_mirror = bool(enabled)

    def get_editor_hint(self) -> Optional[str]:
        return tr("node_timer_hint")

    def get_param_display_name(self, name: str) -> Optional[str]:
        names = {
            "frequency": tr("node_timer_param_frequency"),
            "k": tr("node_timer_param_k"),
            "send_once": tr("node_timer_param_send_once"),
            "active": tr("node_timer_param_active"),
        }
        return names.get(name)

    def get_param_slider_range(self, name: str) -> Optional[Tuple[float, float]]:
        if name == "frequency":
            return (0.01, 1000.0)
        if name == "k":
            return (1.0, 10000.0)
        return None

    def get_param_row_widget(self, name: str) -> Optional[str]:
        if name in ("frequency", "k"):
            return "slider"
        return None

    def _emit_k(self) -> None:
        with self._emit_lock:
            k = int(self.get_param("k", 1))
            if k < 1:
                k = 1
            ts = time.time()
            for _ in range(k):
                self.send_data('output', ts)
            self.processed_count += k

    def set_param(self, name: str, value: Any):
        old_send_once = bool(self.get_param('send_once', False)) if name == 'send_once' else False
        if name == 'frequency':
            try:
                value = float(value)
            except Exception:
                value = 1.0
            if value <= 0.0:
                value = 0.01
        elif name == 'k':
            try:
                value = int(round(float(value)))
            except Exception:
                value = 1
            value = max(1, value)
        elif name in ('send_once', 'active'):
            value = bool(value)
        super().set_param(name, value)
        # Burst-режим: при фронте send_once и active=False отправляем сразу и сбрасываем.
        if name == 'send_once' and bool(value) and (not old_send_once) and (not bool(self.get_param('active', False))):
            self._emit_k()
            super().set_param('send_once', False)

    def _generate_timestamps(self):
        """
        Основной цикл генерации временных меток.
        """
        while self._timer_running:
            if self._ui_mirror:
                time.sleep(0.25)
                continue
            # Проверяем активность таймера
            if self.get_param('active'):
                try:
                    self._emit_k()
                except Exception as e:
                    print(f"TimerNode error: {str(e)}")

                # Вычисляем время сна
                frequency = float(self.get_param('frequency', 1.0))
                sleep_time = 1.0 / frequency if frequency > 0 else 1.0
            else:
                # Если таймер неактивен - увеличиваем время сна
                sleep_time = 0.1
            
            # Ожидаем до следующей генерации
            time.sleep(sleep_time)

    def stop(self):
        """
        Безопасная остановка генератора.
        """
        self._timer_running = False
        if self._timer_thread is not None:
            self._timer_thread.wait(1_000)
            self._timer_thread = None

    def process(self):
        """
        Узел без входов: поддерживаем fallback одноразовой отправки и тут.
        """
        if bool(self.get_param('send_once', False)) and (not bool(self.get_param('active', False))):
            self._emit_k()
            super().set_param('send_once', False)

    def __del__(self):
        """Обеспечиваем остановку потока при удалении узла"""
        self.stop()
