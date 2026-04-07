# SPDX-License-Identifier: MIT
# Copyright (c) 2026 LaLuneDeIdees
# Full license text: LICENSE (repository root).

"""
Вынесение ProcessingEngine в отдельный процесс (multiprocessing, контекст spawn).

Граф синхронизируется снимком JSON-подобного словаря (export_graph_dict / import_graph_dict).
Кадры предпросмотра (ImageDisplayNode) передаются в родительский процесс через очередь.
"""
from __future__ import annotations

import multiprocessing
import time
from multiprocessing import Queue
from multiprocessing.context import BaseContext
from queue import Empty, Full
from typing import Any, Dict, List, Optional


def _collapse_sync_batch(batch: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Подряд идущие sync сворачиваем в последний снимок — иначе child по очереди делает
    несколько stop/import/start и подвисает далеко за UI.
    Порядок остальных команд (pause, clear_port_data, …) сохраняется.
    """
    out: List[Dict[str, Any]] = []
    i = 0
    n = len(batch)
    while i < n:
        msg = batch[i]
        if msg.get("type") != "sync":
            out.append(msg)
            i += 1
            continue
        last_sync = msg
        j = i + 1
        while j < n and batch[j].get("type") == "sync":
            last_sync = batch[j]
            j += 1
        out.append(last_sync)
        i = j
    return out


def _serialize_preview_layers(nodes: Any) -> List[Dict[str, Any]]:
    from nodes.image_display_node import ImageDisplayNode

    out: List[Dict[str, Any]] = []
    for n in nodes:
        if isinstance(n, ImageDisplayNode):
            latest = n.get_latest()
            if latest is None:
                continue
            aff = (
                float(n.get_param("a", 1.0)),
                float(n.get_param("b", 0.0)),
                float(n.get_param("c", 0.0)),
                float(n.get_param("d", 1.0)),
                float(n.get_param("tx", 0.0)),
                float(n.get_param("ty", 0.0)),
            )
            item: Dict[str, Any] = {
                "values": latest.values,
                "x_range": (float(latest.x_range[0]), float(latest.x_range[1])),
                "y_range": (float(latest.y_range[0]), float(latest.y_range[1])),
                "aff": aff,
            }
            if latest.rgb is not None:
                item["rgb"] = latest.rgb
            out.append(item)
    return out


def _install_engine_stats_sink(engine: Any, stats_q: Queue) -> None:
    """Проброс тик-метрик движка в родительский процесс (не блокировать поток движка)."""

    def sink(d: Dict[str, Any]) -> None:
        try:
            stats_q.put_nowait(dict(d))
        except Full:
            try:
                stats_q.get_nowait()
            except Empty:
                pass
            try:
                stats_q.put_nowait(dict(d))
            except Full:
                pass

    engine.set_stats_sink(sink)


def _engine_worker_main(cmd_q: Queue, preview_q: Queue, stats_q: Queue) -> None:
    from graph_io import import_graph_dict
    from nodeEditorAi import NodeGraphEditor
    from nodes.timer_node import TimerSourceNode

    editor = NodeGraphEditor(viewport=(0, 0, 64, 64))
    editor.engine.start()
    _install_engine_stats_sink(editor.engine, stats_q)
    preview_interval = 1.0 / 30.0
    last_prev = 0.0
    running = True

    try:
        while running:
            batch: List[Dict[str, Any]] = []
            try:
                while True:
                    batch.append(cmd_q.get_nowait())
            except Empty:
                pass

            if batch:
                for msg in _collapse_sync_batch(batch):
                    mtype = msg.get("type")
                    if mtype == "stop":
                        running = False
                        break
                    if mtype == "sync":
                        editor.engine.stop()
                        import_graph_dict(editor, msg["data"], apply_session=False)
                        editor.engine.start()
                        _install_engine_stats_sink(editor.engine, stats_q)
                    elif mtype == "toggle_pause":
                        editor.engine.toggle_pause()
                    elif mtype == "pause":
                        editor.engine.pause()
                    elif mtype == "resume":
                        editor.engine.resume()
                    elif mtype == "clear_port_data":
                        editor.clear_all_port_data()

            if not running:
                break

            now = time.monotonic()
            if now - last_prev >= preview_interval:
                dump = _serialize_preview_layers(editor.engine.nodes)
                try:
                    preview_q.put_nowait(dump)
                except Full:
                    try:
                        preview_q.get_nowait()
                    except Empty:
                        pass
                    try:
                        preview_q.put_nowait(dump)
                    except Full:
                        pass
                last_prev = now
            time.sleep(0.001)
    finally:
        editor.engine.stop()
        for n in list(editor.engine.nodes):
            if isinstance(n, TimerSourceNode):
                n.stop()


class EngineSubprocess:
    """Управление дочерним процессом с NodeGraphEditor + ProcessingEngine."""

    def __init__(self, mp_ctx: Optional[BaseContext] = None) -> None:
        self._ctx = mp_ctx or multiprocessing.get_context("spawn")
        self._cmd: Queue = self._ctx.Queue()
        self._preview: Queue = self._ctx.Queue(maxsize=2)
        self._stats: Queue = self._ctx.Queue(maxsize=8)
        self._proc: Optional[Any] = None
        self._mirror_paused: bool = False

    def start(self) -> None:
        if self._proc is not None:
            return
        self._proc = self._ctx.Process(
            target=_engine_worker_main,
            args=(self._cmd, self._preview, self._stats),
            daemon=True,
            name="FractalPainterEngine",
        )
        self._proc.start()

    def stop(self) -> None:
        if self._proc is None:
            return
        try:
            self._cmd.put_nowait({"type": "stop"})
        except Exception:
            pass
        self._proc.join(timeout=5.0)
        if self._proc.is_alive():
            self._proc.terminate()
            self._proc.join(timeout=2.0)
        self._proc = None

    def sync_graph(self, data: Dict[str, Any]) -> None:
        # После sync дочерний engine.start() всегда снимает паузу — зеркало в UI.
        self._mirror_paused = False
        self._cmd.put({"type": "sync", "data": data})

    def toggle_pause(self) -> None:
        self._mirror_paused = not self._mirror_paused
        self._cmd.put({"type": "toggle_pause"})

    def clear_port_data(self) -> None:
        self._cmd.put({"type": "clear_port_data"})

    def drain_preview_to_latest(self) -> Optional[List[Dict[str, Any]]]:
        latest: Optional[List[Dict[str, Any]]] = None
        while True:
            try:
                latest = self._preview.get_nowait()
            except Empty:
                break
        return latest

    def drain_engine_stats(self) -> Optional[Dict[str, Any]]:
        latest: Optional[Dict[str, Any]] = None
        while True:
            try:
                latest = self._stats.get_nowait()
            except Empty:
                break
        return latest

    def is_subprocess_paused_mirror(self) -> bool:
        return self._mirror_paused

    def is_alive(self) -> bool:
        return self._proc is not None and self._proc.is_alive()
