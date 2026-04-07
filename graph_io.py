# SPDX-License-Identifier: MIT
# Copyright (c) 2026 LaLuneDeIdees
# Full license text: LICENSE (repository root).

"""
Сериализация графа узлов (позиции, параметры, связи, вид) в JSON и обратно.
"""
from __future__ import annotations

import copy
import json
import os
import uuid
from typing import Any, Callable, Dict, List, Optional, Tuple, TYPE_CHECKING

import numpy as np

from app_settings import record_recent_graph_path
from nodes.node import Node
from nodes.timer_node import TimerSourceNode
from nodes.sample_on_trigger_node import SampleOnTriggerNode
from nodes.noise_source_node import NoiseSourceNode
from nodes.hist_render_node import HistRenderNode
from nodes.image_display_node import ImageDisplayNode
from nodes.image_process_node import ImageProcessNode
from nodes.image_save_node import ImageSaveNode
from nodes.image_merge_node import ImageMergeNode
from nodes.affine_node import AffineTransformNode
from nodes.identity_node import IdentityNode
from nodes.random_router_node import RandomRouterNode
from nodes.math_transform_node import MathTransformNode
from nodes.point_grid_deform_node import PointGridDeformNode
from nodes.alpha_channel_brush_node import AlphaChannelBrushNode
from nodes.image_point_sampler_node import ImagePointSamplerNode

if TYPE_CHECKING:
    from nodeEditorAi import NodeGraphEditor

GRAPH_FORMAT_VERSION = 1

_GRAPH_NOTE_TEXT_MAX = 16000
_GRAPH_NOTE_DEFAULT_WIDTH = 200.0


def _preview_background_from_graph_dict(data: Dict[str, Any]) -> Tuple[int, int, int]:
    """RGB фона превью из поля preview; по умолчанию чёрный."""
    pv = data.get("preview")
    if not isinstance(pv, dict):
        return (0, 0, 0)
    c = pv.get("background_rgb")
    if not isinstance(c, (list, tuple)) or len(c) < 3:
        return (0, 0, 0)
    try:
        r, g, b = int(c[0]), int(c[1]), int(c[2])
    except (TypeError, ValueError):
        return (0, 0, 0)
    return (
        int(np.clip(r, 0, 255)),
        int(np.clip(g, 0, 255)),
        int(np.clip(b, 0, 255)),
    )


def _normalize_graph_notes(raw: Any) -> List[Dict[str, Any]]:
    if not isinstance(raw, list):
        return []
    out: List[Dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        nid = item.get("id")
        if not isinstance(nid, str) or not nid.strip():
            nid = f"n_{uuid.uuid4().hex}"
        try:
            x = float(item.get("x", 0.0))
            y = float(item.get("y", 0.0))
        except (TypeError, ValueError):
            x, y = 0.0, 0.0
        text = str(item.get("text", ""))[:_GRAPH_NOTE_TEXT_MAX]
        try:
            w = float(item.get("width", _GRAPH_NOTE_DEFAULT_WIDTH))
        except (TypeError, ValueError):
            w = _GRAPH_NOTE_DEFAULT_WIDTH
        w = max(40.0, min(w, 5000.0))
        out.append({"id": nid, "x": x, "y": y, "text": text, "width": w})
    seen: set[str] = set()
    uniq: List[Dict[str, Any]] = []
    for n in out:
        sid = str(n["id"])
        if sid in seen:
            sid = f"n_{uuid.uuid4().hex}"
            n = {**n, "id": sid}
        seen.add(sid)
        uniq.append(n)
    return uniq


def _normalize_graph_groups(
    raw: Any,
    valid_node_ids: Optional[set[str]] = None,
    valid_note_ids: Optional[set[str]] = None,
) -> List[Dict[str, Any]]:
    """UI-группы (узлы и заметки); id фильтруются по существующим."""
    if not isinstance(raw, list):
        return []
    out: List[Dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        gid = item.get("id")
        if not isinstance(gid, str) or not gid.strip():
            gid = f"g_{uuid.uuid4().hex}"
        title = str(item.get("title", "Group"))[:200]
        collapsed = bool(item.get("collapsed"))
        try:
            cx = float(item.get("compact_x", 0.0))
        except (TypeError, ValueError):
            cx = 0.0
        try:
            cy = float(item.get("compact_y", 0.0))
        except (TypeError, ValueError):
            cy = 0.0
        nids_raw = item.get("node_ids", [])
        if not isinstance(nids_raw, list):
            nids_raw = []
        nids = [str(x) for x in nids_raw if x is not None and str(x)]
        notes_raw = item.get("note_ids", [])
        if not isinstance(notes_raw, list):
            notes_raw = []
        note_ids = [str(x) for x in notes_raw if x is not None and str(x)]
        if valid_node_ids is not None:
            nids = [x for x in nids if x in valid_node_ids]
        if valid_note_ids is not None:
            note_ids = [x for x in note_ids if x in valid_note_ids]
        if len(nids) < 1 and len(note_ids) < 1:
            continue
        out.append(
            {
                "id": gid,
                "title": title,
                "node_ids": nids,
                "note_ids": note_ids,
                "collapsed": collapsed,
                "compact_x": cx,
                "compact_y": cy,
            }
        )
    seen: set[str] = set()
    uniq: List[Dict[str, Any]] = []
    for g in out:
        sid = str(g["id"])
        if sid in seen:
            sid = f"g_{uuid.uuid4().hex}"
            g = {**g, "id": sid}
        seen.add(sid)
        uniq.append(g)
    return uniq


# UI: (i18n phase key, current step, total steps). total <= 0 — неопределённый прогресс для этапа.
GraphProgressCb = Optional[Callable[[str, int, int], None]]
DEFAULT_GRAPH_FILE = "graph.json"


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, tuple):
        return list(obj)
    raise TypeError(f"Not JSON serializable: {type(obj)}")


def _normalize_param(key: str, val: Any) -> Any:
    if val is None:
        return val
    if key == "tint_color":
        if isinstance(val, (list, tuple)) and len(val) == 3:
            return (float(val[0]), float(val[1]), float(val[2]))
    if key in ("x_range", "y_range"):
        if isinstance(val, (list, tuple)) and len(val) == 2:
            return (float(val[0]), float(val[1]))
    if isinstance(val, (np.integer, np.floating)):
        return val.item()
    return val


def _params_for_json(params: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in params.items():
        if isinstance(v, np.generic):
            out[k] = v.item()
        elif isinstance(v, tuple):
            out[k] = list(v)
        else:
            out[k] = v
    return out


def export_graph_dict(
    editor: "NodeGraphEditor",
    progress: GraphProgressCb = None,
    *,
    include_session: bool = False,
) -> Dict[str, Any]:
    nodes_out: List[Dict[str, Any]] = []
    with editor.lock:
        node_list = list(editor.engine.nodes)
        positions = dict(editor.positions)
        zoom = editor.zoom
        pan_x = editor.pan_x
        pan_y = editor.pan_y

    n_nodes = len(node_list)
    tot_nodes = max(1, n_nodes)
    if progress:
        progress("save_progress_export", 0, tot_nodes)
    for idx, n in enumerate(node_list):
        params = n.get_all_params()
        save_payload: Optional[Dict[str, Any]] = None
        getter = getattr(n, "get_save_payload", None)
        if callable(getter):
            try:
                save_payload = getter()
            except Exception:
                save_payload = None
        nodes_out.append(
            {
                "id": n.id,
                "type": n.__class__.__name__,
                "name": n.name,
                "x": float(positions.get(n.id, (0.0, 0.0))[0]),
                "y": float(positions.get(n.id, (0.0, 0.0))[1]),
                "params": _params_for_json(params),
                **({"save": save_payload} if save_payload else {}),
            }
        )
        if progress:
            progress("save_progress_export", idx + 1, tot_nodes)
    if progress and n_nodes == 0:
        progress("save_progress_export", 1, 1)

    edges: List[Dict[str, str]] = []
    for n in node_list:
        for sport, conns in n.output_connections.items():
            for tgt, tport in conns:
                edges.append(
                    {
                        "from_id": n.id,
                        "from_port": sport,
                        "to_id": tgt.id,
                        "to_port": tport,
                    }
                )

    notes_payload: List[Dict[str, Any]] = []
    for gn in getattr(editor, "graph_notes", []) or []:
        if not isinstance(gn, dict) or not gn.get("id"):
            continue
        try:
            nw = float(gn.get("width", _GRAPH_NOTE_DEFAULT_WIDTH))
        except (TypeError, ValueError):
            nw = _GRAPH_NOTE_DEFAULT_WIDTH
        nw = max(40.0, min(nw, 5000.0))
        notes_payload.append(
            {
                "id": str(gn["id"]),
                "x": float(gn.get("x", 0.0)),
                "y": float(gn.get("y", 0.0)),
                "text": str(gn.get("text", ""))[:_GRAPH_NOTE_TEXT_MAX],
                "width": nw,
            }
        )

    groups_payload: List[Dict[str, Any]] = []
    for gg in getattr(editor, "graph_groups", []) or []:
        if not isinstance(gg, dict) or not gg.get("id"):
            continue
        try:
            cx = float(gg.get("compact_x", 0.0))
        except (TypeError, ValueError):
            cx = 0.0
        try:
            cy = float(gg.get("compact_y", 0.0))
        except (TypeError, ValueError):
            cy = 0.0
        groups_payload.append(
            {
                "id": str(gg["id"]),
                "title": str(gg.get("title", "Group"))[:200],
                "node_ids": [str(x) for x in gg.get("node_ids", []) if x is not None],
                "note_ids": [str(x) for x in gg.get("note_ids", []) if x is not None],
                "collapsed": bool(gg.get("collapsed")),
                "compact_x": cx,
                "compact_y": cy,
            }
        )

    pr, pg, pb = getattr(editor, "preview_background_rgb", (0, 0, 0))
    try:
        pr, pg, pb = int(pr), int(pg), int(pb)
    except (TypeError, ValueError):
        pr, pg, pb = 0, 0, 0
    pr = int(np.clip(pr, 0, 255))
    pg = int(np.clip(pg, 0, 255))
    pb = int(np.clip(pb, 0, 255))

    payload: Dict[str, Any] = {
        "format_version": GRAPH_FORMAT_VERSION,
        "view": {
            "zoom": float(zoom),
            "pan_x": float(pan_x),
            "pan_y": float(pan_y),
        },
        "preview": {"background_rgb": [pr, pg, pb]},
        "nodes": nodes_out,
        "edges": edges,
        "notes": notes_payload,
        "groups": groups_payload,
    }
    if include_session:
        payload["session"] = editor.export_history_session()
    return payload


def export_node_record(editor: "NodeGraphEditor", node: Node) -> Dict[str, Any]:
    """Одна запись узла в формате поля `nodes` графа (для частичного undo)."""
    params = node.get_all_params()
    save_payload: Optional[Dict[str, Any]] = None
    getter = getattr(node, "get_save_payload", None)
    if callable(getter):
        try:
            save_payload = getter()
        except Exception:
            save_payload = None
    px, py = editor.positions.get(node.id, (0.0, 0.0))
    rec: Dict[str, Any] = {
        "id": node.id,
        "type": node.__class__.__name__,
        "name": node.name,
        "x": float(px),
        "y": float(py),
        "params": _params_for_json(params),
    }
    if save_payload is not None:
        rec["save"] = save_payload
    return rec


def export_edges_list(editor: "NodeGraphEditor") -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    with editor.lock:
        nodes_list = list(editor.engine.nodes)
    for n in nodes_list:
        for sport, conns in n.output_connections.items():
            for tgt, tport in conns:
                out.append(
                    {
                        "from_id": n.id,
                        "from_port": sport,
                        "to_id": tgt.id,
                        "to_port": tport,
                    }
                )
    return out


def clear_all_connections(editor: "NodeGraphEditor") -> None:
    with editor.lock:
        for n in editor.engine.nodes:
            for port in list(n.output_ports):
                n.output_connections[port] = []


def apply_edges_list(editor: "NodeGraphEditor", edges: List[Dict[str, Any]]) -> None:
    # Пустой список может использоваться как "плейсхолдер" для вычисления scope,
    # но тогда не нужно затирать текущие связи всего графа.
    if not edges:
        return
    clear_all_connections(editor)
    with editor.lock:
        node_by_id = {n.id: n for n in editor.engine.nodes}
    for e in edges:
        src = node_by_id.get(str(e.get("from_id", "")))
        dst = node_by_id.get(str(e.get("to_id", "")))
        if src is None or dst is None:
            continue
        try:
            src.connect(dst, str(e["from_port"]), str(e["to_port"]))
        except ValueError:
            pass


def sync_node_from_record(node: Node, entry: Dict[str, Any]) -> None:
    if node.__class__.__name__ != str(entry.get("type", "")):
        return
    nm = entry.get("name")
    if nm is not None:
        node.name = str(nm)
    params = entry.get("params") or {}
    for k, v in params.items():
        node.set_param(k, _normalize_param(k, v))
    loader = getattr(node, "load_save_payload", None)
    if callable(loader) and entry.get("save") is not None:
        try:
            loader(entry["save"])
        except Exception:
            pass


def insert_node_from_record(editor: "NodeGraphEditor", entry: Dict[str, Any]) -> Node:
    """Создать узел по записи и добавить в движок (без undo-checkpoint)."""
    type_name = str(entry.get("type", ""))
    params = dict(entry.get("params") or {})
    name = entry.get("name")
    nm: Optional[str] = str(name) if name is not None else None
    node = _create_node(type_name, params, nm)
    old_id = entry.get("id")
    if isinstance(old_id, str) and old_id:
        node.id = old_id
    x = float(entry.get("x", 0.0))
    y = float(entry.get("y", 0.0))
    with editor.lock:
        editor.engine.add_node(node)
        editor.positions[node.id] = (x, y)
    loader = getattr(node, "load_save_payload", None)
    if callable(loader) and entry.get("save") is not None:
        try:
            loader(entry["save"])
        except Exception:
            pass
    if editor.engine_subprocess is not None and isinstance(node, TimerSourceNode):
        node.set_ui_mirror_mode(True)
    return node


def _bump_node_id_counter_after_import(editor: "NodeGraphEditor") -> None:
    max_suff = -1
    with editor.lock:
        for n in editor.engine.nodes:
            try:
                suff = int(n.id.rsplit("_", 1)[1])
                if suff > max_suff:
                    max_suff = suff
            except Exception:
                pass
    if max_suff >= 0:
        Node._next_id = max(int(getattr(Node, "_next_id", 0)), max_suff + 1)


def restore_partial_history_state(editor: "NodeGraphEditor", st: Dict[str, Any]) -> None:
    """Восстановить срез графа из частичного снимка (kind == partial)."""
    if st.get("pos_only"):
        pos_raw = st.get("positions") or {}
        if isinstance(pos_raw, dict):
            with editor.lock:
                for nid, xy in pos_raw.items():
                    if nid in editor.positions and isinstance(xy, (list, tuple)) and len(xy) >= 2:
                        editor.positions[str(nid)] = (float(xy[0]), float(xy[1]))
        npos = st.get("note_positions") or {}
        if isinstance(npos, dict):
            for nid, xy in npos.items():
                nd = editor._graph_note_dict(str(nid))
                if nd is not None and isinstance(xy, (list, tuple)) and len(xy) >= 2:
                    nd["x"] = float(xy[0])
                    nd["y"] = float(xy[1])
        editor.graph_document_path = st.get("graph_document_path")
        _apply_history_selection(editor, st)
        return

    edges = st.get("edges")
    edges_placeholder = bool(st.get("edges_placeholder"))
    if isinstance(edges, list) and not edges_placeholder:
        # В "обычных" partial-снапшотах `edges` является заменой полного списка связей.
        # Даже если список пустой — нужно очистить связи (иначе будет расхождение).
        clear_all_connections(editor)

    nodes_map = st.get("nodes") or {}
    if isinstance(nodes_map, dict):
        for nid in sorted(nodes_map.keys(), key=str):
            entry = nodes_map[nid]
            existing = editor._by_id(str(nid))
            if entry is None:
                if existing is not None:
                    editor._purge_node(existing)
                continue
            if not isinstance(entry, dict):
                continue
            if existing is None:
                insert_node_from_record(editor, entry)
            else:
                if existing.__class__.__name__ != str(entry.get("type", "")):
                    editor._purge_node(existing)
                    insert_node_from_record(editor, entry)
                else:
                    sync_node_from_record(existing, entry)
                    px = float(
                        entry.get(
                            "x", editor.positions.get(existing.id, (0.0, 0.0))[0]
                        )
                    )
                    py = float(
                        entry.get(
                            "y", editor.positions.get(existing.id, (0.0, 0.0))[1]
                        )
                    )
                    editor.positions[existing.id] = (px, py)

    pos_extra = st.get("positions") or {}
    if isinstance(pos_extra, dict):
        with editor.lock:
            for nid, xy in pos_extra.items():
                if nid in editor.positions and isinstance(xy, (list, tuple)) and len(xy) >= 2:
                    editor.positions[str(nid)] = (float(xy[0]), float(xy[1]))

    if isinstance(edges, list) and not edges_placeholder and edges:
        apply_edges_list(editor, edges)

    if st.get("notes") is not None:
        editor.graph_notes = copy.deepcopy(list(st["notes"]))
    if st.get("groups") is not None:
        v_ids = {n.id for n in editor.engine.nodes}
        v_notes = {str(n.get("id", "")) for n in editor.graph_notes if n.get("id")}
        editor.graph_groups = _normalize_graph_groups(st["groups"], v_ids, v_notes)

    vw = st.get("view")
    if isinstance(vw, dict):
        try:
            editor.zoom = float(np.clip(float(vw.get("zoom", 1.0)), editor.ZOOM_MIN, editor.ZOOM_MAX))
        except Exception:
            pass
        try:
            editor.pan_x = float(vw.get("pan_x", 0.0))
            editor.pan_y = float(vw.get("pan_y", 0.0))
        except Exception:
            pass

    _bump_node_id_counter_after_import(editor)
    editor.graph_document_path = st.get("graph_document_path")
    _apply_history_selection(editor, st)


def _apply_history_selection(editor: "NodeGraphEditor", st: Dict[str, Any]) -> None:
    valid_ids = {n.id for n in editor.engine.nodes}
    selected = {nid for nid in st.get("selected_ids", []) if nid in valid_ids}
    editor.selected_ids = selected
    sid = st.get("selected_id")
    editor.selected_id = sid if isinstance(sid, str) and sid in valid_ids else None
    editor._sync_selected_id()
    valid_notes = {str(n.get("id", "")) for n in editor.graph_notes if n.get("id")}
    sn = st.get("selected_note_ids", [])
    if isinstance(sn, list):
        editor.selected_note_ids = {str(x) for x in sn if isinstance(x, str) and x in valid_notes}
    else:
        editor.selected_note_ids = set()
    valid_g = {str(g.get("id", "")) for g in editor.graph_groups if g.get("id")}
    sg = st.get("selected_group_ids", [])
    if isinstance(sg, list):
        editor.selected_group_ids = {str(x) for x in sg if isinstance(x, str) and x in valid_g}
    else:
        editor.selected_group_ids = set()


def _create_node(type_name: str, params: Dict[str, Any], name: Optional[str]) -> Node:
    p = dict(params)
    nm: Optional[str] = name if name else None

    if type_name == "TimerSourceNode":
        node = TimerSourceNode(
            frequency=float(p.get("frequency", 1.0)),
            active=bool(p.get("active", False)),
            name=nm,
        )
    elif type_name == "BurstTriggerNode":
        # Legacy compatibility: старый Burst теперь маппится на TimerSource в burst-режиме.
        node = TimerSourceNode(
            frequency=float(p.get("frequency", 1.0)),
            active=False,
            name=nm,
        )
        node.set_param("k", int(p.get("k", 1)))
        if bool(p.get("fire", False)):
            node.set_param("send_once", True)
        for k, v in p.items():
            if k in ("frequency", "active", "k", "fire", "send_once"):
                continue
            node.set_param(k, _normalize_param(k, v))
        return node
    elif type_name == "SampleOnTriggerNode":
        node = SampleOnTriggerNode(name=nm)
        for k, v in p.items():
            node.set_param(k, _normalize_param(k, v))
        return node
    elif type_name == "ImagePointSamplerNode":
        node = ImagePointSamplerNode(name=nm)
        for k, v in p.items():
            node.set_param(k, _normalize_param(k, v))
        return node
    elif type_name in ("GaussSourceNode", "NoiseSourceNode"):
        # GaussSourceNode — старый тип в сохранённых графах
        _nd = p.get("noise_distribution") or "normal"
        _nd = str(_nd).strip().lower()
        if _nd not in ("normal", "uniform"):
            _nd = "normal"
        node = NoiseSourceNode(
            batch_size=int(p["batch_size"]),
            k=int(p.get("k", 5)),
            noise_distribution=_nd,
            mu=float(p.get("mu", 0.0)),
            sigma=float(p.get("sigma", 1.0)),
            name=nm,
        )
    elif type_name == "AffineTransformNode":
        node = AffineTransformNode(name=nm)
        for k, v in p.items():
            node.set_param(k, _normalize_param(k, v))
        return node
    elif type_name == "IdentityNode":
        node = IdentityNode(name=nm)
        for k, v in p.items():
            node.set_param(k, _normalize_param(k, v))
        return node
    elif type_name == "RandomRouterNode":
        node = RandomRouterNode(
            n_outputs=int(p.get("n_outputs", 3)),
            name=nm,
        )
        for k, v in p.items():
            if k == "n_outputs":
                continue
            node.set_param(k, _normalize_param(k, v))
        return node
    elif type_name == "HistRenderNode":
        node = HistRenderNode(name=nm)
        for k, v in p.items():
            node.set_param(k, _normalize_param(k, v))
        return node
    elif type_name == "AlphaChannelBrushNode":
        node = AlphaChannelBrushNode(name=nm)
        for k, v in p.items():
            node.set_param(k, _normalize_param(k, v))
        return node
    elif type_name == "ImageDisplayNode":
        node = ImageDisplayNode(name=nm)
        for k, v in p.items():
            node.set_param(k, _normalize_param(k, v))
        return node
    elif type_name == "ImageProcessNode":
        node = ImageProcessNode(name=nm)
        for k, v in p.items():
            node.set_param(k, _normalize_param(k, v))
        return node
    elif type_name == "ImageSaveNode":
        node = ImageSaveNode(name=nm)
        for k, v in p.items():
            node.set_param(k, _normalize_param(k, v))
        return node
    elif type_name == "ImageMergeNode":
        node = ImageMergeNode(name=nm)
        for k, v in p.items():
            node.set_param(k, _normalize_param(k, v))
        return node
    elif type_name == "MathTransformNode":
        node = MathTransformNode(name=nm)
        for k, v in p.items():
            node.set_param(k, _normalize_param(k, v))
        return node
    elif type_name == "PointGridDeformNode":
        node = PointGridDeformNode(name=nm)
        for k, v in p.items():
            node.set_param(k, _normalize_param(k, v))
        return node
    else:
        raise ValueError(f"Неизвестный тип узла: {type_name}")

    for k, v in p.items():
        node.set_param(k, _normalize_param(k, v))
    return node


def clear_graph(editor: "NodeGraphEditor", *, reset_history: bool = True) -> None:
    prev = editor._history_restoring
    editor._history_restoring = True
    try:
        for n in list(editor.engine.nodes):
            editor.remove_node(n)
        editor.selected_ids.clear()
        editor.selected_id = None
        editor.dragging_id = None
        editor._drag_grab_graph = None
        editor._drag_origins = None
        editor.marquee_active = False
        editor.wire_from = None
        editor._panning = False
        editor._pan_last = None
        editor.graph_document_path = None
        editor.graph_notes.clear()
        editor.selected_note_ids.clear()
        editor.dragging_note_id = None
        editor._drag_note_grab_graph = None
        editor._drag_note_origins = None
        editor.resizing_note_id = None
        editor._resize_note_start_mx = 0.0
        editor._resize_note_start_width = 0.0
        editor.graph_groups.clear()
        editor.selected_group_ids.clear()
        editor.dragging_group_id = None
        editor._drag_group_grab_graph = None
        editor._drag_group_origins = None
        editor._drag_group_compact0 = None
        editor._drag_group_note_origins = None
        editor.preview_background_rgb = (0, 0, 0)
    finally:
        editor._history_restoring = prev
    if reset_history:
        editor.clear_history_session()


def import_graph_dict(
    editor: "NodeGraphEditor",
    data: Dict[str, Any],
    progress: GraphProgressCb = None,
    *,
    apply_session: bool = True,
) -> None:
    ver = data.get("format_version", 0)
    if ver != GRAPH_FORMAT_VERSION:
        raise ValueError(
            f"Версия формата {ver} не поддерживается (ожидается {GRAPH_FORMAT_VERSION})"
        )

    prev_restoring = editor._history_restoring
    editor._history_restoring = True
    try:
        clear_graph(editor, reset_history=False)

        view = data.get("view") or {}
        editor.zoom = float(view.get("zoom", 1.0))
        editor.zoom = float(np.clip(editor.zoom, editor.ZOOM_MIN, editor.ZOOM_MAX))
        editor.pan_x = float(view.get("pan_x", 0.0))
        editor.pan_y = float(view.get("pan_y", 0.0))

        br, bg, bb = _preview_background_from_graph_dict(data)
        editor.preview_background_rgb = (br, bg, bb)

        id_map: Dict[str, Node] = {}
        max_node_id_suffix = -1
        entries = data.get("nodes", [])
        n_entries = len(entries)
        tot_imp = max(1, n_entries)
        if progress:
            progress("load_progress_import", 0, tot_imp)
        done_imp = 0
        for entry in entries:
            old_id = entry["id"]
            type_name = entry["type"]
            name = entry.get("name")
            params = entry.get("params") or {}
            save_payload = entry.get("save")
            x = float(entry.get("x", 0.0))
            y = float(entry.get("y", 0.0))
            try:
                node = _create_node(type_name, params, name)
            except ValueError:
                # Узлы, которых больше нет в коде (например AlphaBrush),
                # просто пропускаем при загрузке старых графов.
                done_imp += 1
                if progress:
                    progress("load_progress_import", done_imp, tot_imp)
                continue
            # Важно для undo/redo и UX: сохраняем стабильные id из снимка графа,
            # иначе выделение/привязка к текущему узлу после восстановления теряются.
            if isinstance(old_id, str) and old_id:
                node.id = old_id
                try:
                    suff = int(old_id.rsplit("_", 1)[1])
                    if suff > max_node_id_suffix:
                        max_node_id_suffix = suff
                except Exception:
                    pass
            id_map[old_id] = node
            editor.add_node(node, x, y)
            loader = getattr(node, "load_save_payload", None)
            if callable(loader) and save_payload is not None:
                try:
                    loader(save_payload)
                except Exception:
                    pass
            done_imp += 1
            if progress:
                progress("load_progress_import", done_imp, tot_imp)

        if progress and n_entries == 0:
            progress("load_progress_import", 1, 1)

        for e in data.get("edges", []):
            src = id_map.get(e["from_id"])
            dst = id_map.get(e["to_id"])
            if src is None or dst is None:
                continue
            try:
                src.connect(dst, e["from_port"], e["to_port"])
            except ValueError:
                pass

        # Новые узлы после import должны получать уникальные id.
        if max_node_id_suffix >= 0:
            Node._next_id = max(int(getattr(Node, "_next_id", 0)), max_node_id_suffix + 1)

        editor.graph_notes = _normalize_graph_notes(data.get("notes"))

        valid_ids = {n.id for n in editor.engine.nodes}
        valid_note_ids = {str(n.get("id", "")) for n in editor.graph_notes if n.get("id")}
        editor.graph_groups = _normalize_graph_groups(
            data.get("groups"), valid_ids, valid_note_ids
        )

        editor.mark_worker_graph_dirty()
    finally:
        editor._history_restoring = prev_restoring
    if apply_session:
        sess = data.get("session")
        editor.restore_history_session(sess if isinstance(sess, dict) else None)


def merge_graph_dict(
    editor: "NodeGraphEditor", data: Dict[str, Any], progress: GraphProgressCb = None
) -> None:
    """
    Добавить узлы и рёбра из JSON к уже открытому графу (без смены вида и пути документа).
    Конфликтующие id из файла заменяются автогенерированными; позиции сдвигаются вправо от текущего графа.
    """
    editor.history_begin_batch()
    editor._checkpoint_before_mutation()
    try:
        _merge_graph_dict_impl(editor, data, progress=progress)
    finally:
        editor.history_end_batch()


def _merge_graph_dict_impl(
    editor: "NodeGraphEditor", data: Dict[str, Any], progress: GraphProgressCb = None
) -> None:
    ver = data.get("format_version", 0)
    if ver != GRAPH_FORMAT_VERSION:
        raise ValueError(
            f"Версия формата {ver} не поддерживается (ожидается {GRAPH_FORMAT_VERSION})"
        )

    margin = 100.0
    with editor.lock:
        occupied_ids = {n.id for n in editor.engine.nodes}
        pos_snap = dict(editor.positions)
    entries = list(data.get("nodes", []))
    if entries:
        import_min_x = min(float(e.get("x", 0.0)) for e in entries)
        if pos_snap:
            anchor_x = max(xy[0] for xy in pos_snap.values())
            ox = anchor_x + margin - import_min_x
        else:
            ox = 0.0
    else:
        ox = 0.0

    id_map: Dict[str, Node] = {}
    n_entries = len(entries)
    tot_imp = max(1, n_entries)
    if progress:
        progress("load_progress_import", 0, tot_imp)
    done_imp = 0
    for entry in entries:
        old_id = entry.get("id")
        if not isinstance(old_id, str) or not old_id:
            done_imp += 1
            if progress:
                progress("load_progress_import", done_imp, tot_imp)
            continue
        type_name = entry["type"]
        name = entry.get("name")
        params = entry.get("params") or {}
        save_payload = entry.get("save")
        x = float(entry.get("x", 0.0)) + ox
        y = float(entry.get("y", 0.0))
        try:
            node = _create_node(type_name, params, name)
        except ValueError:
            done_imp += 1
            if progress:
                progress("load_progress_import", done_imp, tot_imp)
            continue
        if old_id not in occupied_ids:
            node.id = old_id
            occupied_ids.add(old_id)
        else:
            occupied_ids.add(node.id)
        id_map[old_id] = node
        editor.add_node(node, x, y, record_undo=False)
        loader = getattr(node, "load_save_payload", None)
        if callable(loader) and save_payload is not None:
            try:
                loader(save_payload)
            except Exception:
                pass
        done_imp += 1
        if progress:
            progress("load_progress_import", done_imp, tot_imp)

    if progress and n_entries == 0:
        progress("load_progress_import", 1, 1)

    for e in data.get("edges", []):
        src = id_map.get(e["from_id"])
        dst = id_map.get(e["to_id"])
        if src is None or dst is None:
            continue
        try:
            src.connect(dst, e["from_port"], e["to_port"])
        except ValueError:
            pass

    max_suff = -1
    with editor.lock:
        for n in editor.engine.nodes:
            try:
                suff = int(n.id.rsplit("_", 1)[1])
                if suff > max_suff:
                    max_suff = suff
            except Exception:
                pass
    if max_suff >= 0:
        Node._next_id = max(int(getattr(Node, "_next_id", 0)), max_suff + 1)

    editor.selected_ids = {n.id for n in id_map.values()}
    editor._sync_selected_id()
    extra_notes = _normalize_graph_notes(data.get("notes"))
    note_file_to_new: Dict[str, str] = {}
    if extra_notes:
        occupied = {str(n.get("id", "")) for n in editor.graph_notes}
        for item in extra_notes:
            old_fid = str(item["id"])
            nid = old_fid
            if nid in occupied:
                nid = f"n_{uuid.uuid4().hex}"
            occupied.add(nid)
            note_file_to_new[old_fid] = nid
            editor.graph_notes.append(
                {
                    "id": nid,
                    "x": float(item["x"]) + ox,
                    "y": float(item["y"]),
                    "text": item["text"],
                    "width": float(item["width"]),
                }
            )

    extra_groups = _normalize_graph_groups(data.get("groups"))
    if extra_groups:
        occupied_g = {str(g.get("id", "")) for g in editor.graph_groups}
        for g in extra_groups:
            gid = str(g.get("id", ""))
            if gid in occupied_g:
                gid = f"g_{uuid.uuid4().hex}"
                g = {**g, "id": gid}
            occupied_g.add(gid)
            old_nids = [str(x) for x in g.get("node_ids", [])]
            new_nids = []
            for oid in old_nids:
                node = id_map.get(oid)
                if node is not None:
                    new_nids.append(node.id)
            old_notes = [str(x) for x in g.get("note_ids", [])]
            new_note_ids_m: List[str] = []
            for oid in old_notes:
                nn = note_file_to_new.get(oid)
                if nn:
                    new_note_ids_m.append(nn)
            if len(new_nids) < 1 and len(new_note_ids_m) < 1:
                continue
            g = {**g, "node_ids": new_nids, "note_ids": new_note_ids_m}
            editor.graph_groups.append(g)
    editor.mark_worker_graph_dirty()


def import_graph_into_project(
    editor: "NodeGraphEditor", path: str, progress: GraphProgressCb = None
) -> None:
    """Слияние графа из файла с текущим проектом; путь сохранённого проекта не меняется."""
    ap = os.path.normpath(os.path.abspath(path))
    if progress:
        progress("load_progress_read", 0, 0)
    with open(ap, encoding="utf-8") as f:
        data = json.load(f)
    merge_graph_dict(editor, data, progress=progress)
    record_recent_graph_path(ap)


def pick_import_graph_path(parent: Any = None) -> Optional[str]:
    """Только диалог выбора файла для импорта (без graph.json по умолчанию)."""
    return _pick_open_path(parent, title_key="dlg_import_graph")


def write_graph_payload_to_path(
    payload: Dict[str, Any], path: str, progress: GraphProgressCb = None
) -> None:
    """
    Записать уже собранный граф в JSON (атомарно: .tmp + replace).
    Папка создаётся при необходимости.
    """
    ap = os.path.normpath(os.path.abspath(path))
    parent_dir = os.path.dirname(ap)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    tmp = ap + ".tmp"
    # Без отступов: для графов с крупными base64-блоками indent=2 сильно увеличивает время и размер файла.
    if progress:
        progress("save_progress_write", 0, 0)
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(
            payload,
            f,
            ensure_ascii=False,
            separators=(",", ":"),
            default=_json_default,
        )
    os.replace(tmp, ap)
    if progress:
        progress("save_progress_write", 1, 1)


def save_graph_to_path(
    editor: "NodeGraphEditor", path: str, progress: GraphProgressCb = None
) -> None:
    payload = export_graph_dict(editor, progress=progress, include_session=True)
    ap = os.path.normpath(os.path.abspath(path))
    write_graph_payload_to_path(payload, ap, progress=progress)
    editor.graph_document_path = ap
    record_recent_graph_path(ap)


def load_graph_from_path(
    editor: "NodeGraphEditor", path: str, progress: GraphProgressCb = None
) -> None:
    ap = os.path.normpath(os.path.abspath(path))
    if progress:
        progress("load_progress_read", 0, 0)
    with open(ap, encoding="utf-8") as f:
        data = json.load(f)
    import_graph_dict(editor, data, progress=progress)
    editor.graph_document_path = ap
    record_recent_graph_path(ap)


def pick_save_graph_path(
    parent: Any = None, title_key: str = "dlg_save_graph_as"
) -> Optional[str]:
    """Диалог сохранения: вернуть путь или None при отмене."""
    return _pick_save_path(parent, title_key)


def _pick_save_path(
    parent: Any = None, title_key: str = "dlg_save_graph"
) -> Optional[str]:
    try:
        from PySide6.QtWidgets import QFileDialog

        from i18n import tr

        path, _ = QFileDialog.getSaveFileName(
            parent,
            tr(title_key),
            "",
            tr("file_dialog_filter"),
        )
        return path if path else None
    except Exception:
        return None


def _pick_open_path(
    parent: Any = None, title_key: str = "dlg_open_graph"
) -> Optional[str]:
    try:
        from PySide6.QtWidgets import QFileDialog

        from i18n import tr

        path, _ = QFileDialog.getOpenFileName(
            parent,
            tr(title_key),
            "",
            tr("file_dialog_filter"),
        )
        return path if path else None
    except Exception:
        return None


def save_graph_quick(
    editor: "NodeGraphEditor", parent: Any = None, progress: GraphProgressCb = None
) -> Optional[str]:
    """
    Сохранить без диалога, если известен graph_document_path; иначе — диалог «Сохранить как».
    """
    p = getattr(editor, "graph_document_path", None)
    if p and str(p).strip():
        ap = os.path.normpath(os.path.abspath(str(p)))
        save_graph_to_path(editor, ap, progress=progress)
        return ap
    return save_graph_save_as(editor, parent, progress=progress)


def save_graph_save_as(
    editor: "NodeGraphEditor", parent: Any = None, progress: GraphProgressCb = None
) -> Optional[str]:
    """Всегда показать диалог выбора файла; отмена — без сохранения."""
    path = _pick_save_path(parent, title_key="dlg_save_graph_as")
    if not path:
        return None
    save_graph_to_path(editor, path, progress=progress)
    return editor.graph_document_path


def pick_load_graph_path(parent: Any = None) -> Optional[str]:
    """Диалог открытия или graph.json по умолчанию; None если нечего открыть."""
    path = _pick_open_path(parent)
    if path:
        return path
    if os.path.isfile(DEFAULT_GRAPH_FILE):
        return os.path.abspath(DEFAULT_GRAPH_FILE)
    return None


def save_graph_interactive(
    editor: "NodeGraphEditor", parent: Any = None
) -> Optional[str]:
    """Совместимость: то же, что save_graph_quick."""
    return save_graph_quick(editor, parent)


def load_graph_interactive(
    editor: "NodeGraphEditor", parent: Any = None, progress: GraphProgressCb = None
) -> Optional[str]:
    path = pick_load_graph_path(parent)
    if not path:
        return None
    load_graph_from_path(editor, path, progress=progress)
    return path
