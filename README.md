<!--
SPDX-License-Identifier: MIT
Copyright (c) 2026 LaLuneDeIdees
Full license text: see LICENSE in the repository root.
-->

# FractoSketch

**FractoSketch** is a desktop node-graph editor for experimenting with point clouds, transforms, and image-based feedback loops—built for expressive, iterative **fractal-style art** and generative imagery. Wire sources, math and affine nodes, histogram rendering, samplers, and saves together; watch the live preview as the graph runs.

<p align="center">
  <img src="fur_therapy.png" alt="FractoSketch — example output (fur therapy)" width="720">
</p>

<p align="center"><em>Example render produced with the graph editor (<code>fur_therapy.png</code>).</em></p>

---

## Features

- **Visual node graph** — Pan, zoom, connect ports, multi-select, copy/paste, and group nodes.
- **Live preview** — Canvas updates from the processing engine; configurable preview background.
- **Rich node set** — Gaussian and noise sources, timers and triggers, affine and math transforms, random routing, point-grid warp, histogram renderer, image merge/process/display, image-point sampler, alpha brush, and more.
- **Torch-backed numerics** — Many paths run on **PyTorch** (CPU/CUDA where available); compute device selectable from the app.
- **Undo / redo** — Graph edits with optional limits (stored with the graph when saved).
- **Persistence** — Save and load graphs as JSON (`format_version`ed); import/export workflows.
- **Internationalization** — **English** and **Russian** UI via **Settings → Language**.
- **Themes** — Dark, light, or follow the system palette.

## Requirements

- **Python** 3.10+ recommended (project tested in a 3.14 venv).
- **PySide6** (Qt widgets UI).
- **NumPy**.
- **PyTorch** (for tensor nodes and resampling).

Install dependencies in a virtual environment, for example:

```bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install PySide6 numpy torch
```

Adjust the `pip install` line if you use a CPU-only or CUDA-specific PyTorch wheel from [pytorch.org](https://pytorch.org).

## Run

From the repository root (the directory that contains `nodeEditorAi.py`):

```bash
python nodeEditorAi.py
```

On first launch, use **File → Open…** to load a sample graph such as `graph.json` or `fur.json` if present in the project.

## Documentation

- **English** node reference: `doc/nodes_en.tex` — build with `pdflatex` from the `doc/` folder.
- **Russian** guide: `doc/nodes_ru.tex` — same assets under `doc/figures/` (see `doc/figures/README.txt`).

## Repository layout (high level)

| Path | Role |
|------|------|
| `nodeEditorAi.py` | Application entry (`main`). |
| `node_editor_qt.py` | Qt shell: menus, graph view, preview, parameters. |
| `graph_io.py` | Graph JSON save/load and related helpers. |
| `nodes/` | Node implementations and tensor helpers. |
| `i18n.py` | UI strings (EN/RU). |
| `doc/` | LaTeX user guides and figure list. |

## Showcase image

Add your screenshot or artwork as **`fur_therapy.png`** next to this README so the centered image above resolves on GitHub and in local Markdown previews.

## License

This project is licensed under the **MIT License** — see the [`LICENSE`](LICENSE) file for the full text.
