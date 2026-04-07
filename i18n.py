# SPDX-License-Identifier: MIT
# Copyright (c) 2026 LaLuneDeIdees
# Full license text: LICENSE (repository root).

"""Строки интерфейса (EN / RU). Язык — в app_settings (ui_language)."""

from __future__ import annotations

from typing import Any, Dict

from app_settings import get_ui_language

STRINGS: Dict[str, Dict[str, str]] = {
    "window_title": {
        "en": "Node editor — Qt UI / ProcessingEngine",
        "ru": "Редактор узлов — Qt UI / ProcessingEngine",
    },
    "menu_file": {"en": "File", "ru": "Файл"},
    "menu_new_graph": {"en": "New graph", "ru": "Новый граф"},
    "menu_save": {"en": "Save", "ru": "Сохранить"},
    "menu_save_as": {"en": "Save As…", "ru": "Сохранить как…"},
    "menu_load": {"en": "Open…", "ru": "Загрузить…"},
    "menu_import_graph": {
        "en": "Import graph…",
        "ru": "Импорт графа…",
    },
    "menu_recent": {"en": "Open recent", "ru": "Недавно открытые"},
    "menu_quit": {"en": "Exit", "ru": "Выход"},
    "menu_view": {"en": "View", "ru": "Вид"},
    "menu_pause_engine": {
        "en": "Pause / resume engine",
        "ru": "Пауза / возобновить engine",
    },
    "menu_reset_graph_view": {"en": "Reset graph view", "ru": "Сбросить вид графа"},
    "menu_reset_preview": {"en": "Reset preview view", "ru": "Сбросить вид превью"},
    "menu_preview_background": {
        "en": "Preview background color…",
        "ru": "Цвет фона превью…",
    },
    "dlg_preview_background": {
        "en": "Preview background",
        "ru": "Фон превью",
    },
    "menu_clear_port_data": {
        "en": "Clear port data queues",
        "ru": "Очистить данные портов",
    },
    "menu_edit": {"en": "Edit", "ru": "Редактировать"},
    "menu_undo": {"en": "Undo", "ru": "Отменить"},
    "menu_redo": {"en": "Redo", "ru": "Повторить"},
    "menu_copy": {"en": "Copy selection", "ru": "Копировать выбранные"},
    "menu_cut": {"en": "Cut selection", "ru": "Вырезать выбранные"},
    "menu_paste": {"en": "Paste", "ru": "Вставить"},
    "menu_disconnect": {
        "en": "Disconnect all (selection)",
        "ru": "Disconnect all (выбранные)",
    },
    "menu_delete": {"en": "Delete selection", "ru": "Удалить выбранные"},
    "menu_settings": {"en": "Settings", "ru": "Настройки"},
    "menu_color_theme": {"en": "Color theme", "ru": "Цветовая тема"},
    "theme_dark": {"en": "Dark", "ru": "Тёмная"},
    "theme_light": {"en": "Light", "ru": "Светлая"},
    "theme_system": {"en": "Match system", "ru": "Как в системе"},
    "menu_language": {"en": "Language", "ru": "Язык"},
    "menu_compute_device": {"en": "Compute device", "ru": "Устройство вычислений"},
    "menu_undo_limits": {
        "en": "Undo history limits…",
        "ru": "Лимиты истории отмены…",
    },
    "undo_limits_dialog_title": {
        "en": "Undo history limits",
        "ru": "Ограничение истории отмены",
    },
    "undo_limits_hint": {
        "en": (
            "0 = no limit. Limits apply to the number of stored snapshots and their "
            "approximate serialized size. They are saved with the graph file (not in settings.json)."
        ),
        "ru": (
            "0 — без ограничения. Учитываются число снимков и примерный объём после сериализации. "
            "Лимиты и история сохраняются в файле графа (не в settings.json)."
        ),
    },
    "undo_limits_unlimited": {"en": "Unlimited", "ru": "Без ограничения"},
    "undo_limits_max_steps": {
        "en": "Max undo steps",
        "ru": "Макс. шагов отмены",
    },
    "undo_limits_max_steps_tip": {
        "en": "Maximum snapshots kept in the undo stack (oldest removed first). 0 = unlimited.",
        "ru": "Сколько снимков хранить в стеке отмены (самые старые удаляются). 0 — без лимита.",
    },
    "undo_limits_max_mb": {
        "en": "Max undo memory (MiB)",
        "ru": "Макс. память отмены (МиБ)",
    },
    "undo_limits_max_mb_tip": {
        "en": "Approximate total serialized size of undo snapshots; oldest removed first. 0 = unlimited.",
        "ru": "Ориентировочный суммарный размер снимков (JSON); сначала удаляются старые. 0 — без лимита.",
    },
    "compute_device_auto": {"en": "Auto", "ru": "Авто"},
    "compute_device_cpu": {"en": "CPU", "ru": "CPU"},
    "lang_en": {"en": "English", "ru": "English"},
    "lang_ru": {"en": "Russian", "ru": "Русский"},
    "menu_help": {"en": "Help", "ru": "Помощь"},
    "menu_hotkeys": {"en": "Keyboard shortcuts", "ru": "Горячие клавиши"},
    "menu_add_timer": {"en": "Add Timer", "ru": "Добавить Timer"},
    "menu_add_sample_trigger": {
        "en": "Add SampleOnTrigger",
        "ru": "Добавить SampleOnTrigger",
    },
    "menu_add_image_point_sampler": {
        "en": "Add image point sampler",
        "ru": "Добавить сэмплер точек по изображению",
    },
    "menu_add_noise_source": {
        "en": "Add noise source",
        "ru": "Добавить источник шума",
    },
    "node_graph_image_point_sampler": {
        "en": "Image source",
        "ru": "Источник изображения",
    },
    "node_graph_noise_source": {
        "en": "Noise source",
        "ru": "Источник шума",
    },
    "menu_add_affine": {"en": "Add Affine", "ru": "Добавить Affine"},
    "menu_add_identity": {"en": "Add Identity", "ru": "Добавить Identity"},
    "menu_add_router": {"en": "Add RandomRouter", "ru": "Добавить RandomRouter"},
    "menu_add_math": {"en": "Add Math", "ru": "Добавить Math"},
    "menu_add_hist": {"en": "Add Hist", "ru": "Добавить Hist"},
    "menu_add_alphabrush": {"en": "Add AlphaBrush", "ru": "Добавить AlphaBrush"},
    "menu_add_merge": {"en": "Add ImageMerge", "ru": "Добавить ImageMerge"},
    "menu_add_imgproc": {"en": "Add ImageProcess", "ru": "Добавить ImageProcess"},
    "menu_add_imgsave": {"en": "Add ImageSave", "ru": "Добавить ImageSave"},
    "menu_add_display": {"en": "Add Display", "ru": "Добавить Display"},
    "menu_add_point_warp": {"en": "Add PointWarp", "ru": "Добавить PointWarp"},
    "recent_empty": {"en": "No recent files", "ru": "Нет недавних файлов"},
    "recent_clear": {"en": "Clear list", "ru": "Очистить список"},
    "msg_file_not_found_title": {"en": "File not found", "ru": "Файл не найден"},
    "msg_file_not_found_body": {
        "en": "Could not open:\n{path}",
        "ru": "Не удалось открыть:\n{path}",
    },
    "help_body": {
        "en": (
            "Selection: click node; Ctrl/⌘ — toggle; Shift — add; "
            "marquee on empty space (with modifier — add to selection).\n"
            "Del — delete selection | C — disconnect all selected\n"
            "Ctrl+Z / Ctrl+Y — undo / redo\n"
            "Ctrl+C / Ctrl+X / Ctrl+V — copy / cut / paste\n"
            "T/G/A/I/R/M/H/B/P/D — add nodes (focus on graph)\n"
            "Preview: Shift — rotate gizmo, Ctrl — scale\n"
            "Wheel — zoom | MMB — pan\n"
            "Ctrl+S — save, Ctrl+Shift+S — save as | Ctrl+O / Ctrl+N / Ctrl+Shift+O — file / import\n"
            "Env FRACTALPAINTER_ENGINE_SUBPROCESS=1 — run engine in a separate process "
            "(default: single process with UI)."
        ),
        "ru": (
            "Выделение: клик по узлу; Ctrl/⌘ — вкл/выкл; Shift — добавить; "
            "рамка на пустом месте (с модификатором — добавить к выделению).\n"
            "Del — удалить выбранные | C — снять связи у всех выбранных\n"
            "Ctrl+Z / Ctrl+Y — отменить / повторить\n"
            "Ctrl+С / Ctrl+X / Ctrl+V — копировать / вырезать / вставить\n"
            "T/G/A/I/R/M/H/B/P/D — добавить узлы (фокус на графе)\n"
            "Превью: Shift — поворот гизмо, Ctrl — масштаб\n"
            "Колёсико — масштаб | СКМ — панорама\n"
            "Ctrl+S — сохранить, Ctrl+Shift+S — сохранить как | Ctrl+O / Ctrl+N / Ctrl+Shift+O — файл / импорт\n"
            "Переменная FRACTALPAINTER_ENGINE_SUBPROCESS=1 — вынести движок в отдельный процесс "
            "(по умолчанию один процесс с UI)."
        ),
    },
    "ctx_copy": {"en": "Copy", "ru": "Копировать"},
    "ctx_cut": {"en": "Cut", "ru": "Вырезать"},
    "ctx_paste": {"en": "Paste", "ru": "Вставить"},
    "ctx_delete_connections": {"en": "Delete connection", "ru": "Удалить соединение"},
    "ctx_delete_connections_n": {
        "en": "Delete connections ({n})",
        "ru": "Удалить соединения ({n})",
    },
    "ctx_delete_many": {"en": "Delete selection", "ru": "Удалить выбранные"},
    "ctx_delete_node": {"en": "Delete node", "ru": "Удалить узел"},
    "ctx_disconnect_all": {"en": "Disconnect all", "ru": "Снять все связи"},
    "ctx_disconnect_all_n": {
        "en": "Disconnect all ({n})",
        "ru": "Снять все связи ({n})",
    },
    "ctx_add_timer": {"en": "Add Timer", "ru": "Добавить Timer"},
    "ctx_add_sample_trigger": {
        "en": "Add SampleOnTrigger",
        "ru": "Добавить SampleOnTrigger",
    },
    "ctx_add_image_point_sampler": {
        "en": "Add image point sampler",
        "ru": "Добавить сэмплер точек по изображению",
    },
    "ctx_add_noise_source": {
        "en": "Add noise source",
        "ru": "Добавить источник шума",
    },
    "ctx_add_affine": {"en": "Add Affine", "ru": "Добавить Affine"},
    "ctx_add_identity": {"en": "Add Identity", "ru": "Добавить Identity"},
    "ctx_add_router": {"en": "Add RandomRouter", "ru": "Добавить RandomRouter"},
    "ctx_add_math": {"en": "Add Math", "ru": "Добавить Math"},
    "ctx_add_hist": {"en": "Add Hist", "ru": "Добавить Hist"},
    "ctx_add_merge": {"en": "Add ImageMerge", "ru": "Добавить ImageMerge"},
    "ctx_add_imgproc": {"en": "Add ImageProcess", "ru": "Добавить ImageProcess"},
    "ctx_add_imgsave": {"en": "Add ImageSave", "ru": "Добавить ImageSave"},
    "ctx_add_display": {"en": "Add Display", "ru": "Добавить Display"},
    "ctx_add_alphabrush": {"en": "Add AlphaBrush", "ru": "Добавить AlphaBrush"},
    "ctx_add_point_warp": {"en": "Add PointWarp", "ru": "Добавить PointWarp"},
    "ctx_add_affine_here": {"en": "Add Affine here", "ru": "Добавить Affine сюда"},
    "ctx_add_hist_here": {"en": "Add Hist here", "ru": "Добавить Hist сюда"},
    "ctx_add_merge_here": {
        "en": "Add ImageMerge here",
        "ru": "Добавить ImageMerge сюда",
    },
    "ctx_add_imgproc_here": {
        "en": "Add ImageProcess here",
        "ru": "Добавить ImageProcess сюда",
    },
    "ctx_add_imgsave_here": {
        "en": "Add ImageSave here",
        "ru": "Добавить ImageSave сюда",
    },
    "ctx_add_display_here": {"en": "Add Display here", "ru": "Добавить Display сюда"},
    "ctx_add_alphabrush_here": {
        "en": "Add AlphaBrush here",
        "ru": "Добавить AlphaBrush сюда",
    },
    "ctx_add_point_warp_here": {
        "en": "Add PointWarp here",
        "ru": "Добавить PointWarp сюда",
    },
    "ctx_affine_random_params": {
        "en": "Random parameters (affine & math mode)",
        "ru": "Случайные параметры (affine и режим Math)",
    },
    "dlg_save_graph": {"en": "Save graph", "ru": "Сохранить граф"},
    "dlg_save_graph_as": {"en": "Save graph as", "ru": "Сохранить граф как"},
    "save_progress_title": {"en": "Saving graph", "ru": "Сохранение графа"},
    "save_progress_export": {
        "en": "Preparing data…",
        "ru": "Подготовка данных…",
    },
    "save_progress_write": {
        "en": "Writing file…",
        "ru": "Запись в файл…",
    },
    "load_progress_title": {"en": "Loading graph", "ru": "Загрузка графа"},
    "load_progress_read": {"en": "Reading file…", "ru": "Чтение файла…"},
    "load_progress_import": {"en": "Building graph…", "ru": "Сборка графа…"},
    "status_engine_line_running": {"en": "Engine: running", "ru": "Движок: работает"},
    "status_engine_line_paused": {"en": "Engine: paused", "ru": "Движок: пауза"},
    "status_engine_line_stopped": {"en": "Engine: stopped", "ru": "Движок: остановлен"},
    "status_engine_line_running_subprocess": {
        "en": "Engine: running (subprocess)",
        "ru": "Движок: работает (отдельный процесс)",
    },
    "status_engine_line_paused_subprocess": {
        "en": "Engine: paused (subprocess)",
        "ru": "Движок: пауза (отдельный процесс)",
    },
    "status_engine_subprocess_dead": {
        "en": "Engine: subprocess not running",
        "ru": "Движок: дочерний процесс не запущен",
    },
    "status_bar_stats": {
        "en": "Peak 1s — tick: {ms:.2f} ms | process calls/tick: {packets} | point rows (queued): {points}",
        "ru": "Пик за 1 с — тик: {ms:.2f} мс | вызовов process/тик: {packets} | строк точек (в очереди): {points}",
    },
    "save_error_title": {"en": "Save failed", "ru": "Ошибка сохранения"},
    "load_error_title": {"en": "Open failed", "ru": "Ошибка загрузки"},
    "save_busy_title": {"en": "Please wait", "ru": "Подождите"},
    "save_busy_message": {
        "en": "Another save operation is already in progress.",
        "ru": "Уже выполняется сохранение.",
    },
    "dlg_open_graph": {"en": "Open graph", "ru": "Открыть граф"},
    "dlg_import_graph": {"en": "Import graph", "ru": "Импорт графа"},
    "import_progress_title": {
        "en": "Importing graph",
        "ru": "Импорт графа",
    },
    "file_dialog_filter": {
        "en": "Graph JSON (*.json);;All files (*.*)",
        "ru": "JSON графа (*.json);;Все файлы (*.*)",
    },
    "params_title": {"en": "Parameters", "ru": "Параметры"},
    "params_select_node": {
        "en": "Select a node on the graph.",
        "ru": "Выберите узел на графе.",
    },
    "params_color_button": {"en": "Color", "ru": "Цвет"},
    "params_eyedropper_button": {"en": "Eyedropper", "ru": "Пипетка"},
    "params_choose_color_tooltip": {"en": "Choose color", "ru": "Выбрать цвет"},
    "params_choose_color_dialog_title": {"en": "Choose color", "ru": "Выберите цвет"},
    "params_pick_from_preview_tooltip": {
        "en": "Pick color from preview (LMB pick, RMB/Esc cancel)",
        "ru": "Взять цвет из preview (ЛКМ — выбрать, ПКМ/Esc — отмена)",
    },
    "params_choose_file_tooltip": {"en": "Choose file", "ru": "Выбрать файл"},
    "params_choose_file_title": {"en": "Choose file path", "ru": "Выбрать путь файла"},
    "params_choose_file_filter": {
        "en": "Images (*.png *.jpg *.jpeg *.bmp *.tiff *.webp);;All files (*.*)",
        "ru": "Изображения (*.png *.jpg *.jpeg *.bmp *.tiff *.webp);;Все файлы (*.*)",
    },
    "node_noise_param_batch_size": {"en": "batch size", "ru": "размер батча"},
    "node_noise_hint": {
        "en": "Noise source: noise in x,y by selected distribution, remaining channels are white (255).",
        "ru": "Источник шума: x,y — по выбранному распределению; остальное — белый (255).",
    },
    "node_noise_param_k": {"en": "point dimension k", "ru": "размерность точки k"},
    "node_noise_param_distribution": {"en": "noise type", "ru": "тип шума"},
    "node_noise_param_mu": {"en": "mu (center / mean)", "ru": "μ (центр / среднее)"},
    "node_noise_param_sigma": {"en": "sigma (scale / half-width)", "ru": "σ (масштаб / полуширина)"},
    "node_noise_choice_normal": {"en": "normal distribution", "ru": "нормальное распределение"},
    "node_noise_choice_uniform": {"en": "uniform distribution", "ru": "равномерное распределение"},
    "node_img_sampler_hint": {
        "en": "Input «image»: values = alpha/weight for pixel distribution (denser where brighter); rgb = color. File: PNG RGBA uses alpha the same way. x,y map to image plane; output on trigger.",
        "ru": "Вход «image»: values — альфа/вес распределения по пикселям (чаще точки там, где ярче), rgb — цвет. Файл RGBA — альфа так же. Координаты x,y привязаны к сетке кадра; выход по trigger.",
    },
    "node_img_sampler_param_path": {"en": "file path", "ru": "путь файла"},
    "node_img_sampler_param_prefer_file": {
        "en": "file only (ignore input image)",
        "ru": "только файл (игнорировать вход image)",
    },
    "node_img_sampler_param_batch_size": {"en": "batch size", "ru": "размер батча"},
    "node_img_sampler_param_k": {"en": "point dimension k", "ru": "размерность точки k"},
    "node_img_sampler_param_x_range": {"en": "x range", "ru": "диапазон x"},
    "node_img_sampler_param_y_range": {"en": "y range", "ru": "диапазон y"},
    "node_timer_hint": {
        "en": "active=True: periodic emit with frequency (k pulses per tick). active=False: send_once emits k pulses once.",
        "ru": "active=True: периодическая отправка по frequency (k импульсов за тик). active=False: send_once выпускает k импульсов один раз.",
    },
    "node_timer_param_frequency": {"en": "frequency (Hz)", "ru": "частота (Гц)"},
    "node_timer_param_k": {"en": "pulses per tick", "ru": "импульсов за тик"},
    "node_timer_param_send_once": {"en": "send once", "ru": "отправить один раз"},
    "node_timer_param_active": {"en": "active", "ru": "активен"},
    "node_affine_param_tint_color": {"en": "tint color", "ru": "цвет подмеса"},
    "node_affine_param_color_mix": {"en": "tint amount", "ru": "сила подмеса"},
    "node_affine_hint": {
        "en": "Point batch transform: affine x,y transform; when RGB exists, tint_color is mixed with color_mix.",
        "ru": "Батч точек: аффинное преобразование x,y; при наличии RGB подмешивает tint_color (color_mix).",
    },
    "node_router_hint": {
        "en": "input -> random output out0…out{n-1}. n_outputs sets number of outputs (1–{n}); shrinking removes extra links.",
        "ru": "Вход input; случайный выход out0…out{n-1}. n_outputs — число выходов (1–{n}); при уменьшении связи с лишних выходов удаляются.",
    },
    "node_router_param_n_outputs": {"en": "output count", "ru": "число выходов"},
    "node_img_save_hint": {
        "en": "Saves incoming image to file when save_once is set, then resets the flag.",
        "ru": "Сохраняет входное изображение в файл при установленном save_once, затем сбрасывает флаг.",
    },
    "node_img_save_param_path": {"en": "file path", "ru": "путь файла"},
    "node_img_save_param_save_once": {"en": "save once", "ru": "сохранить один раз"},
    "node_img_save_param_format": {"en": "format", "ru": "формат"},
    "node_img_save_param_include_alpha": {"en": "include alpha", "ru": "включить alpha"},
    "node_img_save_param_flatten_alpha": {
        "en": "flatten alpha on background",
        "ru": "свести alpha на фон",
    },
    "node_img_save_param_background_rgb": {"en": "background color", "ru": "цвет фона"},
    "node_img_save_param_jpeg_quality": {"en": "jpeg quality", "ru": "качество jpeg"},
    "node_img_save_param_png_compress": {"en": "png compression", "ru": "сжатие png"},
    "node_img_save_choice_auto": {"en": "auto (by extension)", "ru": "auto (по расширению)"},
    "node_img_proc_hint": {
        "en": "Input/output: BoundGrayscaleImage. Sliders: brightness, contrast, saturation, gamma, sharpness, soft light.",
        "ru": "Вход/выход: BoundGrayscaleImage. Ползунки: яркость, контраст, насыщенность, гамма, резкость, soft light.",
    },
    "node_img_proc_param_brightness": {"en": "brightness", "ru": "яркость"},
    "node_img_proc_param_contrast": {"en": "contrast", "ru": "контраст"},
    "node_img_proc_param_saturation": {"en": "saturation", "ru": "насыщенность"},
    "node_img_proc_param_gamma": {"en": "gamma", "ru": "гамма"},
    "node_img_proc_param_sharpness": {"en": "sharpness", "ru": "резкость"},
    "node_math_hint": {
        "en": "Math transform for x,y coordinates.",
        "ru": "Математические преобразования для координат x,y.",
    },
    "node_math_param_mode": {"en": "mode", "ru": "режим"},
    "node_math_param_eps": {"en": "eps", "ru": "eps"},
    "node_math_param_tx": {"en": "tx", "ru": "tx"},
    "node_math_param_ty": {"en": "ty", "ru": "ty"},
    "node_math_mode_identity": {"en": "identity", "ru": "identity"},
    "node_math_mode_translate": {
        "en": "translate (x+tx, y+ty)",
        "ru": "сдвиг (x+tx, y+ty)",
    },
    "node_math_mode_neg": {"en": "negate (-x)", "ru": "инверсия знака (-x)"},
    "node_math_mode_inv": {"en": "inversion", "ru": "inversion"},
    "node_math_mode_sph": {"en": "spherical (x/rho^3)", "ru": "сферическая (x/rho³)"},
    "node_math_mode_swirl": {"en": "swirl", "ru": "завихрение"},
    "node_math_mode_horseshoe": {"en": "horseshoe", "ru": "подкова"},
    "node_math_mode_polar": {"en": "polar (theta/pi, rho-1)", "ru": "полярные (θ/π, ρ−1)"},
    "node_math_mode_handkerchief": {"en": "handkerchief", "ru": "платок"},
    "node_math_mode_heart": {"en": "heart", "ru": "сердце"},
    "node_math_mode_disc": {"en": "disc", "ru": "диск"},
    "node_math_mode_spiral": {"en": "spiral", "ru": "спираль"},
    "node_math_mode_hyperbolic": {"en": "hyperbolic", "ru": "гиперболическая"},
    "node_math_mode_diamond": {"en": "diamond", "ru": "ромб"},
    "node_math_mode_julia": {"en": "julia", "ru": "julia"},
    "node_math_mode_ex": {"en": "ex", "ru": "ex"},
    "node_math_mode_sinusoidal": {"en": "sinusoidal", "ru": "синусоидальная"},
    "node_math_mode_bent": {"en": "bent", "ru": "bent"},
    "node_math_mode_fisheye": {"en": "fisheye", "ru": "fisheye"},
    "node_math_mode_eyefish": {"en": "eyefish", "ru": "eyefish"},
    "node_math_mode_bubble": {"en": "bubble", "ru": "пузырь"},
    "node_math_mode_cylinder": {"en": "cylinder", "ru": "цилиндр"},
    "node_math_mode_exponential": {
        "en": "exponential (flame)",
        "ru": "exponential (flame)",
    },
    "node_math_mode_power": {"en": "power", "ru": "power"},
    "node_math_mode_cosine_map": {
        "en": "cosine (flame)",
        "ru": "cosine (flame)",
    },
    "node_math_mode_tangent": {"en": "tangent", "ru": "tangent"},
    "node_math_mode_secant2": {"en": "secant2", "ru": "secant2"},
    "node_math_mode_cross": {"en": "cross", "ru": "cross"},
    "node_math_mode_butterfly": {"en": "butterfly", "ru": "бабочка"},
    "node_math_mode_elliptic": {"en": "elliptic", "ru": "эллиптическая"},
    "node_math_mode_edisc": {"en": "edisc", "ru": "edisc"},
    "node_math_mode_foci": {"en": "foci", "ru": "foci"},
    "node_math_mode_loonie": {"en": "loonie", "ru": "loonie"},
    "node_math_mode_polar2": {"en": "polar2", "ru": "polar2"},
    "node_math_mode_scry": {"en": "scry", "ru": "scry"},
    "node_math_mode_abs": {"en": "abs", "ru": "abs"},
    "node_math_mode_square": {"en": "square (x^2)", "ru": "square (x^2)"},
    "node_math_mode_sqrt": {"en": "sqrt(abs(x))", "ru": "sqrt(abs(x))"},
    "node_math_mode_sin": {"en": "sin(x)", "ru": "sin(x)"},
    "node_math_mode_cos": {"en": "cos(x)", "ru": "cos(x)"},
    "node_math_mode_tanh": {"en": "tanh(x)", "ru": "tanh(x)"},
    "node_math_mode_exp": {"en": "exp(x)", "ru": "exp(x)"},
    "node_math_mode_log": {"en": "log(abs(x)+eps)", "ru": "log(abs(x)+eps)"},
    "node_math_mode_recip": {"en": "1/(x+eps)", "ru": "1/(x+eps)"},
    "node_math_mode_floor": {"en": "floor(x)", "ru": "floor(x)"},
    "node_math_mode_ceil": {"en": "ceil(x)", "ru": "ceil(x)"},
    "node_math_mode_fract": {"en": "fract(x)", "ru": "fract(x)"},
    "node_hist_hint": {
        "en": "Histogram renderer for point batches (x,y plus optional RGB).",
        "ru": "Гистограмма для батчей точек (x,y и при наличии RGB).",
    },
    "node_warp_hint": {
        "en": "Editable point warp grid. brush_type: stroke or attract/repel to cursor. LMB attracts, RMB repels.",
        "ru": "PointGridDeform: редактируемая сетка деформации для точек. Тип кисти: stroke или притяжение/отталкивание к курсору. ЛКМ — притяжение, ПКМ — отталкивание.",
    },
    "node_warp_param_x_range": {"en": "x range", "ru": "диапазон x"},
    "node_warp_param_y_range": {"en": "y range", "ru": "диапазон y"},
    "node_warp_param_x_bins": {"en": "x nodes", "ru": "узлы по x"},
    "node_warp_param_y_bins": {"en": "y nodes", "ru": "узлы по y"},
    "node_warp_param_brush_radius": {"en": "brush radius", "ru": "радиус кисти"},
    "node_warp_param_brush_strength": {"en": "brush strength", "ru": "сила кисти"},
    "node_warp_param_brush_type": {"en": "brush type", "ru": "тип кисти"},
    "node_warp_choice_stroke": {"en": "stroke", "ru": "stroke"},
    "node_warp_choice_attract_repel": {"en": "attract/repel to cursor", "ru": "притяж./отталк. к курсору"},
    "node_merge_hint": {
        "en": "Inputs: image_a (bottom), image_b (top). Grid x/y ranges and bins. Affine params a..ty for each layer.",
        "ru": "Входы: image_a (низ), image_b (верх). Сетка: x_range, y_range, x_bins, y_bins. Аффинность слоя k=0,1: a{k}..ty{k}.",
    },
    "node_merge_param_x_range": {"en": "x range", "ru": "диапазон X"},
    "node_merge_param_y_range": {"en": "y range", "ru": "диапазон Y"},
    "node_merge_param_x_bins": {"en": "x bins", "ru": "bins X"},
    "node_merge_param_y_bins": {"en": "y bins", "ru": "bins Y"},
    "node_merge_param_a0": {"en": "a (layer A)", "ru": "a (слой A)"},
    "node_merge_param_b0": {"en": "b (layer A)", "ru": "b (слой A)"},
    "node_merge_param_c0": {"en": "c (layer A)", "ru": "c (слой A)"},
    "node_merge_param_d0": {"en": "d (layer A)", "ru": "d (слой A)"},
    "node_merge_param_tx0": {"en": "tx (layer A)", "ru": "tx (слой A)"},
    "node_merge_param_ty0": {"en": "ty (layer A)", "ru": "ty (слой A)"},
    "node_merge_param_a1": {"en": "a (layer B)", "ru": "a (слой B)"},
    "node_merge_param_b1": {"en": "b (layer B)", "ru": "b (слой B)"},
    "node_merge_param_c1": {"en": "c (layer B)", "ru": "c (слой B)"},
    "node_merge_param_d1": {"en": "d (layer B)", "ru": "d (слой B)"},
    "node_merge_param_tx1": {"en": "tx (layer B)", "ru": "tx (слой B)"},
    "node_merge_param_ty1": {"en": "ty (layer B)", "ru": "ty (слой B)"},
    "node_sample_trigger_hint": {
        "en": "Stores last input and emits it for each trigger.",
        "ru": "Запоминает последний input и выдаёт его на каждый trigger.",
    },
    "node_display_hint": {
        "en": "In preview: select node and drag O (move), X and Y (basis) to place frame in world space.",
        "ru": "В превью: выделите узел и тяните O (сдвиг), X и Y (базис) — аффинное положение кадра в мире.",
    },
    "node_alpha_brush_hint": {
        "en": "Alpha brush keeps a delta buffer (-1..1) on x/y range and bins. LMB decreases alpha, RMB increases alpha.",
        "ru": "AlphaChannelBrush: хранит delta буфер (-1..1) на сетке x_range/y_range × x_bins/y_bins. ЛКМ уменьшает alpha, ПКМ увеличивает.",
    },
    "node_alpha_brush_choice_linear": {"en": "linear", "ru": "линейный"},
    "node_alpha_brush_choice_smooth": {"en": "smooth", "ru": "плавный"},
    "graph_help_1": {
        "en": "T — Timer | G — Noise source | A — Affine | I — Identity | R — RandomRouter | M — Math | H — Hist | B — ImageMerge | P — ImageProcess | D — Display",
        "ru": "T — Timer | G — источник шума | A — Affine | I — Identity | R — RandomRouter | M — Math | H — Hist | B — ImageMerge | P — ImageProcess | D — Display",
    },
    "graph_help_2": {
        "en": "LMB — nodes/wires; Ctrl/⌘+LMB — toggle in selection; Shift+LMB — add; marquee on empty",
        "ru": "ЛКМ — узлы/провода | Ctrl/⌘+ЛКМ — вкл/выкл в выбор | Shift+ЛКМ — добавить | рамка на пустом месте",
    },
    "graph_help_3": {
        "en": "RMB on graph — context menu; top bar — quick actions",
        "ru": "ПКМ в графе — контекстное меню, верхняя панель — быстрые кнопки",
    },
    "graph_help_4": {
        "en": "Drag vertical splitters between panels to resize",
        "ru": "Тяните вертикальные разделители между панелями для изменения ширин",
    },
    "graph_help_5": {
        "en": "Preview: Affine/Display — O/X/Y; X/Y: Shift — rotate around O, Ctrl — scale",
        "ru": "В превью: Affine/Display — O/X/Y; у X/Y: Shift — поворот вокруг O, Ctrl — масштаб",
    },
    "graph_help_6": {
        "en": "Hist — frame; ImageMerge — frame and two gizmos (same modifiers on X/Y)",
        "ru": "Hist — рамка; ImageMerge — рамка и два гизмо (те же модификаторы на X/Y)",
    },
    "graph_help_7": {
        "en": "Del — delete selection | C — disconnect all selected | Esc — cancel wire",
        "ru": "Del — удалить выделенные | C — снять связи со всех выделенных | Esc — отменить провод",
    },
    "graph_help_8": {
        "en": "Ctrl+S — save | Ctrl+Shift+S — save as | Ctrl+O — open | Ctrl+N — new graph",
        "ru": "Ctrl+S — сохранить | Ctrl+Shift+S — сохранить как | Ctrl+O — открыть | Ctrl+N — новый граф",
    },
    "graph_help_9": {
        "en": "Notes: RMB — add/edit/delete | double-click — text | drag — move | selected — right edge — width | with nodes+notes selected, drag any — move all",
        "ru": "Заметки: ПКМ | двойной щелчок — текст | перетаскивание | выделенной — правый край — ширина | узлы+заметки в выделении — тяните любой объект, двигаются все",
    },
    "graph_help_10": {
        "en": "Groups (UI only): can include notes | draw order — group layer above outside nodes | Edit / RMB — group selection | drag header or collapsed box | double-click — collapse | Del — ungroup",
        "ru": "Группы (только UI): можно включать заметки | слой группы поверх чужих узлов | Правка/ПКМ — сгруппировать | тяните заголовок или свёрнутый блок | двойной щелчок — свернуть | Del — разгруппировать",
    },
    "menu_graph_group_selection": {
        "en": "Group selection (nodes / notes)",
        "ru": "Сгруппировать выделенное (узлы / заметки)",
    },
    "menu_graph_ungroup": {
        "en": "Ungroup",
        "ru": "Разгруппировать",
    },
    "menu_graph_toggle_collapsed": {
        "en": "Toggle group collapsed",
        "ru": "Свернуть/развернуть группу",
    },
    "ctx_graph_group_nodes": {
        "en": "Group selection (nodes / notes)",
        "ru": "Сгруппировать выделенное (узлы / заметки)",
    },
    "ctx_graph_rename": {
        "en": "Rename group",
        "ru": "Переименовать группу",
    },
    "ctx_graph_rename_prompt": {
        "en": "Group title:",
        "ru": "Название группы:",
    },
    "ctx_graph_toggle_collapsed": {
        "en": "Collapse / expand",
        "ru": "Свернуть / развернуть",
    },
    "ctx_graph_ungroup": {
        "en": "Ungroup",
        "ru": "Разгруппировать",
    },
    "ctx_add_graph_note_here": {
        "en": "Add text note here…",
        "ru": "Добавить текстовую заметку здесь…",
    },
    "ctx_edit_graph_note": {
        "en": "Edit note…",
        "ru": "Изменить заметку…",
    },
    "ctx_delete_graph_note": {
        "en": "Delete note",
        "ru": "Удалить заметку",
    },
    "graph_note_dialog_new": {
        "en": "New note",
        "ru": "Новая заметка",
    },
    "graph_note_dialog_edit": {
        "en": "Edit note",
        "ru": "Редактирование заметки",
    },
}


def graph_node_display_title(node: Any) -> str:
    key = getattr(type(node), "graph_label_i18n_key", None)
    if key:
        return tr(str(key))
    return type(node).__name__


def tr(key: str, **kwargs: Any) -> str:
    lang = get_ui_language()
    row = STRINGS.get(key)
    if not row:
        return key
    s = row.get(lang) or row.get("en") or key
    if kwargs:
        try:
            return s.format(**kwargs)
        except (KeyError, ValueError):
            return s
    return s
