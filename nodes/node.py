# SPDX-License-Identifier: MIT
# Copyright (c) 2026 LaLuneDeIdees
# Full license text: LICENSE (repository root).

from collections import deque
from abc import ABC, abstractmethod
import time
from typing import Any, Callable, ClassVar, Deque, Dict, List, Optional, Set, Tuple
import threading
import traceback

from PySide6.QtCore import QThread


class _ProcessingEngineThread(QThread):
    """Фоновый цикл движка (раньше: threading.Thread(target=ProcessingEngine._run_loop))."""

    def __init__(self, engine: "ProcessingEngine") -> None:
        super().__init__()
        self._engine = engine

    def run(self) -> None:
        self._engine._run_loop()

class Node(ABC):
    """
    Абстрактный базовый класс для создания узлов потоковой обработки данных.
    
    Атрибуты:
        id (str): Уникальный идентификатор узла
        name (str): Человекочитаемое имя узла
        params (Dict[str, Any]): Параметры конфигурации узла
        input_ports (Set[str]): Множество входных портов
        output_ports (Set[str]): Множество выходных портов
        input_queues (Dict[str, Deque]): Очереди данных для входных портов
        output_connections (Dict[str, List[Tuple[Node, str]]]): Подключения выходных портов
        processed_count (int): Счетчик успешно обработанных элементов
        dropped_count (int): Счетчик отброшенных элементов (из-за переполнения)
    """
    _next_id = 0  # Счетчик для генерации уникальных ID
    graph_label_i18n_key: ClassVar[Optional[str]] = None
    
    def __init__(self, 
                 input_ports: List[str], 
                 output_ports: List[str],
                 queue_size: int = 1000,
                 name: Optional[str] = None):
        """
        Инициализация узла.
        
        Аргументы:
            input_ports: Список имен входных портов
            output_ports: Список имен выходных портов
            queue_size: Максимальный размер очереди для каждого порта
            name: Опциональное имя узла (генерируется автоматически если None)
        """
        self.id = f"{self.__class__.__name__}_{Node._next_id}"
        Node._next_id += 1
        self.name = name or self.id
        
        # Параметры конфигурации узла
        self.params: Dict[str, Any] = {}
        self.param_lock = threading.RLock()  # Блокировка для потокобезопасного доступа к параметрам
        
        # Инициализация портов
        self.input_ports: Set[str] = set(input_ports)
        self.output_ports: Set[str] = set(output_ports)
        
        # Инициализация очередей (FIFO) для входных портов
        self.input_queues: Dict[str, Deque] = {
            port: deque(maxlen=queue_size) for port in input_ports
        }
        
        self.queue_lock = threading.RLock()  # Блокировка для потокобезопасного доступа к очередям
        
        # Словарь подключений: {выходной_порт: [(целевой_узел, целевой_порт)]}
        self.output_connections: Dict[str, List[Tuple['Node', str]]] = {
            port: [] for port in output_ports
        }
        
        # Статистика обработки
        self.processed_count = 0
        self.dropped_count = 0

    def connect(self, target: 'Node', source_port: str, target_port: str):
        """
        Соединяет выходной порт текущего узла с входным портом целевого узла.
        
        Аргументы:
            target: Целевой узел для подключения
            source_port: Исходящий порт текущего узла
            target_port: Входящий порт целевого узла
            
        Выбрасывает:
            ValueError: При невалидных именах портов
        """
        if source_port not in self.output_ports:
            raise ValueError(f"Порт {source_port} не существует у источника")
        if target_port not in target.input_ports:
            raise ValueError(f"Порт {target_port} не существует у целевого узла")
        
        self.output_connections[source_port].append((target, target_port))

    def disconnect(self, source_port: str, target: Optional['Node'] = None, target_port: Optional[str] = None) -> int:
        """
        Удаляет соединения из указанного выходного порта.
        
        Аргументы:
            source_port: Исходящий порт текущего узла
            target: Опциональный целевой узел (фильтр)
            target_port: Опциональный целевой порт (фильтр)
            
        Возвращает:
            Количество удаленных соединений
            
        Выбрасывает:
            ValueError: При невалидном имени порта
        """
        if source_port not in self.output_ports:
            raise ValueError(f"Порт {source_port} не существует у источника")
        
        removed_count = 0
        connections = self.output_connections[source_port]
        
        if target is None:
            # Удалить все соединения для порта
            removed_count = len(connections)
            connections.clear()
        else:
            # Фильтрация соединений для удаления
            new_connections = []
            for conn in connections:
                conn_node, conn_port = conn
                
                match_target = (target == conn_node)
                match_port = (target_port is None or target_port == conn_port)
                
                if not (match_target and match_port):
                    new_connections.append(conn)
                else:
                    removed_count += 1
            
            self.output_connections[source_port] = new_connections
        
        return removed_count
    
    def set_param(self, name: str, value: Any):
        """Потокобезопасная установка параметра конфигурации."""
        with self.param_lock:
            self.params[name] = value
    
    def get_param(self, name: str, default: Any = None) -> Any:
        """Потокобезопасное получение значения параметра."""
        with self.param_lock:
            return self.params.get(name, default)
    
    def get_all_params(self) -> Dict[str, Any]:
        """Потокобезопасное получение копии всех параметров."""
        with self.param_lock:
            return self.params.copy()

    def get_param_choices(self, name: str) -> Optional[List[Any]]:
        """
        Опциональные варианты значений параметра для UI.

        Если возвращается список, ParamsEditor может отрисовать выпадающий список
        вместо свободного ввода текста.
        """
        return None

    def get_editor_hint(self) -> Optional[str]:
        """
        Краткая подсказка под заголовком панели параметров (формат данных, особенности узла).
        По умолчанию отсутствует.
        """
        return None

    def get_param_row_widget(self, name: str) -> Optional[str]:
        """
        Виджет строки параметра в ParamsEditor, например \"rgb\" для цвета.
        """
        return None

    def get_param_display_name(self, name: str) -> Optional[str]:
        """Подпись параметра в панели вместо имени ключа; None — показать ключ как есть."""
        return None

    def get_param_slider_range(self, name: str) -> Optional[Tuple[float, float]]:
        """Диапазон (min, max) для ползунка в ParamsEditor; None — обычное поле ввода."""
        return None

    def push_data(self, port: str, data: Any) -> bool:
        """
        Помещает данные во входную очередь указанного порта.
        
        Аргументы:
            port: Целевой входной порт
            data: Данные для обработки
            
        Возвращает:
            True - данные добавлены, False - очередь переполнена (данные отброшены)
            
        Выбрасывает:
            ValueError: При невалидном имени порта
        """
        if port not in self.input_ports:
            raise ValueError(f"Неизвестный входной порт: {port}")
        
        with self.queue_lock:
            if len(self.input_queues[port]) < self.input_queues[port].maxlen:
                self.input_queues[port].append(data)
                self._notify_new_data()  # Уведомление системы о новых данных
                return True
            else:
                self.dropped_count += 1
                return False

    def get_data(self, port: str) -> Any:
        """
        Извлекает данные из начала очереди указанного порта (FIFO).
        
        Возвращает:
            Данные или None если очередь пуста
        """
        if port not in self.input_ports:
            raise ValueError(f"Неизвестный входной порт: {port}")
        
        with self.queue_lock:
            q = self.input_queues[port]
            if not q:
                return None

            # Оптимизация: узлы, принимающие батчи точек, перед обработкой могут склеивать их в один батч.
            # Это снижает overhead от многократных циклов `while self.has_data("points")`.
            if port == "points":
                # Склеиваем совместимые батчи в один torch.Tensor (n, k); иначе — один элемент.
                from .tensor_compat import try_merge_points_queue_items

                items = list(q)
                if not items:
                    return None
                merged, ok = try_merge_points_queue_items(items)
                if ok:
                    q.clear()
                    return merged

            return q.popleft()

    def has_data(self, port: str) -> bool:
        """Проверяет наличие данных в указанном входном порту."""
        return len(self.input_queues[port]) > 0

    def send_data(self, port: str, data: Any):
        """
        Отправляет данные через указанный выходной порт 
        во все подключенные узлы.
        """
        if port not in self.output_ports:
            raise ValueError(f"Неизвестный выходной порт: {port}")
        
        # Отправка данных во все целевые узлы, подключенные к порту
        for target_node, target_port in self.output_connections.get(port, []):
            target_node.push_data(target_port, data)

    @abstractmethod
    def process(self):
        """
        Абстрактный метод обработки данных. 
        Должен быть реализован в дочерних классах.
        
        Логика работы:
        1. Извлечение данных из входных очередей
        2. Выполнение преобразований
        3. Отправка результатов через выходные порты
        4. Обновление счетчиков processed_count
        """
        pass
        

    def _notify_new_data(self):
        """
        Внутренний метод для уведомления системы о появлении новых данных.
        Может быть переопределен для реализации кастомной логики оповещений.
        """
        pass

    def __repr__(self):
        return f"<{self.__class__.__name__} '{self.name}' ID={self.id}>"
    
    def __setstate__(self, state):
        """Для корректной загрузки параметров при десериализации"""
        self.__dict__.update(state)
        # Инициализация блокировок после загрузки
        self.param_lock = threading.RLock()
        self.queue_lock = threading.RLock()


class ProcessingEngine:
    """
    Движок для управления и выполнения узлов обработки данных.
    
    Атрибуты:
        nodes (List[Node]): Зарегистрированные узлы обработки
        running (bool): Флаг активности движка
    """
    def __init__(self):
        self.nodes: List[Node] = []
        self.thread: Optional[QThread] = None
        self.running: bool = False
        # When paused, the event is cleared and the loop waits on it.
        self._resume_event = threading.Event()
        self._resume_event.set()
        self._stats_lock = threading.Lock()
        self._tick_history: deque[Tuple[float, float, int, int]] = deque()
        self._stats_history_horizon_s: float = 2.5
        self._stats_sink: Optional[Callable[[Dict[str, Any]], None]] = None

    def set_stats_sink(self, sink: Optional[Callable[[Dict[str, Any]], None]]) -> None:
        """Необязательный колбэк после каждого тика цикла (для IPC / отладки)."""
        self._stats_sink = sink

    def get_tick_peaks(self, window_s: float = 1.0) -> Tuple[float, int, int]:
        """
        Пики за последние window_s секунд: (макс. время тика, макс. число process() за тик,
        макс. сумма строк точек по батчам в очереди «points» перед этими вызовами).
        """
        now = time.monotonic()
        cut = now - float(window_s)
        max_ms = 0.0
        max_pk = 0
        max_pt = 0
        with self._stats_lock:
            for t, ms, pk, pt in self._tick_history:
                if t >= cut:
                    max_ms = max(max_ms, ms)
                    max_pk = max(max_pk, pk)
                    max_pt = max(max_pt, pt)
        return max_ms, max_pk, max_pt

    def add_node(self, node: Node):
        """Регистрирует узел в движке обработки."""
        self.nodes.append(node)
        
    def start(self):
        """Запускает поток обработки данных."""
        if self.running:
            return
            
        self.running = True
        self._resume_event.set()
        self.thread = _ProcessingEngineThread(self)
        self.thread.start()
        
    def pause(self) -> None:
        """Поставить двигатель на паузу (процессинг не выполняется)."""
        if not self.running:
            return
        self._resume_event.clear()

    def resume(self) -> None:
        """Возобновить двигатель после паузы."""
        if not self.running:
            return
        self._resume_event.set()

    def toggle_pause(self) -> None:
        if self.is_paused():
            self.resume()
        else:
            self.pause()

    def is_paused(self) -> bool:
        return not self._resume_event.is_set()

    def stop(self):
        """Останавливает поток обработки и дожидается завершения."""
        self.running = False
        # Unblock pause() waits so the thread can exit.
        self._resume_event.set()
        if self.thread is not None:
            self.thread.wait(1_000)
            self.thread = None
            
    def _run_loop(self):
        """
        Основной цикл обработки. Выполняется в отдельном потоке.
        
        Логика работы:
        1. Последовательно проверяет узлы на наличие данных
        2. Вызывает process() для узлов с данными
        3. При отсутствии данных делает короткую паузу
        4. Обрабатывает исключения в отдельных узлах
        """
        from nodes.tensor_compat import estimate_points_rows_from_queue_items

        while self.running:
            # If paused, block here until resume() or stop().
            self._resume_event.wait()
            if not self.running:
                break
            t0 = time.perf_counter()
            process_count = 0
            points_sum = 0
            processed_any = False  # Флаг обработки данных в текущей итерации

            for node in self.nodes:
                try:
                    # Проверяем наличие данных в любом из входных портов
                    input_ready = any(node.has_data(port) for port in node.input_ports)

                    if input_ready:
                        if "points" in node.input_ports and node.has_data("points"):
                            with node.queue_lock:
                                q = node.input_queues.get("points")
                                items = list(q) if q else []
                            points_sum += estimate_points_rows_from_queue_items(items)
                        process_count += 1
                        node.process()
                        processed_any = True
                except Exception as e:
                    # Печатаем полный traceback, чтобы было видно точную строку/файл.
                    # Это помогает диагностировать случаи вроде "The truth value of an array..."
                    tb = traceback.format_exc()
                    print(f"Ошибка обработки узла {node.id}: {str(e)}\n{tb}")
                    
                    # Предотвращаем вечный цикл повторных исключений.
                    # Если узел упал, пока во входной очереди оставались данные,
                    # движок будет продолжать дергать process() снова и снова.
                    # Это приводит к зависанию UI (из-за спама/CPU и удержания GIL).
                    # Поэтому для NumPy ambiguous-truth ошибок чистим входные очереди узла,
                    # чтобы дождаться следующих корректных данных.
                    msg = str(e).lower()
                    if "truth value of an array" in msg or "ambiguous" in msg:
                        try:
                            with node.queue_lock:
                                for q in node.input_queues.values():
                                    q.clear()
                        except Exception:
                            pass

            dt_ms = (time.perf_counter() - t0) * 1000.0
            now = time.monotonic()
            with self._stats_lock:
                self._tick_history.append((now, dt_ms, process_count, points_sum))
                horizon = self._stats_history_horizon_s
                while self._tick_history and now - self._tick_history[0][0] > horizon:
                    self._tick_history.popleft()
            sink = self._stats_sink
            if sink is not None:
                try:
                    sink(
                        {
                            "t": now,
                            "tick_ms": dt_ms,
                            "packets": process_count,
                            "points": points_sum,
                        }
                    )
                except Exception:
                    pass

            # Всегда уступаем GIL: без паузы при непрерывной обработке поток крутится
            # на 100% CPU и подвисает интерфейс (Python GIL).
            if not processed_any:
                threading.Event().wait(0.012)
            else:
                # Чуть дольше уступаем GIL UI-потоку (граф/превью), иначе tight-loop process() мешает Qt.
                threading.Event().wait(0.006)