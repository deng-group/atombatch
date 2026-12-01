"""Run many ASE tasks and batch their energy and force requests per model."""

import threading
import time
import weakref
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from ase.calculators.calculator import Calculator, all_changes, equal

from .backends import SOURCE_KEY, Source, as_backend

_REQUIRED = ("energy", "forces")
# Default number of model calls kept in Scheduler.batch_log (about 7 MB).
BATCH_LOG_SIZE = 100_000
# How often an idle run(until=...) checks whether it should stop (seconds).
_IDLE_POLL = 0.05
# Properties every backend returns or derives; others are requested explicitly.
_STANDARD = frozenset(("energy", "free_energy", "energies", "forces", "stress"))
# Atoms.info entries that Symmetrix reads as graph-level model inputs
# (MACE-POLAR-1 charge, spin, Fermi level, and external field).
GRAPH_INPUT_INFO = ("total_charge", "total_spin", "fermi_level", "electric_field")


@dataclass
class TaskResult:
    """Outcome of one task: its return value, or the exception it raised."""

    name: str
    value: Any = None
    error: BaseException | None = None

    @property
    def ok(self):
        return self.error is None


@dataclass
class _Request:
    model: str
    atoms: Any
    properties: tuple
    result: dict | None = None
    error: BaseException | None = None


@dataclass
class _Call:
    """Requests one task thread waits on together."""

    requests: list
    event: threading.Event = field(default_factory=threading.Event)


class BatchCalculator(Calculator):
    """ASE calculator whose evaluations are batched by a :class:`Scheduler`.

    Each instance belongs to one task and one model. ``calculate`` submits a
    request and blocks the task's thread until the scheduler has evaluated
    it together with the requests of the other tasks.

    Calculators created together with :meth:`TaskContext.linked_calculators`
    form a group: a request from one member also evaluates every other member
    whose structure changed, so a task that queries several structures in
    turn, such as an NEB band, submits them as one request.
    """

    implemented_properties = [  # noqa: RUF012 (ASE calculator convention)
        "energy",
        "free_energy",
        "energies",
        "forces",
        "stress",
        "dipole",
    ]

    def __init__(self, scheduler, model, properties=_REQUIRED):
        super().__init__()
        self._scheduler = scheduler
        self._model = model
        self._properties = tuple(dict.fromkeys((*_REQUIRED, *properties)))
        self._group = None
        self._source = Source()

    def check_state(self, atoms, tol=1e-15):
        """Return the system changes since the last evaluation.

        Same result as :meth:`ase.calculators.calculator.Calculator.check_state`,
        which ASE calls several times per optimizer step. Arrays are first
        compared for exact equality, which is much cheaper than ASE's
        ``np.allclose`` for small structures; ASE's tolerance comparison runs
        only when they differ.
        """
        if self.atoms is None:
            return list(all_changes)
        ignored = set(self.ignored_changes)
        changes = []
        if "cell" not in ignored and not _same(
            self.atoms.cell.array, atoms.cell.array, tol
        ):
            changes.append("cell")
        if "pbc" not in ignored and not _same(self.atoms.pbc, atoms.pbc, tol):
            changes.append("pbc")
        names = set(all_changes) - ignored - {"cell", "pbc"}
        arrays1, arrays2 = self.atoms.arrays, atoms.arrays
        changes += names & (arrays1.keys() ^ arrays2.keys())
        changes += [
            prop
            for prop in names & arrays1.keys() & arrays2.keys()
            if not _same(arrays1[prop], arrays2[prop], tol)
        ]
        # Graph-level inputs that models such as MACE-POLAR-1 read from
        # Atoms.info; a change requires a new evaluation, as for Symmetrix.
        if any(
            not _same_info(self.atoms.info.get(key), atoms.info.get(key))
            for key in GRAPH_INPUT_INFO
        ):
            changes.append("info")
        return changes

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        requested = tuple(dict.fromkeys((*self._properties, *properties)))
        members = [(self, atoms)]
        for calculator, other in self._group or ():
            if calculator is self or other.calc is not calculator:
                continue
            stale = calculator.check_state(other) or any(
                prop not in calculator.results for prop in requested
            )
            if stale:
                members.append((calculator, other))
        results = self._scheduler._evaluate(
            [(calculator._model, other, requested) for calculator, other in members],
            sources=[calculator._source for calculator, _ in members],
        )
        for (calculator, other), result in zip(members, results):
            if calculator is not self:
                calculator.atoms = other.copy()
            calculator.results = result


class TaskContext:
    """Handle given to a task function to request batched evaluations."""

    def __init__(self, scheduler, model):
        self._scheduler = scheduler
        self.model = model
        # Held weakly, so that a calculator the task no longer references is
        # collected together with its Source and the backend's trajectory state.
        self._calculators = weakref.WeakSet()

    def calculator(self, model=None, properties=_REQUIRED):
        """Return a new batched calculator for ``model`` (default: the task's).

        Every request from the calculator includes ``properties``, so a task
        that reads several properties at each state (for example forces and
        stress under a cell filter) is evaluated once per state.
        """
        model = self.model if model is None else model
        if model not in self._scheduler._backends:
            raise KeyError(f"Unknown model {model!r}.")
        calculator = BatchCalculator(self._scheduler, model, properties)
        self._calculators.add(calculator)
        return calculator

    def evaluate(self, structures, model=None, properties=_REQUIRED):
        """Evaluate independent structures in one request and return the results.

        Use this when a task needs many evaluations that do not depend on each
        other, such as displaced supercells or trial configurations: they join
        the same batched call instead of one call per round. Each result is a
        dictionary with ``energy``, ``free_energy``, ``forces``, and any further
        ``properties``.
        """
        model = self.model if model is None else model
        if model not in self._scheduler._backends:
            raise KeyError(f"Unknown model {model!r}.")
        if not structures:
            return []
        requested = tuple(dict.fromkeys((*_REQUIRED, *properties)))
        return self._scheduler._evaluate(
            [(model, atoms, requested) for atoms in structures]
        )

    def linked_calculators(self, structures, model=None, properties=_REQUIRED):
        """Attach one grouped calculator to each structure and return them."""
        calculators = [self.calculator(model, properties) for _ in structures]
        group = list(zip(calculators, structures))
        for calculator, atoms in group:
            calculator._group = group
            atoms.calc = calculator
        return calculators


@dataclass
class _Task:
    name: str
    function: Callable
    model: str
    index: int = 0
    thread: threading.Thread | None = None
    result: TaskResult | None = None


class Scheduler:
    """Run ASE tasks in worker threads and batch their model evaluations.

    Each task runs ordinary ASE code with :class:`BatchCalculator` instances.
    When every running task is waiting for a result, the scheduler evaluates
    all pending requests in batched calls, one or more per model, and resumes
    the tasks. At most ``max_active`` tasks run at once; finished tasks are
    replaced from the queue so that batches stay full.

    ``batch_log`` is the number of model calls kept in :attr:`batch_log` (the
    most recent ones); ``None`` keeps none. :attr:`batch_totals` counts calls,
    structures, and atoms per model over the scheduler's lifetime.

    With ``round_timeout`` (seconds), a round starts once its first request
    has waited that long, even if some tasks are still running Python code
    between evaluations. Those tasks are then stalled: later rounds do not
    wait for them until they submit their next request, which joins the next
    round. Without it, a slow or hung task holds back every other task.
    :meth:`waiting_on` shows which tasks a round is waiting for.
    """

    def __init__(self, max_active=None, batch_log=BATCH_LOG_SIZE, round_timeout=None):
        self.max_active = max_active
        self.round_timeout = round_timeout
        self._backends = {}
        self._queue = deque()
        self._tasks = []
        self._active = set()
        self._finished = deque()
        self._pending = []
        self._pending_since = None
        self._waiting = 0
        self._blocked = set()
        self._stalled = set()
        self._resumed = {}
        self._condition = threading.Condition()
        self.batch_log = deque(maxlen=0 if batch_log is None else int(batch_log))
        self.batch_totals = {}

    def add_model(self, name, model, max_atoms=None):
        """Register a model under ``name``.

        ``model`` is a :class:`~atombatch.Backend`, a Symmetrix calculator with
        ``calculate_batch``, a TorchSim model, a function with the
        :meth:`Backend.evaluate` signature, or any other ASE calculator, which
        is evaluated one structure at a time. ``max_atoms`` bounds the atoms in
        one batched call.
        """
        self._backends[name] = as_backend(model, max_atoms=max_atoms)

    def submit(self, function, model, name=None):
        """Queue ``function(context)``; its return value becomes the result.

        Tasks may be submitted from any thread, also while :meth:`run` is
        running; they start as soon as ``max_active`` allows.
        """
        if model not in self._backends:
            raise KeyError(f"Unknown model {model!r}; register it with add_model.")
        with self._condition:
            index = len(self._tasks)
            task = _Task(name or f"task-{index}", function, model, index)
            self._tasks.append(task)
            self._queue.append(task)
            self._condition.notify_all()
        return task.name

    def run(self, until=None, on_result=None):
        """Run queued tasks and return their results in submission order.

        The result list contains every task that finished during this call,
        including tasks submitted from other threads while it ran. Without
        ``until``, :meth:`run` returns once no task is running or queued. With
        ``until``, a :class:`threading.Event` or any object with ``is_set()``,
        it waits for further submissions while idle and returns once ``until``
        is set and no task is running or queued. ``on_result(result)`` is
        called in this thread with each :class:`TaskResult` as its task
        finishes.
        """
        finished = []
        self._admit()
        while True:
            with self._condition:
                while not self._ready(until):
                    self._condition.wait(self._wait_time(until))
                completed = list(self._finished)
                self._finished.clear()
                calls = []
                if self._pending and self._round_due():
                    if len(self._active) - len(self._stalled) != self._waiting:
                        # The round timed out: the tasks without a request
                        # are stalled, and later rounds do not wait for them
                        # until they submit again.
                        self._stalled = self._active - self._blocked
                    calls, self._pending = self._pending, []
                    self._pending_since = None
                stop = (
                    not self._active
                    and not self._queue
                    and (until is None or until.is_set())
                )
            for task in completed:
                finished.append(task)
                if on_result is not None:
                    on_result(task.result)
            if calls:
                self._serve(calls)
            if stop:
                break
            self._admit()
        finished.sort(key=lambda task: task.index)
        return [task.result for task in finished]

    def waiting_on(self):
        """Return ``(name, seconds)`` for each running task without a request.

        These are the tasks a round waits for. ``seconds`` is the time since
        the task started or last received a result, so a task that stays in
        the list for long is slow or hung between evaluations.
        """
        now = time.monotonic()
        with self._condition:
            return [
                (name, now - since)
                for name, since in self._resumed.items()
                if name not in self._blocked
            ]

    def _round_due(self):
        # Called with the condition held: every task that is not stalled is
        # waiting, or the first request has waited round_timeout.
        if len(self._active) - len(self._stalled) == self._waiting:
            return True
        return (
            self.round_timeout is not None
            and self._pending_since is not None
            and time.monotonic() - self._pending_since >= self.round_timeout
        )

    def _ready(self, until):
        # Called with the condition held: something for run() to act on.
        if self._finished:
            return True
        if self._queue and (
            self.max_active is None or len(self._active) < self.max_active
        ):
            return True
        if self._pending:
            return self._round_due()
        if not self._active and not self._queue:
            return until is None or until.is_set()
        return False

    def _wait_time(self, until):
        # Called with the condition held: how long to wait before the next
        # check, for conditions that no notification announces.
        if self._pending and self.round_timeout is not None:
            elapsed = time.monotonic() - self._pending_since
            return max(self.round_timeout - elapsed, 0.0)
        if until is not None and not self._active and not self._queue:
            return _IDLE_POLL
        return None

    def _admit(self):
        with self._condition:
            while self._queue and (
                self.max_active is None or len(self._active) < self.max_active
            ):
                task = self._queue.popleft()
                self._active.add(task.name)
                self._resumed[task.name] = time.monotonic()
                task.thread = threading.Thread(
                    target=self._run_task, args=(task,), name=task.name, daemon=True
                )
                task.thread.start()

    def _run_task(self, task):
        result = TaskResult(task.name)
        task.result = result
        context = TaskContext(self, task.model)
        try:
            result.value = task.function(context)
        except Exception as error:  # noqa: BLE001 (reported in the task result)
            result.error = error
        finally:
            # The task's trajectories have ended. Results may still hold its
            # calculators, so drop their Source objects, which lets backends
            # release per-trajectory state now rather than when the results
            # are discarded.
            for calculator in list(context._calculators):
                calculator._source = None
            with self._condition:
                self._active.discard(task.name)
                self._stalled.discard(task.name)
                self._resumed.pop(task.name, None)
                self._finished.append(task)
                self._condition.notify_all()

    def _evaluate(self, items, sources=None):
        requests = []
        for index, (model, atoms, properties) in enumerate(items):
            snapshot = atoms.copy()
            if sources is not None:
                # Identifies the trajectory a structure belongs to, so that
                # backends can reuse per-trajectory state such as neighbor
                # lists between steps.
                snapshot.info[SOURCE_KEY] = sources[index]
            requests.append(_Request(model, snapshot, properties))
        call = _Call(requests)
        name = threading.current_thread().name
        with self._condition:
            if not self._pending:
                self._pending_since = time.monotonic()
            self._pending.append(call)
            self._waiting += 1
            self._blocked.add(name)
            self._stalled.discard(name)
            self._condition.notify_all()
        call.event.wait()
        with self._condition:
            self._blocked.discard(name)
            if name in self._resumed:
                self._resumed[name] = time.monotonic()
        for request in call.requests:
            if request.error is not None:
                raise request.error
        return [request.result for request in call.requests]

    def _serve(self, calls):
        requests = [request for call in calls for request in call.requests]
        groups = {}
        for request in requests:
            stress = "stress" in request.properties
            # Further properties, such as the dipole of MACE-POLAR-1, are
            # passed to the backend; requests differing in them are separate.
            extras = tuple(
                sorted(prop for prop in request.properties if prop not in _STANDARD)
            )
            groups.setdefault((request.model, stress, extras), []).append(request)
        for (model, stress, extras), group in groups.items():
            backend = self._backends[model]
            properties = (*_REQUIRED, *(("stress",) if stress else ()), *extras)
            for chunk in _chunks(group, backend.max_atoms):
                atoms = sum(len(r.atoms) for r in chunk)
                self.batch_log.append((model, len(chunk), atoms))
                totals = self.batch_totals.setdefault(
                    model, {"calls": 0, "structures": 0, "atoms": 0}
                )
                totals["calls"] += 1
                totals["structures"] += len(chunk)
                totals["atoms"] += atoms
                try:
                    results = backend.evaluate([r.atoms for r in chunk], properties)
                    if len(results) != len(chunk):
                        raise RuntimeError(
                            f"Backend {model!r} returned {len(results)} results "
                            f"for {len(chunk)} structures."
                        )
                except Exception as error:  # noqa: BLE001 (raised in each task)
                    for request in chunk:
                        request.error = error
                    continue
                for request, result in zip(chunk, results):
                    result = dict(result)
                    result.setdefault("free_energy", result["energy"])
                    request.result = result
        with self._condition:
            self._waiting -= len(calls)
        for call in calls:
            call.event.set()


def _same(first, second, tol):
    # Exact equality implies ASE's tolerance test, so the slower test runs only
    # for arrays that differ.
    if first.shape != second.shape:
        return False
    return bool((first == second).all()) or equal(first, second, atol=tol)


def _same_info(first, second):
    if first is None or second is None:
        return first is None and second is None
    return np.array_equal(np.asarray(first), np.asarray(second))


def _chunks(requests, max_atoms):
    if max_atoms is None:
        yield requests
        return
    chunk, atoms = [], 0
    for request in requests:
        size = len(request.atoms)
        if chunk and atoms + size > max_atoms:
            yield chunk
            chunk, atoms = [], 0
        chunk.append(request)
        atoms += size
    if chunk:
        yield chunk
