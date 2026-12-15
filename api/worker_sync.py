"""Keeps the model the same in all uvicorn workers after POST /model/reload.

Workers are separate processes and one request reaches only one of them. The worker that got the request writes
a new reload id to a shared folder (WORKER_SYNC_DIR); a background thread in every other worker sees it within
POLL_SECONDS, loads the model and records the result. Each worker owns one state file: <pid>.json."""
from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Callable

log = logging.getLogger("api.sync")
POLL_SECONDS = 0.5


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def _write(path: Path, data: str) -> None:
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(data)
    tmp.replace(path)  # atomic: a reader never sees half a file


class WorkerSync:
    def __init__(self, folder: str | Path, reload_model: Callable[[], None]):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.reload_model = reload_model
        self.signal = self.folder / "reload_id"
        self.seen = self._current()   # read before the model is loaded: a later signal is never missed
        self._stop = threading.Event()
        self._lock = threading.Lock()  # the watcher must not run between setting `seen` and writing the signal

    def _current(self) -> str:
        return self.signal.read_text() if self.signal.exists() else ""

    def _record(self, ok: bool) -> None:
        _write(self.folder / f"{os.getpid()}.json", json.dumps({"reload_id": self.seen, "ok": ok}))

    def start(self) -> None:
        self._record(ok=True)
        threading.Thread(target=self._watch, daemon=True, name="model-reload-watch").start()

    def stop(self) -> None:
        self._stop.set()
        (self.folder / f"{os.getpid()}.json").unlink(missing_ok=True)

    def _watch(self) -> None:
        while not self._stop.wait(POLL_SECONDS):
            try:
                self.check()
            except Exception:  # the watcher must survive any single failure
                log.exception("model reload check failed")

    def check(self) -> None:
        with self._lock:
            current = self._current()
            if current == self.seen:
                return
            self.seen = current
            try:
                self.reload_model()
                ok = True
            except Exception as exc:  # keep serving the old model
                log.error("worker %s kept the previous model: %s", os.getpid(), exc)
                ok = False
            self._record(ok)

    def announce(self, timeout: float = 30.0) -> tuple[int, int]:
        """Called by the worker that already has the new model. Returns (workers updated, workers alive)."""
        with self._lock:
            self.seen = uuid.uuid4().hex
            self._record(ok=True)
            _write(self.signal, self.seen)
        deadline = time.monotonic() + timeout
        while True:
            states = [json.loads(f.read_text()) for f in self.folder.glob("*.json") if _alive(int(f.stem))]
            answered = [s for s in states if s["reload_id"] == self.seen]
            if len(answered) == len(states) or time.monotonic() > deadline:
                return sum(s["ok"] for s in answered), len(states)
            time.sleep(0.1)
