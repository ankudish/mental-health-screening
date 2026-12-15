"""POST /model/reload must switch every API worker, not only the one that received the request."""
import os
import subprocess
import sys
import textwrap
import time

import pytest

from api.worker_sync import WorkerSync

OTHER_WORKER = textwrap.dedent("""
    import sys, time
    from api.worker_sync import WorkerSync
    def load():
        if sys.argv[2] == "broken":
            raise RuntimeError("bad model")
    s = WorkerSync(sys.argv[1], load)
    s.start()
    print("ready", flush=True)
    time.sleep(60)
""")


@pytest.fixture
def other_worker(tmp_path):
    procs = []

    def start(mode: str):
        p = subprocess.Popen([sys.executable, "-c", OTHER_WORKER, str(tmp_path), mode], stdout=subprocess.PIPE, text=True)
        assert p.stdout.readline().strip() == "ready"
        procs.append(p)
        return p
    yield start
    for p in procs:
        p.kill()
        p.wait()


def test_reload_reaches_the_other_worker(tmp_path, other_worker):
    other_worker("ok")
    me = WorkerSync(tmp_path, lambda: None)
    assert me.announce(timeout=15) == (2, 2)


def test_worker_that_kept_the_old_model_is_reported(tmp_path, other_worker):
    other_worker("broken")
    assert WorkerSync(tmp_path, lambda: None).announce(timeout=15) == (1, 2)


def test_dead_worker_is_not_waited_for(tmp_path, other_worker):
    p = other_worker("ok")
    p.kill()
    p.wait()
    t0 = time.monotonic()
    assert WorkerSync(tmp_path, lambda: None).announce(timeout=15) == (1, 1)
    assert time.monotonic() - t0 < 5


def test_signal_sent_before_start_is_not_repeated(tmp_path):
    WorkerSync(tmp_path, lambda: None).announce(timeout=1)
    loads = []
    late = WorkerSync(tmp_path, lambda: loads.append(os.getpid()))  # started later: already has the new files
    late.check()
    assert loads == []


def test_endpoint_fails_if_a_worker_kept_the_old_model(predictor, monkeypatch):
    from fastapi.testclient import TestClient

    from api.main import app, state
    monkeypatch.setenv("LOG_PREDICTIONS", "0")
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.setattr(state, "predictor", predictor)

    class HalfUpdated:
        def announce(self): return 1, 2
        def start(self): pass
        def stop(self): pass
    with TestClient(app) as c:
        monkeypatch.setattr(state, "sync", HalfUpdated())
        r = c.post("/model/reload")
    assert r.status_code == 500 and "1 of 2 workers" in r.json()["detail"]
