"""The API runs several uvicorn workers: /metrics must return the sum over all of them."""
import os
import subprocess
import sys

WORKER = """
from api.main import PREDICTIONS
PREDICTIONS.labels("true", "Anxiety").inc({n})
"""
SCRAPE = """
from api.main import metrics
print(metrics().body.decode())
"""
SERIES = 'model_predictions_total{condition="Anxiety",is_disorder="true"}'


def _run(code: str, env: dict) -> str:
    return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout


def _value(text: str) -> float | None:
    return next((float(line.rsplit(" ", 1)[1]) for line in text.splitlines() if line.startswith(SERIES)), None)


def test_metrics_are_summed_over_workers(tmp_path):
    env = {**os.environ, "PROMETHEUS_MULTIPROC_DIR": str(tmp_path)}
    _run(WORKER.format(n=3), env)
    _run(WORKER.format(n=4), env)
    assert _value(_run(SCRAPE, env)) == 7


def test_without_shared_directory_a_process_sees_only_itself():
    env = {k: v for k, v in os.environ.items() if k != "PROMETHEUS_MULTIPROC_DIR"}
    _run(WORKER.format(n=3), env)
    assert _value(_run(SCRAPE, env)) is None
