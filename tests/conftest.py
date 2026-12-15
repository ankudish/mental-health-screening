import socket

import pytest

from src.config import get_settings


def _port_open(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=0.5):
            return True
    except OSError:
        return False


@pytest.fixture(scope="session")
def settings():
    return get_settings()


@pytest.fixture(scope="session")
def pg_available(settings):
    if not _port_open(settings.pg_host, settings.pg_port):
        pytest.skip("PostgreSQL is not running")
    return True


@pytest.fixture(scope="session")
def kafka_available(settings):
    host, port = settings.kafka_bootstrap.split(",")[0].split(":")
    if not _port_open(host, int(port)):
        pytest.skip("Kafka is not running")
    return True


@pytest.fixture(scope="session")
def predictor(settings):
    from src.models.predictor import Predictor
    from src.models.predictor import ARTIFACT
    if not (settings.model_dir / ARTIFACT).exists():
        pytest.skip("model artifacts are not built yet")
    return Predictor.load(settings.model_dir)
