import pytest
from sqlalchemy import text

pytestmark = pytest.mark.integration


def test_register_and_activate(pg_available, settings):
    from src.db import get_engine
    from src.models.registry import active_version, register
    if not (settings.model_dir / "model_card.json").exists():
        pytest.skip("no model")
    eng = get_engine()
    v = register(eng, settings.model_dir)
    assert active_version(eng) == v
    with eng.connect() as c:
        assert c.execute(text("SELECT count(*) FROM ml.model_registry WHERE is_active")).scalar() == 1
