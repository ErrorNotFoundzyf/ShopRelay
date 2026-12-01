"""Give each API test its own database instead of reusing project-local data."""

import pytest
from sse_starlette.sse import AppStatus

from app.config.settings import clear_settings_cache


@pytest.fixture(autouse=True)
def isolated_database(tmp_path, monkeypatch):
    # Each TestClient owns a new loop; do not reuse SSE's process-global loop-bound event.
    monkeypatch.setattr(AppStatus, "should_exit_event", None)
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{(tmp_path / 'api.db').as_posix()}")
    clear_settings_cache()
    yield
    clear_settings_cache()
