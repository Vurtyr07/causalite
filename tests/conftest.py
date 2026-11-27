import pytest

import src.ai.gemini_service as gs


@pytest.fixture(autouse=True)
def _isolate_project_dotenv(monkeypatch):
    """Keep local credentials out of test and CI processes."""
    monkeypatch.setattr(gs, "load_dotenv", lambda *args, **kwargs: False)
