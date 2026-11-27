import pytest

from fieldnote.models import MODEL_ENV_VAR


@pytest.fixture(autouse=True)
def offline_model(monkeypatch):
    """Keep every test on the fake model, even if the developer's shell sets FIELDNOTE_MODEL."""
    monkeypatch.delenv(MODEL_ENV_VAR, raising=False)
