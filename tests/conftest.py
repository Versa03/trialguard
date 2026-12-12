import pytest
from fastapi.testclient import TestClient

from trialguard.app import app


@pytest.fixture(scope="session")
def client():
    # The MCP session manager runs once per process, so every test shares one app lifespan.
    with TestClient(app) as c:
        yield c


@pytest.fixture(autouse=True)
def _no_upstream_backoff(monkeypatch):
    """Tests answer 5xx instantly; real backoff delays would only slow the suite."""
    import trialguard.paper
    import trialguard.registry

    for module in (trialguard.paper, trialguard.registry):
        monkeypatch.setattr(module, "TRANSIENT_RETRY_DELAYS", (0.0, 0.0), raising=False)
