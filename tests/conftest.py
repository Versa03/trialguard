import pytest
from fastapi.testclient import TestClient

from trialguard.app import app


@pytest.fixture(scope="session")
def client():
    # The MCP session manager runs once per process, so every test shares one app lifespan.
    with TestClient(app) as c:
        yield c
