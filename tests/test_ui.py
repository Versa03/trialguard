import pytest
from fastapi.testclient import TestClient

from trialguard import app as app_module
from trialguard.app import app

HEADERS = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}


@pytest.fixture(scope="module")
def client():
    # The MCP session manager allows only one run() per process and test_mcp.py
    # already entered and exited it, so lift the one-shot guard for this
    # module's lifespan and restore it afterwards.
    manager = app_module.mcp.session_manager
    prior = manager._has_started
    manager._has_started = False
    try:
        with TestClient(app) as c:
            yield c
    finally:
        manager._has_started = prior


def test_index_returns_html_with_demo_buttons(client) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    for marker in ("demo-cached", "demo-live", "demo-pdf", "audit-form"):
        assert marker in response.text


def test_static_demo_json_is_served(client) -> None:
    response = client.get("/static/demo/NCT03876145.json")
    assert response.status_code == 200
    assert response.json()["ids"]["nct_id"] == "NCT03876145"


def test_static_app_js_is_served(client) -> None:
    response = client.get("/static/app.js")
    assert response.status_code == 200
    assert "javascript" in response.headers["content-type"]


def test_mcp_initialize_still_works(client) -> None:
    response = client.post(
        "/mcp",
        headers=HEADERS,
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "t", "version": "0"},
            },
        },
    )
    assert response.status_code == 200
    assert response.json()["result"]["serverInfo"]["name"] == "TrialGuard"
