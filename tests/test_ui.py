HEADERS = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}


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


def test_app_js_labels_every_category(client) -> None:
    response = client.get("/static/app.js")
    for category in (
        "MATCHED_EXACT",
        "PRIMARY_DEMOTED",
        "SECONDARY_PROMOTED",
        "TIMEPOINT_CHANGED",
        "METRIC_CHANGED",
        "MISSING_PRIMARY",
        "MISSING_SECONDARY",
        "NEW_PRIMARY",
        "NEW_SECONDARY",
        "REPORTED_NON_ENDPOINT",
        "BASELINE_CHARACTERISTIC",
        "REPORTED_FOR_ALL_ARMS",
    ):
        assert category in response.text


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
