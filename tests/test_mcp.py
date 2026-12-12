from fastapi.testclient import TestClient

from trialguard.app import app

HEADERS = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}


def rpc(client: TestClient, method: str, params: dict, id_: int = 1) -> dict:
    response = client.post("/mcp", headers=HEADERS, json={"jsonrpc": "2.0", "id": id_, "method": method, "params": params})
    assert response.status_code == 200, response.text
    return response.json()


def test_mcp_lists_and_calls_audit_trial() -> None:
    with TestClient(app) as client:
        init = rpc(client, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "0"}})
        assert init["result"]["serverInfo"]["name"] == "TrialGuard"
        tools = rpc(client, "tools/list", {}, 2)["result"]["tools"]
        assert [t["name"] for t in tools] == ["audit_trial"]
        called = rpc(client, "tools/call", {"name": "audit_trial", "arguments": {"identifier": "NCT00000000"}}, 3)
        assert called["result"]["isError"] is False
