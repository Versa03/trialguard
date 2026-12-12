import json

import pytest
from fastapi.testclient import TestClient

from trialguard import app as app_module
from trialguard.app import app
from trialguard.guard import DailyBudget, RateLimiter
from trialguard.registry import UnresolvedIdentifier

HEADERS = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}
CANNED = {"ids": {"nct_id": "NCT03876145"}, "discrepant": False, "decisions": []}


@pytest.fixture(scope="module")
def client():
    # The MCP session manager runs once per process, so every test shares one app lifespan.
    with TestClient(app) as c:
        yield c


@pytest.fixture(autouse=True)
def fake_pipeline(monkeypatch):
    seen: list[str] = []

    def audit(identifier, *, client, llm, embedder, pdf=None):
        seen.append(identifier)
        if identifier == "bogus":
            raise UnresolvedIdentifier(identifier)

        class Result:
            usage = type("U", (), {"usd": 0.001})()

            def model_dump(self, mode):
                return CANNED

        return Result()

    monkeypatch.setattr(app_module, "audit", audit)
    monkeypatch.setattr(app_module, "limiter", RateLimiter(limit=10, window_s=60.0))
    monkeypatch.setattr(app_module, "budget", DailyBudget(cap_usd=1.0))
    app_module._cache.clear()
    return seen


def rpc(client: TestClient, method: str, params: dict, id_: int = 1) -> dict:
    response = client.post("/mcp", headers=HEADERS, json={"jsonrpc": "2.0", "id": id_, "method": method, "params": params})
    assert response.status_code == 200, response.text
    return response.json()


def test_mcp_tool_returns_the_same_json_as_the_api(client, fake_pipeline) -> None:
    init = rpc(client, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "0"}})
    assert init["result"]["serverInfo"]["name"] == "TrialGuard"
    tools = rpc(client, "tools/list", {}, 2)["result"]["tools"]
    assert [t["name"] for t in tools] == ["audit_trial"]
    called = rpc(client, "tools/call", {"name": "audit_trial", "arguments": {"identifier": "NCT03876145"}}, 3)
    assert called["result"]["isError"] is False
    assert json.loads(called["result"]["content"][0]["text"]) == CANNED
    assert client.post("/api/audit", data={"identifier": "NCT03876145"}).json() == CANNED
    assert fake_pipeline == ["NCT03876145"]


def test_unresolvable_identifier_is_a_tool_error_and_a_422(client) -> None:
    called = rpc(client, "tools/call", {"name": "audit_trial", "arguments": {"identifier": "bogus"}})
    assert called["result"]["isError"] is True
    assert "ClinicalTrials.gov" in called["result"]["content"][0]["text"]
    assert client.post("/api/audit", data={"identifier": "bogus"}).status_code == 422


def test_eleventh_audit_in_a_minute_returns_429(client) -> None:
    codes = [client.post("/api/audit", data={"identifier": f"NCT{i:08d}"}).status_code for i in range(11)]
    assert codes == [200] * 10 + [429]


def test_daily_cap_returns_503_but_cached_results_still_serve(client, monkeypatch) -> None:
    monkeypatch.setattr(app_module, "budget", DailyBudget(cap_usd=0.0015))
    codes = [client.post("/api/audit", data={"identifier": i}).status_code for i in ("NCT1", "NCT2", "NCT3", "nct1")]
    assert codes == [200, 200, 503, 200]


def test_spend_on_a_failed_extraction_counts_against_the_daily_cap(client, monkeypatch) -> None:
    from trialguard.extract import ExtractionError
    from trialguard.models import Usage

    budget = DailyBudget(cap_usd=1.0)
    monkeypatch.setattr(app_module, "budget", budget)

    def failing(identifier, *, client, llm, embedder, pdf=None):
        raise ExtractionError("bad output twice", Usage(usd=0.06))

    monkeypatch.setattr(app_module, "audit", failing)
    assert client.post("/api/audit", data={"identifier": "NCT00000009"}).status_code == 502
    assert budget.spent_usd == 0.06


def statuses(client, forwarded_for) -> list[int]:
    return [
        client.post("/api/audit", data={"identifier": f"NCT{i:08d}"}, headers={"X-Forwarded-For": forwarded_for(i)}).status_code
        for i in range(11)
    ]


def test_a_forged_leftmost_hop_does_not_dodge_the_limit(client) -> None:
    assert statuses(client, lambda i: f"203.0.113.{i}, 198.51.100.7, 10.222.42.14, 10.223.245.2") == [200] * 10 + [429]


def test_clients_behind_render_load_balancers_get_their_own_buckets(client) -> None:
    assert statuses(client, lambda i: f"198.51.100.{100 + i}, 10.222.42.14, 10.223.245.2") == [200] * 11


def test_the_edge_client_ip_header_wins(client) -> None:
    codes = [
        client.post(
            "/api/audit",
            data={"identifier": f"NCT{i:08d}"},
            headers={"True-Client-IP": "192.0.2.50", "X-Forwarded-For": f"198.51.100.{200 + i}"},
        ).status_code
        for i in range(11)
    ]
    assert codes == [200] * 10 + [429]


def test_oversized_pdf_is_rejected_before_any_work(client, fake_pipeline, monkeypatch) -> None:
    monkeypatch.setattr(app_module, "MAX_PDF_BYTES", 10)
    response = client.post("/api/audit", data={"identifier": "NCT1"}, files={"pdf": ("p.pdf", b"x" * 11, "application/pdf")})
    assert response.status_code == 413
    assert fake_pipeline == []
