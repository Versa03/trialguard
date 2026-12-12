import ipaddress
import os
import threading
from collections import OrderedDict
from contextlib import asynccontextmanager
from contextvars import ContextVar
from pathlib import Path

import anyio
import httpx
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings

from trialguard.embed import FastEmbedder
from trialguard.extract import ExtractionError
from trialguard.guard import BudgetExhausted, DailyBudget, RateLimited, RateLimiter
from trialguard.llm import LLMError, OpenAICompatibleClient
from trialguard.paper import PaperParseError
from trialguard.pipeline import PaperUnavailable, audit
from trialguard.registry import UnresolvedIdentifier

ERROR_STATUS = {
    UnresolvedIdentifier: 422,
    PaperUnavailable: 422,
    PaperParseError: 422,
    RateLimited: 429,
    BudgetExhausted: 503,
    LLMError: 502,
    ExtractionError: 502,
    httpx.HTTPError: 502,
}
ERROR_MESSAGE = {
    UnresolvedIdentifier: "Could not link this identifier to a ClinicalTrials.gov registration.",
    PaperUnavailable: "No open-access full text or abstract found; upload the paper PDF.",
    PaperParseError: "The uploaded PDF could not be read.",
    RateLimited: "Rate limit: at most 10 audits per minute per client.",
    BudgetExhausted: "The demo's daily LLM budget is used up; try again tomorrow.",
    LLMError: "The extraction model failed; try again.",
    ExtractionError: "The extraction model returned invalid output twice; try again.",
    httpx.HTTPError: "An upstream service (ClinicalTrials.gov or Europe PMC) failed; try again.",
}

limiter = RateLimiter(limit=10, window_s=60.0)
budget = DailyBudget(cap_usd=float(os.getenv("TRIALGUARD_DAILY_USD_CAP", "0.50")))
embedder = FastEmbedder()
client_ip: ContextVar[str] = ContextVar("client_ip", default="unknown")

_CACHE_SIZE = 64
MAX_PDF_BYTES = 20 * 1024 * 1024
_cache: OrderedDict[str, dict] = OrderedDict()
_cache_lock = threading.Lock()


def run_audit(identifier: str, ip: str, pdf: bytes | None = None) -> dict:
    key = identifier.strip().lower()
    if pdf is None:
        with _cache_lock:
            if key in _cache:
                _cache.move_to_end(key)
                return _cache[key]
    limiter.check(ip)
    budget.check()
    try:
        with httpx.Client(timeout=60.0, follow_redirects=True) as client, OpenAICompatibleClient() as llm:
            result = audit(identifier, client=client, llm=llm, embedder=embedder, pdf=pdf)
    except ExtractionError as exc:
        budget.charge(exc.usage.usd)
        raise
    budget.charge(result.usage.usd)
    payload = result.model_dump(mode="json")
    if pdf is None:
        with _cache_lock:
            _cache[key] = payload
            while len(_cache) > _CACHE_SIZE:
                _cache.popitem(last=False)
    return payload


def error_for(exc: Exception) -> tuple[int, str] | None:
    for kind, status in ERROR_STATUS.items():
        if isinstance(exc, kind):
            if kind is PaperParseError:
                return status, f"The uploaded PDF could not be read: {exc}."
            return status, ERROR_MESSAGE[kind]
    return None


mcp = MCPServer("TrialGuard")


@mcp.tool()
async def audit_trial(identifier: str) -> dict:
    """Audit a clinical trial for outcome switching: compare the outcomes registered on ClinicalTrials.gov
    with those reported in the published paper. Accepts an NCT ID, DOI, PMID or PMCID. Verdicts are
    computed deterministically; the LLM only extracts outcomes with verbatim quotes."""
    ip = client_ip.get()
    try:
        return await anyio.to_thread.run_sync(run_audit, identifier, ip)
    except Exception as exc:
        mapped = error_for(exc)
        if mapped is None:
            raise
        raise ToolError(mapped[1]) from exc


# The app sits behind the hf.space proxy, whose Host header is not known ahead of time.
mcp_app = mcp.streamable_http_app(
    streamable_http_path="/mcp",
    stateless_http=True,
    json_response=True,
    transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
)


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Load the ONNX model once before traffic, so concurrent first audits do not each build a session.
    await anyio.to_thread.run_sync(embedder.embed, ["warm up"])
    async with mcp.session_manager.run():
        yield


app = FastAPI(title="TrialGuard", lifespan=lifespan)


PROXY_NETS = tuple(
    ipaddress.ip_network(n)
    for n in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "100.64.0.0/10", "127.0.0.0/8", "169.254.0.0/16", "::1/128", "fc00::/7", "fe80::/10")
)


def is_proxy_hop(hop: str) -> bool:
    try:
        address = ipaddress.ip_address(hop)
    except ValueError:
        return False
    return any(address in net for net in PROXY_NETS)


def peer_ip(request: Request) -> str:
    """The client as Render's edge saw it.

    The edge sets True-Client-IP / CF-Connecting-IP and overwrites any client copy. Without them, the rightmost
    X-Forwarded-For hop that is not an internal load balancer: hops to its left are client-supplied and forgeable.
    """
    for header in ("true-client-ip", "cf-connecting-ip"):
        if value := request.headers.get(header, "").strip():
            return value
    hops = [h.strip() for h in request.headers.get("x-forwarded-for", "").split(",") if h.strip()]
    for hop in reversed(hops):
        if not is_proxy_hop(hop):
            return hop
    if hops:
        return hops[0]
    return request.client.host if request.client else "unknown"


@app.middleware("http")
async def remember_client_ip(request: Request, call_next):
    token = client_ip.set(peer_ip(request))
    try:
        return await call_next(request)
    finally:
        client_ip.reset(token)


@app.get("/health")
def health() -> dict[str, str]:
    commit = os.environ.get("RENDER_GIT_COMMIT", "").strip()
    return {"status": "ok", "commit": commit[:7] if commit else "unknown"}


@app.post("/api/audit")
def api_audit(request: Request, identifier: str = Form(...), pdf: UploadFile | None = File(None)):
    data = pdf.file.read(MAX_PDF_BYTES + 1) if pdf is not None else None
    if data is not None and len(data) > MAX_PDF_BYTES:
        return JSONResponse(status_code=413, content={"error": "PDF is larger than 20 MB."})
    ip = peer_ip(request)
    try:
        return run_audit(identifier, ip, data or None)
    except Exception as exc:
        mapped = error_for(exc)
        if mapped is None:
            raise
        return JSONResponse(status_code=mapped[0], content={"error": mapped[1]})


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(Path(__file__).parent / "static" / "index.html")


app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"), name="static")

app.mount("/", mcp_app)
