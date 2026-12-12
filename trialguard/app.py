from contextlib import asynccontextmanager

from fastapi import FastAPI
from mcp.server.mcpserver import MCPServer
from mcp.server.transport_security import TransportSecuritySettings

mcp = MCPServer("TrialGuard")


@mcp.tool()
def audit_trial(identifier: str) -> dict:
    """Audit a clinical trial for outcome switching. Accepts an NCT ID, DOI, PMID or PMCID."""
    return {"status": "not_implemented", "identifier": identifier}


# The app sits behind the hf.space proxy, whose Host header is not known ahead of time.
mcp_app = mcp.streamable_http_app(
    streamable_http_path="/mcp",
    stateless_http=True,
    json_response=True,
    transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
)


@asynccontextmanager
async def lifespan(_: FastAPI):
    async with mcp.session_manager.run():
        yield


app = FastAPI(title="TrialGuard", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


app.mount("/", mcp_app)
