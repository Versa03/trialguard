from fastapi import FastAPI

app = FastAPI(title="TrialGuard")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
