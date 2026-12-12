"""Regenerate the UI's cached demo audit on the current code.

Runs one live audit (needs TRIALGUARD_LLM_API_KEY) and writes the result the
"Cached trial" button loads. Usage: uv run python scripts/build_demo.py [NCT]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from trialguard.embed import FastEmbedder  # noqa: E402
from trialguard.llm import OpenAICompatibleClient  # noqa: E402
from trialguard.pipeline import audit  # noqa: E402

DEMO_DIR = ROOT / "trialguard" / "static" / "demo"


def main(nct: str = "NCT03876145") -> None:
    with httpx.Client(timeout=60.0, follow_redirects=True) as client, OpenAICompatibleClient() as llm:
        result = audit(nct, client=client, llm=llm, embedder=FastEmbedder())
    path = DEMO_DIR / f"{nct}.json"
    path.write_text(json.dumps(result.model_dump(mode="json"), indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {path.name}: {len(result.decisions)} decisions, discrepant={result.discrepant}, usd={result.usage.usd:.5f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
