import inspect
import json
from pathlib import Path

import httpx
import pytest
from rapidfuzz import fuzz

from trialguard.extract import (
    OUTCOME_SCHEMA,
    ExtractionError,
    build_prompt,
    extract,
    extract_two_pass,
)
from trialguard.llm import LLMError, OpenAICompatibleClient
from trialguard.models import (
    ExtractedOutcome,
    Paper,
    PaperSection,
    RegisteredOutcome,
    RegistryRecord,
    Usage,
)
from trialguard.textnorm import align_quote, normalize_for_alignment

FIXTURES = Path(__file__).parent / "fixtures" / "extract"


class FakeLLM:
    def __init__(self, responses: list[tuple[dict, Usage] | BaseException]) -> None:
        self.responses = list(responses)
        self.calls: list[dict] = []

    def complete_json(self, prompt: str, schema: dict) -> tuple[dict, Usage]:
        self.calls.append({"prompt": prompt, "schema": schema})
        if not self.responses:
            raise AssertionError("FakeLLM ran out of responses")
        item = self.responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


def outcome(**overrides) -> dict:
    data = {
        "measure": "all-cause mortality",
        "metric": "risk ratio",
        "timepoint_raw": "12 months",
        "reported_role": "primary",
        "quote": "all-cause mortality",
        "section": "results",
    }
    data.update(overrides)
    return data


def make_paper() -> Paper:
    abstract = "The primary outcome was all-cause mortality at 12 months."
    methods = "Adults were randomised to treatment or placebo."
    results = "All-cause mortality was 12% versus 15%; quality of life improved."
    sections = (
        PaperSection(name="abstract", text=abstract),
        PaperSection(name="methods", text=methods),
        PaperSection(name="results", text=results),
    )
    table = "| Outcome | Treatment | Control |\n| All-cause mortality | 12% | 15% |"
    return Paper(
        source="oa_xml",
        text="\n".join([abstract, methods, results, table]),
        sections=sections,
        tables=(table,),
    )


def valid_payloads() -> list[dict]:
    return [
        {"outcomes": [outcome()]},
        {
            "outcomes": [
                outcome(metric=None, timepoint_raw=None, reported_role="unspecified")
            ]
        },
        {"outcomes": []},
        {
            "outcomes": [
                outcome(measure="quality of life", quote="quality of life"),
                outcome(measure="all-cause mortality", quote="All-cause mortality"),
            ]
        },
    ]


def test_normalize_for_alignment_handles_paper_noise() -> None:
    assert normalize_for_alignment("  Myocar-\ndial  ﬁle  ") == "myocardial file"
    assert normalize_for_alignment("12–24—x −1") == "12-24-x -1"
    assert normalize_for_alignment("“a” ‘b’") == "\"a\" 'b'"
    assert normalize_for_alignment("ＡＳＡ") == "asa"
    assert normalize_for_alignment("a\u00a0b") == "a b"
    assert normalize_for_alignment("Hyper\u00adtension") == "hypertension"
    assert normalize_for_alignment("a\n\t b") == "a b"


def test_align_quote_exact_fast_path() -> None:
    paper_norm = normalize_for_alignment("The primary outcome was all-cause mortality.")
    score, start, end = align_quote(paper_norm, "all-cause mortality")
    assert score == 100.0
    assert start is not None and end is not None
    assert paper_norm[start:end] == "all-cause mortality"


def test_quote_corpus_aligns_with_correct_offsets() -> None:
    pairs = json.loads((FIXTURES / "quote_pairs.json").read_text(encoding="utf-8"))
    assert len(pairs) >= 20

    aligned = 0
    for pair in pairs:
        paper_norm = normalize_for_alignment(pair["paper"])
        quote_norm = normalize_for_alignment(pair["quote"])
        score, start, end = align_quote(paper_norm, pair["quote"])

        if score < 92 or start is None or end is None:
            continue
        aligned += 1
        assert 0 <= start < end <= len(paper_norm)
        fragment = paper_norm[start:end]
        if pair["kind"] == "exact":
            assert fragment == quote_norm
        else:
            assert fuzz.ratio(fragment, quote_norm) >= 90

    assert aligned / len(pairs) >= 0.95


def test_fabricated_quote_does_not_align() -> None:
    paper_norm = normalize_for_alignment(
        "The primary outcome was all-cause mortality at 12 months."
    )
    score, start, end = align_quote(
        paper_norm, "participants reported unprecedented cosmic ray exposure"
    )
    assert score < 92
    assert start is None and end is None


def test_build_prompt_contains_no_registry_data() -> None:
    paper = make_paper()
    registry = RegistryRecord(
        nct_id="NCT00000000",
        title="Registry only title",
        outcomes=(
            RegisteredOutcome(
                id="P1",
                role="primary",
                measure="Testosterone normalization rate zzq",
                description="Registry-only description zzq",
                time_frame="Registry-only time frame zzq",
            ),
            RegisteredOutcome(
                id="S1",
                role="secondary",
                measure="Composite cardiovascular endpoint qwerty",
                description="Another registry-only description",
            ),
        ),
    )
    prompt = build_prompt(paper)
    prompt_lower = prompt.lower()
    for item in registry.outcomes:
        assert item.measure.lower() not in prompt_lower
        assert not item.description or item.description.lower() not in prompt_lower
        assert not item.time_frame or item.time_frame.lower() not in prompt_lower
    assert "zzq" not in prompt_lower
    assert "qwerty" not in prompt_lower

    parameters = inspect.signature(build_prompt).parameters
    assert list(parameters) == ["paper"]


def test_build_prompt_includes_sections_and_tables() -> None:
    prompt = build_prompt(make_paper())
    assert "[ABSTRACT]" in prompt
    assert "[METHODS]" in prompt
    assert "[RESULTS]" in prompt
    assert "All-cause mortality was 12% versus 15%" in prompt
    assert "Table 1:" in prompt
    assert "| All-cause mortality | 12% | 15% |" in prompt


@pytest.mark.parametrize("payload", valid_payloads())
def test_fake_llm_outputs_that_match_schema_validate(payload: dict) -> None:
    for item in payload["outcomes"]:
        ExtractedOutcome.model_validate(item)

    fake = FakeLLM([(payload, Usage())])
    aligned, _ = extract(make_paper(), fake)
    assert len(aligned) == len(payload["outcomes"])
    for item in aligned:
        assert item.aligned
        assert item.quote_start is not None and item.quote_end is not None


def test_malformed_first_response_triggers_exactly_one_retry() -> None:
    fake = FakeLLM(
        [
            ({"not_outcomes": []}, Usage(input_tokens=10, output_tokens=2, usd=0.001)),
            ({"outcomes": [outcome()]}, Usage(input_tokens=20, output_tokens=5, usd=0.002)),
        ]
    )
    aligned, usage = extract(make_paper(), fake)
    assert len(fake.calls) == 2
    assert len(aligned) == 1
    assert usage.input_tokens == 30
    assert usage.output_tokens == 7
    assert usage.usd == pytest.approx(0.003)


def test_two_malformed_responses_raise_clear_error() -> None:
    fake = FakeLLM(
        [
            ({"outcomes": "not-a-list"}, Usage()),
            ({"outcomes": [{"measure": "all-cause mortality"}]}, Usage()),
        ]
    )
    with pytest.raises(ExtractionError) as excinfo:
        extract(make_paper(), fake)
    assert len(fake.calls) == 2
    assert "2 attempts" in str(excinfo.value)


def test_exact_duplicate_outcomes_are_deduplicated() -> None:
    duplicated = outcome()
    fake = FakeLLM([({"outcomes": [duplicated, duplicated]}, Usage())])
    aligned, _ = extract(make_paper(), fake)
    assert len(aligned) == 1


def test_alignment_offsets_index_into_full_paper() -> None:
    fake = FakeLLM(
        [({"outcomes": [outcome(quote="Adults were randomised to treatment")]}, Usage())]
    )
    aligned, _ = extract(make_paper(), fake)
    item = aligned[0]
    paper_norm = normalize_for_alignment(make_paper().text)
    assert item.quote_start is not None and item.quote_end is not None
    assert paper_norm[item.quote_start:item.quote_end] == "adults were randomised to treatment"


def test_two_pass_merges_and_dedupes_by_measure_and_timepoint() -> None:
    fake = FakeLLM(
        [
            (
                {
                    "outcomes": [
                        outcome(
                            measure="Overall survival",
                            timepoint_raw="12 months",
                            quote="all-cause mortality at 12 months",
                            section="abstract",
                        )
                    ]
                },
                Usage(input_tokens=10, output_tokens=3, usd=0.001),
            ),
            (
                {
                    "outcomes": [
                        outcome(
                            measure="overall survival",
                            timepoint_raw="12 Months",
                            quote="All-cause mortality was 12%",
                            section="results",
                        ),
                        outcome(
                            measure="Quality of life",
                            timepoint_raw=None,
                            quote="quality of life improved",
                            section="results",
                        ),
                    ]
                },
                Usage(input_tokens=20, output_tokens=4, usd=0.002),
            ),
        ]
    )
    aligned, usage = extract_two_pass(make_paper(), fake)

    assert len(fake.calls) == 2
    assert "[ABSTRACT]" in fake.calls[0]["prompt"]
    assert "[METHODS]" in fake.calls[0]["prompt"]
    assert "[RESULTS]" not in fake.calls[0]["prompt"]
    assert "[RESULTS]" in fake.calls[1]["prompt"]
    assert "[TABLES]" in fake.calls[1]["prompt"]
    assert [item.outcome.measure for item in aligned] == ["Overall survival", "Quality of life"]
    assert usage.input_tokens == 30
    assert usage.output_tokens == 7


def test_openai_client_request_shape_and_cost(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRIALGUARD_LLM_BASE_URL", "https://llm.example.test/v1beta/openai")
    monkeypatch.setenv("TRIALGUARD_LLM_API_KEY", "test-secret-key")
    monkeypatch.setenv("TRIALGUARD_LLM_MODEL", "test-model")
    monkeypatch.setenv("TRIALGUARD_LLM_USD_PER_MTOK_IN", "0.30")
    monkeypatch.setenv("TRIALGUARD_LLM_USD_PER_MTOK_OUT", "2.50")
    monkeypatch.setenv("TRIALGUARD_LLM_REASONING_EFFORT", "none")

    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["authorization"] = request.headers.get("authorization")
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps({"outcomes": []})}}],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 500},
            },
        )

    http = httpx.Client(transport=httpx.MockTransport(handler))
    client = OpenAICompatibleClient(http)
    payload, usage = client.complete_json("prompt", OUTCOME_SCHEMA)

    assert payload == {"outcomes": []}
    assert captured["url"] == "https://llm.example.test/v1beta/openai/chat/completions"
    assert captured["authorization"] == "Bearer test-secret-key"
    body = captured["body"]
    assert body["model"] == "test-model"
    assert body["temperature"] == 0
    assert body["reasoning_effort"] == "none"
    assert body["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "outcomes", "schema": OUTCOME_SCHEMA, "strict": True},
    }
    assert usage.input_tokens == 1000
    assert usage.output_tokens == 500
    assert usage.usd == pytest.approx(0.0003 + 0.00125)


def test_openai_client_omits_reasoning_effort_when_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TRIALGUARD_LLM_REASONING_EFFORT", "")
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"outcomes": []}'}}],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0},
            },
        )

    client = OpenAICompatibleClient(httpx.Client(transport=httpx.MockTransport(handler)))
    client.complete_json("prompt", OUTCOME_SCHEMA)
    assert "reasoning_effort" not in captured["body"]


def test_openai_client_never_logs_api_key(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("TRIALGUARD_LLM_API_KEY", "super-secret-key-value")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"outcomes": []}'}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            },
        )

    caplog.set_level("DEBUG")
    client = OpenAICompatibleClient(httpx.Client(transport=httpx.MockTransport(handler)))
    client.complete_json("prompt", OUTCOME_SCHEMA)
    assert "super-secret-key-value" not in caplog.text


def test_openai_client_raises_on_http_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRIALGUARD_LLM_API_KEY", "test-key")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="upstream exploded")

    client = OpenAICompatibleClient(httpx.Client(transport=httpx.MockTransport(handler)))
    with pytest.raises(LLMError):
        client.complete_json("prompt", OUTCOME_SCHEMA)
