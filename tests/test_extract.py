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
from trialguard.llm import LLMError, LLMResponseError, OpenAICompatibleClient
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
        "quote": "all-cause mortality at 12 months",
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
                outcome(
                    measure="quality of life",
                    quote="quality of life improved",
                ),
                outcome(quote="All-cause mortality was 12% versus 15%"),
            ]
        },
    ]


def completion_response(
    content: object,
    *,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    finish_reason: str = "stop",
) -> dict:
    return {
        "choices": [
            {
                "message": {"content": content},
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
        },
    }


def test_normalize_for_alignment_handles_paper_noise() -> None:
    assert normalize_for_alignment("  Myocar-\ndial  ﬁle  ") == "myocardial file"
    assert normalize_for_alignment("12–24—x −1") == "12-24-x -1"
    assert normalize_for_alignment("“a” ‘b’") == "\"a\" 'b'"
    assert normalize_for_alignment("ＡＳＡ") == "asa"
    assert normalize_for_alignment("a\u00a0b") == "a b"
    assert normalize_for_alignment("Hyper\u00adtension") == "hypertension"
    assert normalize_for_alignment("a\n\t b") == "a b"


def test_normalize_rejoins_soft_hyphen_wraps() -> None:
    assert (
        normalize_for_alignment("myocar\u00ad\ndial infarction")
        == "myocardial infarction"
    )
    assert (
        normalize_for_alignment("myocar\u00ad \n  dial") == "myocardial"
    )


def test_normalize_keeps_sign_before_number_at_line_end() -> None:
    assert (
        normalize_for_alignment("Mean change of \u2212\n2.4 points")
        == "mean change of -2.4 points"
    )
    assert normalize_for_alignment("a score of 3\u2013\n4 points") == "a score of 3-4 points"


def test_normalize_keeps_separator_dash_before_words() -> None:
    assert normalize_for_alignment("Table 1 -\nOutcomes") == "table 1 - outcomes"
    assert normalize_for_alignment("trial\u2014\nplacebo") == "trial- placebo"


def test_normalize_only_rejoins_hyphen_between_letters() -> None:
    assert normalize_for_alignment("myocar-\ndial") == "myocardial"
    assert normalize_for_alignment("12-\nweeks") == "12- weeks"
    assert normalize_for_alignment("12-\n24") == "12-24"


def test_align_quote_exact_fast_path() -> None:
    paper_norm = normalize_for_alignment("The primary outcome was all-cause mortality.")
    score, start, end = align_quote(
        paper_norm, "the primary outcome was all-cause mortality"
    )
    assert score == 100.0
    assert start is not None and end is not None
    assert paper_norm[start:end] == "the primary outcome was all-cause mortality"


@pytest.mark.parametrize("quote", ["e", "the", "heart fail", "for 24 mo", "at 12 months"])
def test_trivial_quotes_do_not_align(quote: str) -> None:
    paper_norm = normalize_for_alignment(
        "The primary outcome was all-cause mortality at 12 months."
    )
    assert align_quote(paper_norm, quote) == (0.0, None, None)


def test_short_three_word_quote_aligns() -> None:
    paper_norm = normalize_for_alignment("Pain at rest was lower in the treatment arm.")
    score, start, end = align_quote(paper_norm, "the treatment arm")
    assert score == 100.0 and paper_norm[start:end] == "the treatment arm"
    assert align_quote(paper_norm, "Pain at rest") == (0.0, None, None)


@pytest.mark.parametrize(
    "quote",
    [
        "overall survival improved markedly at 2 years. a",
        "overall survival improved markedly at 2 years. in",
        "x overall survival improved markedly at 2 years",
    ],
)
def test_fuzzy_snap_does_not_bleed_into_the_neighbouring_sentence(quote: str) -> None:
    paper_norm = normalize_for_alignment(
        "Baseline data were balanced. Overall survival improved markedly at two years. "
        "Adverse events were rare."
    )
    _, start, end = align_quote(paper_norm, quote)
    assert start is None or paper_norm[start:end] == "overall survival improved markedly at two years"


@pytest.mark.parametrize(
    ("paper", "quote", "expected"),
    [
        (
            "Mean change from baseline in HbA1c was -1.5 points.",
            "mean change from baseline in hba1c is -1.5",
            "mean change from baseline in hba1c was -1.5",
        ),
        (
            "All-cause mortality at 12 months was 12.4% versus 15.1%.",
            "all cause mortality at 12 months was 12.4% versus 15.1%",
            "all-cause mortality at 12 months was 12.4% versus 15.1%",
        ),
        (
            "The primary outcome was mortality with hazard ratio 0.75 (95% CI 0.65-0.86).",
            "primary outcome was mortality, hazard ratio 0.75 (95% ci 0.65-0.86)",
            "primary outcome was mortality with hazard ratio 0.75 (95% ci 0.65-0.86)",
        ),
        (
            "Baseline data were balanced. Overall survival improved markedly at 2 years. Adverse events were rare.",
            "overall survival improved markedly at two years.",
            "overall survival improved markedly at 2 years",
        ),
        (
            "Overall survival improved markedly at 1 year. Serious adverse events were rare.",
            "overall survival improved markedly at 1 yr.",
            "overall survival improved markedly at 1 year",
        ),
        (
            "Hazard ratio 0.75 (95% CI 0.65-0.86) for all-cause mortality at 12 months.",
            "(95% ci 0.65-0.86) for all cause mortality at 12 months",
            "(95% ci 0.65-0.86) for all-cause mortality at 12 months",
        ),
    ],
)
def test_fuzzy_snap_keeps_numbers_and_brackets_and_stops_at_sentence_end(paper, quote, expected) -> None:
    paper_norm = normalize_for_alignment(paper)
    score, start, end = align_quote(paper_norm, quote)
    assert score >= 92
    assert paper_norm[start:end] == expected


def test_exact_match_does_not_land_inside_a_longer_word() -> None:
    paper_norm = normalize_for_alignment(
        "Results showed non-all-cause mortality was 8%. All-cause mortality was 12%."
    )
    score, start, end = align_quote(paper_norm, "all-cause mortality was")
    assert score == 100.0
    assert start == paper_norm.index("all-cause mortality was 12%")


def test_quote_needs_a_letter_but_table_rows_still_align() -> None:
    paper_norm = normalize_for_alignment("Codes 1.2.3.4.5.6.7.8 were assigned to sites.")
    assert align_quote(paper_norm, "1.2.3.4.5.6.7.8") == (0.0, None, None)
    row = "| Degeneration | 0.53 \u00b1 0.18 | 0.42 \u00b1 0.16 | 0.236 |"
    paper_norm = normalize_for_alignment(f"Table 3\n{row}\n| Excellent | 4.03 | 1.54 | 0.003 |")
    score, start, end = align_quote(paper_norm, row)
    assert score == 100.0 and paper_norm[start:end] == normalize_for_alignment(row)


@pytest.mark.parametrize(
    ("paper", "quote"),
    [
        ("Table 2: |subgroup-1|subgroup-2|subgroup-3|subgroup-4|all-cause-mortality|12.4%|15.1%| End.", "all cause-mortality"),
        ("Results: alpha-beta-gamma-delta-epsilon-zeta-eta-theta-all-cause-mortality-rate-final. Done.", "all-cause-mortality"),
        ("Results showed non-all-cause mortality was 8%.", "all-cause mortality"),
        ("Patients experienced non-fatal myocardial infarction at 12 months.", "fatal myocardial infarction at 12 months"),
    ],
)
def test_alignment_never_returns_a_span_unlike_the_quote(paper: str, quote: str) -> None:
    paper_norm = normalize_for_alignment(paper)
    score, start, end = align_quote(paper_norm, quote)
    if start is not None:
        assert fuzz.ratio(paper_norm[start:end], normalize_for_alignment(quote)) >= 92


@pytest.mark.parametrize(
    ("paper", "quote"),
    [
        ("Patients(all-cause mortality was 12.4%) improved.", "(all-cause mortality was 12.4%)"),
        ("All-cause mortality was 12% (p<0.001);adverse events were rare.", "all-cause mortality was 12% (p<0.001);"),
    ],
)
def test_punctuation_edged_quotes_take_the_exact_path(paper: str, quote: str) -> None:
    paper_norm = normalize_for_alignment(paper)
    score, start, end = align_quote(paper_norm, quote)
    assert score == 100.0
    assert paper_norm[start:end] == normalize_for_alignment(quote)


def test_quote_longer_than_paper_does_not_align() -> None:
    paper_norm = normalize_for_alignment("Results showed reduced mortality.")
    fabricated = (
        "Fabricated preamble here. results showed reduced mortality. "
        "Fabricated postscript here."
    )
    assert len(normalize_for_alignment(fabricated)) > len(paper_norm)
    assert align_quote(paper_norm, fabricated) == (0.0, None, None)


def test_quote_corpus_aligns_with_correct_offsets() -> None:
    pairs = json.loads((FIXTURES / "quote_pairs.json").read_text(encoding="utf-8"))
    assert len(pairs) >= 20

    aligned = 0
    fuzzy_seen = 0
    for pair in pairs:
        paper_norm = normalize_for_alignment(pair["paper"])
        quote_norm = normalize_for_alignment(pair["quote"])
        if pair["kind"] == "fuzzy":
            assert paper_norm.find(quote_norm) == -1
        score, start, end = align_quote(paper_norm, pair["quote"])

        if score < 92 or start is None or end is None:
            continue
        aligned += 1
        assert 0 <= start < end <= len(paper_norm)
        fragment = paper_norm[start:end]
        if pair["kind"] == "exact":
            assert fragment == quote_norm
        else:
            fuzzy_seen += 1
            assert fuzz.ratio(fragment, quote_norm) >= 90
            if "expected" in pair:
                assert pair["expected"] in fragment

    assert aligned / len(pairs) >= 0.95
    assert fuzzy_seen >= 8


def test_fuzzy_offsets_snap_to_word_boundaries() -> None:
    paper_norm = normalize_for_alignment(
        "The primary endpoint was all-cause mortality at 12 months."
    )
    score, start, end = align_quote(
        paper_norm, "primary endpoint: all-cause mortality at 12 months"
    )
    assert score >= 92
    assert start is not None and end is not None
    assert paper_norm[start:end] == "primary endpoint was all-cause mortality at 12 months"

    paper_norm = normalize_for_alignment(
        "Secondary outcomes included stroke and myocardial infarction."
    )
    score, start, end = align_quote(
        paper_norm, "secondary outcomes include stroke and myocardial infarction"
    )
    assert score >= 92
    assert start is not None and end is not None
    fragment = paper_norm[start:end]
    assert fragment == "secondary outcomes included stroke and myocardial infarction"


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


def test_build_prompt_does_not_duplicate_table_sections() -> None:
    table_md = "| Outcome | Treatment | Control |\n| All-cause mortality | 12% | 15% |"
    paper = Paper(
        source="oa_xml",
        text=f"Results text.\n{table_md}",
        sections=(
            PaperSection(name="results", text="Results text."),
            PaperSection(name="table", text=table_md),
        ),
        tables=(table_md,),
    )
    prompt = build_prompt(paper)
    assert prompt.count(table_md) == 1
    assert "[TABLE]" in prompt
    assert "[TABLES]" not in prompt


def test_build_prompt_appends_tables_when_no_table_section() -> None:
    table_md = "| Outcome | Result |\n| Mortality | 12% |"
    paper = Paper(
        source="oa_xml",
        text=f"Results text.\n{table_md}",
        sections=(PaperSection(name="results", text="Results text."),),
        tables=(table_md,),
    )
    prompt = build_prompt(paper)
    assert prompt.count(table_md) == 1
    assert "[TABLES]" in prompt


def test_build_prompt_falls_back_to_paper_text() -> None:
    paper = Paper(source="abstract_only", text="Only the abstract text.", sections=(), tables=())
    prompt = build_prompt(paper)
    assert "Only the abstract text." in prompt


def test_build_prompt_covers_recall_edge_cases() -> None:
    prompt = build_prompt(make_paper()).lower()
    assert "adverse-event" in prompt
    assert "post-hoc" in prompt
    assert "table" in prompt
    assert "one entry per timepoint" in prompt
    assert "proportion" in prompt
    assert "this trial" in prompt
    assert "verbatim" in prompt
    assert '"table"' in prompt or '"other"' in prompt


def test_build_prompt_excludes_baseline_characteristics_but_not_outcomes_measured_on_them() -> None:
    prompt = build_prompt(make_paper())
    assert "Do NOT extract baseline or demographic characteristics" in prompt
    assert "only when the paper measures it as an outcome" in prompt
    assert "List each distinct outcome once" in prompt


def test_build_prompt_skips_references_section() -> None:
    paper = Paper(
        source="oa_xml",
        text="Real results. Smith J cited trial.",
        sections=(
            PaperSection(name="results", text="Real results."),
            PaperSection(name="references", text="Smith J cited trial."),
        ),
    )
    prompt = build_prompt(paper)
    assert "Real results." in prompt
    assert "Smith J cited trial." not in prompt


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


def test_retry_prompt_notes_the_previous_error() -> None:
    fake = FakeLLM(
        [
            ({"not_outcomes": []}, Usage()),
            ({"outcomes": []}, Usage()),
        ]
    )
    extract(make_paper(), fake)
    assert len(fake.calls) == 2
    assert fake.calls[1]["prompt"] != fake.calls[0]["prompt"]
    assert "rejected" in fake.calls[1]["prompt"]
    assert "outcomes" in fake.calls[1]["prompt"]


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


def test_blank_measure_is_rejected() -> None:
    bad = {"outcomes": [outcome(measure="   ")]}
    fake = FakeLLM([(bad, Usage()), (bad, Usage())])
    with pytest.raises(ExtractionError):
        extract(make_paper(), fake)
    assert len(fake.calls) == 2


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
                            quote="All-cause mortality was 12% versus 15%",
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
    assert "All-cause mortality was 12% versus 15%" not in fake.calls[0]["prompt"]
    assert "All-cause mortality was 12% versus 15%" in fake.calls[1]["prompt"]
    assert "[TABLES]" in fake.calls[1]["prompt"]
    assert [item.outcome.measure for item in aligned] == ["Overall survival", "Quality of life"]
    assert usage.input_tokens == 30
    assert usage.output_tokens == 7


def test_two_pass_keeps_other_sections_in_second_pass() -> None:
    paper = Paper(
        source="oa_xml",
        text="Abstract text here. Supplementary outcome details follow.",
        sections=(
            PaperSection(name="abstract", text="Abstract text here."),
            PaperSection(name="other", text="Supplementary outcome details follow."),
        ),
    )
    fake = FakeLLM(
        [
            ({"outcomes": []}, Usage()),
            ({"outcomes": []}, Usage()),
        ]
    )
    extract_two_pass(paper, fake)
    assert len(fake.calls) == 2
    assert "Supplementary outcome details follow." not in fake.calls[0]["prompt"]
    assert "Supplementary outcome details follow." in fake.calls[1]["prompt"]


def test_two_pass_prefers_aligned_and_richer_duplicate() -> None:
    paper = Paper(
        source="oa_xml",
        text=(
            "Abstract mentions overall survival at 12 months. "
            "Results: overall survival hazard ratio 0.80 at 12 months."
        ),
        sections=(
            PaperSection(
                name="abstract",
                text="Abstract mentions overall survival at 12 months.",
            ),
            PaperSection(
                name="results",
                text="Results: overall survival hazard ratio 0.80 at 12 months.",
            ),
        ),
    )
    fake = FakeLLM(
        [
            (
                {
                    "outcomes": [
                        outcome(
                            measure="Overall survival",
                            timepoint_raw="12 months",
                            metric=None,
                            reported_role="unspecified",
                            quote="overall survival at 12 months",
                            section="abstract",
                        )
                    ]
                },
                Usage(),
            ),
            (
                {
                    "outcomes": [
                        outcome(
                            measure="overall survival",
                            timepoint_raw="12 months",
                            metric="hazard ratio",
                            reported_role="secondary",
                            quote="overall survival hazard ratio 0.80 at 12 months",
                            section="results",
                        )
                    ]
                },
                Usage(),
            ),
        ]
    )
    aligned, _ = extract_two_pass(paper, fake)
    assert len(aligned) == 1
    item = aligned[0]
    assert item.outcome.metric == "hazard ratio"
    assert item.outcome.reported_role == "secondary"
    assert item.aligned


def test_distinct_metrics_at_same_timepoint_survive() -> None:
    paper = Paper(
        source="oa_xml",
        text=(
            "HbA1c mean change was -0.5%. "
            "HbA1c responder proportion was 40% at 24 weeks."
        ),
        sections=(
            PaperSection(
                name="results",
                text=(
                    "HbA1c mean change was -0.5%. "
                    "HbA1c responder proportion was 40% at 24 weeks."
                ),
            ),
        ),
    )
    fake = FakeLLM(
        [
            (
                {
                    "outcomes": [
                        outcome(
                            measure="HbA1c",
                            timepoint_raw="24 weeks",
                            metric="mean change",
                            quote="hba1c mean change was -0.5%",
                        ),
                        outcome(
                            measure="HbA1c",
                            timepoint_raw="24 weeks",
                            metric="proportion",
                            quote="hba1c responder proportion was 40%",
                        ),
                    ]
                },
                Usage(),
            )
        ]
    )
    aligned, _ = extract(paper, fake)
    assert len(aligned) == 2
    assert {item.outcome.metric for item in aligned} == {"mean change", "proportion"}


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
            json=completion_response(
                json.dumps({"outcomes": []}), prompt_tokens=1000, completion_tokens=500
            ),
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


def test_reasoning_effort_defaults_to_none_for_every_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TRIALGUARD_LLM_REASONING_EFFORT", raising=False)
    bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json=completion_response('{"outcomes": []}'))

    http = httpx.Client(transport=httpx.MockTransport(handler))
    for model in ("deepseek/deepseek-v4.1-flash", "openai/gpt-6-luna", "gemini-2.5-pro"):
        with OpenAICompatibleClient(http, model=model) as client:
            client.complete_json("p", OUTCOME_SCHEMA)
        assert bodies[-1]["reasoning_effort"] == "none", model

    with OpenAICompatibleClient(http, model="m", reasoning_effort="") as client:
        client.complete_json("p", OUTCOME_SCHEMA)
    assert "reasoning_effort" not in bodies[-1]


def _client_returning(body: dict, **kwargs) -> OpenAICompatibleClient:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=json.dumps(body), headers={"content-type": "application/json"})

    return OpenAICompatibleClient(
        httpx.Client(transport=httpx.MockTransport(handler)),
        usd_per_mtok_in=0.30,
        usd_per_mtok_out=2.50,
        **kwargs,
    )


@pytest.mark.parametrize(
    ("cost", "expected"),
    [
        (0.00042, 0.00042),
        (0, 0.0),
        (None, 0.0003 + 0.00125),
        (True, 0.0003 + 0.00125),
        ("0.1", 0.0003 + 0.00125),
        (float("nan"), 0.0003 + 0.00125),
        (float("inf"), 0.0003 + 0.00125),
        (-0.5, 0.0003 + 0.00125),
    ],
)
def test_reported_usage_cost_wins_over_list_prices(cost, expected) -> None:
    body = completion_response('{"outcomes": []}', prompt_tokens=1000, completion_tokens=500)
    body["usage"]["cost"] = cost
    _, usage = _client_returning(body).complete_json("p", OUTCOME_SCHEMA)
    assert usage.usd == pytest.approx(expected)


def test_content_parts_with_null_text_are_skipped() -> None:
    body = completion_response(
        [{"type": "text", "text": None}, {"type": "text", "text": 123}, {"type": "text", "text": '{"outcomes": []}'}]
    )
    payload, _ = _client_returning(body).complete_json("p", OUTCOME_SCHEMA)
    assert payload == {"outcomes": []}


def test_api_key_straddling_the_error_body_limit_is_redacted() -> None:
    key = "sk-or-straddle-secret"
    text = "x" * (1000 - 5) + key + " trailing"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text=text)

    client = OpenAICompatibleClient(
        httpx.Client(transport=httpx.MockTransport(handler)), api_key=key
    )
    with pytest.raises(LLMError) as excinfo:
        client.complete_json("p", OUTCOME_SCHEMA)
    assert key[:5] not in str(excinfo.value).split("HTTP 401: ")[1][-20:]
    assert "***" in str(excinfo.value)


def test_blank_metric_does_not_overwrite_a_real_one() -> None:
    fake = FakeLLM(
        [
            (
                {
                    "outcomes": [
                        outcome(metric="", timepoint_raw="12 months"),
                        outcome(metric="risk ratio", quote="All-cause mortality was 12% versus 15%"),
                    ]
                },
                Usage(),
            )
        ]
    )
    aligned, _ = extract(make_paper(), fake)
    assert [item.outcome.metric for item in aligned] == ["risk ratio"]


def test_soft_hyphen_metric_counts_as_blank() -> None:
    fake = FakeLLM(
        [
            (
                {
                    "outcomes": [
                        outcome(metric="\u00ad"),
                        outcome(metric="risk ratio", quote="All-cause mortality was 12% versus 15%"),
                    ]
                },
                Usage(),
            )
        ]
    )
    aligned, _ = extract(make_paper(), fake)
    assert [item.outcome.metric for item in aligned] == ["risk ratio"]


def test_key_and_reasoning_effort_are_stripped() -> None:
    client = OpenAICompatibleClient(api_key="sk-or-abc\n", model="m", reasoning_effort="  ")
    assert client._headers()["Authorization"] == "Bearer sk-or-abc"
    assert client.reasoning_effort == ""


def test_blank_timepoint_is_treated_as_missing() -> None:
    fake = FakeLLM([({"outcomes": [outcome(timepoint_raw="  ")]}, Usage())])
    aligned, _ = extract(make_paper(), fake)
    assert aligned[0].outcome.timepoint_raw is None


def test_openai_client_omits_reasoning_effort_when_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TRIALGUARD_LLM_REASONING_EFFORT", "")
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json=completion_response('{"outcomes": []}'))

    client = OpenAICompatibleClient(httpx.Client(transport=httpx.MockTransport(handler)))
    client.complete_json("prompt", OUTCOME_SCHEMA)
    assert "reasoning_effort" not in captured["body"]


def test_openai_client_never_logs_api_key(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("TRIALGUARD_LLM_API_KEY", "super-secret-key-value")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=completion_response('{"outcomes": []}'))

    caplog.set_level("DEBUG")
    client = OpenAICompatibleClient(httpx.Client(transport=httpx.MockTransport(handler)))
    client.complete_json("prompt", OUTCOME_SCHEMA)
    assert "super-secret-key-value" not in caplog.text
    assert "super-secret-key-value" not in repr(client)


def test_openai_client_repr_hides_api_key() -> None:
    client = OpenAICompatibleClient(api_key="sk-live-secret", model="m")
    assert "sk-live-secret" not in repr(client)
    assert "m" in repr(client)


def test_openai_client_raises_on_http_error_with_status_and_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TRIALGUARD_LLM_API_KEY", "leak-me-not")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, text='INVALID_ARGUMENT for key leak-me-not ' + "x" * 2000)

    client = OpenAICompatibleClient(httpx.Client(transport=httpx.MockTransport(handler)))
    with pytest.raises(LLMError) as excinfo:
        client.complete_json("prompt", OUTCOME_SCHEMA)
    message = str(excinfo.value)
    assert "HTTP 400" in message
    assert "INVALID_ARGUMENT" in message
    assert "leak-me-not" not in message
    assert len(message) < 1200


def test_usage_from_failed_attempt_is_summed_on_retry() -> None:
    requests: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        if len(requests) == 1:
            return httpx.Response(
                200,
                json=completion_response(
                    "{this is not json", prompt_tokens=100, completion_tokens=40
                ),
            )
        return httpx.Response(
            200,
            json=completion_response(
                json.dumps({"outcomes": [outcome()]}),
                prompt_tokens=200,
                completion_tokens=90,
            ),
        )

    client = OpenAICompatibleClient(httpx.Client(transport=httpx.MockTransport(handler)))
    aligned, usage = extract(make_paper(), client)

    assert len(requests) == 2
    assert "rejected" in requests[1]["messages"][0]["content"]
    assert len(aligned) == 1
    assert usage.input_tokens == 300
    assert usage.output_tokens == 130


def test_markdown_fenced_json_is_parsed() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=completion_response(
                "```json\n" + json.dumps({"outcomes": []}) + "\n```",
                prompt_tokens=5,
                completion_tokens=3,
            ),
        )

    client = OpenAICompatibleClient(httpx.Client(transport=httpx.MockTransport(handler)))
    payload, usage = client.complete_json("prompt", OUTCOME_SCHEMA)
    assert payload == {"outcomes": []}
    assert usage.input_tokens == 5


def test_content_none_and_finish_reason_length_are_failed_attempts() -> None:
    responses = iter(
        [
            completion_response(None, prompt_tokens=10, completion_tokens=5),
            completion_response(
                json.dumps({"outcomes": []}),
                prompt_tokens=10,
                completion_tokens=5,
                finish_reason="length",
            ),
            completion_response(
                json.dumps({"outcomes": []}), prompt_tokens=10, completion_tokens=5
            ),
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=next(responses))

    client = OpenAICompatibleClient(httpx.Client(transport=httpx.MockTransport(handler)))
    for _ in range(2):
        with pytest.raises(LLMResponseError) as excinfo:
            client.complete_json("prompt", OUTCOME_SCHEMA)
        assert excinfo.value.usage.input_tokens == 10
        assert excinfo.value.usage.output_tokens == 5
    payload, usage = client.complete_json("prompt", OUTCOME_SCHEMA)
    assert payload == {"outcomes": []}
    assert usage.input_tokens == 10
    assert usage.output_tokens == 5


def test_llm_response_error_carries_usage() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=completion_response("garbage{", prompt_tokens=7, completion_tokens=3),
        )

    client = OpenAICompatibleClient(httpx.Client(transport=httpx.MockTransport(handler)))
    with pytest.raises(LLMResponseError) as excinfo:
        client.complete_json("prompt", OUTCOME_SCHEMA)
    assert excinfo.value.usage.input_tokens == 7
    assert excinfo.value.usage.output_tokens == 3


def test_outcome_schema_is_strict_mode_legal() -> None:
    def walk(node: object, path: str) -> None:
        if not isinstance(node, dict):
            return
        node_type = node.get("type")
        if isinstance(node_type, list):
            assert "null" in node_type, path
            assert all(isinstance(item, str) for item in node_type), path
        if "properties" in node:
            assert node.get("additionalProperties") is False, path
            properties = node["properties"]
            assert set(node.get("required", [])) == set(properties), path
            for name, subschema in properties.items():
                walk(subschema, f"{path}.{name}")
        if node_type == "array" or "items" in node:
            walk(node.get("items"), f"{path}[]")

    walk(OUTCOME_SCHEMA, "outcome_schema")


def test_openai_client_context_manager_closes_owned_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TRIALGUARD_LLM_BASE_URL", "http://unused.invalid")
    with OpenAICompatibleClient() as client:
        assert client.base_url == "http://unused.invalid"
        inner = client._client
    assert inner.is_closed


@pytest.mark.parametrize("raw", ["nan", "inf", "-1"])
def test_bad_price_env_values_fall_back_to_defaults(monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
    monkeypatch.setenv("TRIALGUARD_LLM_USD_PER_MTOK_IN", raw)
    client = OpenAICompatibleClient(api_key="k", model="m")
    assert client.usd_per_mtok_in == 0.05
    assert client.usd_per_mtok_out == pytest.approx(0.48) or "TRIALGUARD_LLM_USD_PER_MTOK_OUT" in __import__("os").environ


def test_transport_errors_never_carry_the_api_key() -> None:
    key = "sk-or-transport-secret"

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"failed for {key}", request=request)

    client = OpenAICompatibleClient(httpx.Client(transport=httpx.MockTransport(handler)), api_key=key)
    with pytest.raises(LLMError) as excinfo:
        client.complete_json("p", OUTCOME_SCHEMA)
    assert key not in str(excinfo.value)


@pytest.mark.parametrize(
    ("paper", "quote"),
    [
        ("The trial ran in 18 centres. Primary endpoint was all-cause mortality at 12 months.", "The primary endpoint was all-cause mortality at 12 months"),
        ("Results showed non-all-cause mortality was 8%.", "all-cause mortality"),
        ("Patients experienced non-fatal myocardial infarction at 12 months.", "fatal myocardial infarction at 12 months"),
        ("All-cause mortality was 112.4% versus 15.1% at 12 months.", "12.4% versus 15.1% at 12 months"),
        ("Mean HbA1c change was -1.5% at 24 weeks in active arm.", "1.5% at 24 weeks in active arm"),
        ("Results: alpha-beta-gamma-delta-epsilon-all-cause-mortality. Done.", "all-cause-mortality"),
        ("Results showed non-all-cause mortality was 8%.", "-all-cause mortality was 8%"),
    ],
)
def test_aligned_spans_start_and_end_on_token_boundaries(paper: str, quote: str) -> None:
    paper_norm = normalize_for_alignment(paper)
    _, start, end = align_quote(paper_norm, quote)
    if start is not None:
        assert start == 0 or paper_norm[start - 1] == " "
        assert end == len(paper_norm) or paper_norm[end] in " .,;:"


@pytest.mark.parametrize(
    "paper",
    [
        "Overall survival improved markedly at 2 years. A total of 5 patients died.",
        "Overall survival improved markedly at 2 years. In the control arm it did not.",
    ],
)
def test_short_next_sentence_starters_are_not_pulled_in(paper: str) -> None:
    paper_norm = normalize_for_alignment(paper)
    _, start, end = align_quote(paper_norm, "overall survival improved markedly at two years.")
    assert start is None or paper_norm[start:end] == "overall survival improved markedly at 2 years"


@pytest.mark.parametrize(("raw", "expected"), [(-5, 0), ("abc", 0), (True, 0), ("12", 12), (None, 0)])
def test_token_counts_are_clamped(raw, expected) -> None:
    body = completion_response('{"outcomes": []}')
    body["usage"]["prompt_tokens"] = raw
    _, usage = _client_returning(body).complete_json("p", OUTCOME_SCHEMA)
    assert usage.input_tokens == expected


def test_redacted_transport_error_does_not_chain_the_original() -> None:
    key = "sk-or-chain-secret"

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"failed for {key}", request=request)

    client = OpenAICompatibleClient(httpx.Client(transport=httpx.MockTransport(handler)), api_key=key)
    with pytest.raises(LLMError) as excinfo:
        client.complete_json("p", OUTCOME_SCHEMA)
    assert excinfo.value.__cause__ is None


def test_explicit_nan_price_falls_back() -> None:
    assert OpenAICompatibleClient(api_key="k", model="m", usd_per_mtok_in=float("nan")).usd_per_mtok_in == 0.05


def _sent_payload(base_url: str, monkeypatch, providers: str | None = None) -> dict:
    if providers is not None:
        monkeypatch.setenv("TRIALGUARD_LLM_PROVIDERS", providers)
    sent: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        body = {"choices": [{"message": {"content": json.dumps({"outcomes": []})}}], "usage": {}}
        return httpx.Response(200, content=json.dumps(body), headers={"content-type": "application/json"})

    client = OpenAICompatibleClient(
        httpx.Client(transport=httpx.MockTransport(handler)), base_url=base_url, api_key="k"
    )
    client.complete_json("p", OUTCOME_SCHEMA)
    return sent[0]


def test_openrouter_requests_pin_a_provider_order_and_seed(monkeypatch):
    payload = _sent_payload("https://openrouter.ai/api/v1", monkeypatch, "deepinfra/fp8, parasail/fp8")
    assert payload["seed"] == 0
    assert payload["provider"] == {
        "order": ["deepinfra/fp8", "parasail/fp8"],
        "allow_fallbacks": True,
        "require_parameters": True,
    }


def test_other_endpoints_get_no_openrouter_routing_fields(monkeypatch):
    payload = _sent_payload("http://localhost:8000/v1", monkeypatch)
    assert "provider" not in payload and "seed" not in payload


def test_outcome_schema_and_prompt_include_kind() -> None:
    item_schema = OUTCOME_SCHEMA["properties"]["outcomes"]["items"]
    assert "kind" in item_schema["required"]
    assert set(item_schema["properties"]["kind"]["enum"]) == {
        "endpoint",
        "subgroup",
        "safety_event",
        "baseline",
        "sensitivity",
        "process",
    }
    prompt = build_prompt(make_paper())
    assert "kind" in prompt


def test_kind_is_validated_and_defaults_to_endpoint() -> None:
    from trialguard.extract import _validate_payload

    payload = {"outcomes": [{"measure": "x", "quote": "q", "section": "results"}]}
    outcomes = _validate_payload(payload)
    assert outcomes[0].kind == "endpoint"
