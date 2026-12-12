import json
from pathlib import Path

import httpx
import pytest

from trialguard.models import ResolvedIds
from trialguard.paper import (
    abstract_only,
    fetch_abstract,
    fetch_oa_paper,
    parse_jats,
    parse_pdf,
)

FIXTURES = Path(__file__).parent / "fixtures" / "paper"
JATS_XML = (FIXTURES / "PMC10994632.jats.xml").read_text(encoding="utf-8")
PDF_DATA = (FIXTURES / "two_column.pdf").read_bytes()


def names(paper):
    return [s.name for s in paper.sections]


def test_parse_jats_real_rct():
    paper = parse_jats(JATS_XML)
    assert paper.source == "oa_xml"
    assert {"abstract", "methods", "results", "discussion"} <= set(names(paper))
    assert "table" in names(paper)
    assert len(paper.tables) >= 1
    text = paper.text
    assert "\n\n".join(s.text for s in paper.sections) == text
    # reference list must be dropped
    assert "Multi-nutrient fortification of human milk" not in text
    assert "Cochrane" not in text


def test_parse_jats_table_markdown():
    paper = parse_jats(JATS_XML)
    table = paper.tables[0]
    assert table.startswith("Table 1.")
    assert "Baseline characteristics" in table
    assert "| Characteristic | UHM (n = 35) | FHM (n = 34) | PTF (n = 34) |" in table
    assert "| Boys | 20 (57) | 21 (62) | 19 (56) |" in table
    # every table-wrap produced a section and a tables entry
    assert len(paper.tables) == names(paper).count("table")


def test_parse_pdf_two_column():
    paper = parse_pdf(PDF_DATA)
    assert paper.source == "pdf"
    assert {"methods", "results", "discussion"} <= set(names(paper))
    # everything from the References heading onward is dropped
    assert "Roe P" not in paper.text
    assert "Smith J" not in paper.text
    assert len(paper.tables) == 1
    table = paper.tables[0]
    assert "| Outcome | Drug 10 mg | Placebo |" in table
    assert "| Response rate, % | 58 | 41 |" in table
    assert "| Mean change in score | -4.2 | -1.1 |" in table
    assert any(s.name == "table" and "Response rate" in s.text for s in paper.sections)


def test_abstract_only_banner_condition():
    paper = abstract_only("  Some paywalled abstract text.  ")
    assert paper.source == "abstract_only"
    assert paper.abstract_only
    assert paper.text == "Some paywalled abstract text."
    assert names(paper) == ["abstract"]
    assert paper.tables == ()


def _client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_fetch_oa_paper_replays_fixture():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/PMC10994632/fullTextXML")
        assert request.headers["User-Agent"].startswith("TrialGuard/")
        return httpx.Response(200, text=JATS_XML)

    paper = fetch_oa_paper("PMC10994632", _client(handler))
    assert paper is not None
    assert paper.source == "oa_xml"
    assert "methods" in names(paper)


def test_fetch_oa_paper_404_and_empty():
    def not_found(request):
        return httpx.Response(404)

    def empty(request):
        return httpx.Response(200, text="   ")

    assert fetch_oa_paper("PMC00000000", _client(not_found)) is None
    assert fetch_oa_paper("PMC00000000", _client(empty)) is None


def test_fetch_abstract_replays_fixture():
    payload = (FIXTURES / "search_core_38091960.json").read_bytes()

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/search")
        assert request.url.params["resultType"] == "core"
        return httpx.Response(200, content=payload)

    ids = ResolvedIds(
        nct_id="NCT00000000",
        pmid="38091960",
        pmcid="PMC10994632",
        doi="10.1159/000535498",
    )
    abstract = fetch_abstract(ids, _client(handler))
    assert abstract is not None
    assert "preterm infants" in abstract
    assert "<h4>" not in abstract


def test_fetch_abstract_no_ids_and_no_result():
    assert fetch_abstract(ResolvedIds(nct_id="NCT1"), _client(lambda r: httpx.Response(500))) is None

    def empty(request):
        return httpx.Response(200, json={"resultList": {"result": []}})

    ids = ResolvedIds(nct_id="NCT1", doi="10.1/xyz")
    assert fetch_abstract(ids, _client(empty)) is None
