import base64
import json
import time
from pathlib import Path

import httpx
import pytest

from trialguard.models import ResolvedIds
from trialguard.paper import (
    PaperParseError,
    abstract_only,
    fetch_abstract,
    fetch_oa_paper,
    parse_jats,
    parse_pdf,
)
FIXTURES = Path(__file__).parent / "fixtures" / "paper"
JATS_XML = (FIXTURES / "PMC4700047.jats.xml").read_text(encoding="utf-8")
PDF_DATA = (FIXTURES / "two_column.pdf").read_bytes()

# A one-page PDF encrypted with RC4-128 (generated once with pypdf and embedded
# so the test needs no writer dependency). PDFium refuses it without a password.
ENCRYPTED_PDF = base64.b64decode(
    "JVBERi0xLjMKJeLjz9MKMSAwIG9iago8PAovUHJvZHVjZXIgPDI1MTIxNjlmNTQ+Cj4+CmVuZG9iagoy"
    "IDAgb2JqCjw8Ci9UeXBlIC9QYWdlcwovQ291bnQgMQovS2lkcyBbIDQgMCBSIF0KPj4KZW5kb2Jq"
    "CjMgMCBvYmoKPDwKL1R5cGUgL0NhdGFsb2cKL1BhZ2VzIDIgMCBSCj4+CmVuZG9iago0IDAgb2Jq"
    "Cjw8Ci9UeXBlIC9QYWdlCi9SZXNvdXJjZXMgPDwKPj4KL01lZGlhQm94IFsgMC4wIDAuMCA2MTIg"
    "NzkyIF0KL1BhcmVudCAyIDAgUgo+PgplbmRvYmoKNSAwIG9iago8PAovViAyCi9SIDMKL0xlbmd0"
    "aCAxMjgKL1AgNDI5NDk2NzI5MgovRmlsdGVyIC9TdGFuZGFyZAovTyA8MGRiNTg1NWZjNTMyNjU2"
    "OWU3NjU5MDZjYWY2NGU0NDI5YTRjMjBkNmU5OTZmZGVmOTYzZTliNTA4MGY5ZTA4Mz4KL1UgPGIz"
    "NDdiMmI5OGRiMjAwYThlMzFmNGM0Y2I1ZjI0NTNkMjhiZjRlNWU0ZTc1OGE0MTY0MDA0ZTU2ZmZm"
    "YTAxMDg+Cj4+CmVuZG9iagp4cmVmCjAgNgowMDAwMDAwMDAwIDY1NTM1IGYgCjAwMDAwMDAwMTUg"
    "MDAwMDAgbiAKMDAwMDAwMDA1OSAwMDAwMCBuIAowMDAwMDAwMTE4IDAwMDAwIG4gCjAwMDAwMDAx"
    "NjcgMDAwMDAgbiAKMDAwMDAwMDI2MSAwMDAwMCBuIAp0cmFpbGVyCjw8Ci9TaXplIDYKL1Jvb3Qg"
    "MyAwIFIKL0luZm8gMSAwIFIKL0lEIFsgPDU0MTllYzQ0ODQyNzU3ZWUwMTUyOTQ0ODAwMjJkOGYz"
    "PiA8NTQxOWVjNDQ4NDI3NTdlZTAxNTI5NDQ4MDAyMmQ4ZjM+IF0KL0VuY3J5cHQgNSAwIFIKPj4K"
    "c3RhcnR4cmVmCjQ3NgolJUVPRgo="
)


def names(paper):
    return [s.name for s in paper.sections]


def _client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


# --- synthetic PDF writer -------------------------------------------------

PAGE_H = 792


def _escape(s: str) -> str:
    return s.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")


def _stream(items) -> bytes:
    ops = []
    for item in items:
        if item[0] == "rule":  # ("rule", x1, top1, x2, top2)
            _, x1, top1, x2, top2 = item
            ops.append(f"{x1} {PAGE_H - top1} m {x2} {PAGE_H - top2} l S")
        else:  # ("text", x, top, size, bold, value)
            _, x, top, size, bold, value = item
            font = "F2" if bold else "F1"
            ops.append(
                f"BT /{font} {size} Tf 1 0 0 1 {x} {PAGE_H - top} Tm "
                f"({_escape(value)}) Tj ET"
            )
    return "\n".join(ops).encode("ascii")


def _make_pdf(pages: list[list]) -> bytes:
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".encode(),
        (b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
         b"/Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> /Contents 4 0 R >>"),
        b"<< /Length 0 >>\nstream\n\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>",
    ]
    # For multiple pages the page and content objects are appended dynamically.
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    extra = []
    kids = []
    next_id = len(objects) + 1
    for page in pages:
        stream = _stream(page)
        content_id = next_id
        page_id = next_id + 1
        extra.append((content_id, b"<< /Length " + str(len(stream)).encode()
                      + b" >>\nstream\n" + stream + b"\nendstream"))
        extra.append((page_id, (b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                                b"/Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> "
                                b"/Contents " + str(content_id).encode() + b" 0 R >>")))
        kids.append(page_id)
        next_id += 2
    objects[1] = (f"<< /Type /Pages /Kids [{' '.join(f'{k} 0 R' for k in kids)}] "
                  f"/Count {len(kids)} >>").encode()
    all_objects = [obj for obj in objects] + [obj for _, obj in extra]
    ids = list(range(1, len(objects) + 1)) + [i for i, _ in extra]
    for obj_id, obj in zip(ids, all_objects):
        offsets.append((obj_id, len(out)))
        out += f"{obj_id} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref_pos = len(out)
    size = max(ids) + 1
    out += f"xref\n0 {size}\n".encode()
    out += b"0000000000 65535 f \n"
    by_id = dict(offsets)
    for obj_id in range(1, size):
        if obj_id in by_id:
            out += f"{by_id[obj_id]:010d} 00000 n \n".encode()
        else:
            out += b"0000000000 65535 f \n"
    out += (f"trailer\n<< /Size {size} /Root 1 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n").encode()
    return bytes(out)


def _prose_pdf() -> bytes:
    filler = (
        "Participants attended clinics every three months and completed "
        "structured questionnaires about adherence and sexual behaviour."
    )
    page1 = [
        ("text", 50, 60, 12, True, "2 Methods"),
        ("text", 50, 80, 9, False, "We enrolled adults in a multicentre open-label trial."),
        ("text", 50, 92, 9, False, filler),
        ("text", 50, 104, 9, False, filler),
        ("text", 322, 60, 12, True, "Results"),
        ("text", 322, 80, 9, False, "Response was 58% in the drug arm and 41% on placebo."),
        ("text", 322, 92, 9, False, filler),
        ("text", 322, 104, 9, False, "No serious adverse events were attributed to treatment."),
    ]
    page2 = [
        ("text", 50, 60, 12, True, "Discussion"),
        ("text", 50, 80, 9, False, "The effect is consistent with earlier pilot data."),
        ("text", 50, 92, 9, False, filler),
        ("text", 50, 104, 9, False, "Limitations include short follow-up and single-site design."),
        ("text", 50, 300, 12, True, "References"),
        ("text", 50, 320, 8, False, "1. Smith J, Doe A. A trial of things. Journal of Trials."),
        ("text", 50, 332, 8, False, "2. Roe P, Poe Q. Another study. Trials Review."),
    ]
    # A ruled grid after the References heading must never reach Paper.tables.
    for top in (360, 374, 388):
        page2.append(("rule", 50, top, 350, top))
    for x in (50, 150, 250, 350):
        page2.append(("rule", x, 360, x, 388))
    for top, cells in ((367, ("Ref", "A", "B")), (381, ("row", "1", "2"))):
        for x, value in zip((55, 155, 255), cells):
            page2.append(("text", x, top, 9, False, value))
    return _make_pdf([page1, page2])


def _ruled_table_pdf() -> bytes:
    filler = (
        "Participants attended clinics every three months and completed "
        "structured questionnaires about adherence and sexual behaviour. "
    ) * 5
    page1 = [
        ("text", 50, 60, 12, True, "Results"),
        ("text", 50, 80, 9, False, filler),
        ("text", 50, 92, 9, False, "The response rate is shown in the table below."),
    ]
    for top in (120, 134, 148, 162):
        page1.append(("rule", 50, top, 320, top))
    for x in (50, 140, 230, 320):
        page1.append(("rule", x, 120, x, 162))
    rows = [
        (127, ["Outcome", "Drug", "Placebo"]),
        (141, ["Response rate, %", "58", "41"]),
        (155, ["Mean change", "-4.2", "-1.1"]),
    ]
    for top, cells in rows:
        for x, value in zip((55, 145, 235), cells):
            page1.append(("text", x, top, 9, False, value))
    page2 = [
        ("text", 50, 60, 12, True, "Discussion"),
        ("text", 50, 80, 9, False, filler),
        ("text", 50, 92, 9, False, "The findings support the primary hypothesis."),
    ]
    return _make_pdf([page1, page2])


# --- JATS ----------------------------------------------------------------


def test_fixture_licence_is_cc_by():
    licence_file = (FIXTURES / "LICENSES.md").read_text(encoding="utf-8")
    assert "PMC4700047" in licence_file
    assert "CC BY 4.0" in licence_file
    assert "creativecommons.org/licenses/by/4.0/" in JATS_XML
    assert "by-nc" not in JATS_XML.lower()
    assert "by-nc" not in licence_file.lower()


def test_parse_jats_real_rct():
    paper = parse_jats(JATS_XML)
    assert paper.source == "oa_xml"
    assert {"abstract", "methods", "results", "discussion", "table"} <= set(names(paper))
    assert len(paper.tables) == 3
    assert names(paper).count("table") == 3
    assert "\n\n".join(s.text for s in paper.sections) == paper.text
    # nested Methods subsections inherit the parent name and keep their titles
    outcomes = [s for s in paper.sections if s.name == "methods" and s.text.startswith("Outcomes.")]
    stats = [s for s in paper.sections if s.name == "methods" and s.text.startswith("Statistical analysis.")]
    assert outcomes and "primary outcome was time to accrual" in outcomes[0].text
    assert stats and "sample size of 5000" in stats[0].text
    # references and back matter are dropped
    assert "Nakagawa" not in paper.text
    assert "Supplementary Material" not in paper.text
    # table rows and footnotes survived; plain sections do not duplicate table cells
    assert "| Age (years) | 35 (30–43) | 35 (29–42) |  |" in paper.tables[0]
    assert "| Gonorrhoea† | 103/261 (39%) | 89/242 (37%) |" in paper.tables[2]
    assert "Data are median (IQR) or n (%)" in paper.tables[0]
    assert "Infections diagnosed during deferral phase" in paper.tables[2]
    assert "| Age (years) |" not in "\n\n".join(
        s.text for s in paper.sections if s.name != "table"
    )


def test_parse_jats_nested_subsections_and_sec_type_precedence():
    xml = """<article><front><article-meta><abstract><p>Abstract.</p></abstract>
    </article-meta></front><body>
    <sec><title>Materials and Methods</title><p>We did a trial.</p>
      <sec><title>Study Outcomes</title><p>The primary outcome was response.</p></sec>
      <sec><title>Statistical Analysis</title><p>We used logistic regression.</p></sec>
    </sec>
    <sec sec-type="results"><title>Outcomes and Methodology Summary</title>
      <p>Response was 58%.</p></sec>
    <sec sec-type="discussion"><title>Summary of Main Results</title>
      <p>We interpret this cautiously.</p></sec>
    </body></article>"""
    paper = parse_jats(xml)
    by_text = {s.text.split("\n", 1)[0]: s for s in paper.sections}
    assert by_text["Study Outcomes."].name == "methods"
    assert by_text["Statistical Analysis."].name == "methods"
    assert by_text["Outcomes and Methodology Summary."].name == "results"
    assert by_text["Summary of Main Results."].name == "discussion"
    assert "logistic regression" not in by_text["Materials and Methods."].text
    assert "Study Outcomes." in paper.text


def test_parse_jats_renders_every_table_in_a_wrap_with_caption_and_footnotes():
    xml = """<article><front><article-meta><abstract><p>Abstract.</p></abstract>
    </article-meta></front><body><sec><title>Results</title>
    <p>Outcome tables follow.</p>
    <table-wrap id="t1"><label>Table 1</label>
      <caption><p>Outcomes by arm.</p></caption>
      <table><tr><th>Outcome</th><th>Drug</th></tr>
        <tr><td>Response | rate</td><td>58</td></tr></table>
      <table><tr><th>Outcome</th><th>Placebo</th></tr>
        <tr><td>Response | rate</td><td>41</td></tr></table>
      <table-wrap-foot><fn><p>p&lt;0.05 for the difference.</p></fn></table-wrap-foot>
    </table-wrap></sec></body></article>"""
    paper = parse_jats(xml)
    assert len(paper.tables) == 1
    table = paper.tables[0]
    assert table.startswith("Table 1 Outcomes by arm")
    assert "| Response \\| rate | 58 |" in table
    assert "| Response \\| rate | 41 |" in table
    assert "p<0.05 for the difference." in table
    table_sections = [s for s in paper.sections if s.name == "table"]
    assert len(table_sections) == 1
    assert table_sections[0].text == table


def test_parse_jats_namespaces_floats_body_paragraphs_and_abstract_selection():
    xml = """<article xmlns="https://jats.nlm.nih.gov/archiving/1.4/">
    <front><article-meta>
      <abstract abstract-type="graphical"><p>GRAPHICAL ONLY.</p></abstract>
      <abstract><title>Abstract</title><p>Main abstract sentence.</p></abstract>
    </article-meta></front>
    <body>
      <p>Loose body paragraph without a section.</p>
      <sec><title>Results</title><p>Before table
        <table-wrap><label>Table 9</label><caption><p>Inline table.</p></caption>
          <table><tr><th>A</th><th>B</th></tr><tr><td>1</td><td>2</td></tr></table>
        </table-wrap> after table.</p></sec>
    </body>
    <floats-group><table-wrap><label>Table 10</label>
      <caption><p>Floating table.</p></caption>
      <table><tr><th>C</th><th>D</th></tr><tr><td>3</td><td>4</td></tr></table>
    </table-wrap></floats-group></article>"""
    paper = parse_jats(xml)
    assert "GRAPHICAL ONLY" not in paper.text
    abstract = next(s for s in paper.sections if s.name == "abstract")
    assert "Main abstract sentence." in abstract.text
    assert "Loose body paragraph without a section." in paper.text
    assert next(s for s in paper.sections if "Loose body paragraph" in s.text).name == "other"
    assert len(paper.tables) == 2
    assert "| 1 | 2 |" not in "\n\n".join(
        s.text for s in paper.sections if s.name != "table"
    )
    results = next(s for s in paper.sections if s.name == "results")
    assert "Before table after table." in results.text
    assert "Inline table" in paper.tables[0]
    assert "Floating table" in paper.tables[1]


def test_parse_jats_block_children_do_not_glue_words():
    xml = """<article><front><article-meta><abstract><p>Abstract.</p></abstract>
    </article-meta></front><body><sec><title>Results</title>
    <p>Outcomes were<list list-type="bullet"><list-item><p>death</p></list-item></list>measured at 30 days.</p>
    </sec></body></article>"""
    paper = parse_jats(xml)
    assert "Outcomes were death measured at 30 days." in paper.text


# --- PDF -----------------------------------------------------------------


def test_parse_pdf_two_column():
    paper = parse_pdf(PDF_DATA)
    assert paper.source == "pdf"
    assert {"methods", "results", "discussion"} <= set(names(paper))
    assert "Roe P" not in paper.text
    assert "Smith J" not in paper.text
    assert len(paper.tables) == 1
    table = paper.tables[0]
    assert "| Outcome | Drug 10 mg | Placebo |" in table
    assert "| Response rate, % | 58 | 41 |" in table
    assert "| Mean change in score | -4.2 | -1.1 |" in table
    assert any(s.name == "table" and "Response rate" in s.text for s in paper.sections)


def test_parse_pdf_prose_and_references_pages_do_not_become_tables():
    paper = parse_pdf(_prose_pdf())
    assert paper.tables == ()
    assert [s for s in paper.sections if s.name == "table"] == []
    assert "Smith J" not in paper.text
    assert "Roe P" not in paper.text
    assert "1. Smith J" not in "".join(paper.tables)
    assert "Response was 58% in the drug arm" in paper.text
    assert {"methods", "results", "discussion"} <= set(names(paper))


def test_parse_pdf_tables_follow_their_page_text():
    paper = parse_pdf(_ruled_table_pdf())
    assert len(paper.tables) == 1
    assert "| Response rate, % | 58 | 41 |" in paper.tables[0]
    layout = [(s.name, s.text[:40]) for s in paper.sections]
    table_index = next(i for i, (name, _) in enumerate(layout) if name == "table")
    discussion_index = next(i for i, (name, _) in enumerate(layout) if name == "discussion")
    assert table_index < discussion_index
    assert "The findings support the primary hypothesis." in paper.text
    assert "Discussion" not in paper.tables[0]


def test_parse_pdf_heading_variants():
    filler = (
        "Participants attended clinics every three months and completed "
        "structured questionnaires about adherence and sexual behaviour."
    )
    page = [
        ("text", 50, 60, 12, True, "Summary"),
        ("text", 50, 80, 9, False, filler),
        ("text", 50, 100, 12, True, "Patients and methods"),
        ("text", 50, 120, 9, False, filler),
        ("text", 50, 140, 12, True, "2 Methods"),
        ("text", 50, 160, 9, False, filler),
        ("text", 50, 180, 12, True, "Statistical analysis"),
        ("text", 50, 200, 9, False, filler),
        ("text", 50, 220, 12, True, "2. Outcomes"),
        ("text", 50, 240, 9, False, filler),
        ("text", 50, 260, 12, True, "Findings"),
        ("text", 50, 280, 9, False, filler),
        ("text", 50, 300, 12, True, "Interpretation"),
        ("text", 50, 320, 9, False, filler),
        ("text", 50, 350, 9, False, "References to earlier work were considered."),
        ("text", 50, 380, 12, True, "References"),
        ("text", 50, 400, 8, False, "1. Smith J. Dropped reference. Journal."),
    ]
    paper = parse_pdf(_make_pdf([page]))
    assert {"abstract", "methods", "results", "discussion"} <= set(names(paper))
    assert "References to earlier work were considered." in paper.text
    assert "Smith J" not in paper.text
    assert "Dropped reference" not in paper.text


def test_parse_pdf_drops_supplement_pages_and_their_tables():
    filler = (
        "Participants attended clinics every three months and completed "
        "structured questionnaires about adherence and sexual behaviour. "
    ) * 4
    article1 = [
        ("text", 50, 60, 12, True, "Methods"),
        ("text", 50, 80, 9, False, "We enrolled adults in a multicentre trial."),
        ("text", 50, 92, 9, False, filler),
        ("text", 50, 104, 9, False, filler),
        ("text", 322, 60, 12, True, "Results"),
        ("text", 322, 80, 9, False, "Response was 58% in the drug arm."),
        ("text", 322, 92, 9, False, filler),
    ]
    article2 = [
        ("text", 50, 60, 12, True, "Discussion"),
        ("text", 50, 80, 9, False, "The effect is consistent with pilot data."),
        ("text", 50, 92, 9, False, filler),
    ]
    cover = [
        ("text", 50, 60, 12, True, "Supplementary Appendix"),
        ("text", 50, 80, 9, False,
         "This appendix has been provided by the authors to give readers "
         "additional information about the trial."),
        ("text", 50, 92, 9, False,
         "Supplement to: Doe J, Roe P, et al. A trial of things. "
         "N Engl J Med 2015;373:1-9."),
    ]
    protocol = [
        ("text", 50, 60, 12, True, "CLINICAL STUDY PROTOCOL"),
        ("text", 50, 80, 9, False, "Study Title: A study of things."),
        ("text", 50, 92, 9, False, filler),
        ("text", 50, 104, 9, False, filler),
    ]
    # A ruled grid on the protocol page must not reach Paper.tables either.
    for top in (140, 154, 168):
        protocol.append(("rule", 50, top, 350, top))
    for x in (50, 150, 250, 350):
        protocol.append(("rule", x, 140, x, 168))
    for top, cells in ((147, ("Arm", "n")), (161, ("Drug", "100"))):
        for x, value in zip((55, 155), cells):
            protocol.append(("text", x, top, 9, False, value))
    sap = [
        ("text", 50, 60, 12, True, "STATISTICAL ANALYSIS PLAN"),
        ("text", 50, 80, 9, False, "Endpoint hierarchy and analysis sets."),
        ("text", 50, 92, 9, False, filler),
    ]
    paper = parse_pdf(_make_pdf([article1, article2, cover, protocol, sap]))
    assert "Response was 58% in the drug arm." in paper.text
    assert "The effect is consistent with pilot data." in paper.text
    assert "Supplementary Appendix" not in paper.text
    assert "provided by the authors" not in paper.text
    assert "CLINICAL STUDY PROTOCOL" not in paper.text
    assert "STATISTICAL ANALYSIS PLAN" not in paper.text
    assert "Study Title: A study of things." not in paper.text
    assert "Endpoint hierarchy and analysis sets." not in paper.text
    assert paper.tables == ()


def test_parse_pdf_supplement_only_raises_paper_parse_error():
    cover = [
        ("text", 50, 60, 12, True, "Protocol"),
        ("text", 50, 80, 9, False,
         "This trial protocol has been provided by the authors to give "
         "readers additional information about the trial design."),
        ("text", 50, 92, 9, False,
         "Protocol for: Doe J, Roe P, et al. A trial of things. "
         "N Engl J Med 2015;373:1-9. DOI: 10.1056/NEJMoa0000000"),
    ]
    filler = (
        "The protocol describes eligibility criteria, interventions, "
        "outcome measures, and the statistical analysis plan in detail. "
    ) * 6
    page = cover + [
        ("text", 50, 140, 9, False, filler),
        ("text", 50, 152, 9, False, filler),
    ]
    with pytest.raises(PaperParseError, match="supplementary material only"):
        parse_pdf(_make_pdf([page]))


def test_parse_pdf_drops_one_column_and_single_row_tables():
    filler = (
        "Participants attended clinics every three months and completed "
        "structured questionnaires about adherence and sexual behaviour. "
    ) * 5
    page = [("text", 50, 60, 9, False, filler), ("text", 50, 80, 9, False, filler)]
    # one-column grid (2 rows x 1 column)
    for top in (120, 134, 148):
        page.append(("rule", 50, top, 300, top))
    for x in (50, 300):
        page.append(("rule", x, 120, x, 148))
    # one-row grid (1 row x 2 columns)
    for top in (180, 194):
        page.append(("rule", 50, top, 300, top))
    for x in (50, 150, 300):
        page.append(("rule", x, 180, x, 194))
    page.append(("text", 55, 127, 9, False, "Only one column"))
    page.append(("text", 55, 187, 9, False, "Left"))
    page.append(("text", 155, 187, 9, False, "Right"))
    paper = parse_pdf(_make_pdf([page]))
    assert paper.tables == ()


def test_parse_pdf_corrupt_bytes_raise_paper_parse_error():
    with pytest.raises(PaperParseError, match="corrupt or encrypted"):
        parse_pdf(b"this is not a PDF")


def test_parse_pdf_encrypted_bytes_raise_paper_parse_error():
    with pytest.raises(PaperParseError, match="corrupt or encrypted"):
        parse_pdf(ENCRYPTED_PDF)


def test_parse_pdf_without_extractable_text_raises_paper_parse_error():
    page = [("text", 50, 60, 10, False, "Short.")]
    with pytest.raises(PaperParseError, match=r"no extractable text; scanned PDF\?"):
        parse_pdf(_make_pdf([page]))


# --- abstract-only and fetching ------------------------------------------


def test_abstract_only_banner_condition():
    paper = abstract_only("  Some paywalled abstract text.  ")
    assert paper.source == "abstract_only"
    assert paper.abstract_only
    assert paper.text == "Some paywalled abstract text."
    assert names(paper) == ["abstract"]
    assert paper.tables == ()


def test_fetch_oa_paper_replays_fixture():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/PMC4700047/fullTextXML")
        assert request.headers["User-Agent"].startswith("TrialGuard/")
        return httpx.Response(200, text=JATS_XML)

    paper = fetch_oa_paper("PMC4700047", _client(handler))
    assert paper is not None
    assert paper.source == "oa_xml"
    assert "methods" in names(paper)


def test_fetch_oa_paper_returns_none_for_404_empty_and_non_jats():
    def respond(body, status=200):
        return lambda request: httpx.Response(status, text=body)

    assert fetch_oa_paper("PMC0", _client(respond("", 404))) is None
    assert fetch_oa_paper("PMC0", _client(respond("   "))) is None
    assert fetch_oa_paper("PMC0", _client(respond("<error><message>nope</message></error>"))) is None
    assert fetch_oa_paper("PMC0", _client(respond("<html><body>nope</body></html>"))) is None
    assert fetch_oa_paper("PMC0", _client(respond("<article><body>"))) is None


def test_an_author_manuscript_europe_pmc_refuses_is_read_from_ncbi():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "www.ebi.ac.uk":
            return httpx.Response(500)
        assert request.url.params["db"] == "pmc" and request.url.params["id"] == "4700047"
        return httpx.Response(200, text="<pmc-articleset>" + JATS_XML[JATS_XML.index("<article "):] + "</pmc-articleset>")

    paper = fetch_oa_paper("PMC4700047", _client(handler))
    assert paper is not None and "methods" in names(paper)
    assert paper.source == "author_manuscript"


def test_ncbi_429_retries_once_after_the_capped_retry_after(monkeypatch):
    calls = []
    waits = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "www.ebi.ac.uk":
            return httpx.Response(500)
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(429, headers={"Retry-After": "30"})
        return httpx.Response(200, text=JATS_XML)

    monkeypatch.setattr(time, "sleep", waits.append)
    paper = fetch_oa_paper("PMC4700047", _client(handler))
    assert paper is not None and paper.source == "author_manuscript"
    assert len(calls) == 2
    assert waits == [3.0]


def test_ncbi_429_twice_gives_up_without_a_third_request(monkeypatch):
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "www.ebi.ac.uk":
            return httpx.Response(500)
        calls.append(request)
        return httpx.Response(429, headers={"Retry-After": "0"})

    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    assert fetch_oa_paper("PMC4700047", _client(handler)) is None
    assert len(calls) == 2


def test_ncbi_params_include_tool_and_only_include_email_when_configured(monkeypatch):
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "www.ebi.ac.uk":
            return httpx.Response(500)
        seen.append(dict(request.url.params))
        return httpx.Response(200, text=JATS_XML)

    monkeypatch.delenv("TRIALGUARD_CONTACT_EMAIL", raising=False)
    assert fetch_oa_paper("PMC4700047", _client(handler)) is not None
    assert seen[-1]["tool"] == "trialguard"
    assert seen[-1]["db"] == "pmc" and seen[-1]["id"] == "4700047"
    assert "email" not in seen[-1]

    monkeypatch.setenv("TRIALGUARD_CONTACT_EMAIL", "trials@example.org")
    assert fetch_oa_paper("PMC4700047", _client(handler)) is not None
    assert seen[-1]["email"] == "trials@example.org"


def test_no_full_text_from_either_source_is_none_not_an_error():
    assert fetch_oa_paper("PMC4700047", _client(lambda request: httpx.Response(503))) is None


def test_a_client_error_from_europe_pmc_still_raises():
    with pytest.raises(httpx.HTTPStatusError):
        fetch_oa_paper("PMC4700047", _client(lambda request: httpx.Response(429)))


def test_fetch_abstract_strips_markup_but_keeps_inequalities():
    payload = {
        "resultList": {
            "result": [
                {
                    "abstractText": (
                        "<h4>Results</h4> Response was 58% (p<0.05), "
                        "HR>1.5 &amp; significant."
                    )
                }
            ]
        }
    }

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/search")
        assert request.url.params["resultType"] == "core"
        return httpx.Response(200, json=payload)

    ids = ResolvedIds(nct_id="NCT02065986", pmid="26364263", pmcid="PMC4700047")
    abstract = fetch_abstract(ids, _client(handler))
    assert abstract is not None
    assert "<h4>" not in abstract
    assert "p<0.05" in abstract
    assert "HR>1.5" in abstract
    assert "& significant" in abstract


def test_fetch_abstract_no_ids_no_result_and_5xx():
    calls = []

    def never(request):
        calls.append(request)
        return httpx.Response(500)

    assert fetch_abstract(ResolvedIds(nct_id="NCT1"), _client(never)) is None
    assert calls == []

    def empty(request):
        return httpx.Response(200, json={"resultList": {"result": []}})

    ids = ResolvedIds(nct_id="NCT1", doi="10.1/xyz")
    assert fetch_abstract(ids, _client(empty)) is None

    def failing(request):
        return httpx.Response(500)

    with pytest.raises(httpx.HTTPStatusError):
        fetch_abstract(ids, _client(failing))


# --- wave-3 review regressions -------------------------------------------


def _timeout_read(request: httpx.Request) -> float:
    return request.extensions["timeout"]["read"]


def test_fetch_oa_paper_retries_once_after_a_timeout():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        assert _timeout_read(request) == 60.0
        if len(calls) == 1:
            raise httpx.ReadTimeout("slow Europe PMC", request=request)
        return httpx.Response(200, text=JATS_XML)

    paper = fetch_oa_paper("PMC4700047", _client(handler))
    assert paper is not None
    assert "methods" in names(paper)
    assert len(calls) == 2


def test_fetch_oa_paper_timeout_twice_propagates_and_stops_retrying():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        raise httpx.ReadTimeout("still slow", request=request)

    with pytest.raises(httpx.TimeoutException):
        fetch_oa_paper("PMC4700047", _client(handler))
    assert len(calls) == 2


def test_fetch_abstract_retries_once_after_a_timeout():
    calls = []
    payload = {"resultList": {"result": [{"abstractText": "Plain text."}]}}

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        assert _timeout_read(request) == 60.0
        if len(calls) == 1:
            raise httpx.ReadTimeout("slow Europe PMC", request=request)
        return httpx.Response(200, json=payload)

    ids = ResolvedIds(nct_id="NCT1", pmid="37340371")
    assert fetch_abstract(ids, _client(handler)) == "Plain text."
    assert len(calls) == 2


def test_fetch_abstract_timeout_twice_propagates_and_stops_retrying():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        raise httpx.ReadTimeout("still slow", request=request)

    ids = ResolvedIds(nct_id="NCT1", pmid="37340371")
    with pytest.raises(httpx.TimeoutException):
        fetch_abstract(ids, _client(handler))
    assert len(calls) == 2


def test_parse_jats_reads_article_wrapped_in_articleset():
    xml = (
        "<pmc-articleset>"
        "<article><front><article-meta><abstract><p>Abstract.</p></abstract>"
        "</article-meta></front><body><sec><title>Results</title>"
        "<p>Response was 58%.</p></sec></body></article>"
        "</pmc-articleset>"
    )
    paper = parse_jats(xml)
    assert "Response was 58%." in paper.text
    assert names(paper) == ["abstract", "results"]


def test_fetch_oa_paper_parses_wrapped_article_instead_of_empty_paper():
    xml = (
        "<pmc-articleset>"
        "<article><front><article-meta><abstract><p>Abstract.</p></abstract>"
        "</article-meta></front><body><sec><title>Results</title>"
        "<p>Response was 58%.</p></sec></body></article>"
        "</pmc-articleset>"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=xml)

    paper = fetch_oa_paper("PMC1", _client(handler))
    assert paper is not None
    assert "Response was 58%." in paper.text


def test_fetch_oa_paper_returns_none_without_usable_body():
    def respond(body: str):
        return lambda request: httpx.Response(200, text=body)

    # Empty body.
    assert fetch_oa_paper(
        "PMC1", _client(respond("<article><body></body></article>"))
    ) is None
    # Abstract-only stub (no body at all).
    assert fetch_oa_paper(
        "PMC1",
        _client(
            respond(
                "<article><front><article-meta><abstract><p>Only abstract.</p>"
                "</abstract></article-meta></front></article>"
            )
        ),
    ) is None
    # Article with neither front nor body.
    assert fetch_oa_paper("PMC1", _client(respond("<article></article>"))) is None


def test_parse_jats_reads_table_nested_inside_alternatives():
    xml = """<article><front><article-meta><abstract><p>Abstract.</p></abstract>
    </article-meta></front><body><sec><title>Results</title><p>See table.</p>
    <table-wrap><label>Table 1</label><caption><p>Alternatives table.</p></caption>
      <alternatives><graphic/>
        <table><tr><th>Outcome</th><th>Drug</th></tr>
          <tr><td>Response</td><td>58</td></tr></table>
      </alternatives>
    </table-wrap></sec></body></article>"""
    paper = parse_jats(xml)
    assert len(paper.tables) == 1
    assert "Alternatives table" in paper.tables[0]
    assert "| Outcome | Drug |" in paper.tables[0]
    assert "| Response | 58 |" in paper.tables[0]


def test_fetch_abstract_inserts_space_for_block_tags():
    payload = {
        "resultList": {
            "result": [
                {
                    "abstractText": (
                        "<h4>Background</h4>Currently, optimal method."
                        "<h4>Results</h4>Response was 58% (p<0.05), HR>1.5."
                        "<p>One</p><p>Two</p>Three<br/>Four"
                    )
                }
            ]
        }
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    ids = ResolvedIds(nct_id="NCT1", pmid="37340371")
    abstract = fetch_abstract(ids, _client(handler))
    assert abstract is not None
    assert "Background Currently, optimal method." in abstract
    assert "BackgroundCurrently" not in abstract
    assert "Results Response was 58%" in abstract
    assert "One Two Three Four" in abstract
    assert "p<0.05" in abstract
    assert "HR>1.5" in abstract


def test_fetch_abstract_returns_none_for_non_json_200():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, text="<html>Maintenance</html>", headers={"content-type": "text/html"}
        )

    ids = ResolvedIds(nct_id="NCT1", pmid="37340371")
    assert fetch_abstract(ids, _client(handler)) is None


@pytest.mark.parametrize(
    "opening",
    [
        "Statistical Analysis Plan",
        "statistical analysis plan are available at NEJM.org.",
        "protocol amendment increased enrollment to 900 patients.",
        "clinical study protocol (available at NEJM.org).",
    ],
)
def test_parse_pdf_keeps_article_pages_that_mention_protocol_documents(opening):
    filler = (
        "Participants attended clinics every three months and completed "
        "structured questionnaires about adherence and sexual behaviour. "
    ) * 4
    page1 = [
        ("text", 50, 60, 12, True, "Methods"),
        ("text", 50, 80, 9, False, "We enrolled adults in a multicentre trial."),
        ("text", 50, 92, 9, False, filler),
        ("text", 50, 104, 9, False, filler),
    ]
    page2 = [
        ("text", 50, 60, 9, False, opening),
        ("text", 50, 80, 12, True, "Results"),
        ("text", 50, 92, 9, False, "Response was 58% in the drug arm."),
        ("text", 50, 104, 9, False, filler),
    ]
    paper = parse_pdf(_make_pdf([page1, page2]))
    assert "Response was 58% in the drug arm." in paper.text


def test_paper_parse_error_reason_reaches_the_api_message():
    from trialguard.app import error_for
    from trialguard.paper import PaperParseError

    status, message = error_for(PaperParseError("no article pages; PDF is supplementary material only"))
    assert status == 422
    assert "supplementary material only" in message


def test_fetch_oa_paper_retries_a_transient_overload(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr("trialguard.paper.time.sleep", sleeps.append)
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        if "europepmc" not in str(request.url):
            return httpx.Response(404)  # no NCBI fallback to hide a missing retry
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(503)
        return httpx.Response(200, text=JATS_XML)

    paper = fetch_oa_paper("PMC4700047", _client(handler))
    assert paper is not None
    assert paper.source == "oa_xml"
    assert len(calls) == 2
    assert len(sleeps) == 1


def test_fetch_oa_paper_does_not_retry_the_author_manuscript_500(monkeypatch):
    monkeypatch.setattr("trialguard.paper.time.sleep", lambda _s: pytest.fail("500 must not be retried"))
    epmc_calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        if "europepmc" in str(request.url):
            epmc_calls.append(request)
            return httpx.Response(500)
        return httpx.Response(404)

    fetch_oa_paper("PMC4700047", _client(handler))
    assert len(epmc_calls) == 1
