"""FR-3 paper input: JATS XML, PDF, abstract-only, and Europe PMC fetchers."""

from __future__ import annotations

import html
import io
import re
from xml.etree import ElementTree as ET

import httpx
import pdfplumber
import pypdfium2 as pdfium

from trialguard.models import Paper, PaperSection, ResolvedIds

EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest"
_HEADERS = {"User-Agent": "TrialGuard/0.1 (research tool)"}
_TIMEOUT = 30.0


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


_BLOCK_TAGS = {
    "p", "title", "sec", "abstract", "list", "list-item", "disp-formula",
    "table-wrap", "caption", "label", "tr", "table", "td", "th",
}


def _text(el: ET.Element) -> str:
    out: list[str] = []

    def rec(e: ET.Element) -> None:
        if e.text:
            out.append(e.text)
        for ch in e:
            rec(ch)
            if ch.tail:
                out.append(ch.tail)
            if _local(ch.tag) in _BLOCK_TAGS:
                out.append(" ")

    rec(el)
    return " ".join("".join(out).split())


def _sec_name(sec: ET.Element) -> str:
    title_el = sec.find("title")
    title = _text(title_el) if title_el is not None else ""
    s = f"{sec.get('sec-type') or ''} {title}".lower()
    if "abstract" in s:
        return "abstract"
    if "method" in s or "material" in s:
        return "methods"
    if "result" in s:
        return "results"
    if "discuss" in s or "conclusion" in s:
        return "discussion"
    return "other"


def _cell(s: str) -> str:
    return " ".join(s.split()).replace("|", "/")


def _md_table(rows: list[list[str]]) -> str:
    width = max((len(r) for r in rows), default=0)
    return "\n".join("| " + " | ".join((r + [""] * width)[:width]) + " |" for r in rows)


def _jats_table_md(table_el: ET.Element) -> str:
    rows = []
    for tr in table_el.iter("tr"):
        cells = [_cell(_text(c)) for c in tr if _local(c.tag) in ("td", "th")]
        if any(cells):
            rows.append(cells)
    return _md_table(rows)


def _emit_table(tw: ET.Element, sections: list[PaperSection], tables: list[str]) -> None:
    label_el = tw.find("label")
    cap_el = tw.find("caption")
    head = " ".join(
        x for x in (_text(label_el) if label_el is not None else "",
                    _text(cap_el) if cap_el is not None else "") if x
    ).strip(" .")
    table_el = tw.find("table")
    md = _jats_table_md(table_el) if table_el is not None else ""
    if not md:
        return
    text = f"{head}\n{md}" if head else md
    sections.append(PaperSection(name="table", text=text))
    tables.append(text)


def _sec_text(sec: ET.Element) -> str:
    parts = []
    for ch in sec:
        if _local(ch.tag) in ("sec", "table-wrap", "title"):
            continue
        t = _text(ch)
        if t:
            parts.append(t)
    return "\n\n".join(parts)


def _handle_sec(sec: ET.Element, sections: list[PaperSection], tables: list[str]) -> None:
    text = _sec_text(sec)
    if text.strip():
        sections.append(PaperSection(name=_sec_name(sec), text=text))
    for ch in sec:
        tag = _local(ch.tag)
        if tag == "sec":
            _handle_sec(ch, sections, tables)
        elif tag == "table-wrap":
            _emit_table(ch, sections, tables)


def _walk(el: ET.Element, sections: list[PaperSection], tables: list[str]) -> None:
    for ch in el:
        tag = _local(ch.tag)
        if tag == "sec":
            _handle_sec(ch, sections, tables)
        elif tag == "table-wrap":
            _emit_table(ch, sections, tables)


def parse_jats(xml: str) -> Paper:
    root = ET.fromstring(xml)
    sections: list[PaperSection] = []
    tables: list[str] = []
    front = root.find("front")
    if front is not None:
        abstract = front.find(".//abstract")
        if abstract is not None:
            parts = [
                _text(ch) for ch in abstract if _local(ch.tag) != "title"
            ]
            text = "\n\n".join(p for p in parts if p)
            if text.strip():
                sections.append(PaperSection(name="abstract", text=text))
    body = root.find("body")
    if body is not None:
        _walk(body, sections, tables)
    return Paper(
        source="oa_xml",
        text="\n\n".join(s.text for s in sections),
        sections=tuple(sections),
        tables=tuple(tables),
    )


_HEADING_RE = re.compile(r"^\s*(?:\d+[\.\)]\s*)?([A-Za-z][A-Za-z &\-]{2,40}?)\s*[:.]?\s*$")
_PDF_HEADINGS = {
    "abstract": "abstract",
    "introduction": "other",
    "background": "other",
    "methods": "methods",
    "methodology": "methods",
    "materials and methods": "methods",
    "results": "results",
    "discussion": "discussion",
    "conclusion": "discussion",
    "conclusions": "discussion",
    "references": "__stop__",
    "bibliography": "__stop__",
}


def _pdf_rows_md(table: list[list]) -> str:
    rows = [
        [_cell("" if c is None else str(c)) for c in row]
        for row in table
        if any(c is not None and str(c).strip() for c in row)
    ]
    return _md_table(rows)


def _split_pdf_sections(lines: list[str]) -> list[PaperSection]:
    sections: list[PaperSection] = []
    name = "other"
    buf: list[str] = []

    def flush() -> None:
        nonlocal buf
        text = "\n".join(buf).strip()
        if text:
            sections.append(PaperSection(name=name, text=text))
        buf = []

    for line in lines:
        m = _HEADING_RE.match(line)
        key = _PDF_HEADINGS.get(m.group(1).strip().lower()) if m else None
        if key == "__stop__":
            break
        if key:
            flush()
            name = key
            continue
        s = line.strip()
        if s:
            buf.append(s)
    flush()
    return sections


def _pdf_tables(data: bytes) -> list[str]:
    tables: list[str] = []
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        for page in pdf.pages:
            found = page.extract_tables() or []
            if not found:
                found = (
                    page.extract_tables(
                        {"vertical_strategy": "text", "horizontal_strategy": "text"}
                    )
                    or []
                )
            for t in found:
                md = _pdf_rows_md(t)
                if md:
                    tables.append(md)
    return tables


def parse_pdf(data: bytes) -> Paper:
    doc = pdfium.PdfDocument(data)
    texts = []
    for i in range(len(doc)):
        page = doc[i]
        textpage = page.get_textpage()
        texts.append(textpage.get_text_range())
        textpage.close()
        page.close()
    doc.close()
    lines = [ln for t in texts for ln in t.splitlines()]
    sections = _split_pdf_sections(lines)
    tables = _pdf_tables(data)
    sections.extend(PaperSection(name="table", text=md) for md in tables)
    return Paper(
        source="pdf",
        text="\n\n".join(s.text for s in sections),
        sections=tuple(sections),
        tables=tuple(tables),
    )


def abstract_only(abstract: str) -> Paper:
    text = abstract.strip()
    return Paper(
        source="abstract_only",
        text=text,
        sections=(PaperSection(name="abstract", text=text),),
    )


def fetch_oa_paper(pmcid: str, client: httpx.Client) -> Paper | None:
    r = client.get(
        f"{EPMC}/{pmcid}/fullTextXML", headers=_HEADERS, timeout=_TIMEOUT
    )
    if r.status_code == 404:
        return None
    r.raise_for_status()
    if not r.text.strip():
        return None
    return parse_jats(r.text)


def fetch_abstract(ids: ResolvedIds, client: httpx.Client) -> str | None:
    if ids.pmid:
        query = f"EXT_ID:{ids.pmid} AND SRC:MED"
    elif ids.pmcid:
        query = f"PMCID:{ids.pmcid}"
    elif ids.doi:
        query = f'DOI:"{ids.doi}"'
    else:
        return None
    r = client.get(
        f"{EPMC}/search",
        params={
            "query": query,
            "format": "json",
            "pageSize": 1,
            "resultType": "core",
        },
        headers=_HEADERS,
        timeout=_TIMEOUT,
    )
    r.raise_for_status()
    results = r.json().get("resultList", {}).get("result", [])
    if not results:
        return None
    abstract = results[0].get("abstractText")
    if not abstract:
        return None
    text = html.unescape(re.sub(r"<[^>]+>", " ", abstract))
    return " ".join(text.split())
