"""FR-3 paper input: JATS XML, PDF, abstract-only, and Europe PMC fetchers."""

from __future__ import annotations

import html
import io
import os
import re
import time
from xml.etree import ElementTree as ET

import httpx
import pdfplumber
import pypdfium2 as pdfium

from trialguard.models import Paper, PaperSection, PaperSource, ResolvedIds
from trialguard.registry import TRANSIENT_RETRY_DELAYS, TRANSIENT_STATUSES

EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest"
NCBI_EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
_HEADERS = {"User-Agent": "TrialGuard/0.1 (research tool)"}
_TIMEOUT = 60.0
_MIN_PDF_TEXT_CHARS = 500


class PaperParseError(ValueError):
    """The uploaded PDF could not be turned into usable body text."""


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


_BLOCK_TAGS = {
    "p", "title", "sec", "abstract", "list", "list-item", "disp-formula",
    "table-wrap", "table-wrap-foot", "caption", "label", "tr", "table", "td",
    "th", "fig", "ref-list",
}
_SKIP_TEXT = {"table-wrap", "ref-list"}


def _text(el: ET.Element) -> str:
    out: list[str] = []

    def rec(e: ET.Element) -> None:
        if e.text:
            out.append(e.text)
        for ch in e:
            tag = _local(ch.tag) if isinstance(ch.tag, str) else ""
            if tag not in _SKIP_TEXT:
                if tag in _BLOCK_TAGS:
                    out.append(" ")
                rec(ch)
                if tag in _BLOCK_TAGS:
                    out.append(" ")
            if ch.tail:
                out.append(ch.tail)

    rec(el)
    return " ".join("".join(out).split())


def _classify(s: str) -> str:
    low = s.lower()
    if "abstract" in low:
        return "abstract"
    if "discuss" in low or "conclusion" in low:
        return "discussion"
    if "result" in low or "finding" in low:
        return "results"
    if any(
        w in low
        for w in (
            "method", "material", "patient", "participant", "statistical",
            "outcome", "endpoint", "study design", "randomi", "intervention",
            "procedure", "measure",
        )
    ):
        return "methods"
    return "other"


def _sec_name(sec: ET.Element) -> str:
    sec_type = (sec.get("sec-type") or "").strip()
    if sec_type:
        name = _classify(sec_type)
        if name != "other":
            return name
    title_el = sec.find("title")
    return _classify(_text(title_el)) if title_el is not None else "other"


def _is_reference_sec(sec: ET.Element) -> bool:
    if (sec.get("sec-type") or "").lower() in ("references", "bibliography"):
        return True
    title_el = sec.find("title")
    title = _text(title_el).strip(" .").lower() if title_el is not None else ""
    return title in ("references", "bibliography")


def _cell(s: str) -> str:
    return " ".join(s.split()).replace("|", r"\|")


def _md_table(rows: list[list[str]]) -> str:
    width = max((len(r) for r in rows), default=0)
    return "\n".join("| " + " | ".join((r + [""] * width)[:width]) + " |" for r in rows)


def _jats_table_md(table_el: ET.Element) -> str:
    rows = []
    for tr in table_el.findall(".//tr"):
        cells = [_cell(_text(c)) for c in tr if _local(c.tag) in ("td", "th")]
        if any(cells):
            rows.append(cells)
    return _md_table(rows)


def _emit_table(tw: ET.Element, sections: list[PaperSection], tables: list[str]) -> None:
    label_el = tw.find("label")
    cap_el = tw.find("caption")
    head = " ".join(
        x for x in (
            _text(label_el) if label_el is not None else "",
            _text(cap_el) if cap_el is not None else "",
        ) if x
    ).strip(" .")
    # JATS 1.1+ often nests the table under <alternatives> next to a graphic.
    blocks = [md for md in (_jats_table_md(t) for t in tw.findall(".//table")) if md]
    foot_el = tw.find("table-wrap-foot")
    foot = _text(foot_el) if foot_el is not None else ""
    if not blocks:
        return
    parts = [head] if head else []
    parts.extend(blocks)
    if foot:
        parts.append(foot)
    text = "\n\n".join(parts)
    sections.append(PaperSection(name="table", text=text))
    tables.append(text)


def _sec_text(sec: ET.Element) -> str:
    parts = []
    title_el = sec.find("title")
    if title_el is not None:
        title = _text(title_el)
        if title:
            parts.append(title if title.endswith((".", ":", "?")) else f"{title}.")
    for ch in sec:
        tag = _local(ch.tag)
        if tag in ("sec", "table-wrap", "title"):
            continue
        t = _text(ch)
        if t:
            parts.append(t)
    return "\n\n".join(parts)


def _emit_p_tables(el: ET.Element, sections: list[PaperSection], tables: list[str]) -> None:
    for tw in el.iter("table-wrap"):
        _emit_table(tw, sections, tables)


def _handle_sec(
    sec: ET.Element,
    sections: list[PaperSection],
    tables: list[str],
    parent_name: str,
) -> None:
    name = _sec_name(sec)
    if name == "other":
        name = parent_name
    text = _sec_text(sec)
    if text.strip():
        sections.append(PaperSection(name=name, text=text))
    for ch in sec:
        tag = _local(ch.tag)
        if tag == "sec":
            _handle_sec(ch, sections, tables, name)
        elif tag == "table-wrap":
            _emit_table(ch, sections, tables)
        elif tag == "p":
            _emit_p_tables(ch, sections, tables)


def _walk(el: ET.Element, sections: list[PaperSection], tables: list[str]) -> None:
    for ch in el:
        tag = _local(ch.tag)
        if tag == "sec":
            if not _is_reference_sec(ch):
                _handle_sec(ch, sections, tables, "other")
        elif tag == "table-wrap":
            _emit_table(ch, sections, tables)
        elif tag == "floats-group":
            for tw in ch.iter("table-wrap"):
                _emit_table(tw, sections, tables)
        elif tag == "p":
            _emit_p_tables(ch, sections, tables)
            text = _text(ch)
            if text:
                sections.append(PaperSection(name="other", text=text))


def _pick_abstract(front: ET.Element) -> ET.Element | None:
    abstracts = front.findall(".//abstract")
    for abstract in abstracts:
        if not (abstract.get("abstract-type") or "").strip():
            return abstract
    for abstract in abstracts:
        if (abstract.get("abstract-type") or "").lower() not in ("graphical", "teaser"):
            return abstract
    return None


def parse_jats(xml: str) -> Paper:
    root = ET.fromstring(xml)
    for el in root.iter():
        if isinstance(el.tag, str):
            el.tag = _local(el.tag)
    sections: list[PaperSection] = []
    tables: list[str] = []
    # Some Europe PMC payloads wrap the real article in <pmc-articleset>.
    article = root if root.tag == "article" else root.find(".//article")
    if article is None:
        return Paper(source="oa_xml", text="", sections=(), tables=())
    front = article.find("front")
    if front is not None:
        abstract = _pick_abstract(front)
        if abstract is not None:
            parts = [_text(ch) for ch in abstract if _local(ch.tag) != "title"]
            text = "\n\n".join(p for p in parts if p)
            if text.strip():
                sections.append(PaperSection(name="abstract", text=text))
    body = article.find("body")
    if body is not None:
        _walk(body, sections, tables)
    for floats in article.findall("floats-group"):
        for tw in floats.iter("table-wrap"):
            _emit_table(tw, sections, tables)
    return Paper(
        source="oa_xml",
        text="\n\n".join(s.text for s in sections),
        sections=tuple(sections),
        tables=tuple(tables),
    )


_HEADING_RE = re.compile(
    r"^\s*(?:\d+(?:\.\d+)*[\.\)]?\s+)?([A-Za-z][A-Za-z &\-]{2,40}?)\s*[:.]?\s*$"
)
_PDF_HEADINGS = {
    "abstract": "abstract",
    "summary": "abstract",
    "introduction": "other",
    "background": "other",
    "methods": "methods",
    "methodology": "methods",
    "materials and methods": "methods",
    "methods and materials": "methods",
    "patients and methods": "methods",
    "subjects and methods": "methods",
    "study design": "methods",
    "statistical analysis": "methods",
    "study outcomes": "methods",
    "outcomes": "methods",
    "outcome measures": "methods",
    "endpoints": "methods",
    "participants": "methods",
    "results": "results",
    "findings": "results",
    "discussion": "discussion",
    "interpretation": "discussion",
    "conclusion": "discussion",
    "conclusions": "discussion",
    "references": "__stop__",
    "bibliography": "__stop__",
}


def _pdf_heading(line: str) -> str | None:
    m = _HEADING_RE.match(line)
    if not m:
        return None
    return _PDF_HEADINGS.get(m.group(1).strip().lower())


def _pdf_rows_md(table: list[list]) -> str:
    rows = [
        [_cell("" if c is None else str(c)) for c in row]
        for row in table
        if any(c is not None and str(c).strip() for c in row)
    ]
    return _md_table(rows)


def _split_pdf_blocks(blocks: list[tuple[bool, str]]) -> list[PaperSection]:
    sections: list[PaperSection] = []
    name = "other"
    buf: list[str] = []

    def flush() -> None:
        nonlocal buf
        text = "\n".join(buf).strip()
        if text:
            sections.append(PaperSection(name=name, text=text))
        buf = []

    for is_table, block in blocks:
        if is_table:
            flush()
            sections.append(PaperSection(name="table", text=block))
            continue
        key = _pdf_heading(block)
        if key == "__stop__":
            break
        if key:
            flush()
            name = key
            continue
        s = block.strip()
        if s:
            buf.append(s)
    flush()
    return sections


def _pdf_tables(
    data: bytes, last_page: int | None, heading_page: int | None
) -> dict[int, list[str]]:
    found_by_page: dict[int, list[str]] = {}
    try:
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            for i, page in enumerate(pdf.pages):
                if last_page is not None and i > last_page:
                    break
                stop_top = None
                stop_x0 = None
                stop_x1 = None
                if i == heading_page:
                    for line in page.extract_text_lines():
                        if _pdf_heading(line.get("text", "")) == "__stop__":
                            stop_top = line.get("top", 0)
                            stop_x0 = line.get("x0")
                            stop_x1 = line.get("x1")
                            break
                    if stop_top is None:
                        # pdfplumber can merge two-column lines, so fall back to
                        # the heading word's vertical position.
                        for word in page.extract_words():
                            token = word.get("text", "").strip(".:;,")
                            if _PDF_HEADINGS.get(token.lower()) == "__stop__":
                                top = word["top"]
                                if stop_top is None or top < stop_top:
                                    stop_top = top
                                    stop_x0 = word.get("x0")
                                    stop_x1 = word.get("x1")
                if stop_top is None and i == heading_page:
                    stop_top = 0.0
                for table in page.find_tables():
                    if stop_top is not None:
                        below = table.bbox[1] >= stop_top - 1
                        same_column = (
                            stop_x0 is None
                            or stop_x1 is None
                            or (table.bbox[0] < stop_x1 and table.bbox[2] > stop_x0)
                        )
                        if below and same_column:
                            continue
                    rows = [
                        r for r in table.extract()
                        if any(c is not None and str(c).strip() for c in r)
                    ]
                    width = max((len(r) for r in rows), default=0)
                    if len(rows) < 2 or width < 2:
                        continue
                    md = _pdf_rows_md(rows)
                    if md:
                        found_by_page.setdefault(i, []).append(md)
    except PaperParseError:
        raise
    except Exception as exc:  # pdfplumber raises several vendor-specific errors
        raise PaperParseError("could not read PDF (corrupt or encrypted)") from exc
    return found_by_page


def _references_page(texts: list[str]) -> int | None:
    for i, text in enumerate(texts):
        if any(_pdf_heading(line) == "__stop__" for line in text.splitlines()):
            return i
    return None


# Publisher downloads often bundle the article with its protocol and
# supplementary appendix; some downloads are the supplement alone. Pages
# carrying these markers are supplementary material, not article text.
_SUPPLEMENT_PAGE_RES = (
    re.compile(r"has been provided by the authors to give readers", re.IGNORECASE),
    re.compile(r"this supplement contains the following items", re.IGNORECASE),
    re.compile(r"^\s*protocol for:\s", re.IGNORECASE | re.MULTILINE),
    re.compile(r"^\s*supplement to:\s", re.IGNORECASE | re.MULTILINE),
)


def _supplement_page(text: str) -> bool:
    return any(r.search(text) for r in _SUPPLEMENT_PAGE_RES)


def _supplement_start(texts: list[str]) -> int | None:
    return next((i for i, text in enumerate(texts) if _supplement_page(text)), None)


def parse_pdf(data: bytes) -> Paper:
    try:
        doc = pdfium.PdfDocument(data)
    except Exception as exc:
        raise PaperParseError("could not read PDF (corrupt or encrypted)") from exc
    texts: list[str] = []
    try:
        for i in range(len(doc)):
            page = doc[i]
            textpage = None
            try:
                textpage = page.get_textpage()
                texts.append(textpage.get_text_range() or "")
            finally:
                if textpage is not None:
                    textpage.close()
                page.close()
    except PaperParseError:
        raise
    except Exception as exc:
        raise PaperParseError("could not read PDF (corrupt or encrypted)") from exc
    finally:
        doc.close()
    if sum(1 for text in texts for ch in text if not ch.isspace()) < _MIN_PDF_TEXT_CHARS:
        raise PaperParseError("no extractable text; scanned PDF?")
    supp_page = _supplement_start(texts)
    if supp_page == 0:
        raise PaperParseError(
            "no article pages; PDF is supplementary material only"
        )
    stop_page = _references_page(texts)
    end_page = len(texts)
    last_table_page = len(texts) - 1
    if supp_page is not None:
        end_page = supp_page
        last_table_page = supp_page - 1
    heading_page = None
    if stop_page is not None and stop_page < end_page:
        heading_page = stop_page
        end_page = stop_page + 1
        last_table_page = min(last_table_page, stop_page)
    kept = texts[:end_page]
    if sum(1 for text in kept for ch in text if not ch.isspace()) < _MIN_PDF_TEXT_CHARS:
        raise PaperParseError("no article text found; PDF front matter only?")
    tables_by_page = _pdf_tables(data, last_table_page, heading_page)
    blocks: list[tuple[bool, str]] = []
    for i, text in enumerate(kept):
        lines = text.splitlines()
        if heading_page == i:
            cut = next(
                (j for j, line in enumerate(lines) if _pdf_heading(line) == "__stop__"),
                len(lines),
            )
            blocks.extend((False, line) for line in lines[:cut])
            blocks.extend((True, md) for md in tables_by_page.get(i, []))
            blocks.extend((False, line) for line in lines[cut:])
        else:
            blocks.extend((False, line) for line in lines)
            blocks.extend((True, md) for md in tables_by_page.get(i, []))
    sections = _split_pdf_blocks(blocks)
    return Paper(
        source="pdf",
        text="\n\n".join(s.text for s in sections),
        sections=tuple(sections),
        tables=tuple(md for mds in tables_by_page.values() for md in mds),
    )


def abstract_only(abstract: str) -> Paper:
    text = abstract.strip()
    return Paper(
        source="abstract_only",
        text=text,
        sections=(PaperSection(name="abstract", text=text),),
    )


def _epmc_get(client: httpx.Client, url: str, **kwargs) -> httpx.Response:
    """GET Europe PMC with a 60 s timeout, one retry on timeout, and backoff on 502/503/504.

    Live ``fullTextXML`` responses routinely take 30-55 s, so one slow attempt
    should not fail the audit. A second timeout propagates to the caller.
    """
    def once() -> httpx.Response:
        try:
            return client.get(url, headers=_HEADERS, timeout=_TIMEOUT, **kwargs)
        except httpx.TimeoutException:
            return client.get(url, headers=_HEADERS, timeout=_TIMEOUT, **kwargs)

    # A brief 502/503/504 overload is retried; the 500 Europe PMC returns for
    # author manuscripts is a real answer and is not.
    response = once()
    for delay in TRANSIENT_RETRY_DELAYS:
        if response.status_code not in TRANSIENT_STATUSES:
            break
        time.sleep(delay)
        response = once()
    return response


def _full_text(xml: str, source: PaperSource = "oa_xml") -> Paper | None:
    text = xml.strip()
    if not text:
        return None
    try:
        root = ET.fromstring(text)
    except ET.ParseError:
        return None
    if _local(root.tag) == "error":
        return None
    if _local(root.tag) != "article" and not any(_local(e.tag) == "article" for e in root.iter()):
        return None
    paper = parse_jats(text)
    # No usable body means the pipeline must fall back to the abstract; a stub
    # with only an abstract would otherwise masquerade as full text.
    if not any(s.name != "abstract" and s.text.strip() for s in paper.sections):
        return None
    # parse_jats always labels its output as the Europe PMC open-access XML;
    # callers that know the body came from elsewhere relabel it here.
    return paper if paper.source == source else paper.model_copy(update={"source": source})


def fetch_oa_paper(pmcid: str, client: httpx.Client) -> Paper | None:
    """Full text from Europe PMC, else from NCBI PMC.

    Europe PMC serves XML only for its open-access subset and answers author manuscripts (free to read under funder
    public-access policies) with a 500, while NCBI's E-utilities return their full JATS body.
    """
    r = _epmc_get(client, f"{EPMC}/{pmcid}/fullTextXML")
    if r.status_code == 200 and (paper := _full_text(r.text)) is not None:
        return paper
    if r.status_code != 200 and r.status_code != 404 and r.status_code < 500:
        r.raise_for_status()
    return _fetch_ncbi_pmc(pmcid, client)


def _fetch_ncbi_pmc(pmcid: str, client: httpx.Client) -> Paper | None:
    """Full text from NCBI's PMC E-utilities for an author manuscript.

    NCBI answers a burst of requests with 429, which used to drop the paper to
    its abstract even though a second attempt succeeds. Retry once after the
    advertised delay (or one second), capped at three seconds.
    """
    digits = re.sub(r"(?i)^pmc", "", pmcid.strip())
    params = {"db": "pmc", "id": digits, "tool": "trialguard"}
    email = os.environ.get("TRIALGUARD_CONTACT_EMAIL", "").strip()
    if email:
        params["email"] = email
    r: httpx.Response | None = None
    for attempt in range(2):
        try:
            r = client.get(NCBI_EFETCH, params=params, headers=_HEADERS, timeout=_TIMEOUT)
        except httpx.TransportError:
            return None
        if r.status_code != 429:
            break
        if attempt == 0:
            try:
                wait = float(r.headers.get("Retry-After", ""))
            except ValueError:
                wait = 1.0
            time.sleep(max(0.0, min(wait, 3.0)))
    if r is None or r.status_code != 200:
        return None
    return _full_text(r.text, source="author_manuscript")


_BLOCK_HTML_RE = re.compile(
    r"</?(?:h[1-6]|p|br|div|sec|title|li)\b[^>]*>", re.IGNORECASE
)
_INLINE_TAG_RE = re.compile(r"</?[A-Za-z][^>]*>")


def fetch_abstract(ids: ResolvedIds, client: httpx.Client) -> str | None:
    if ids.pmid:
        query = f"EXT_ID:{ids.pmid} AND SRC:MED"
    elif ids.pmcid:
        query = f"PMCID:{ids.pmcid}"
    elif ids.doi:
        query = f'DOI:"{ids.doi}"'
    else:
        return None
    r = _epmc_get(
        client,
        f"{EPMC}/search",
        params={
            "query": query,
            "format": "json",
            "pageSize": 1,
            "resultType": "core",
        },
    )
    r.raise_for_status()
    try:
        payload = r.json()
    except ValueError:
        # 200 maintenance/HTML pages are not JSON; treat them as no abstract.
        return None
    if not isinstance(payload, dict):
        return None
    results = payload.get("resultList", {}).get("result", [])
    if not results:
        return None
    abstract = results[0].get("abstractText")
    if not abstract:
        return None
    # Block/heading tags need whitespace so "<h4>Background</h4>Currently"
    # does not become "BackgroundCurrently". Inline tags are removed, and the
    # tag pattern only matches real tags so "p<0.05" / "HR>1.5" survive.
    text = _BLOCK_HTML_RE.sub(" ", abstract)
    text = _INLINE_TAG_RE.sub("", text)
    return " ".join(html.unescape(text).split())
