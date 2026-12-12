"""Generate two_column.pdf: a synthetic two-column paper layout with a ruled table.

Run: uv run python tests/fixtures/paper/make_pdf.py
Writes tests/fixtures/paper/two_column.pdf (gitignored as *.pdf; force-add it).
"""

import pathlib

PAGE_W, PAGE_H = 612, 792

# (x, top_y, font, size, text); font "F1"=Helvetica, "F2"=Helvetica-Bold
TEXT = [
    (50, 40, "F2", 14, "TrialGuard Fixture: Two-Column RCT Layout"),
    # left column
    (50, 80, "F2", 11, "1. Introduction"),
    (50, 96, "F1", 9, "We randomly assigned 200 adults with moderate disease to"),
    (50, 108, "F1", 9, "drug 10 mg once daily or matching placebo for 12 weeks."),
    (50, 120, "F1", 9, "The primary outcome was the proportion of responders."),
    (50, 150, "F2", 11, "2. Methods"),
    (50, 166, "F1", 9, "Participants were recruited from primary care clinics."),
    (50, 178, "F1", 9, "Randomisation was central and allocation concealed."),
    (50, 190, "F1", 9, "The trial was approved by the local ethics committee."),
    (50, 220, "F2", 11, "3. Results"),
    (50, 236, "F1", 9, "Baseline characteristics were balanced across arms."),
    # table rows: header band top 250-264, then 14pt bands; baseline ~11pt into band
    (261, "F2", 9, [(50, "Outcome"), (140, "Drug 10 mg"), (230, "Placebo")]),
    (275, "F1", 9, [(50, "Response rate, %"), (140, "58"), (230, "41")]),
    (289, "F1", 9, [(50, "Mean change in score"), (140, "-4.2"), (230, "-1.1")]),
    (303, "F1", 9, [(50, "Adverse events, n"), (140, "12"), (230, "9")]),
    (50, 330, "F1", 9, "Table 1. Primary and secondary outcomes at week 12."),
    (50, 352, "F1", 9, "The difference in response rate was statistically"),
    (50, 364, "F1", 9, "significant in favour of the drug arm."),
    # right column
    (322, 80, "F2", 11, "4. Discussion"),
    (322, 96, "F1", 9, "The observed effect is consistent with prior pilot"),
    (322, 108, "F1", 9, "data. Limitations include the short follow-up"),
    (322, 120, "F1", 9, "and single-centre recruitment."),
    (322, 150, "F2", 11, "5. References"),
    (322, 166, "F1", 8, "1. Smith J, Doe A. A trial of things. Journal"),
    (322, 178, "F1", 8, "of Trials, 2020; 12: 345-352."),
    (322, 190, "F1", 8, "2. Roe P, Poe Q. Another study. Trials"),
    (322, 202, "F1", 8, "Review, 2021; 8: 99-110."),
]

TABLE_X = [50, 140, 230, 320]
TABLE_TOP, TABLE_BOTTOM = 250, 320  # ruling lines at 250,264,...,320; 4 bands of 14pt


def _pdf_escape(s: str) -> str:
    return s.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")


def _content() -> bytes:
    ops = []
    # ruled table lines
    for y in range(TABLE_TOP, TABLE_BOTTOM + 1, 14):
        ops.append(f"{TABLE_X[0]} {PAGE_H - y} m {TABLE_X[-1]} {PAGE_H - y} l S")
    for x in TABLE_X:
        ops.append(f"{x} {PAGE_H - TABLE_TOP} m {x} {PAGE_H - TABLE_BOTTOM} l S")
    for item in TEXT:
        if len(item) == 5 and isinstance(item[4], str):
            x, top, font, size, text = item
            y = PAGE_H - top
            ops.append(f"BT /{font} {size} Tf 1 0 0 1 {x} {y} Tm ({_pdf_escape(text)}) Tj ET")
        else:
            top, font, size, cells = item
            for x, text in cells:
                y = PAGE_H - top
                ops.append(f"BT /{font} {size} Tf 1 0 0 1 {x} {y} Tm ({_pdf_escape(text)}) Tj ET")
    stream = "\n".join(ops).encode("ascii")
    return stream


def build_pdf() -> bytes:
    stream = _content()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
         b"/Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> /Contents 4 0 R >>"),
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, obj in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref_pos = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += (f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n").encode()
    return bytes(out)


if __name__ == "__main__":
    dest = pathlib.Path(__file__).with_name("two_column.pdf")
    dest.write_bytes(build_pdf())
    print(f"wrote {dest} ({dest.stat().st_size} bytes)")
