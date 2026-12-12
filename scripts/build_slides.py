#!/usr/bin/env python3
"""Reproducible build for TrialGuard's slide deck PDF and 1920x1080 cover image.

Uses headless Chrome or Microsoft Edge to print:
  - docs/slides/slides.html -> docs/slides/trialguard-slides.pdf
  - docs/slides/cover.html  -> docs/cover.png

Usage:
  uv run python scripts/build_slides.py
  uv run python scripts/build_slides.py --preview-dir tmp/slide-previews
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SLIDES_HTML = ROOT / "docs" / "slides" / "slides.html"
SLIDES_PDF = ROOT / "docs" / "slides" / "trialguard-slides.pdf"
COVER_HTML = ROOT / "docs" / "slides" / "cover.html"
COVER_PNG = ROOT / "docs" / "cover.png"

EXPECTED_SLIDE_COUNT = 9


def find_browser(explicit: str | None = None) -> Path:
    """Locate a Chrome or Edge executable across Windows, macOS, and Linux."""
    candidates: list[str] = []
    if explicit:
        candidates.append(explicit)
    for env_key in ("TRIALGUARD_BROWSER", "CHROME_PATH", "EDGE_PATH"):
        val = os.environ.get(env_key)
        if val:
            candidates.append(val)

    for name in (
        "google-chrome",
        "google-chrome-stable",
        "chromium",
        "chromium-browser",
        "chrome",
        "msedge",
        "microsoft-edge",
    ):
        found = shutil.which(name)
        if found:
            candidates.append(found)

    # Standard OS install locations
    candidates.extend(
        [
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
        ]
    )

    for raw in candidates:
        p = Path(raw)
        if p.is_file():
            return p

    raise FileNotFoundError(
        "Could not find Chrome or Microsoft Edge. Set CHROME_PATH or pass --browser."
    )


def _run_browser(browser: Path, args: list[str]) -> None:
    cmd = [
        str(browser),
        "--headless=new",
        "--disable-gpu",
        "--disable-extensions",
        "--run-all-compositor-stages-before-draw",
        "--virtual-time-budget=2000",
        *args,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(
            f"Browser command failed ({res.returncode}): {' '.join(cmd)}\n"
            f"stdout: {res.stdout}\nstderr: {res.stderr}"
        )


def build_pdf(browser: Path, html_path: Path, pdf_path: Path) -> None:
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    _run_browser(
        browser,
        [
            "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_path}",
            html_path.resolve().as_uri(),
        ],
    )
    if not pdf_path.is_file() or pdf_path.stat().st_size == 0:
        raise RuntimeError(f"Expected PDF was not written: {pdf_path}")


def build_cover(browser: Path, html_path: Path, png_path: Path) -> None:
    png_path.parent.mkdir(parents=True, exist_ok=True)
    _run_browser(
        browser,
        [
            "--window-size=1920,1080",
            "--force-device-scale-factor=1",
            "--hide-scrollbars",
            f"--screenshot={png_path}",
            html_path.resolve().as_uri(),
        ],
    )
    if not png_path.is_file() or png_path.stat().st_size == 0:
        raise RuntimeError(f"Expected cover PNG was not written: {png_path}")


def verify_and_preview(pdf_path: Path, preview_dir: Path | None) -> int:
    """Verify PDF page count (and optionally render each page to PNG via pypdfium2)."""
    try:
        import pypdfium2 as pdfium  # type: ignore[import-untyped]
    except ImportError:
        print("note: pypdfium2 not installed; skipping PDF page-count verification.", file=sys.stderr)
        return -1

    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        page_count = len(doc)
        if preview_dir is not None:
            preview_dir.mkdir(parents=True, exist_ok=True)
            for idx in range(page_count):
                page = doc[idx]
                bitmap = page.render(scale=1.0)
                pil_img = bitmap.to_pil()
                out = preview_dir / f"slide-{idx + 1:02d}.png"
                pil_img.save(out)
                page.close()
        return page_count
    finally:
        doc.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build TrialGuard slides PDF and cover PNG.")
    parser.add_argument("--browser", help="Path to Chrome or Edge executable.")
    parser.add_argument(
        "--preview-dir",
        type=Path,
        default=None,
        help="Optional directory to render each PDF page as PNG for visual inspection.",
    )
    args = parser.parse_args(argv)

    browser = find_browser(args.browser)
    print(f"Using browser: {browser}")

    build_pdf(browser, SLIDES_HTML, SLIDES_PDF)
    print(f"Wrote {SLIDES_PDF.relative_to(ROOT)} ({SLIDES_PDF.stat().st_size:,} bytes)")

    build_cover(browser, COVER_HTML, COVER_PNG)
    print(f"Wrote {COVER_PNG.relative_to(ROOT)} ({COVER_PNG.stat().st_size:,} bytes)")

    page_count = verify_and_preview(SLIDES_PDF, args.preview_dir)
    if page_count != -1:
        print(f"PDF page count: {page_count} (expected {EXPECTED_SLIDE_COUNT})")
        if page_count != EXPECTED_SLIDE_COUNT:
            print(
                f"ERROR: expected {EXPECTED_SLIDE_COUNT} pages, got {page_count}",
                file=sys.stderr,
            )
            return 1
        if args.preview_dir is not None:
            print(f"Rendered {page_count} preview PNGs to {args.preview_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
