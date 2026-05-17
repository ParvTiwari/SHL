"""Scrape the SHL Individual Test Solutions catalog.

Output: data/catalog.json — an array of records whose fields match what
``app/catalog.py`` already consumes. Run this as a refresh path; the
application loads from the JSON, not the live site.

Strategy:
  1. Page through the catalog index (type=2 = Individual Test Solutions).
     The index gives us name + detail URL + remote/adaptive flags + the
     single-letter test-type codes.
  2. For each detail URL, fetch the product page and parse job levels,
     languages, duration, and the long description.
  3. Convert single-letter codes back to the verbose "keys" field that the
     loader expects, so a single normalization map (KEY_TO_CODE) is the
     only thing that has to stay in sync.

The scraper is concurrent (httpx + asyncio) but politely throttled.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx
from bs4 import BeautifulSoup

# Make ``app.*`` imports work when run as a script.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.catalog import CODE_TO_LABEL  # noqa: E402

log = logging.getLogger("scrape")

CATALOG_BASE = "https://www.shl.com/solutions/products/product-catalog/"
CATALOG_HOST = "https://www.shl.com"

CODE_FOR_LABEL = {label.lower(): code for code, label in CODE_TO_LABEL.items()}
LABEL_FOR_CODE = CODE_TO_LABEL


def _classify_keys(codes: list[str]) -> list[str]:
    """Convert single-letter codes back to the verbose 'keys' the loader uses."""
    return [LABEL_FOR_CODE[c] for c in codes if c in LABEL_FOR_CODE]


def _yesno(cell_text: str) -> str:
    """The catalog listing uses a filled circle for 'yes'. Detect either form."""
    t = cell_text.strip().lower()
    if "●" in t or "yes" in t or "true" in t:
        return "yes"
    return "no"


def _absolute(url: str) -> str:
    if url.startswith("http"):
        return url
    if url.startswith("/"):
        return CATALOG_HOST + url
    return CATALOG_HOST + "/" + url


def parse_listing_page(html: str) -> list[dict]:
    """Parse one paginated listing page into rough records.

    The catalog markup periodically changes; this parser is permissive — it
    looks for product anchors and walks the surrounding row for flags.
    """
    soup = BeautifulSoup(html, "lxml")
    rows: list[dict] = []
    # Each product anchor lives in /products/product-catalog/view/...
    anchors = soup.select('a[href*="/products/product-catalog/view/"]')
    seen: set[str] = set()
    for a in anchors:
        href = _absolute(a.get("href", "").strip())
        if href in seen:
            continue
        seen.add(href)
        name = a.get_text(strip=True)
        if not name:
            continue

        tr = a.find_parent("tr")
        remote = "no"
        adaptive = "no"
        codes: list[str] = []
        if tr:
            tds = tr.find_all("td")
            # Heuristic: the catalog table is (name, remote, adaptive, types)
            if len(tds) >= 4:
                remote = _yesno(tds[-3].get_text(" ", strip=True))
                adaptive = _yesno(tds[-2].get_text(" ", strip=True))
                type_cell = tds[-1].get_text(" ", strip=True)
                # Test type cells are single letters separated by spaces
                # or contained in span/badge elements.
                for token in re.findall(r"\b[A-Z]\b", type_cell):
                    if token in LABEL_FOR_CODE and token not in codes:
                        codes.append(token)
        rows.append(
            {
                "name": name,
                "link": href,
                "remote": remote,
                "adaptive": adaptive,
                "codes": codes,
            }
        )
    return rows


_DUR_RE = re.compile(r"(?:Approximate\s+Completion\s+Time\s+in\s+minutes\s*=\s*)(.+?)(?:\n|$)", re.IGNORECASE)


def parse_detail_page(html: str) -> dict:
    """Parse a product detail page for description, levels, languages, duration."""
    soup = BeautifulSoup(html, "lxml")

    def section(label: str) -> str:
        # SHL detail pages use <h4>Label</h4> followed by <p>text</p>.
        for h in soup.select("h4, h3, strong, b"):
            if h.get_text(strip=True).lower().startswith(label.lower()):
                sib = h.find_next(["p", "div", "span"])
                if sib:
                    return sib.get_text(" ", strip=True)
        return ""

    description = section("Description") or section("description")
    job_levels_raw = section("Job levels")
    languages_raw = section("Languages")
    duration_raw = section("Assessment length") or section("Completion time")

    duration = ""
    m = _DUR_RE.search(duration_raw or "")
    if m:
        duration = m.group(1).strip() + " minutes"
    elif duration_raw:
        # If "Approximate Completion Time" appears as a sentence inside the cell
        m2 = re.search(r"(\d+|Variable)\s*(?:minutes|mins)?", duration_raw)
        if m2:
            d = m2.group(0)
            duration = d if "minute" in d.lower() else d + " minutes"

    def listify(raw: str) -> list[str]:
        if not raw:
            return []
        # The site uses comma-separated lists with trailing commas.
        parts = [p.strip() for p in raw.split(",")]
        return [p for p in parts if p]

    return {
        "description": description.strip(),
        "job_levels": listify(job_levels_raw),
        "job_levels_raw": job_levels_raw,
        "languages": listify(languages_raw),
        "languages_raw": languages_raw,
        "duration": duration,
        "duration_raw": duration_raw,
    }


async def fetch(client: httpx.AsyncClient, url: str) -> str:
    r = await client.get(url, timeout=30.0)
    r.raise_for_status()
    return r.text


async def discover_listing(client: httpx.AsyncClient, max_pages: int = 60) -> list[dict]:
    """Walk paginated listings until no new products appear."""
    results: list[dict] = []
    seen_links: set[str] = set()
    for page in range(max_pages):
        # Start offset of 12 per page is the SHL convention; we tolerate misses.
        start = page * 12
        url = f"{CATALOG_BASE}?start={start}&type=2&type=1"
        try:
            html = await fetch(client, url)
        except httpx.HTTPError as e:
            log.warning("page %d (%s) failed: %s", page, url, e)
            break
        page_rows = parse_listing_page(html)
        new = [r for r in page_rows if r["link"] not in seen_links]
        if not new:
            log.info("page %d returned 0 new products; stopping", page)
            break
        for r in new:
            seen_links.add(r["link"])
            results.append(r)
        log.info("page %d: %d new (total %d)", page, len(new), len(results))
    return results


async def hydrate(
    client: httpx.AsyncClient,
    rows: list[dict],
    concurrency: int = 6,
) -> list[dict]:
    """Fetch and parse each detail page. Skip on errors with a clear note."""
    sem = asyncio.Semaphore(concurrency)
    out: list[dict] = []

    async def one(row: dict) -> None:
        async with sem:
            try:
                html = await fetch(client, row["link"])
            except httpx.HTTPError as e:
                log.warning("detail fetch failed for %s: %s", row["link"], e)
                out.append({**row, "status": "fetch_failed", "scraped_at": _now_iso()})
                return
            detail = parse_detail_page(html)
            rec = {
                "entity_id": row["link"].rstrip("/").rsplit("/", 1)[-1],
                "name": row["name"],
                "link": row["link"],
                "scraped_at": _now_iso(),
                "job_levels": detail["job_levels"],
                "job_levels_raw": detail["job_levels_raw"],
                "languages": detail["languages"],
                "languages_raw": detail["languages_raw"],
                "duration": detail["duration"],
                "duration_raw": detail["duration_raw"],
                "status": "ok",
                "remote": row["remote"],
                "adaptive": row["adaptive"],
                "description": detail["description"],
                "keys": _classify_keys(row["codes"]),
            }
            out.append(rec)

    await asyncio.gather(*(one(r) for r in rows))
    return out


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


async def amain(output_path: Path, max_pages: int, concurrency: int) -> None:
    async with httpx.AsyncClient(
        headers={
            "User-Agent": (
                "Mozilla/5.0 (compatible; SHL-Recommender-Bot/1.0; "
                "research/educational use)"
            ),
            "Accept": "text/html,application/xhtml+xml",
        },
        follow_redirects=True,
    ) as client:
        t0 = time.perf_counter()
        listing = await discover_listing(client, max_pages=max_pages)
        log.info("Discovered %d products in %.1fs", len(listing), time.perf_counter() - t0)

        t1 = time.perf_counter()
        hydrated = await hydrate(client, listing, concurrency=concurrency)
        log.info("Hydrated %d details in %.1fs", len(hydrated), time.perf_counter() - t1)

        # Sort by name for deterministic diffs.
        hydrated.sort(key=lambda r: (r.get("name") or "").lower())
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(hydrated, ensure_ascii=False, indent=2), encoding="utf-8")
        log.info("Wrote %s (%d records)", output_path, len(hydrated))


def main() -> int:
    parser = argparse.ArgumentParser(description="Scrape SHL Individual Test Solutions catalog.")
    parser.add_argument("--output", type=Path, default=Path("data/catalog.json"))
    parser.add_argument("--max-pages", type=int, default=60)
    parser.add_argument("--concurrency", type=int, default=6)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s: %(message)s",
    )

    try:
        asyncio.run(amain(args.output, args.max_pages, args.concurrency))
    except KeyboardInterrupt:
        log.warning("Interrupted.")
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
