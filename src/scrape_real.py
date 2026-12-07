"""Scrape 1,080+ multi-source Bengali Real + Evidence news (Prothom Alo, Daily Star, Dhaka Post, BBC)."""

from __future__ import annotations

import json
import sys
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from utils import (  # noqa: E402
    create_session,
    download_and_validate_image,
    fetch_with_retry,
    normalize_bengali,
)

RAW_OUT = ROOT / "data" / "raw" / "real_raw.jsonl"
IMAGES_DIR = ROOT / "data" / "images"
PROTHOMALO_MEDIA_CDN = "https://media.prothomalo.com/"


def extract_prothomalo_paras(cards: list[dict[str, Any]]) -> list[str]:
    """Extract clean paragraphs from Prothom Alo story cards."""
    paras: list[str] = []
    for card in cards or []:
        for el in card.get("story-elements", []):
            if el.get("type") == "text":
                txt = normalize_bengali(
                    BeautifulSoup(el.get("text", ""), "lxml").get_text(
                        " ", strip=True
                    )
                )
                if len(txt) >= 25:
                    paras.append(txt)
    return paras


def split_real_claim_and_evidence(paras: list[str]) -> tuple[str, str]:
    """Split a real news article into lead claim (para 1) and supporting evidence (paras 2-5)."""
    if len(paras) >= 2:
        claim = paras[0]
        evidence = " ".join(paras[1:5]).strip()
        return claim, evidence
    if len(paras) == 1 and len(paras[0]) >= 160:
        full = paras[0]
        mid = full.find("।", len(full) // 3)
        if mid != -1 and len(full) - mid > 60:
            return full[: mid + 1].strip(), full[mid + 1 :].strip()
    return "", ""


def _process_prothomalo_story(
    story: dict[str, Any], img_idx: int
) -> dict[str, Any] | None:
    """Process one Prothom Alo story item concurrently."""
    url = (story.get("url") or "").strip()
    headline = normalize_bengali(story.get("headline") or "")
    hero_key = (story.get("hero-image-s3-key") or "").strip()
    slug = (story.get("slug") or "").strip()
    if not url or not headline or not hero_key:
        return None

    session = create_session()
    paras = extract_prothomalo_paras(story.get("cards", []))
    if len(paras) < 2 and slug:
        full_resp = fetch_with_retry(
            session,
            f"https://www.prothomalo.com/api/v1/stories-by-slug?slug={slug}",
            timeout=12,
            retries=1,
        )
        if full_resp is not None:
            try:
                full_story = full_resp.json().get("story") or {}
                paras = extract_prothomalo_paras(full_story.get("cards", []))
            except ValueError:
                pass

    claim_text, evidence_text = split_real_claim_and_evidence(paras)
    if len(claim_text) < 40 or len(evidence_text) < 50:
        return None

    img_url = PROTHOMALO_MEDIA_CDN + hero_key.lstrip("/")
    img_filename = f"real_{img_idx:04d}.jpg"
    img_dest = IMAGES_DIR / img_filename
    if not download_and_validate_image(
        session, img_url, img_dest, timeout=10, retries=1
    ):
        return None

    pub_ms = story.get("last-published-at") or story.get("published-at")
    date_str = ""
    if isinstance(pub_ms, (int, float)) and pub_ms > 0:
        date_str = time.strftime("%Y-%m-%d", time.gmtime(pub_ms / 1000))

    return {
        "id": f"real_{img_idx:04d}",
        "raw_title": headline,
        "raw_claim_text": claim_text,
        "raw_evidence_text": evidence_text,
        "image_url": img_url,
        "image_path": f"images/{img_filename}",
        "label": 1,
        "label_name": "Real",
        "source": "prothomalo",
        "date": date_str,
        "url": url,
    }


def scrape_prothomalo(
    target_count: int, next_idx_start: int, seen_urls: set[str]
) -> tuple[list[dict[str, Any]], int]:
    """Scrape Prothom Alo collections concurrently."""
    session = create_session()
    records: list[dict[str, Any]] = []
    idx_cursor = next_idx_start

    collections = [
        ("latest-all", 1400),
        ("politics", 200),
        ("bangladesh", 150),
        ("world", 150),
        ("sports", 150),
    ]
    for col_name, max_off in collections:
        offset = 0
        while len(records) < target_count and offset <= max_off:
            api_url = (
                f"https://www.prothomalo.com/api/v1/collections/{col_name}"
                f"?limit=50&offset={offset}"
            )
            resp = fetch_with_retry(session, api_url, timeout=15, retries=2)
            if resp is None:
                break
            try:
                items = resp.json().get("items", [])
            except ValueError:
                break
            if not items:
                break

            jobs = []
            for item in items:
                story = item.get("story") or {}
                url = (story.get("url") or "").strip()
                if not url or url in seen_urls:
                    continue
                seen_urls.add(url)
                jobs.append((story, idx_cursor))
                idx_cursor += 1

            if jobs:
                with ThreadPoolExecutor(max_workers=8) as pool:
                    futures = [
                        pool.submit(_process_prothomalo_story, st, idx)
                        for st, idx in jobs
                    ]
                    for fut in as_completed(futures):
                        res = fut.result()
                        if res is not None:
                            records.append(res)

            print(
                f"[prothomalo:{col_name}] offset={offset} collected={len(records)}/{target_count}",
                flush=True,
            )
            offset += 50
            time.sleep(0.2)
        if len(records) >= target_count:
            break

    return records[:target_count], idx_cursor


def _process_html_article(
    url: str, source_name: str, img_idx: int
) -> dict[str, Any] | None:
    """Fetch and parse one Daily Star Bangla or Dhaka Post article concurrently."""
    session = create_session()
    resp = fetch_with_retry(session, url, timeout=12, retries=1)
    if resp is None:
        return None

    soup = BeautifulSoup(resp.text, "lxml")
    h1 = soup.find("h1")
    headline = normalize_bengali(h1.get_text(" ", strip=True) if h1 else "")
    if not headline:
        return None

    img_candidates: list[str] = []
    if source_name == "dhakapost":
        for img in soup.select("article img, figure img, main img"):
            src = (img.get("data-src") or img.get("src") or "").strip()
            if src and "media/imgAll" in src and "/og-image/" not in src:
                img_candidates.append(src)
    og = soup.find("meta", property="og:image")
    if og and og.get("content"):
        img_candidates.append(og["content"].strip())
    if not img_candidates:
        return None

    paras = [
        normalize_bengali(p.get_text(" ", strip=True))
        for p in soup.select("article p, .pb-20 p, .news-details p, main p")
    ]
    if len(paras) < 2:
        paras = [
            normalize_bengali(p.get_text(" ", strip=True))
            for p in soup.find_all("p")
        ]
    paras = [
        p
        for p in dict.fromkeys(paras)
        if len(p) >= 30
        and "The Daily Star" not in p
        and "ঢাকা পোস্ট" not in p
    ]
    claim_text, evidence_text = split_real_claim_and_evidence(paras)
    if len(claim_text) < 40 or len(evidence_text) < 50:
        return None

    img_filename = f"real_{img_idx:04d}.jpg"
    img_dest = IMAGES_DIR / img_filename
    saved_url = None
    for cand in img_candidates[:2]:
        if download_and_validate_image(
            session, cand, img_dest, timeout=10, retries=1
        ):
            saved_url = cand
            break
    if saved_url is None:
        return None

    return {
        "id": f"real_{img_idx:04d}",
        "raw_title": headline,
        "raw_claim_text": claim_text,
        "raw_evidence_text": evidence_text,
        "image_url": saved_url,
        "image_path": f"images/{img_filename}",
        "label": 1,
        "label_name": "Real",
        "source": source_name,
        "date": "",
        "url": url,
    }


def scrape_sitemap_source(
    source_name: str,
    sitemap_urls: list[str],
    target_count: int,
    next_idx_start: int,
    seen_urls: set[str],
) -> tuple[list[dict[str, Any]], int]:
    """Scrape HTML news articles from XML sitemaps concurrently."""
    session = create_session()
    ns = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}
    candidate_urls: list[str] = []

    for sm_url in sitemap_urls:
        resp = fetch_with_retry(session, sm_url, timeout=15, retries=2)
        if resp is None:
            continue
        try:
            root = ET.fromstring(resp.content)
        except ET.ParseError:
            continue
        locs = [el.text.strip() for el in root.findall(".//sm:loc", ns) if el.text]
        candidate_urls.extend(locs)
        if len(candidate_urls) >= target_count * 2:
            break

    records: list[dict[str, Any]] = []
    idx_cursor = next_idx_start
    batch_size = 40

    for start in range(0, len(candidate_urls), batch_size):
        if len(records) >= target_count:
            break
        batch = []
        for u in candidate_urls[start : start + batch_size]:
            if u not in seen_urls:
                seen_urls.add(u)
                batch.append((u, idx_cursor))
                idx_cursor += 1
        if not batch:
            continue

        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = [
                pool.submit(_process_html_article, u, source_name, idx)
                for u, idx in batch
            ]
            for fut in as_completed(futures):
                res = fut.result()
                if res is not None:
                    records.append(res)

        print(
            f"[{source_name}] collected={len(records)}/{target_count}",
            flush=True,
        )

    return records[:target_count], idx_cursor


def scrape_bbc_bangla(
    target_count: int, next_idx_start: int, seen_urls: set[str]
) -> tuple[list[dict[str, Any]], int]:
    """Scrape BBC Bangla RSS articles with unbranded images."""
    session = create_session()
    records: list[dict[str, Any]] = []
    idx_cursor = next_idx_start

    resp = fetch_with_retry(
        session, "https://feeds.bbci.co.uk/bengali/rss.xml", timeout=15
    )
    if resp is None:
        return records, idx_cursor
    try:
        root = ET.fromstring(resp.content)
    except ET.ParseError:
        return records, idx_cursor

    for item in root.findall(".//item"):
        if len(records) >= target_count:
            break
        link = (item.findtext("link") or "").strip()
        if not link or link in seen_urls or "/live/" in link:
            continue
        art_resp = fetch_with_retry(session, link, timeout=12, retries=1)
        if art_resp is None:
            continue
        soup = BeautifulSoup(art_resp.text, "lxml")
        h1 = soup.find("h1")
        headline = normalize_bengali(
            h1.get_text(" ", strip=True)
            if h1
            else (item.findtext("title") or "")
        )
        img_cands = [
            img.get("src")
            for img in soup.select("main img")
            if img.get("src")
            and "ichef.bbci.co.uk" in img.get("src", "")
            and "branded_" not in img.get("src", "")
        ]
        paras = [
            normalize_bengali(p.get_text(" ", strip=True))
            for p in soup.select("main p")
            if len(p.get_text(strip=True)) >= 30
        ]
        claim_text, evidence_text = split_real_claim_and_evidence(paras)
        if (
            not headline
            or not img_cands
            or len(claim_text) < 40
            or len(evidence_text) < 50
        ):
            continue

        img_filename = f"real_{idx_cursor:04d}.jpg"
        img_dest = IMAGES_DIR / img_filename
        saved_url = None
        for cand in img_cands[:2]:
            if download_and_validate_image(
                session, cand, img_dest, timeout=10, retries=1
            ):
                saved_url = cand
                break
        if saved_url is None:
            continue

        seen_urls.add(link)
        records.append(
            {
                "id": f"real_{idx_cursor:04d}",
                "raw_title": headline,
                "raw_claim_text": claim_text,
                "raw_evidence_text": evidence_text,
                "image_url": saved_url,
                "image_path": f"images/{img_filename}",
                "label": 1,
                "label_name": "Real",
                "source": "bbc_bangla",
                "date": "",
                "url": link,
            }
        )
        idx_cursor += 1

    print(f"[bbc_bangla] collected={len(records)}/{target_count}", flush=True)
    return records, idx_cursor


def main() -> None:
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    RAW_OUT.parent.mkdir(parents=True, exist_ok=True)

    seen_urls: set[str] = set()
    idx_cursor = 1

    pa_records, idx_cursor = scrape_prothomalo(520, idx_cursor, seen_urls)
    ds_records, idx_cursor = scrape_sitemap_source(
        "dailystar_bangla",
        ["https://bangla.thedailystar.net/sitemaps/2026/sitemap-2026-1.xml"],
        300,
        idx_cursor,
        seen_urls,
    )
    dp_records, idx_cursor = scrape_sitemap_source(
        "dhakapost",
        ["https://www.dhakapost.com/sitemaps/news-sitemap.xml"],
        240,
        idx_cursor,
        seen_urls,
    )
    bbc_records, idx_cursor = scrape_bbc_bangla(20, idx_cursor, seen_urls)

    all_records = pa_records + ds_records + dp_records + bbc_records
    if len(all_records) < 1080:
        needed = 1080 - len(all_records)
        extra_ds, idx_cursor = scrape_sitemap_source(
            "dailystar_bangla",
            ["https://bangla.thedailystar.net/sitemaps/2025/sitemap-2025-1.xml"],
            needed,
            idx_cursor,
            seen_urls,
        )
        all_records.extend(extra_ds)

    with RAW_OUT.open("w", encoding="utf-8") as f:
        for rec in all_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(
        f"Saved {len(all_records)} raw real records -> {RAW_OUT} "
        f"(prothomalo={sum(r['source']=='prothomalo' for r in all_records)}, "
        f"dailystar={sum(r['source']=='dailystar_bangla' for r in all_records)}, "
        f"dhakapost={sum(r['source']=='dhakapost' for r in all_records)}, "
        f"bbc={sum(r['source']=='bbc_bangla' for r in all_records)})",
        flush=True,
    )


if __name__ == "__main__":
    main()
