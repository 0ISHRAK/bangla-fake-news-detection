"""Scrape 1,080+ multi-source Bengali Fake + Evidence samples (Rumor Scanner, FactWatch, Dismislab)."""

from __future__ import annotations

import json
import sys
import time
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

RAW_OUT = ROOT / "data" / "raw" / "fake_raw.jsonl"
IMAGES_DIR = ROOT / "data" / "images"

SPLIT_MARKERS = (
    "রিউমর স্ক্যানার",
    "ফ্যাক্টওয়াচ",
    "ফ্যাক্টওয়াচ",
    "ডিসমিসল্যাব",
    "অনুসন্ধানে",
    "যাচাইয়ে",
    "যাচাইয়ে",
    "রিভার্স ইমেজ",
    "প্রকৃতপক্ষে",
    "মূলত,",
    "তথ্যসূত্র",
)

BOILERPLATE_PARAS = (
    "পোস্ট দেখুন এখানে",
    "পোস্টগুলোর কয়েকটি এখানে",
    "আর্কাইভ)",
    "দেখুন এখানে",
    "পাওয়া যায় এখানে",
    "প্রচারিত কিছু পোস্ট",
    "উক্ত দাবিতে প্রচারিত",
)


def extract_content_images(content_html: str) -> list[str]:
    """Extract embedded content image URLs (excluding featured_media cards)."""
    soup = BeautifulSoup(content_html, "lxml")
    urls: list[str] = []
    for img in soup.find_all("img"):
        src = (
            img.get("data-src")
            or img.get("data-lazy-src")
            or img.get("src")
            or ""
        ).strip()
        if src and src not in urls:
            urls.append(src)
    return urls


def extract_claim_and_evidence(content_html: str) -> tuple[str, str]:
    """Split a fact-check article into pre-investigation claim and post-split evidence."""
    soup = BeautifulSoup(content_html, "lxml")
    raw_paras = [
        normalize_bengali(p.get_text(" ", strip=True))
        for p in soup.find_all("p")
    ]
    paras = [
        p
        for p in raw_paras
        if len(p) >= 20 and not any(b in p for b in BOILERPLATE_PARAS)
    ]
    if len(paras) < 2:
        return "", ""

    split_idx = None
    for idx, p in enumerate(paras):
        if idx > 0 and any(m in p for m in SPLIT_MARKERS):
            split_idx = idx
            break

    if split_idx is not None:
        claim_paras = paras[:split_idx]
        evidence_paras = paras[split_idx : split_idx + 4]
    else:
        claim_paras = paras[:2] if len(paras) >= 3 else paras[:1]
        evidence_paras = paras[len(claim_paras) : len(claim_paras) + 3]

    claim_text = " ".join(claim_paras).strip()
    evidence_text = " ".join(evidence_paras).strip()
    return claim_text, evidence_text


def _process_wp_post(
    item: dict[str, Any], source_name: str, img_idx: int
) -> dict[str, Any] | None:
    """Download and validate one WordPress post's content image + claim/evidence."""
    link = (item.get("link") or "").strip()
    title = normalize_bengali(
        BeautifulSoup(
            item.get("title", {}).get("rendered", ""), "lxml"
        ).get_text(" ", strip=True)
    )
    content_html = item.get("content", {}).get("rendered", "")
    if not link or not title or not content_html:
        return None

    claim_text, evidence_text = extract_claim_and_evidence(content_html)
    if len(claim_text) < 40 or len(evidence_text) < 40:
        return None

    img_urls = extract_content_images(content_html)
    if not img_urls:
        return None

    img_filename = f"fake_{img_idx:04d}.jpg"
    img_dest = IMAGES_DIR / img_filename
    session = create_session()

    saved_img_url = None
    for cand in img_urls[:3]:
        if download_and_validate_image(
            session, cand, img_dest, timeout=10, retries=1
        ):
            saved_img_url = cand
            break
    if saved_img_url is None:
        return None

    return {
        "id": f"fake_{img_idx:04d}",
        "raw_title": title,
        "raw_claim_text": claim_text,
        "raw_evidence_text": evidence_text,
        "image_url": saved_img_url,
        "image_path": f"images/{img_filename}",
        "label": 0,
        "label_name": "Fake",
        "source": source_name,
        "date": (item.get("date") or "")[:10],
        "url": link,
    }


def scrape_wp_source(
    source_name: str,
    api_base: str,
    target_count: int,
    next_idx_start: int,
    seen_urls: set[str],
    per_page: int = 50,
    start_page: int = 1,
    max_pages: int = 25,
) -> tuple[list[dict[str, Any]], int]:
    """Paginate a WordPress REST API concurrently via ThreadPoolExecutor."""
    session = create_session()
    records: list[dict[str, Any]] = []
    page = start_page
    idx_cursor = next_idx_start

    while len(records) < target_count and page < start_page + max_pages:
        url = f"{api_base}?per_page={per_page}&page={page}"
        resp = fetch_with_retry(session, url, timeout=20, retries=2)
        if resp is None:
            print(f"[{source_name}] Stopped/exhausted at page {page}", flush=True)
            break
        try:
            posts = resp.json()
        except ValueError:
            break
        if not isinstance(posts, list) or not posts:
            break

        batch_jobs = []
        for post in posts:
            link = (post.get("link") or "").strip()
            if not link or link in seen_urls:
                continue
            seen_urls.add(link)
            batch_jobs.append((post, idx_cursor))
            idx_cursor += 1

        if batch_jobs:
            with ThreadPoolExecutor(max_workers=8) as pool:
                futures = [
                    pool.submit(_process_wp_post, post, source_name, idx)
                    for post, idx in batch_jobs
                ]
                for fut in as_completed(futures):
                    res = fut.result()
                    if res is not None:
                        records.append(res)

        print(
            f"[{source_name}] page={page} collected={len(records)}/{target_count}",
            flush=True,
        )
        page += 1
        time.sleep(0.2)

    return records[:target_count], idx_cursor


def main() -> None:
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    RAW_OUT.parent.mkdir(parents=True, exist_ok=True)

    seen_urls: set[str] = set()
    idx_cursor = 1

    rs_records, idx_cursor = scrape_wp_source(
        source_name="rumorscanner",
        api_base="https://rumorscanner.com/wp-json/wp/v2/posts",
        target_count=650,
        next_idx_start=idx_cursor,
        seen_urls=seen_urls,
        per_page=100,
        start_page=1,
        max_pages=15,
    )
    fw_records, idx_cursor = scrape_wp_source(
        source_name="factwatch",
        api_base="https://fact-watch.org/wp-json/wp/v2/posts",
        target_count=250,
        next_idx_start=idx_cursor,
        seen_urls=seen_urls,
        per_page=20,
        start_page=1,
        max_pages=22,
    )
    dl_records, idx_cursor = scrape_wp_source(
        source_name="dismislab",
        api_base="https://dismislab.com/wp-json/wp/v2/posts",
        target_count=180,
        next_idx_start=idx_cursor,
        seen_urls=seen_urls,
        per_page=50,
        start_page=1,
        max_pages=10,
    )

    all_records = rs_records + fw_records + dl_records
    if len(all_records) < 1080:
        needed = 1080 - len(all_records)
        extra_rs, idx_cursor = scrape_wp_source(
            source_name="rumorscanner",
            api_base="https://rumorscanner.com/wp-json/wp/v2/posts",
            target_count=needed,
            next_idx_start=idx_cursor,
            seen_urls=seen_urls,
            per_page=100,
            start_page=16,
            max_pages=10,
        )
        all_records.extend(extra_rs)

    with RAW_OUT.open("w", encoding="utf-8") as f:
        for rec in all_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(
        f"Saved {len(all_records)} raw fake records -> {RAW_OUT} "
        f"(rumorscanner={sum(r['source']=='rumorscanner' for r in all_records)}, "
        f"factwatch={sum(r['source']=='factwatch' for r in all_records)}, "
        f"dismislab={sum(r['source']=='dismislab' for r in all_records)})",
        flush=True,
    )


if __name__ == "__main__":
    main()
