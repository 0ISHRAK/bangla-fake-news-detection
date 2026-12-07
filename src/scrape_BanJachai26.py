"""Collect the BanJachai-26 raw pools (text only; images are fetched later for selected items).

BanJachai-26 fixes the source/time confound found in the data audit
(Publish_Paper/notes/data_audit_and_fix_plan.md):
  * fake: every Bangla fact-check published by Rumor Scanner and Dismislab
    between 2026-06-01 and 2026-11-30 (WordPress REST API, full content);
  * real: a date-stratified pool of Prothom Alo stories (search API, one
    window per day) and Daily Star Bangla articles (2026 sitemap) from the
    SAME period, so that the two classes cover the same months and topics.

Polite crawling: robots.txt allows every endpoint used here, requests are
sequential or use at most 3 workers with a delay between them.
Dhaka Post (Cloudflare challenge) and Fact Watch (HTTP 403) are skipped.

Usage:  python src/scrape_BanJachai26.py [fake|prothomalo|dailystar|all]
"""

from __future__ import annotations

import json
import random
import re
import sys
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from utils import create_session, fetch_with_retry, normalize_bengali  # noqa: E402

OUT = ROOT / "data" / "raw_BanJachai-26"
START = datetime(2026, 6, 1, tzinfo=timezone(timedelta(hours=6)))
END = datetime(2026, 12, 1, tzinfo=timezone(timedelta(hours=6)))
DELAY = 0.6  # seconds between sequential requests
BN = re.compile(r"[ঀ-৿]")


def _paras_from_html(html: str) -> list[str]:
    soup = BeautifulSoup(html, "lxml")
    out = [normalize_bengali(p.get_text(" ", strip=True)) for p in soup.find_all("p")]
    return [p for p in out if len(p) >= 20]


def _imgs_from_html(html: str) -> list[str]:
    soup = BeautifulSoup(html, "lxml")
    urls = []
    for img in soup.find_all("img"):
        src = (img.get("data-src") or img.get("data-lazy-src") or img.get("src") or "").strip()
        if src.startswith("http") and src not in urls:
            urls.append(src)
    return urls


def scrape_factchecks() -> None:
    sess = create_session()
    dest = OUT / "fake_factchecks.jsonl"
    n = 0
    with dest.open("w", encoding="utf-8") as fh:
        for source, base in [("rumorscanner", "https://rumorscanner.com"), ("dismislab", "https://dismislab.com")]:
            page = 1
            while True:
                url = (f"{base}/wp-json/wp/v2/posts?per_page=100&page={page}"
                       f"&after={START:%Y-%m-%dT00:00:00}&before={END:%Y-%m-%dT00:00:00}"
                       "&_fields=id,date,link,title,content")
                resp = fetch_with_retry(sess, url, timeout=60, retries=3, backoff=3)
                if resp is None:
                    break
                items = resp.json()
                if not items:
                    break
                for it in items:
                    title = normalize_bengali(BeautifulSoup(it["title"]["rendered"], "lxml").get_text(" ", strip=True))
                    html = it["content"]["rendered"]
                    paras = _paras_from_html(html)
                    if not title or not BN.search(title) or len(paras) < 2:
                        continue  # skips English-language posts
                    fh.write(json.dumps({
                        "source": source, "date": it["date"][:10], "url": it["link"],
                        "title": title, "paras": paras, "images": _imgs_from_html(html)[:5],
                    }, ensure_ascii=False) + "\n")
                    n += 1
                print(f"[{source}] page {page}: total kept {n}", flush=True)
                page += 1
                time.sleep(DELAY)
    print(f"fact-checks saved: {n} -> {dest}")


def _pa_paras(cards: list[dict]) -> list[str]:
    paras = []
    for card in cards or []:
        for el in card.get("story-elements", []):
            if el.get("type") == "text":
                t = normalize_bengali(BeautifulSoup(el.get("text", ""), "lxml").get_text(" ", strip=True))
                if len(t) >= 25:
                    paras.append(t)
    return paras


def scrape_prothomalo(per_day: int = 60) -> None:
    sess = create_session()
    dest = OUT / "real_prothomalo.jsonl"
    seen, n = set(), 0
    day = START
    with dest.open("w", encoding="utf-8") as fh:
        while day < END:
            a, b = int(day.timestamp() * 1000), int((day + timedelta(days=1)).timestamp() * 1000)
            got = 0
            for offset in range(0, per_day, 30):
                url = (f"https://www.prothomalo.com/api/v1/advanced-search?published-after={a}&published-before={b}"
                       f"&limit=30&offset={offset}&fields=headline,url,published-at,cards,hero-image-s3-key,sections,story-template")
                resp = fetch_with_retry(sess, url, timeout=30, retries=3, backoff=3)
                time.sleep(DELAY)
                if resp is None:
                    break
                items = resp.json().get("items", [])
                for it in items:
                    u = it.get("url", "")
                    if u in seen or it.get("story-template") not in ("text", None):
                        continue
                    paras = _pa_paras(it.get("cards"))
                    if len(paras) < 2 or not it.get("hero-image-s3-key"):
                        continue
                    seen.add(u)
                    fh.write(json.dumps({
                        "source": "prothomalo",
                        "date": datetime.fromtimestamp(it["published-at"] / 1000, timezone(timedelta(hours=6))).strftime("%Y-%m-%d"),
                        "url": u, "title": normalize_bengali(it.get("headline", "")), "paras": paras[:6],
                        "section": ";".join(s.get("name", "") for s in it.get("sections", [])),
                        "images": ["https://media.prothomalo.com/" + it["hero-image-s3-key"]],
                    }, ensure_ascii=False) + "\n")
                    n += 1
                    got += 1
                if len(items) < 30:
                    break
            print(f"[prothomalo] {day:%Y-%m-%d}: +{got} (total {n})", flush=True)
            day += timedelta(days=1)
    print(f"prothomalo saved: {n} -> {dest}")


def _ds_article(url: str) -> dict | None:
    sess = create_session()
    time.sleep(DELAY)
    resp = fetch_with_retry(sess, url, timeout=20, retries=2, backoff=2)
    if resp is None:
        return None
    soup = BeautifulSoup(resp.text, "lxml")
    h1 = soup.find("h1")
    title = normalize_bengali(h1.get_text(" ", strip=True) if h1 else "")
    meta = soup.find("meta", property="article:published_time")
    date = (meta.get("content") if meta else "") or ""
    if not date:
        m = re.search(r'"datePublished"\s*:\s*"([0-9-]{10})', resp.text)
        date = m.group(1) if m else ""
    paras = [normalize_bengali(p.get_text(" ", strip=True)) for p in soup.select("article p, .pb-20 p, main p")]
    paras = [p for p in dict.fromkeys(paras) if len(p) >= 30 and "The Daily Star" not in p]
    og = soup.find("meta", property="og:image")
    if not title or len(paras) < 2:
        return None
    return {"source": "dailystar_bangla", "date": date[:10], "url": url, "title": title,
            "paras": paras[:6], "section": url.split("/")[3] if url.count("/") > 3 else "",
            "images": [og["content"]] if og and og.get("content") else []}


def scrape_dailystar(sample_n: int = 2400, seed: int = 7) -> None:
    sess = create_session()
    resp = fetch_with_retry(sess, "https://bangla.thedailystar.net/sitemaps/2026/sitemap-2026-1.xml", timeout=90)
    (OUT / "dailystar_sitemap_2026.xml").write_bytes(resp.content)  # article pages carry no date; builder uses <lastmod>
    root = ET.fromstring(resp.content)
    ns = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}
    urls = []
    for u in root.findall("sm:url", ns):
        loc, lm = u.findtext("sm:loc", "", ns), u.findtext("sm:lastmod", "", ns)
        if "2026-06" <= lm[:7] <= "2026-11" and "/news-" in loc:
            urls.append(loc)
    random.Random(seed).shuffle(urls)
    urls = urls[:sample_n]
    print(f"[dailystar] {len(urls)} sitemap URLs sampled", flush=True)
    dest = OUT / "real_dailystar.jsonl"
    n = 0
    with dest.open("w", encoding="utf-8") as fh, ThreadPoolExecutor(max_workers=3) as pool:
        for i, rec in enumerate(pool.map(_ds_article, urls)):
            if rec:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n += 1
            if i % 200 == 0:
                print(f"[dailystar] {i}/{len(urls)} kept {n}", flush=True)
    print(f"dailystar saved: {n} -> {dest}")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("fake", "all"):
        scrape_factchecks()
    if what in ("prothomalo", "all"):
        scrape_prothomalo()
    if what in ("dailystar", "all"):
        scrape_dailystar()
