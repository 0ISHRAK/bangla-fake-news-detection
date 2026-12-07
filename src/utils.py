"""Shared HTTP, image validation, and Bengali text utilities for BanFakeNews."""

from __future__ import annotations

import html
import io
import re
import time
import unicodedata
from pathlib import Path
from typing import Optional

import requests
from PIL import Image, UnidentifiedImageError

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "bn,en-US;q=0.9,en;q=0.8",
}

SKIP_IMG_SUBSTRINGS = (
    "logo",
    "icon",
    "avatar",
    "emoji",
    "badge",
    "banner",
    "placeholder",
    "spinner",
    "1x1",
    "pixel",
    "gravatar",
    "wp-includes",
)


def create_session() -> requests.Session:
    """Create a configured requests Session with default headers."""
    session = requests.Session()
    session.headers.update(DEFAULT_HEADERS)
    return session


def fetch_with_retry(
    session: requests.Session,
    url: str,
    timeout: int = 15,
    retries: int = 3,
    backoff: float = 1.0,
) -> Optional[requests.Response]:
    """Fetch a URL with bounded retries and polite exponential backoff."""
    for attempt in range(retries):
        try:
            resp = session.get(url, timeout=timeout)
            if resp.status_code == 200:
                return resp
            if resp.status_code in (429, 500, 502, 503, 504):
                time.sleep(backoff * (attempt + 1))
                continue
            return None
        except requests.RequestException:
            if attempt < retries - 1:
                time.sleep(backoff * (attempt + 1))
    return None


def is_candidate_image_url(url: str) -> bool:
    """Filter out obvious non-content images like icons, logos, SVGs, and GIFs."""
    if not url or not url.startswith(("http://", "https://")):
        return False
    lower = url.lower().split("?")[0]
    if lower.endswith((".svg", ".gif", ".ico")):
        return False
    if any(tok in lower for tok in SKIP_IMG_SUBSTRINGS):
        return False
    return True


def download_and_validate_image(
    session: requests.Session,
    url: str,
    dest_path: Path,
    min_width: int = 100,
    min_height: int = 100,
    timeout: int = 10,
    retries: int = 1,
) -> bool:
    """Download an image, verify minimum dimensions via Pillow, and save as RGB JPEG."""
    if not is_candidate_image_url(url):
        return False
    resp = fetch_with_retry(session, url, timeout=timeout, retries=retries)
    if resp is None or not resp.content:
        return False
    try:
        with Image.open(io.BytesIO(resp.content)) as img:
            w, h = img.size
            if w < min_width or h < min_height:
                return False
            rgb = img.convert("RGB")
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            rgb.save(dest_path, format="JPEG", quality=90)
        return True
    except (UnidentifiedImageError, OSError, ValueError):
        return False


def normalize_bengali(text: str) -> str:
    """Normalize Bengali Unicode text to NFC and clean whitespace/HTML entities."""
    if not text:
        return ""
    text = html.unescape(text)
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\u00a0", " ").replace("\u200b", "").replace("\ufeff", "")
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text
