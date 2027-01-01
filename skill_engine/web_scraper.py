"""Clean web & Wikipedia scraper for Evolve-LLM using stdlib html.parser.

Uses `requests` + Python's built-in `html.parser` with zero extra dependencies,
and automatically takes advantage of `beautifulsoup4` if installed later.
"""

from __future__ import annotations

import ipaddress
import re
import socket
import time
from html.parser import HTMLParser
from typing import Any, Iterable, Optional
from urllib.parse import urljoin, urlparse

import requests

try:
    from bs4 import BeautifulSoup  # type: ignore

    _HAS_BS4 = True
except Exception:
    BeautifulSoup = None
    _HAS_BS4 = False

_DEFAULT_HEADERS = {
    "User-Agent": "EvolveLLM-SkillEngine/1.0 (+https://localhost; educational research bot)",
    "Accept-Language": "en,hi;q=0.9",
}

_SKIP_TAGS = {
    "script", "style", "noscript", "nav", "header", "footer",
    "aside", "svg", "canvas", "form", "button", "iframe",
}
_BLOCK_TAGS = {"p", "div", "section", "article", "h1", "h2", "h3", "h4", "li", "br", "tr"}


class _CleanTextHTMLParser(HTMLParser):
    """Stdlib HTML parser that extracts page title and readable body text."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._in_title = False
        self.title_parts: list[str] = []
        self.text_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        if t in _SKIP_TAGS:
            self._skip_depth += 1
        elif t == "title":
            self._in_title = True
        elif self._skip_depth == 0 and t in _BLOCK_TAGS:
            self.text_parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in _SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif t == "title":
            self._in_title = False
        elif self._skip_depth == 0 and t in _BLOCK_TAGS:
            self.text_parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._in_title:
            self.title_parts.append(data)
        else:
            self.text_parts.append(data)

    def get_title(self) -> str:
        return " ".join(" ".join(self.title_parts).split()).strip()

    def get_text(self) -> str:
        raw = "".join(self.text_parts)
        lines = [" ".join(line.split()) for line in raw.splitlines()]
        non_empty = [line for line in lines if line]
        return "\n".join(non_empty)


def _extract_html(html: str) -> tuple[str, str]:
    """Return `(title, clean_text)` from HTML using bs4 if installed, else stdlib."""
    if _HAS_BS4 and BeautifulSoup is not None:
        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(list(_SKIP_TAGS)):
            tag.decompose()
        title = soup.title.get_text(" ", strip=True) if soup.title else ""
        text = soup.get_text("\n", strip=True)
        lines = [" ".join(line.split()) for line in text.splitlines() if line.strip()]
        return title, "\n".join(lines)

    parser = _CleanTextHTMLParser()
    parser.feed(html)
    parser.close()
    return parser.get_title(), parser.get_text()


def chunk_text(
    text: str,
    min_chars: int = 180,
    target_chars: int = 600,
    max_chars: int = 800,
) -> list[str]:
    """Split text into clean ~400-800 char passages preserving paragraphs/sentences."""
    cleaned = (text or "").strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    paragraphs = [p.strip() for p in re.split(r"\n{1,}", cleaned) if p.strip()]
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    def _flush() -> None:
        nonlocal current, current_len
        if current:
            merged = " ".join(current).strip()
            if merged:
                chunks.append(merged)
        current = []
        current_len = 0

    for para in paragraphs:
        # Break overly long paragraphs into sentences (handles English `.?!` and Hindi danda `।`)
        if len(para) > max_chars:
            sentences = re.split(r"(?<=[.!?।])\s+", para)
        else:
            sentences = [para]

        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue
            if len(sent) > max_chars:
                _flush()
                for i in range(0, len(sent), target_chars):
                    piece = sent[i : i + target_chars].strip()
                    if piece:
                        chunks.append(piece)
                continue

            if current_len + len(sent) + (1 if current else 0) > max_chars and current_len >= min_chars:
                _flush()
            current.append(sent)
            current_len += len(sent) + (1 if len(current) > 1 else 0)
            if current_len >= target_chars:
                _flush()

    _flush()

    # Merge tiny trailing fragment into previous chunk if it fits reasonably
    if len(chunks) >= 2 and len(chunks[-1]) < min_chars and len(chunks[-2]) + len(chunks[-1]) + 1 <= max_chars + 150:
        tail = chunks.pop()
        chunks[-1] = f"{chunks[-1]} {tail}"

    return chunks


def _is_public_http_url(url: str) -> tuple[bool, str | None]:
    """Validate HTTP(S) URL and block loopback/private/link-local/reserved SSRF targets."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        return False, f"Unsupported URL scheme: {parsed.scheme!r}"
    host = parsed.hostname
    if not host:
        return False, "Missing hostname in URL."
    if host.lower() in {"localhost", "localhost.localdomain"} or host.lower().endswith(".local"):
        return False, f"Blocked local host: {host!r}"
    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        return False, f"DNS resolution failed for {host!r}: {exc}"
    if not infos:
        return False, f"No IP addresses resolved for {host!r}"
    for info in infos:
        ip_str = info[4][0]
        try:
            ip_obj = ipaddress.ip_address(ip_str)
        except ValueError:
            return False, f"Invalid resolved IP: {ip_str!r}"
        if (
            ip_obj.is_private
            or ip_obj.is_loopback
            or ip_obj.is_link_local
            or ip_obj.is_multicast
            or ip_obj.is_reserved
            or ip_obj.is_unspecified
        ):
            return False, f"Blocked non-public IP address ({ip_str}) for host {host!r}"
    return True, None


class WebScraper:
    """Fetches clean web pages and bilingual Wikipedia articles for skill learning."""

    def __init__(self, timeout: float = 12.0, user_agent: Optional[str] = None, max_response_bytes: int = 2_000_000) -> None:
        self.timeout = float(timeout)
        self.max_response_bytes = int(max_response_bytes)
        self.session = requests.Session()
        headers = dict(_DEFAULT_HEADERS)
        if user_agent:
            headers["User-Agent"] = user_agent
        self.session.headers.update(headers)

    @property
    def parser_backend(self) -> str:
        return "bs4" if _HAS_BS4 else "stdlib_html_parser"

    def fetch_url(self, url: str, max_chars: int = 8000, max_redirects: int = 5) -> dict[str, Any]:
        """Fetch an HTTP/HTTPS page safely with SSRF checks, redirect validation, and size cap."""
        current_url = url
        try:
            for _ in range(max_redirects + 1):
                ok, err = _is_public_http_url(current_url)
                if not ok:
                    return {
                        "ok": False,
                        "url": current_url,
                        "title": "",
                        "text": "",
                        "error": err,
                    }

                resp = self.session.get(current_url, timeout=self.timeout, allow_redirects=False, stream=True)
                try:
                    if resp.is_redirect and resp.headers.get("Location"):
                        current_url = urljoin(current_url, resp.headers["Location"])
                        continue
                    resp.raise_for_status()
                    ctype = (resp.headers.get("Content-Type") or "").lower()
                    if ctype and not any(t in ctype for t in ("text/", "application/xhtml", "application/xml")):
                        return {
                            "ok": False,
                            "url": str(resp.url),
                            "title": "",
                            "text": "",
                            "error": f"Unsupported Content-Type: {ctype!r}",
                        }
                    chunks: list[bytes] = []
                    total = 0
                    for chunk in resp.iter_content(chunk_size=65536):
                        if not chunk:
                            continue
                        total += len(chunk)
                        if total > self.max_response_bytes:
                            return {
                                "ok": False,
                                "url": str(resp.url),
                                "title": "",
                                "text": "",
                                "error": f"Response exceeded size cap ({self.max_response_bytes} bytes).",
                            }
                        chunks.append(chunk)
                    raw_html = b"".join(chunks).decode(resp.encoding or "utf-8", errors="replace")
                    title, text = _extract_html(raw_html)
                    return {
                        "ok": True,
                        "url": str(resp.url),
                        "title": title,
                        "text": text[:max_chars],
                        "error": None,
                    }
                finally:
                    resp.close()

            return {
                "ok": False,
                "url": current_url,
                "title": "",
                "text": "",
                "error": f"Exceeded maximum redirects ({max_redirects}).",
            }
        except Exception as exc:
            return {
                "ok": False,
                "url": current_url,
                "title": "",
                "text": "",
                "error": str(exc),
            }

    def search_wikipedia(self, topic: str, lang: str = "en", limit: int = 3) -> list[dict[str, Any]]:
        """Query Wikipedia API (supports 'en', 'hi', etc.) for concise article extracts."""
        query = (topic or "").strip()
        if not query or limit <= 0:
            return []

        lang_code = re.sub(r"[^a-z]", "", lang.lower()) or "en"
        endpoint = f"https://{lang_code}.wikipedia.org/w/api.php"
        params = {
            "action": "query",
            "generator": "search",
            "gsrsearch": query,
            "gsrlimit": int(limit),
            "prop": "extracts|info",
            "inprop": "url",
            "explaintext": 1,
            "exintro": 1,
            "exchars": 2500,
            "format": "json",
            "utf8": 1,
        }

        try:
            resp = self.session.get(endpoint, params=params, timeout=self.timeout)
            resp.raise_for_status()
            payload = resp.json()
        except Exception:
            return []

        pages = payload.get("query", {}).get("pages", {})
        results: list[dict[str, Any]] = []
        for page in sorted(pages.values(), key=lambda p: p.get("index", 999)):
            extract = (page.get("extract") or "").strip()
            if not extract:
                continue
            results.append(
                {
                    "title": page.get("title", query),
                    "url": page.get("fullurl", f"https://{lang_code}.wikipedia.org/wiki/{page.get('title', '').replace(' ', '_')}"),
                    "lang": lang_code,
                    "text": extract,
                }
            )
        return results[:limit]

    def learn_topic(
        self,
        topic: str,
        vector_store: Any,
        langs: Iterable[str] = ("en", "hi"),
        limit_per_lang: int = 2,
        reward: float = 0.85,
        delay_sec: float = 0.25,
    ) -> int:
        """Scrape Wikipedia summaries for `topic`, chunk, and store in LocalVectorStore."""
        added = 0
        for lang in langs:
            articles = self.search_wikipedia(topic, lang=lang, limit=limit_per_lang)
            for art in articles:
                chunks = chunk_text(art["text"], min_chars=180, target_chars=550, max_chars=800)
                for idx, chunk in enumerate(chunks):
                    prefixed = f"[{art['title']} ({lang})] {chunk}"
                    vector_store.add(
                        text=prefixed,
                        role="fact",
                        source="web_skill",
                        reward=reward,
                        tags=["web_skill", lang, topic.lower()],
                        metadata={
                            "topic": topic,
                            "title": art["title"],
                            "url": art["url"],
                            "lang": lang,
                            "chunk_index": idx,
                        },
                    )
                    added += 1
            if delay_sec > 0:
                time.sleep(delay_sec)
        return added
