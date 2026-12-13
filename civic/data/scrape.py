"""Scrape English public-service pages into a raw civic corpus (parquet).

Owns discovery (sitemaps, depth-2 crawl), polite fetching, extraction, page filters and
date recovery. Writes the kept pages to --out and the run counters to --stats; `dedup.py`
and `split.py` turn that file into `civic_docs.parquet`.
"""

import argparse
import datetime as dt
import gzip
import hashlib
import json
import logging
import random
import re
import threading
import time
import urllib.robotparser
from collections import Counter
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit, urlunsplit

import pandas as pd
import py3langid
import requests
import tiktoken
import trafilatura
import yaml
from lxml import etree
from lxml import html as lxml_html
from transformers import AutoTokenizer

logger = logging.getLogger(__name__)

USER_AGENT = "civic-plain-research (Halo Competition dataset)"
TOKENIZER_ID = "google/gemma-4-26B-A4B-it"
TIMEOUT_S = 20
MIN_INTERVAL_S = 1.0
DEFAULT_BACKOFF_S = 60.0
MAX_BYLINE_CHARS = 120
MAX_BYTES = 3_000_000
MAX_REDIRECTS = 5
MIN_TOKENS, MAX_TOKENS = 300, 2500
CRAWL_DEPTH = 2
LINKS_PER_PAGE = 150
FLUSH_EVERY = 100
RECENT_LASTMOD = "2025-02-01"
TRACKING_PARAMS = {"fbclid", "gclid", "msclkid", "mc_cid", "mc_eid", "igshid", "ref", "source", "cid"}
SKIP_EXT = re.compile(
    r"\.(pdf|docx?|xlsx?|pptx?|zip|gz|csv|xml|json|jpe?g|png|gif|svg|webp|mp[34]|mov|avi|wav|ics|rss|exe)$", re.I
)

MONTHS = r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|Sept?(?:ember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
DATE_RE = re.compile(
    rf"\b{MONTHS}\.? \d{{1,2}}(?:st|nd|rd|th)?(?:,? \d{{4}})?\b|\b\d{{1,2}} {MONTHS}\.?,? \d{{4}}\b"
    rf"|\b{MONTHS}\.? \d{{4}}\b|\b\d{{1,2}}/\d{{1,2}}/\d{{2,4}}\b|\b\d{{4}}-\d{{2}}-\d{{2}}\b"
)
DOLLAR_RE = re.compile(r"\$\s?\d")
ELIGIBILITY_RE = re.compile(r"\b(eligible|eligibility|qualif(?:y|ies|ied)|must|required?|deadline|apply by)\b", re.I)
NOT_FOUND_RE = re.compile(r"page not found|404|access denied|error", re.I)

META_PUBLISHED = {
    "article:published_time",
    "og:article:published_time",
    "dcterms.date",
    "dcterms.issued",
    "dcterms.created",
    "dc.date",
    "dc.date.issued",
    "dc.date.created",
    "datepublished",
    "pubdate",
    "publishdate",
    "publish_date",
}
JSONLD_PUBLISHED_RE = re.compile(r'"datePublished"\s*:\s*"([^"]+)"')
# Matched case-sensitively at the start of a short element only, so prose such as "will be posted on
# December 31, 2026" or "HETS2026-4 Release - 12/4/2026" is never read as the page's publication date.
VISIBLE_PUBLISHED_RE = re.compile(
    rf"(?:Published|Posted|Release Date|Date Published|Issued)(?: on| date)?\s*[:\-]?\s*"
    rf"({MONTHS}\.? \d{{1,2}},? \d{{4}}|\d{{1,2}}/\d{{1,2}}/\d{{4}}|\d{{1,2}} {MONTHS}\.?,? \d{{4}}|\d{{4}}-\d{{2}}-\d{{2}})"
)
ISO_PREFIX_RE = re.compile(r"(\d{4})-(\d{2})-(\d{2})")
US_DATE_RE = re.compile(r"(\d{1,2})/(\d{1,2})/(\d{4})")


class HostLimiter:
    """At most one request per interval for each host, shared by every worker."""

    def __init__(self):
        self._lock = threading.Lock()
        self._next = {}
        self._delay = {}

    def set_delay(self, host, delay):
        self._delay[host] = max(MIN_INTERVAL_S, delay)

    def back_off(self, host, seconds):
        with self._lock:
            self._next[host] = max(self._next.get(host, 0.0), time.monotonic() + seconds)

    def wait(self, host):
        with self._lock:
            now = time.monotonic()
            start = max(now, self._next.get(host, 0.0))
            self._next[host] = start + self._delay.get(host, MIN_INTERVAL_S)
        time.sleep(max(0.0, start - now))


class Crawler:
    def __init__(self, deadline, out, stats_path, seed):
        self.deadline = deadline
        self.out = Path(out)
        self.stats_path = Path(stats_path)
        self.limiter = HostLimiter()
        self.robots = {}
        self.robots_lock = threading.Lock()
        self.tok_lock = threading.Lock()
        self.rows_lock = threading.Lock()
        self.rows = []
        self.seen = set()
        self.seen_lock = threading.Lock()
        self.fetched = 0
        self.rejections = Counter()
        self.rejections_by_host = {}
        self.status = Counter()
        self.blocked_hosts = {}
        self.sessions = threading.local()
        self.rng = random.Random(seed)
        self.encode_len = None
        self.tokenizer_name = TOKENIZER_ID

    def load_tokenizer(self):
        try:
            tok = AutoTokenizer.from_pretrained(TOKENIZER_ID)
            self.encode_len = lambda text: len(tok(text, add_special_tokens=False)["input_ids"])
        except Exception as exc:  # the task allows a flagged tiktoken fallback
            logger.error("Gemma 4 tokenizer unavailable (%r); falling back to tiktoken cl100k", exc)
            enc = tiktoken.get_encoding("cl100k_base")
            self.encode_len = lambda text: len(enc.encode(text))
            self.tokenizer_name = "tiktoken cl100k_base (FALLBACK, factor 1.0, NOT Gemma 4)"

    def count_tokens(self, text):
        with self.tok_lock:
            return self.encode_len(text)

    def session(self):
        if not hasattr(self.sessions, "s"):
            self.sessions.s = requests.Session()
            self.sessions.s.headers["User-Agent"] = USER_AGENT
        return self.sessions.s

    def reject(self, host, reason):
        with self.rows_lock:
            self.rejections[reason] += 1
            self.rejections_by_host.setdefault(host, Counter())[reason] += 1

    def robots_for(self, host):
        with self.robots_lock:
            if host in self.robots:
                return self.robots[host]
        rp = urllib.robotparser.RobotFileParser()
        self.limiter.wait(host)
        try:
            resp = self.session().get(f"https://{host}/robots.txt", timeout=TIMEOUT_S, allow_redirects=True)
            if resp.status_code in (401, 403, 429) or resp.status_code >= 500:
                rp.disallow_all = True
                self.blocked_hosts[host] = f"robots.txt returned {resp.status_code}; treated as disallow-all"
            elif resp.status_code >= 400:
                rp.allow_all = True
            else:
                rp.parse(resp.text.splitlines())
                delay = rp.crawl_delay(USER_AGENT) or rp.crawl_delay("*")
                if delay:
                    self.limiter.set_delay(host, float(delay))
        except requests.RequestException as exc:
            rp.disallow_all = True
            self.blocked_hosts[host] = f"robots.txt unreachable: {type(exc).__name__}"
        with self.robots_lock:
            self.robots[host] = rp
        return rp

    def allowed(self, url):
        host = urlsplit(url).netloc
        return self.robots_for(host).can_fetch(USER_AGENT, url)

    def get(self, url, accept_types=("text/html", "application/xhtml"), hosts=None):
        """Return (final_url, response) or (None, reason). Obeys robots, rate limit and redirects.

        With ``hosts``, a redirect to any other host stops before it is fetched.
        """
        for _ in range(MAX_REDIRECTS + 1):
            host = urlsplit(url).netloc
            if not self.allowed(url):
                return None, "robots_disallowed"
            self.limiter.wait(host)
            try:
                resp = self.session().get(url, timeout=TIMEOUT_S, allow_redirects=False, stream=True)
            except requests.RequestException as exc:
                return None, f"fetch_error_{type(exc).__name__}"
            self.status[resp.status_code // 100 * 100] += 1
            if resp.is_redirect and resp.headers.get("Location"):
                url = normalize_url(urljoin(url, resp.headers["Location"]))
                resp.close()
                if hosts and urlsplit(url).netloc not in hosts:
                    return None, "offsite_redirect"
                continue
            if resp.status_code in (429, 503):
                self.limiter.back_off(host, retry_after_s(resp.headers.get("Retry-After")))
            if resp.status_code != 200:
                resp.close()
                if resp.status_code in (401, 403, 429):
                    self.blocked_hosts.setdefault(host, f"HTTP {resp.status_code} on pages")
                return None, f"http_{resp.status_code}"
            ctype = resp.headers.get("Content-Type", "").lower()
            if accept_types and not any(t in ctype for t in accept_types):
                resp.close()
                return None, "not_html"
            body = resp.raw.read(MAX_BYTES + 1, decode_content=True)
            resp.close()
            if len(body) > MAX_BYTES:
                return None, "too_large_download"
            resp.encoding = resp.encoding or "utf-8"
            return url, (resp, body)
        return None, "too_many_redirects"

    def sitemap_urls(self, host, sitemaps, limit=30000):
        """Collect (url, lastmod) from sitemap files, following indexes breadth-first."""
        queue = list(sitemaps)
        rp = self.robots_for(host)
        queue += [s for s in (rp.site_maps() or []) if s not in queue]
        found, visited = {}, 0
        while queue and visited < 40 and len(found) < limit and time.time() < self.deadline:
            sm = queue.pop(0)
            visited += 1
            final, res = self.get(sm, accept_types=())
            if final is None:
                continue
            body = res[1]
            if sm.endswith(".gz") or body[:2] == b"\x1f\x8b":
                try:
                    body = gzip.decompress(body)
                except OSError:
                    continue
            try:
                root = etree.fromstring(body, parser=etree.XMLParser(recover=True, huge_tree=True))
            except etree.XMLSyntaxError:
                continue
            if root is None:
                continue
            tag = etree.QName(root).localname
            for el in root:
                loc = lastmod = None
                for child in el:
                    name = etree.QName(child).localname
                    if name == "loc":
                        loc = (child.text or "").strip()
                    elif name == "lastmod":
                        lastmod = (child.text or "").strip()[:10]
                if not loc:
                    continue
                if tag == "sitemapindex":
                    queue.append(loc)
                else:
                    found.setdefault(loc, lastmod)
        return found

    def build_frontier(self, src, defaults):
        hosts = set(src["hosts"])
        primary = src["hosts"][0]
        urls = self.sitemap_urls(primary, src.get("sitemaps") or [])
        urls = {
            u: lm for u, lm in urls.items() if urlsplit(u).netloc in hosts and not SKIP_EXT.search(urlsplit(u).path)
        }
        include = re.compile(src["include"]) if src.get("include") else None
        if include:
            urls = {u: lm for u, lm in urls.items() if include.search(urlsplit(u).path)}
        exclude = re.compile(src["exclude"], re.I) if src.get("exclude") else None
        if exclude:
            urls = {u: lm for u, lm in urls.items() if not exclude.search(u)}
        mode = "sitemap" if len(urls) >= src.get("min_sitemap_urls", defaults["min_sitemap_urls"]) else "crawl"
        items = []
        if mode == "sitemap":
            recent = [(u, lm) for u, lm in urls.items() if lm and lm >= RECENT_LASTMOD]
            rest = [(u, lm) for u, lm in urls.items() if not (lm and lm >= RECENT_LASTMOD)]
            self.rng.shuffle(recent)
            self.rng.shuffle(rest)
            # interleave recent and older pages so a time-boxed run covers both
            for i in range(max(len(recent), len(rest))):
                for pool in (recent, rest):
                    if i < len(pool):
                        items.append((pool[i][0], 0, pool[i][1]))
        else:
            items = [(s, 0, None) for s in src["seeds"]]
        return mode, items, len(urls)

    def run_source(self, src, defaults):
        host = src["hosts"][0]
        hosts = set(src["hosts"])
        max_fetch = src.get("max_fetch", defaults["max_fetch"])
        max_keep = src.get("max_keep", defaults["max_keep"])
        if not self.robots_for(host).can_fetch(USER_AGENT, f"https://{host}/"):
            self.reject(host, "site_blocked_by_robots")
            logger.warning("%s: blocked by robots; skipped", host)
            return
        mode, frontier, n_sitemap = self.build_frontier(src, defaults)
        logger.info("%s: mode=%s sitemap_urls=%d frontier=%d", host, mode, n_sitemap, len(frontier))
        lastmods = {}
        fetched = kept = 0
        while frontier and fetched < max_fetch and kept < max_keep and time.time() < self.deadline:
            raw_url, depth, lastmod = frontier.pop(0)
            url = normalize_url(raw_url)
            with self.seen_lock:
                if url in self.seen:
                    continue
                self.seen.add(url)
            fetched += 1
            final, res = self.get(url, hosts=hosts)
            if final is None:
                self.reject(host, res)
                continue
            final_norm = normalize_url(final)
            if SKIP_EXT.search(urlsplit(final_norm).path):
                self.reject(host, "skipped_extension")
                continue
            resp, body = res
            html_text = body.decode(resp.encoding or "utf-8", errors="replace")
            with self.seen_lock:
                if final_norm != url and final_norm in self.seen:
                    self.reject(host, "duplicate_url")
                    continue
                self.seen.add(final_norm)
            row, reason = self.process(final_norm, html_text, src, lastmod or lastmods.get(final_norm))
            if row is None:
                self.reject(host, reason)
            else:
                kept += 1
                self.add_row(row)
            if mode == "crawl" and depth < CRAWL_DEPTH:
                for link in extract_links(html_text, final):
                    link_norm = normalize_url(link)
                    if urlsplit(link_norm).netloc in hosts and not SKIP_EXT.search(urlsplit(link_norm).path):
                        frontier.append((link_norm, depth + 1, None))
            self.maybe_flush()
        logger.info("%s: done fetched=%d kept=%d", host, fetched, kept)

    def process(self, url, html_text, src, lastmod):
        text = trafilatura.extract(
            html_text, url=url, include_comments=False, include_tables=True, favor_precision=True
        )
        if not text:
            return None, "no_main_text"
        if len(text) < 600:
            return None, "too_short"
        if len(text) > 60000:
            return None, "too_long"
        lang, _ = py3langid.classify(text[:4000])
        if lang != "en":
            return None, "not_english"
        title = page_title(html_text)
        if title and NOT_FOUND_RE.search(title) and len(text) < 1500:
            return None, "error_page"
        signals = sum(bool(r.search(text)) for r in (DATE_RE, DOLLAR_RE, ELIGIBILITY_RE))
        if signals < 2:
            return None, "fewer_than_two_fact_signals"
        n_tokens = self.count_tokens(text)
        if n_tokens < MIN_TOKENS:
            return None, "too_few_tokens"
        if n_tokens > MAX_TOKENS:
            return None, "too_many_tokens"
        date, date_source = find_published_date(html_text)
        if date is None and lastmod:
            date, date_source = lastmod, "sitemap_lastmod"
        return {
            "doc_id": hashlib.sha1(url.encode()).hexdigest(),
            "url": url,
            "title": title,
            "agency": src["agency"],
            "jurisdiction": src["jurisdiction"],
            "published_date": date,
            "published_date_source": date_source or "none",
            "fetched_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
            "text_en": text,
            "n_tokens": int(n_tokens),
            "split": "",
        }, None

    def add_row(self, row):
        with self.rows_lock:
            self.rows.append(row)

    def maybe_flush(self):
        with self.rows_lock:
            self.fetched += 1
            due = self.fetched % FLUSH_EVERY == 0
        if due:
            self.flush()

    def flush(self):
        with self.rows_lock:
            rows = list(self.rows)
            stats = {
                "tokenizer": self.tokenizer_name,
                "pages_fetched": self.fetched,
                "pages_kept": len(rows),
                "http_status_classes": dict(self.status),
                "rejections": dict(self.rejections),
                "rejections_by_host": {h: dict(c) for h, c in self.rejections_by_host.items()},
                "blocked_hosts": dict(self.blocked_hosts),
                "updated_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
            }
        tmp = self.out.with_suffix(".tmp")
        pd.DataFrame(rows).to_parquet(tmp, index=False)
        tmp.replace(self.out)
        self.stats_path.write_text(json.dumps(stats, indent=2))


def normalize_url(url):
    parts = urlsplit(url.strip())
    query = [
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if not k.lower().startswith("utm_") and k.lower() not in TRACKING_PARAMS
    ]
    netloc = parts.netloc.lower()
    netloc = re.sub(r":(80|443)$", "", netloc)
    return urlunsplit((parts.scheme.lower(), netloc, parts.path or "/", urlencode(query), ""))


def extract_links(html_text, base):
    try:
        tree = lxml_html.fromstring(html_text)
    except (etree.ParserError, ValueError):
        return []
    links = []
    for _, attr, link, _ in tree.iterlinks():
        if attr == "href" and link.startswith(("http", "/")):
            links.append(urljoin(base, link))
        if len(links) >= LINKS_PER_PAGE * 3:
            break
    return list(dict.fromkeys(links))[:LINKS_PER_PAGE]


def page_title(html_text):
    m = re.search(r"<title[^>]*>(.*?)</title>", html_text, re.S | re.I)
    return re.sub(r"\s+", " ", lxml_html.fromstring(f"<p>{m.group(1)}</p>").text_content()).strip() if m else ""


def retry_after_s(value):
    """Seconds a 429/503 asks the crawler to wait; HTTP-date and missing values get the default."""
    return float(value) if value and value.strip().isdigit() else DEFAULT_BACKOFF_S


def parse_date(raw):
    """Return an ISO date from 1990 up to today (UTC), else None: a future date is never a publication date."""
    raw = raw.strip()
    m = ISO_PREFIX_RE.match(raw)
    if m:
        y, mo, d = map(int, m.groups())
    else:
        m = US_DATE_RE.search(raw)
        if m:
            mo, d, y = map(int, m.groups())
        else:
            parsed = pd.to_datetime(raw, errors="coerce")
            if pd.isna(parsed):
                return None
            y, mo, d = parsed.year, parsed.month, parsed.day
    try:
        date = dt.date(y, mo, d)
    except ValueError:
        return None
    return date.isoformat() if dt.date(1990, 1, 1) <= date <= dt.datetime.now(dt.UTC).date() else None


def find_published_date(html_text):
    """Return (ISO date, 'meta'|'visible') from page metadata first, then visible text."""
    try:
        tree = lxml_html.fromstring(html_text)
    except (etree.ParserError, ValueError):
        return None, None
    for meta in tree.iter("meta"):
        key = (meta.get("property") or meta.get("name") or meta.get("itemprop") or "").lower()
        if key in META_PUBLISHED and meta.get("content"):
            date = parse_date(meta.get("content"))
            if date:
                return date, "meta"
    m = JSONLD_PUBLISHED_RE.search(html_text)
    if m and parse_date(m.group(1)):
        return parse_date(m.group(1)), "meta"
    for el in tree.iter("time"):
        if el.get("itemprop") == "datePublished" and el.get("datetime") and parse_date(el.get("datetime")):
            return parse_date(el.get("datetime")), "meta"
    for bad in tree.xpath("//script|//style|//noscript"):
        bad.drop_tree()
    for el in tree.iter(etree.Element):
        text = re.sub(r"\s+", " ", el.text_content()).strip()
        m = VISIBLE_PUBLISHED_RE.match(text) if len(text) <= MAX_BYLINE_CHARS else None
        if m and parse_date(m.group(1)):
            return parse_date(m.group(1)), "visible"
    return None, None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sources", default=str(Path(__file__).with_name("sources.yaml")))
    ap.add_argument("--out", required=True, help="raw parquet written during and after the run")
    ap.add_argument("--stats", required=True, help="JSON counters written with every flush")
    ap.add_argument("--minutes", type=float, default=70.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", help="comma-separated hosts to run (smoke test)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    cfg = yaml.safe_load(Path(args.sources).read_text())
    sources = cfg["sources"]
    if args.only:
        wanted = set(args.only.split(","))
        sources = [s for s in sources if wanted & set(s["hosts"])]
    crawler = Crawler(time.time() + args.minutes * 60, args.out, args.stats, args.seed)
    crawler.load_tokenizer()
    threads = [threading.Thread(target=crawler.run_source, args=(s, cfg["defaults"]), daemon=True) for s in sources]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    crawler.flush()
    logger.info("finished: fetched=%d kept=%d", crawler.fetched, len(crawler.rows))


if __name__ == "__main__":
    main()
