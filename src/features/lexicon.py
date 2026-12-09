"""Dataset enrichment via web scraping: a condition lexicon from U.S. government health sources.

Sources (public-domain works of the U.S. Government, written for patients in plain language):
  * NIMH - National Institute of Mental Health (nimh.nih.gov): topic pages and patient brochures,
    scraped as HTML (robots.txt allows /health/).
  * MedlinePlus - National Library of Medicine: health-topic summaries, fetched through the official
    MedlinePlus web service (wsearch.nlm.nih.gov), not by crawling medlineplus.gov.

From the text of each condition the most condition-specific terms are picked (smoothed log-odds of a
term in that condition's pages vs. the other conditions' pages) and saved with provenance and a version
to data/external/condition_lexicon.json. Every text then gets the features
lex_<condition> = share of its tokens that belong to that condition's lexicon.

The JSON is committed, so ETL and training are reproducible offline. The lexicon is rebuilt only on
purpose (`python -m src.features.lexicon`, or `docker compose --profile jobs run lexicon`); its sha256 is
written into the model card, and the API refuses a model trained with a different lexicon.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

from src.config import EXTERNAL_DIR

LEXICON_PATH = EXTERNAL_DIR / "condition_lexicon.json"
USER_AGENT = "mh-course-project/1.0 (educational, non-commercial)"
LICENSE = "Public domain: works of the U.S. Government (NIMH, NLM/MedlinePlus)"
NIMH = "https://www.nimh.nih.gov"
MEDLINEPLUS_WS = "https://wsearch.nlm.nih.gov/ws/query"

# condition -> list of (publisher, url, web-service search term or None)
SOURCES: dict[str, list[tuple[str, str, str | None]]] = {
    "depression": [
        ("NIMH", f"{NIMH}/health/topics/depression", None),
        ("NIMH", f"{NIMH}/health/publications/depression", None),
        ("NIMH", f"{NIMH}/health/publications/teen-depression", None),
        ("MedlinePlus", "https://medlineplus.gov/depression.html", "depression"),
    ],
    "anxiety": [
        ("NIMH", f"{NIMH}/health/topics/anxiety-disorders", None),
        ("NIMH", f"{NIMH}/health/publications/generalized-anxiety-disorder-gad", None),
        ("NIMH", f"{NIMH}/health/publications/panic-disorder-when-fear-overwhelms", None),
        ("NIMH", f"{NIMH}/health/publications/social-anxiety-disorder-more-than-just-shyness", None),
        ("MedlinePlus", "https://medlineplus.gov/anxiety.html", "anxiety"),
        ("MedlinePlus", "https://medlineplus.gov/panicdisorder.html", "panic disorder"),
    ],
    "suicidal": [
        ("NIMH", f"{NIMH}/health/topics/suicide-prevention", None),
        ("NIMH", f"{NIMH}/health/publications/suicide-faq", None),
        ("NIMH", f"{NIMH}/health/publications/warning-signs-of-suicide", None),
        ("NIMH", f"{NIMH}/health/publications/5-action-steps-to-help-someone-having-thoughts-of-suicide", None),
        ("MedlinePlus", "https://medlineplus.gov/suicide.html", "suicide"),
    ],
}
CONDITIONS = tuple(SOURCES)
LEXICON_FEATURES = [f"lex_{c}" for c in CONDITIONS]
TOP_K = 80
MIN_FREQ = 2
_STOP = set("""a about above after again against all am an and any are as at be because been before being
below between both but by can could did do does doing down during each few for from further had has have
having he her here hers herself him himself his how i if in into is it its itself just me more most my
myself no nor not now of off on once only or other our ours ourselves out over own same she should so some
such than that the their theirs them themselves then there these they this those through to too under
until up very was we were what when where which while who whom why will with would you your yours yourself
yourselves also may often one two three many however although et al use used among like within without
include including includes known people person years year disorder disorders patients study studies
associated rates rate risk number world health retrieved original archived pdf isbn doi pmid pmc
nimh nih medlineplus national institute institutes library medicine gov www https http espa ol page pages
download learn information research researchers website visit publication publications share
webpage disponible isn don doesn date office products""".split())
_WORD_RE = re.compile(r"[a-z]{3,}")
_DROP = "nav, header, footer, aside, script, style, sup, table, form, .usa-breadcrumb, .reflist, .navbox"


def _html_to_text(html: str) -> str:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    body = soup.select_one("main") or soup.select_one("#mw-content-text") or soup
    for tag in body.select(_DROP):
        tag.decompose()
    return " ".join(el.get_text(" ", strip=True) for el in body.select("p, li"))


def fetch_page_text(url: str, timeout: int = 30) -> str:
    """Download an HTML page (NIMH) and return the text of its paragraphs and list items."""
    import requests

    resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=timeout)
    resp.raise_for_status()
    return _html_to_text(resp.text)


def fetch_medlineplus_summary(topic_url: str, term: str, timeout: int = 30) -> str:
    """Return the full summary of a MedlinePlus health topic via the official NLM web service."""
    import requests

    resp = requests.get(MEDLINEPLUS_WS, params={"db": "healthTopics", "term": term, "retmax": 20},
                        headers={"User-Agent": USER_AGENT}, timeout=timeout)
    resp.raise_for_status()
    for doc in ET.fromstring(resp.content).iter("document"):
        if doc.get("url") == topic_url:
            summary = next((c.text or "" for c in doc.iter("content") if c.get("name") == "FullSummary"), "")
            from bs4 import BeautifulSoup
            return BeautifulSoup(summary, "html.parser").get_text(" ", strip=True)
    raise LookupError(f"MedlinePlus topic {topic_url} not found for term '{term}'")


def fetch_source(url: str, term: str | None) -> str:
    return fetch_medlineplus_summary(url, term) if term else fetch_page_text(url)


def build_lexicon(texts_by_condition: dict[str, str], top_k: int = TOP_K,
                  min_freq: int = MIN_FREQ) -> dict[str, list[str]]:
    """Pick terms that are over-represented in one condition vs. the others (smoothed log-odds)."""
    counts = {c: Counter(w for w in _WORD_RE.findall(t.lower()) if w not in _STOP)
              for c, t in texts_by_condition.items()}
    lexicon: dict[str, list[str]] = {}
    for cond, cnt in counts.items():
        other = Counter()
        for c2, cnt2 in counts.items():
            if c2 != cond:
                other.update(cnt2)
        n_c, n_o = sum(cnt.values()) or 1, sum(other.values()) or 1
        scored = []
        for w, f in cnt.items():
            if f < min_freq:
                continue
            score = math.log((f + 1) / n_c) - math.log((other.get(w, 0) + 1) / n_o)
            if score <= 0:  # not more frequent here than elsewhere -> not specific
                continue
            scored.append((score * math.log1p(f), w))
        lexicon[cond] = [w for _, w in sorted(scored, reverse=True)[:top_k]]
    return lexicon


def lexicon_sha256(lexicon: dict[str, list[str]]) -> str:
    """Content hash of the word lists only (stable across re-scrapes that change nothing)."""
    canon = json.dumps({c: sorted(ws) for c, ws in sorted(lexicon.items())}, sort_keys=True)
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def scrape_and_save(path: Path = LEXICON_PATH) -> dict:
    texts: dict[str, str] = {}
    sources: dict[str, list[dict]] = {}
    for cond, items in SOURCES.items():
        parts, meta = [], []
        for publisher, url, term in items:
            text_ = fetch_source(url, term)
            parts.append(text_)
            meta.append({"publisher": publisher, "url": url, "n_chars": len(text_)})
        texts[cond] = " ".join(parts)
        sources[cond] = meta
    lexicon = build_lexicon(texts)
    now = datetime.now(timezone.utc)
    sha = lexicon_sha256(lexicon)
    payload = {
        "version": f"{now:%Y.%m.%d}-{sha[:8]}",
        "sha256": sha,
        "scraped_at": now.isoformat(timespec="seconds"),
        "license": LICENSE,
        "method": f"smoothed log-odds vs. other conditions, min_freq={MIN_FREQ}, top_k={TOP_K}",
        "sources": sources,
        "n_chars": {c: len(t) for c, t in texts.items()},
        "lexicon": lexicon,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def diff_lexicons(old: dict[str, list[str]], new: dict[str, list[str]]) -> dict[str, dict[str, list[str]]]:
    return {c: {"added": sorted(set(new.get(c, [])) - set(old.get(c, []))),
                "removed": sorted(set(old.get(c, [])) - set(new.get(c, [])))}
            for c in sorted(set(old) | set(new))}


@lru_cache(maxsize=1)
def load_lexicon(path: str = str(LEXICON_PATH)) -> dict[str, frozenset]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {c: frozenset(words) for c, words in data["lexicon"].items()}


def lexicon_info(path: Path = LEXICON_PATH) -> dict:
    """Version and content hash of the lexicon file (recorded in the model card at training time)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {"version": data.get("version", "unversioned"), "sha256": lexicon_sha256(data["lexicon"]),
            "scraped_at": data.get("scraped_at")}


def lexicon_scores(tokens: list[str], lexicon: dict[str, frozenset] | None = None) -> dict[str, float]:
    lexicon = lexicon if lexicon is not None else load_lexicon()
    n = len(tokens)
    return {f"lex_{c}": (sum(t in words for t in tokens) / n if n else 0.0) for c, words in lexicon.items()}


if __name__ == "__main__":
    old = json.loads(LEXICON_PATH.read_text(encoding="utf-8"))["lexicon"] if LEXICON_PATH.exists() else {}
    result = scrape_and_save()
    print("lexicon", result["version"], "| chars per condition:", result["n_chars"])
    for cond, words in result["lexicon"].items():
        print(f"{cond:<11} {len(words):>3} terms: {', '.join(words[:15])} ...")
    changes = diff_lexicons(old, result["lexicon"])
    if any(d["added"] or d["removed"] for d in changes.values()):
        print("\nCHANGED vs previous file -> re-run ETL, retrain, compare and register the model:")
        for cond, d in changes.items():
            print(f"  {cond}: +{len(d['added'])} -{len(d['removed'])}")
    else:
        print("\nno change vs previous file")
