"""Dataset enrichment via web scraping.

Scrapes Wikipedia articles about each condition, extracts the most condition-specific terms
(log-odds of a term in the condition's articles vs. all other scraped articles) and saves a
lexicon to data/external/condition_lexicon.json. The lexicon is then turned into per-text
features lex_<condition> = share of tokens that belong to that condition's lexicon.
The JSON is committed, so training is reproducible offline."""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

from src.config import EXTERNAL_DIR

LEXICON_PATH = EXTERNAL_DIR / "condition_lexicon.json"
USER_AGENT = "mh-course-project/1.0 (educational, non-commercial)"
SOURCES = {
    "depression": ["https://en.wikipedia.org/wiki/Major_depressive_disorder",
                   "https://en.wikipedia.org/wiki/Depression_(mood)"],
    "anxiety": ["https://en.wikipedia.org/wiki/Anxiety_disorder",
                "https://en.wikipedia.org/wiki/Generalized_anxiety_disorder",
                "https://en.wikipedia.org/wiki/Panic_attack"],
    "suicidal": ["https://en.wikipedia.org/wiki/Suicidal_ideation",
                 "https://en.wikipedia.org/wiki/Suicide"],
}
CONDITIONS = tuple(SOURCES)
LEXICON_FEATURES = [f"lex_{c}" for c in CONDITIONS]
TOP_K = 80
_STOP = set("""a about above after again against all am an and any are as at be because been before being
below between both but by can could did do does doing down during each few for from further had has have
having he her here hers herself him himself his how i if in into is it its itself just me more most my
myself no nor not now of off on once only or other our ours ourselves out over own same she should so some
such than that the their theirs them themselves then there these they this those through to too under
until up very was we were what when where which while who whom why will with would you your yours yourself
yourselves also may often one two three many however although et al use used among like within without
include including includes known people person years year disorder disorders patients study studies
associated rates rate risk number world health retrieved original archived pdf isbn doi pmid pmc""".split())
_WORD_RE = re.compile(r"[a-z]{3,}")


def fetch_article_text(url: str, timeout: int = 20) -> str:
    """Download a Wikipedia article and return the text of its paragraphs and list items."""
    import requests
    from bs4 import BeautifulSoup

    resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=timeout)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    body = soup.select_one("#mw-content-text") or soup
    for tag in body.select("sup, table, style, script, .reflist, .navbox"):
        tag.decompose()
    return " ".join(el.get_text(" ", strip=True) for el in body.select("p, li"))


def build_lexicon(texts_by_condition: dict[str, str], top_k: int = TOP_K) -> dict[str, list[str]]:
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
            if f < 3:
                continue
            score = math.log((f + 1) / n_c) - math.log((other.get(w, 0) + 1) / n_o)
            scored.append((score * math.log1p(f), w))
        lexicon[cond] = [w for _, w in sorted(scored, reverse=True)[:top_k]]
    return lexicon


def scrape_and_save(path: Path = LEXICON_PATH) -> dict:
    texts = {c: " ".join(fetch_article_text(u) for u in urls) for c, urls in SOURCES.items()}
    lexicon = build_lexicon(texts)
    payload = {
        "scraped_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sources": SOURCES,
        "n_chars": {c: len(t) for c, t in texts.items()},
        "lexicon": lexicon,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


@lru_cache(maxsize=1)
def load_lexicon(path: str = str(LEXICON_PATH)) -> dict[str, frozenset]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {c: frozenset(words) for c, words in data["lexicon"].items()}


def lexicon_scores(tokens: list[str], lexicon: dict[str, frozenset] | None = None) -> dict[str, float]:
    lexicon = lexicon if lexicon is not None else load_lexicon()
    n = len(tokens)
    return {f"lex_{c}": (sum(t in words for t in tokens) / n if n else 0.0) for c, words in lexicon.items()}


if __name__ == "__main__":
    result = scrape_and_save()
    for cond, words in result["lexicon"].items():
        print(cond, len(words), words[:15])
