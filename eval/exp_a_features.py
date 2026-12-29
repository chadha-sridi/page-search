"""Query-time features of the real and offsection queries, for experiment A's per-query exploration and routing.

    uv run exp_a_features.py   # after exp_a_sparse.py for sent and c240

Writes `results/expA/features.jsonl`, one record per (set, query, section, partition), with features a
search service could compute when the query arrives (no labels):

- `words`: whitespace-separated words
- `ident`: identifier, code or version (has `_`, `.`, a digit, camelCase or `::`)
- `partial`: a word of 3+ letters in no cached page text or title (`data/pages/`, the manifest) that starts a
  word of the site (cut short: `collec`)
- `typo`: a word of 3+ letters in no page text or title that starts no word of the site (`colection`)
- `verbatim`: the lowercased query is a substring of a page title or a Markdown heading
- `idf_mean`, `idf_max`: over the query's words, IDF = ln(N / df) over the cached pages (unknown words get df 1)
- `offdocs`: typed outside the docs (section isn't exactly `documentation`)
- `sp_<collection>_top1`, `_margin`, `_ratio`: from `results/expA/sparse-<collection>.jsonl`
"""

import json
import math
import re
from collections import Counter
from pathlib import Path

from labels import read_jsonl

FILES = ["data/real.labeled.jsonl", "data/real2.labeled.jsonl", "data/offsection.labeled.jsonl"]
OUT = Path("results/expA")
WORD = re.compile(r"[a-z0-9]+")
IDENT = re.compile(r"[_.\d]|[a-z][A-Z]|::")


def site_text() -> tuple[Counter, set[str], list[str], int]:
    """Document frequency of each word, the vocabulary, and every title and heading (lowercased)."""
    df: Counter = Counter()
    headings: list[str] = []
    manifest = json.loads(Path("data/docs-manifest.json").read_text())["pages"]
    for page in manifest:
        headings.append(page.get("title", "").lower())
    files = sorted(Path("data/pages").rglob("index.md"))
    for f in files:
        text = f.read_text(errors="ignore").lower()
        df.update(set(WORD.findall(text)))
        headings += [line.lstrip("#").strip() for line in text.splitlines() if line.startswith("#")]
    vocab = set(df) | {w for h in headings for w in WORD.findall(h)}
    return df, vocab, headings, len(files)


def features(query: str, section: str, df: Counter, vocab: set, headings: list[str], n: int) -> dict:
    words = WORD.findall(query.lower())
    unknown = [w for w in words if len(w) >= 3 and w.isalpha() and w not in vocab]
    idf = [math.log(n / max(df.get(w, 0), 1)) for w in words] or [0.0]
    q = query.lower().strip()
    return {
        "words": len(query.split()),
        "ident": bool(IDENT.search(query)),
        "partial": any(w not in vocab and any(v.startswith(w) for v in vocab) for w in unknown),
        "typo": any(not any(v.startswith(w) for v in vocab) for w in unknown),
        "verbatim": bool(q) and any(q in h for h in headings),
        "idf_mean": sum(idf) / len(idf),
        "idf_max": max(idf),
        "offdocs": section != "documentation",
    }


def main() -> None:
    df, vocab, headings, n = site_text()
    sparse = {}
    for short in ("sent", "c240"):
        path = OUT / f"sparse-{short}.jsonl"
        if path.exists():
            for r in read_jsonl(path):
                key = (r["set"], r["query"], r["section"], r["partition"])
                sparse.setdefault(key, {}).update(
                    {f"sp_{short}_{f}": r.get(f) for f in ("top1", "margin", "ratio", "n_terms")}
                )
    out = []
    for path in FILES:
        for q in read_jsonl(path):
            key = (q["set"], q["query"], q.get("section", ""), q.get("partition", ""))
            rec = dict(zip(("set", "query", "section", "partition"), key, strict=True))
            out.append(rec | features(q["query"], key[2], df, vocab, headings, n) | sparse.get(key, {}))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "features.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out))
    print(
        f"{len(out)} queries, {n} pages, {len(vocab)} words; with sparse scores: {sum('sp_sent_top1' in r for r in out)}"
    )


if __name__ == "__main__":
    main()
