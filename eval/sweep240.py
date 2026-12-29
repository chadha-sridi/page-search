"""Shared scoring for the c240 hybrid tuning sweep: top-10 metrics, keys, and query-clustered paired CIs.

Scores are recomputed from each run's saved pages with the current labels (`labels.lookup`, typing
prefixes use their full query's label), at depth 10:

- `rr`: reciprocal rank within the top 5 (MRR@5, as in every earlier wave), `hit1`, `hit5`
- `ndcg5`, `ndcg10`: binary-gain nDCG
- `unjudged5`, `unjudged10`: share of the top 5 / top 10 that no judge has seen for the (full) query

Typing records are keyed by (set, prefix, full, section, partition) as in wave 3. Paired CIs for typing
resample **full queries** (all prefixes of one query move together), so they are wider than the
per-prefix CIs of waves 3 to 6, which treated prefixes as independent.
"""

import math
import random
import statistics
from collections import defaultdict

from labels import by_query, lookup, read_jsonl
from metrics import page_key, split_of

LABELS = ["data/real.labeled.jsonl", "data/real2.labeled.jsonl", "data/offsection.labeled.jsonl"]
FULL_LABELS = LABELS + ["data/generated.jsonl", "data/handwritten.jsonl"]
BUCKETS = (("1-3", 1, 3), ("4-6", 4, 6), ("7+", 7, 10_000))
FIELDS = ("rr", "ndcg10", "ndcg5", "hit1", "hit5", "unjudged10", "unjudged5")
RESAMPLES = 10_000
SEED = 7


def labels_all() -> dict:
    return by_query(FULL_LABELS)


def metrics10(pages: list[str], relevant: list[str], judged: list[str] | None) -> dict:
    rel = {page_key(p) for p in relevant}
    seen = rel | {page_key(p) for p in judged or []}
    top5, top10 = pages[:5], pages[:10]
    rank = next((i + 1 for i, p in enumerate(top5) if p in rel), None)

    def ndcg(top: list[str], depth: int) -> float:
        dcg = sum(1 / math.log2(i + 2) for i, p in enumerate(top) if p in rel)
        ideal = sum(1 / math.log2(i + 2) for i in range(min(len(rel), depth)))
        return dcg / ideal if ideal else 0.0

    return {
        "rank": rank,
        "rr": 1 / rank if rank else 0.0,
        "hit1": float(rank == 1),
        "hit5": float(rank is not None),
        "ndcg5": ndcg(top5, 5),
        "ndcg10": ndcg(top10, 10),
        "unjudged5": sum(p not in seen for p in top5) / len(top5) if top5 else 0.0,
        "unjudged10": sum(p not in seen for p in top10) / len(top10) if top10 else 0.0,
    }


def tkey(r: dict) -> tuple:
    return r["set"], r["query"], r.get("full"), r.get("section"), r.get("partition")


def fkey(r: dict) -> tuple:
    return r["set"], r["query"], r.get("section"), r.get("partition")


def load(path: str, labels: dict, typing: bool, half: str | None = None) -> dict:
    """Records of a run by key, rescored at depth 10; `half` keeps only the dev or test half (by the full query)."""
    out = {}
    for r in read_jsonl(path):
        text = r.get("full") or r["query"]
        if half and split_of(text) != half:
            continue
        label = lookup(labels, r["set"], text, r.get("section") or "")
        rel = (label or r).get("relevant", [])
        judged = (label or r).get("judged")
        rec = {k: r[k] for k in ("set", "query", "full", "section", "partition", "pages", "error", "ms") if k in r}
        rec["relevant"] = rel
        if "error" not in r:
            rec |= metrics10(r["pages"], rel, judged)
        out[tkey(r) if typing else fkey(r)] = rec
    return out


def value(rec: dict | None, field: str) -> float:
    if rec is None or "error" in rec:
        return 1.0 if field.startswith("unjudged") else 0.0
    return float(rec[field])


def cluster_of(key: tuple, typing: bool) -> tuple:
    return (key[0], key[2], key[3]) if typing else key


def mean(run: dict, keys: list, field: str) -> float:
    return statistics.fmean(value(run.get(k), field) for k in keys) if keys else float("nan")


def paired(a: dict, b: dict, keys: list, field: str, typing: bool) -> tuple[float, float, float]:
    """Mean of b − a over `keys`, with a 95% bootstrap CI that resamples clusters (full queries)."""
    groups = defaultdict(list)
    for k in keys:
        groups[cluster_of(k, typing)].append(value(b.get(k), field) - value(a.get(k), field))
    sums = [(sum(v), len(v)) for v in groups.values()]
    if not sums:
        return float("nan"), float("nan"), float("nan")
    rng = random.Random(SEED)
    n = len(sums)
    stats = []
    for _ in range(RESAMPLES):
        s = c = 0
        for i in rng.choices(range(n), k=n):
            s += sums[i][0]
            c += sums[i][1]
        stats.append(s / c)
    stats.sort()
    total = sum(x for x, _ in sums) / sum(c for _, c in sums)
    return total, stats[int(0.025 * RESAMPLES)], stats[int(0.975 * RESAMPLES) - 1]


def fmt(t: tuple[float, float, float]) -> str:
    d, lo, hi = t
    return f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]{'*' if lo > 0 or hi < 0 else ''}"


def answerable_keys(run: dict, sets: tuple[str, ...], bucket: tuple | None = None, half: str | None = None) -> list:
    """Keys of answerable records in `sets`, optionally by prefix length and in one half (by the full query)."""
    out = []
    for k, r in run.items():
        if k[0] not in sets or not r.get("relevant"):
            continue
        if half and split_of(r.get("full") or k[1]) != half:
            continue
        if bucket and not bucket[1] <= len(k[1]) <= bucket[2]:
            continue
        out.append(k)
    return sorted(out)


def switch(low: dict, high: dict, threshold: int) -> dict:
    """`low` for prefixes shorter than `threshold` characters, `high` from then on."""
    return {k: (high.get(k, r) if len(k[1]) >= threshold else r) for k, r in low.items()}


def stability(a: dict, b: dict, keys: list) -> tuple[list[float], list[float]]:
    """Per key with pages in both: top-5 overlap / 5 and same top-1 page."""
    overlap, same = [], []
    for k in keys:
        x, y = a.get(k), b.get(k)
        if not x or not y or "error" in x or "error" in y or not x["pages"] or not y["pages"]:
            continue
        overlap.append(len(set(x["pages"][:5]) & set(y["pages"][:5])) / 5)
        same.append(float(x["pages"][0] == y["pages"][0]))
    return overlap, same
