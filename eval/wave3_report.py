"""Score the typing runs (search as you type) with the current labels and write the wave 3 tables.

    uv run wave3_report.py --runs results/wave3/w3t-*.jsonl \\
        --baseline results/baseline-old-prB-typing.jsonl --out results/wave3

Each typing record is one prefix on the way to one full query, scored with the
labels of the full query. Only the dev half (`metrics.split_of` of the full
query) is used. Records are keyed by set, prefix, full query, section and
partition, so the same prefix typed towards two queries counts twice (once
per query), unlike `compare.key`. Writes `tables.md` and `best.json` (the top
2 Zero or Nano configs per collection by real:typing dev MRR).
"""

import argparse
import json
import re
import statistics
from pathlib import Path

from compare import scored, value
from labels import by_query
from metrics import answerable, percentile, split_of
from stats import paired_diff_ci

LABELS = ["data/real.labeled.jsonl", "data/real2.labeled.jsonl", "data/offsection.labeled.jsonl"]
NAME = re.compile(
    r"w3t-(?P<coll>sent|c240|c450)-(?P<model>zero|nano|stella)-(?P<fusion>[a-z0-9]+)-(?P<limit>\d+)(-b(?P<boost_scale>[\d.]+))?$"
)
SETS = ("real:typing", "offsection:typing")
BUCKETS = (("1-3", 1, 3), ("4-6", 4, 6), ("7+", 7, 10_000))
METRICS = (("rr", "MRR"), ("hit1", "hit@1"), ("hit5", "hit@5"), ("ndcg5", "nDCG@5"))
COLLS = ("sent", "c240", "c450")


def grid_config(g: dict) -> str:
    """The run's `grid.py` config, `fusion:k:limit:weights:boost_scale`."""
    if g["fusion"] == "dense":
        return f"dense::{g['limit']}::1"
    m = re.match(r"(rrf|dbsf)(\d*)(?:w(\d)(\d))?$", g["fusion"])
    fusion, k, w1, w2 = m.groups()
    weights = f"{w1},{w2}" if w1 else ""
    return f"{fusion}:{k}:{g['limit']}:{weights}:{float(g['boost_scale'] or 1):g}"


def key(r: dict) -> tuple:
    return r["set"], r["query"], r.get("full"), r.get("section"), r.get("partition")


def dev(results: list[dict]) -> dict[tuple, dict]:
    return {key(r): r for r in results if split_of(r.get("full") or r["query"]) == "dev"}


def keys_of(results: dict[tuple, dict], set_name: str, bucket: tuple | None = None) -> list[tuple]:
    out = []
    for k, r in results.items():
        if k[0] != set_name or not answerable(r):
            continue
        if bucket and not bucket[1] <= len(r["query"]) <= bucket[2]:
            continue
        out.append(k)
    return sorted(out)


def mean(results: dict, keys: list[tuple], field: str) -> float:
    return statistics.fmean(value(results.get(k), field) for k in keys) if keys else float("nan")


def paired(a: dict, b: dict, keys: list[tuple], field: str) -> str:
    keys = [k for k in keys if k in a and k in b]
    diff, low, high = paired_diff_ci([value(a[k], field) for k in keys], [value(b[k], field) for k in keys])
    return f"{diff:+.3f} [{low:+.3f}, {high:+.3f}]{'*' if low > 0 or high < 0 else ''}"


def ms(results: dict, field: str, p: float) -> str:
    values = [r[field] for r in results.values() if field in r and "error" not in r]
    return f"{percentile(values, p):.1f}" if values else "-"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--labels", nargs="+", default=LABELS)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    labels = by_query(args.labels)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    base = dev(scored(args.baseline, labels))
    runs = {}
    for path in args.runs:
        name = Path(path).stem
        if m := NAME.match(name):
            runs[name] = (m.groupdict(), dev(scored(path, labels)))
    # The keys every run is scored on: answerable dev prefixes of the typing file.
    any_run = next(iter(runs.values()))[1]
    keys = {s: keys_of(any_run, s) for s in SETS}
    missing = {s: sum(k not in base for k in keys[s]) for s in SETS}

    def dense_of(g: dict) -> dict | None:
        ref = runs.get(f"w3t-{g['coll']}-{g['model']}-dense-100")
        return ref[1] if ref else None

    order = sorted(
        runs,
        key=lambda n: (COLLS.index(runs[n][0]["coll"]), -mean(runs[n][1], keys["real:typing"], "rr")),
    )
    lines = [
        (
            f"Dev half, answerable: real:typing {len(keys['real:typing'])} prefixes, "
            f"offsection:typing {len(keys['offsection:typing'])}. Baseline is missing "
            f"{missing['real:typing']} / {missing['offsection:typing']} of them (scored 0 where missing; "
            "paired CIs use only shared prefixes)."
        ),
        "",
        "## All runs",
        "",
    ]
    head = ["Run"]
    for s in SETS:
        head += [f"{s} {label}" for _, label in METRICS]
    head += ["unjudged@5 real", "unjudged@5 off", "encode p50", "encode p95", "e2e p50", "e2e p95", "errors"]
    lines += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]

    def row(name: str, results: dict) -> str:
        cells = [name]
        for s in SETS:
            cells += [f"{mean(results, keys[s], f):.3f}" for f, _ in METRICS]
        cells += [f"{mean(results, keys[s], 'unjudged5'):.1%}" for s in SETS]
        cells += [ms(results, "encode_ms", 50), ms(results, "encode_ms", 95)]
        cells += [ms(results, "ms", 50), ms(results, "ms", 95)]
        cells.append(str(sum("error" in r for r in results.values())))
        return "| " + " | ".join(cells) + " |"

    lines.append(row("baseline (prod, old-prB)", base))
    for name in order:
        lines.append(row(name, runs[name][1]))

    lines += ["", "## Paired 95% CIs: vs baseline, and vs the dense run of the same collection and model", ""]
    lines += [
        (
            "| Run | real MRR | vs baseline: MRR Δ | hit@5 Δ | nDCG@5 Δ | off MRR Δ "
            "| vs dense: MRR Δ | hit@5 Δ | nDCG@5 Δ | off MRR Δ |"
        ),
        "|" + "---|" * 10,
    ]
    for name in order:
        g, results = runs[name]
        cells = [name, f"{mean(results, keys['real:typing'], 'rr'):.3f}"]
        cells += [paired(base, results, keys["real:typing"], f) for f in ("rr", "hit5", "ndcg5")]
        cells.append(paired(base, results, keys["offsection:typing"], "rr"))
        dense = dense_of(g)
        if dense is not None and g["fusion"] != "dense":
            cells += [paired(dense, results, keys["real:typing"], f) for f in ("rr", "hit5", "ndcg5")]
            cells.append(paired(dense, results, keys["offsection:typing"], "rr"))
        else:
            cells += ["-"] * 4
        lines.append("| " + " | ".join(cells) + " |")

    # Best Zero or Nano configs per collection.
    best = {}
    for coll in COLLS:
        names = [n for n in order if runs[n][0]["coll"] == coll and runs[n][0]["model"] != "stella"]
        best[coll] = [
            {
                "run": n,
                **runs[n][0],
                "boost_scale": float(runs[n][0]["boost_scale"] or 1),
                "grid_config": grid_config(runs[n][0]),
                "real_typing_dev_mrr": round(mean(runs[n][1], keys["real:typing"], "rr"), 4),
                "offsection_typing_dev_mrr": round(mean(runs[n][1], keys["offsection:typing"], "rr"), 4),
            }
            for n in names[:2]
        ]

    # Prefix-length buckets: every run, MRR; then paired CIs for the best configs.
    bucket_keys = {b[0]: keys_of(any_run, "real:typing", b) for b in BUCKETS}
    lines += ["", "## real:typing dev MRR by prefix length (characters typed)", ""]
    lines += [
        "| Run | " + " | ".join(f"{b} (n={len(bucket_keys[b])})" for b, _, _ in BUCKETS) + " |",
        "|" + "---|" * (1 + len(BUCKETS)),
    ]
    lines.append("| baseline | " + " | ".join(f"{mean(base, bucket_keys[b], 'rr'):.3f}" for b, _, _ in BUCKETS) + " |")
    for name in order:
        results = runs[name][1]
        lines.append(
            f"| {name} | " + " | ".join(f"{mean(results, bucket_keys[b], 'rr'):.3f}" for b, _, _ in BUCKETS) + " |"
        )

    lines += ["", "## Best configs by prefix length: MRR Δ vs baseline and vs dense (same coll+model), 95% CIs", ""]
    lines += [
        "| Run | " + " | ".join(f"{b} vs baseline | {b} vs dense" for b, _, _ in BUCKETS) + " |",
        "|" + "---|" * (1 + 2 * len(BUCKETS)),
    ]
    tops = [e["run"] for coll in COLLS for e in best[coll]]
    tops += [n for n in order if runs[n][0]["model"] == "stella"]
    for name in tops:
        g, results = runs[name]
        dense = dense_of(g)
        cells = [name]
        for b, _, _ in BUCKETS:
            cells.append(paired(base, results, bucket_keys[b], "rr"))
            cells.append(paired(dense, results, bucket_keys[b], "rr") if dense and g["fusion"] != "dense" else "-")
        lines.append("| " + " | ".join(cells) + " |")

    (out / "tables.md").write_text("\n".join(lines) + "\n")
    (out / "best.json").write_text(json.dumps(best, indent=2) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
