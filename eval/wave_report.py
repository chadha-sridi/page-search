"""Score a set of runs with the current labels and write the tables of a wave summary.

    uv run wave_report.py --runs results/wave1/step1w1-*.jsonl --reference results/step1-*-dense-*.jsonl \\
        results/step1-*-sparse.jsonl --baseline results/step1-baseline.jsonl --out results/wave1

Choices use the dev half of the real set only (`metrics.split_of`), answerable
queries only. Writes `tables.md` (all tables) and `best.json` (the top 3
hybrid configs per collection and model by real dev MRR) to `--out`.
"""

import argparse
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

from compare import key, scored, value
from labels import by_query
from metrics import answerable, percentile, split_of
from stats import paired_diff_ci

LABELS = [
    "data/real.labeled.jsonl",
    "data/real2.labeled.jsonl",
    "data/offsection.labeled.jsonl",
    "data/generated.jsonl",
    "data/handwritten.jsonl",
]
NAME = re.compile(
    r"step1w1(chk)?-(?P<coll>\w+)-(?P<model>zero|nano|stella)-(?P<fusion>[a-z0-9]+)-(?P<limit>\d+)(-b(?P<boost_scale>[\d.]+))?$"
)
REF = re.compile(r"step1-(?P<coll>sent|c240|c450)-(?P<mode>dense|sparse)(-(?P<model>zero|nano|stella))?$")
METRICS = (("rr", "MRR"), ("hit5", "hit@5"), ("ndcg5", "nDCG@5"))


def grid_config(g: dict) -> str:
    """The run's `grid.py` config, `fusion:k:limit:weights:boost_scale`."""
    m = re.match(r"(rrf|dbsf)(\d*)(?:w(\d)(\d))?$", g["fusion"])
    fusion, k, w1, w2 = m.groups()
    weights = f"{w1},{w2}" if w1 else ""
    return f"{fusion}:{k}:{g['limit']}:{weights}:{g['boost_scale']:g}"


def subsets(results: list[dict]) -> dict[str, list[dict]]:
    real = [r for r in results if r["set"] == "real"]
    return {
        "real dev": [r for r in real if split_of(r["query"]) == "dev"],
        "offsection": [r for r in results if r["set"] == "offsection"],
        "generated": [r for r in results if r["set"] == "generated"],
        "handwritten": [r for r in results if r["set"] == "handwritten"],
        "real": real,
    }


def mean(results: list[dict], field: str) -> float:
    ok = [r for r in results if answerable(r)]
    return statistics.fmean(value(r, field) for r in ok) if ok else float("nan")


def unjudged(results: list[dict]) -> float:
    ok = [r for r in results if answerable(r)]
    return statistics.fmean(value(r, "unjudged5") for r in ok) if ok else float("nan")


def paired(a: list[dict], b: list[dict], field: str) -> tuple[float, float, float]:
    by_a, by_b = {key(r): r for r in a}, {key(r): r for r in b}
    keys = sorted(k for k in by_a.keys() & by_b.keys() if answerable(by_a[k]))
    return paired_diff_ci([value(by_a[k], field) for k in keys], [value(by_b[k], field) for k in keys])


def ci(d: tuple[float, float, float]) -> str:
    diff, low, high = d
    return f"{diff:+.3f} [{low:+.3f}, {high:+.3f}]{'*' if low > 0 or high < 0 else ''}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--reference", nargs="*", default=[])
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--labels", nargs="+", default=LABELS)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    labels = by_query(args.labels)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    base = subsets(scored(args.baseline, labels))
    runs, refs = {}, {}
    for path in args.runs:
        name = Path(path).stem
        if m := NAME.match(name):
            groups = m.groupdict() | {"boost_scale": float(m["boost_scale"] or 1)}
            runs[name] = (groups, subsets(scored(path, labels)))
    for path in args.reference:
        name = Path(path).stem
        if m := REF.match(name):
            refs[name] = (m.groupdict(), subsets(scored(path, labels)))

    lines = []

    def row_cells(sets: dict) -> list[str]:
        cells = []
        for set_name in ("real dev", "offsection", "generated", "handwritten"):
            cells += [f"{mean(sets[set_name], f):.3f}" for f, _ in METRICS]
        cells += [f"{unjudged(sets['real']):.1%}", f"{unjudged(sets['offsection']):.1%}"]
        ms = [r["ms"] for s in ("real", "offsection", "generated", "handwritten") for r in sets[s] if "ms" in r]
        errors = sum("error" in r for s in ("real", "offsection", "generated", "handwritten") for r in sets[s])
        cells += [f"{percentile(ms, 50):.0f}", f"{percentile(ms, 95):.0f}", str(errors)]
        return cells

    head = ["Run"]
    for set_name in ("real dev", "offsection", "generated", "handwritten"):
        head += [f"{set_name} {label}" for _, label in METRICS]
    head += ["unjudged@5 real", "unjudged@5 off", "p50 ms", "p95 ms", "errors"]
    lines += ["## All runs (current labels, answerable only)", ""]
    lines += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines.append("| baseline (prod, old-prB) | " + " | ".join(row_cells(base)) + " |")
    for name, (_, sets) in sorted(refs.items()):
        lines.append(f"| {name} (Step 1) | " + " | ".join(row_cells(sets)) + " |")
    order = sorted(runs, key=lambda n: (runs[n][0]["coll"], runs[n][0]["model"], -mean(runs[n][1]["real dev"], "rr")))
    for name in order:
        lines.append(f"| {name} | " + " | ".join(row_cells(runs[name][1])) + " |")

    # Best per (collection, model), and paired CIs.
    groups = defaultdict(list)
    for name in order:
        g = runs[name][0]
        groups[(g["coll"], g["model"])].append(name)
    best = {}
    lines += ["", "## Best hybrid config per collection and model (real dev MRR), paired 95% CIs", ""]
    lines += [
        (
            "| Collection | Model | Best config | real dev MRR | vs baseline: MRR Δ | hit@5 Δ | nDCG@5 Δ "
            "| vs Step 1 dense (same coll+model): dense MRR | MRR Δ | hit@5 Δ | nDCG@5 Δ | offsection MRR Δ vs dense |"
        ),
        "|" + "---|" * 12,
    ]
    for (coll, model), names in sorted(groups.items()):
        names = sorted(names, key=lambda n: -mean(runs[n][1]["real dev"], "rr"))
        best[f"{coll}/{model}"] = [
            {
                "run": n,
                **runs[n][0],
                "grid_config": grid_config(runs[n][0]),
                "real_dev_mrr": round(mean(runs[n][1]["real dev"], "rr"), 4),
                "offsection_mrr": round(mean(runs[n][1]["offsection"], "rr"), 4),
            }
            for n in names[:3]
        ]
        top = runs[names[0]][1]
        dense = refs.get(f"step1-{coll}-dense-{model}")
        cells = [coll, model, names[0], f"{mean(top['real dev'], 'rr'):.3f}"]
        cells += [ci(paired(base["real dev"], top["real dev"], f)) for f, _ in METRICS]
        if dense:
            d = dense[1]
            cells.append(f"{mean(d['real dev'], 'rr'):.3f}")
            cells += [ci(paired(d["real dev"], top["real dev"], f)) for f, _ in METRICS]
            cells.append(ci(paired(d["offsection"], top["offsection"], "rr")))
        else:
            cells += ["-"] * 5
        lines.append("| " + " | ".join(cells) + " |")

    # Marginal effects: mean real dev MRR over the other factors.
    lines += ["", "## Effects (mean real dev MRR over the other factors, per collection and model)", ""]
    # The unweighted grid with production's boosts only: the other runs cover only some configs.
    grid = {n for n in runs if "w" not in runs[n][0]["fusion"] and runs[n][0]["boost_scale"] == 1}
    fusions = sorted({runs[n][0]["fusion"] for n in grid})
    limits = sorted({runs[n][0]["limit"] for n in runs}, key=int)
    lines += [
        "| Collection | Model | " + " | ".join(fusions) + " | " + " | ".join(f"limit {x}" for x in limits) + " |",
        "|" + "---|" * (2 + len(fusions) + len(limits)),
    ]
    for (coll, model), names in sorted(groups.items()):
        cells = [coll, model]
        for factor, levels in (("fusion", fusions), ("limit", limits)):
            for level in levels:
                vals = [mean(runs[n][1]["real dev"], "rr") for n in names if runs[n][0][factor] == level and n in grid]
                cells.append(f"{statistics.fmean(vals):.3f}" if vals else "-")
        lines.append("| " + " | ".join(cells) + " |")

    (out / "tables.md").write_text("\n".join(lines) + "\n")
    (out / "best.json").write_text(json.dumps(best, indent=2) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
