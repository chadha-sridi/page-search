"""Offline routing between dense and hybrid, per query, from existing runs (experiment A). No new searches.

    uv run exp_a_route.py choose   # dev half: rank rules, keep up to 3 per index, write routed runs
    uv run exp_a_route.py test     # test half, once: the kept routers vs dense alone and hybrid alone

A rule sends a query to hybrid when it holds, else to dense. Atoms use only query-time features
(`results/expA/features.jsonl`): word count, identifier, off-docs section, unknown words, verbatim title match,
IDF, and the index's own sparse top-1 score and margin (thresholds at the dev deciles). Rules are one atom, or
two atoms joined by `or` / `and`. Selection: MRR@5 over answerable real + offsection dev queries; the a-priori
rule `≥2 words or off-docs` is always kept, then the best single atom and the best pair. Indexes: c240 (Stella
dense vs the tuned c240 hybrid) and sent (Stella dense vs the best sentences hybrid of `sweep-sent.json`).

`choose` writes `results/expA/routers.json`, `route-dev.md` and the routed runs
`results/expA/expA-route-<index>-<router>.jsonl` (both halves, real and offsection, run.py's format plus `route`).
`test` writes `route-test.md`.
"""

import argparse
import itertools
import json
import statistics
from pathlib import Path

from exp_a_explore import features, pairs
from labels import read_jsonl
from metrics import summarize
from sweep240 import answerable_keys, fkey, fmt, labels_all, load, mean, paired

OUT = Path("results/expA")
SETS = ("real", "offsection")
PRIOR = ["or", [["words", ">=", 2], ["offdocs", "==", True]]]


def atoms(feats: dict, keys: list, short: str) -> list[list]:
    out = [
        ["words", ">=", 2],
        ["words", ">=", 3],
        ["ident", "==", True],
        ["offdocs", "==", True],
        ["typo", "==", True],
        ["partial", "==", False],
        ["verbatim", "==", False],
        ["verbatim", "==", True],
    ]
    for field in ("idf_mean", "idf_max", f"sp_{short}_top1", f"sp_{short}_margin"):
        cuts = statistics.quantiles([feats[k][field] for k in keys], n=10)
        for t in sorted({round(c, 3) for c in cuts}):
            out += [[field, ">=", t], [field, "<", t]]
    return out


def holds(atom: list, f: dict) -> bool:
    field, op, t = atom
    v = f[field]
    return v >= t if op == ">=" else v < t if op == "<" else v == t


def use_hybrid(rule: list, f: dict) -> bool:
    join, parts = rule
    results = [holds(a, f) for a in parts]
    return any(results) if join == "or" else all(results)


def describe(rule: list) -> str:
    def one(a: list) -> str:
        field, op, t = a
        if op == "==":
            return field if t is True else f"not {field}"
        return f"{field} {op} {t:g}"

    return f" {rule[0]} ".join(one(a) for a in rule[1])


def routed(dense: dict, hybrid: dict, feats: dict, rule: list) -> dict:
    return {k: (hybrid[k] if use_hybrid(rule, feats[k]) else d) for k, d in dense.items() if k in feats}


def load_pair(short: str, labels: dict) -> tuple[dict, dict, tuple[str, str]]:
    dpath, hpath = pairs()[short]
    return load(dpath, labels, False), load(hpath, labels, False), (dpath, hpath)


def choose() -> None:
    labels, feats = labels_all(), features()
    doc, lines = {}, ["# Experiment A: routing between dense and hybrid, chosen on the dev half", ""]
    for short in ("c240", "sent"):
        dense, hybrid, (dpath, hpath) = load_pair(short, labels)
        keys = answerable_keys(dense, SETS, half="dev")
        base = atoms(feats, keys, short)
        rules = [["or", [a]] for a in base]
        rules += [[j, [a, b]] for a, b in itertools.combinations(base, 2) for j in ("or", "and") if a[0] != b[0]]
        scored = []
        for rule in rules:
            r = routed(dense, hybrid, feats, rule)
            share = statistics.fmean(use_hybrid(rule, feats[k]) for k in keys)
            scored.append((mean(r, keys, "rr"), mean(r, keys, "ndcg10"), share, rule))
        scored.sort(key=lambda s: (-s[0], -s[1], len(s[3][1])))
        single = next(s for s in scored if len(s[3][1]) == 1)
        pair = next(s for s in scored if len(s[3][1]) == 2)
        kept = {"prior": PRIOR, "single": single[3], "pair": pair[3]}
        lines += [
            f"## {short}: dense `{Path(dpath).stem}`, hybrid `{Path(hpath).stem}`",
            "",
            (
                f"Dev answerable real + offsection: {len(keys)}. Dense MRR {mean(dense, keys, 'rr'):.3f}, hybrid "
                f"{mean(hybrid, keys, 'rr'):.3f}, oracle (best of the two per query) "
                f"{statistics.fmean(max(dense[k]['rr'], hybrid[k]['rr']) for k in keys):.3f}. {len(rules)} rules tried."
            ),
            "",
            "Top 10 rules on dev:",
            "",
            "| Rule | share to hybrid | MRR | nDCG@10 |",
            "|---|---|---|---|",
        ]
        lines += [f"| {describe(s[3])} | {s[2]:.0%} | {s[0]:.3f} | {s[1]:.3f} |" for s in scored[:10]]
        lines += [
            "",
            "Kept routers (dev):",
            "",
            "| Router | rule | share to hybrid | MRR Δ vs dense | MRR Δ vs hybrid | nDCG@10 Δ vs dense |",
            "|---|---|---|---|---|---|",
        ]
        for rid, rule in kept.items():
            r = routed(dense, hybrid, feats, rule)
            share = statistics.fmean(use_hybrid(rule, feats[k]) for k in keys)
            lines.append(
                f"| {rid} | {describe(rule)} | {share:.0%} | {fmt(paired(dense, r, keys, 'rr', False))} | "
                f"{fmt(paired(hybrid, r, keys, 'rr', False))} | {fmt(paired(dense, r, keys, 'ndcg10', False))} |"
            )
            write_run(short, rid, rule, dpath, hpath, feats)
        lines.append("")
        doc[short] = {"dense": dpath, "hybrid": hpath, "routers": kept}
    (OUT / "routers.json").write_text(json.dumps(doc, indent=1) + "\n")
    (OUT / "route-dev.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def write_run(short: str, rid: str, rule: list, dpath: str, hpath: str, feats: dict) -> None:
    """The routed run in run.py's format: each query's record from the run it is routed to, plus `route`."""
    dense = {fkey(r): r for r in read_jsonl(dpath)}
    hybrid = {fkey(r): r for r in read_jsonl(hpath)}
    records = []
    for k, d in dense.items():
        if k not in feats:
            continue
        to_hybrid = use_hybrid(rule, feats[k])
        records.append((hybrid[k] if to_hybrid else d) | {"route": "hybrid" if to_hybrid else "dense"})
    name = f"expA-route-{short}-{rid}"
    (OUT / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    (OUT / f"{name}.summary.json").write_text(json.dumps(summarize(records), indent=2))


def test() -> None:
    labels, feats = labels_all(), features()
    doc = json.loads((OUT / "routers.json").read_text())
    lines = [
        "# Experiment A: routers on the test half (scored once)",
        "",
        "Answerable real + offsection test queries, and the docs-page subset. Paired 95% bootstrap CIs.",
        "",
    ]
    for short, d in doc.items():
        dense, hybrid, _ = load_pair(short, labels)
        keys = answerable_keys(dense, SETS, half="test")
        docs = [k for k in keys if k[0] == "real" and k[2] == "documentation"]
        lines += [
            f"## {short}",
            "",
            (
                f"Test: {len(keys)} queries ({len(docs)} docs). Dense MRR {mean(dense, keys, 'rr'):.3f} "
                f"(docs {mean(dense, docs, 'rr'):.3f}), hybrid {mean(hybrid, keys, 'rr'):.3f} (docs {mean(hybrid, docs, 'rr'):.3f}); "
                f"hybrid − dense {fmt(paired(dense, hybrid, keys, 'rr', False))}, docs {fmt(paired(dense, hybrid, docs, 'rr', False))}."
            ),
            "",
            (
                "| Router | rule | share to hybrid | MRR | Δ vs dense | Δ vs hybrid | nDCG@10 Δ vs dense | nDCG@10 Δ vs hybrid "
                "| docs MRR Δ vs dense | docs Δ vs hybrid |"
            ),
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for rid, rule in d["routers"].items():
            r = routed(dense, hybrid, feats, rule)
            share = statistics.fmean(use_hybrid(rule, feats[k]) for k in keys)
            lines.append(
                f"| {rid} | {describe(rule)} | {share:.0%} | {mean(r, keys, 'rr'):.3f} | "
                f"{fmt(paired(dense, r, keys, 'rr', False))} | {fmt(paired(hybrid, r, keys, 'rr', False))} | "
                f"{fmt(paired(dense, r, keys, 'ndcg10', False))} | {fmt(paired(hybrid, r, keys, 'ndcg10', False))} | "
                f"{fmt(paired(dense, r, docs, 'rr', False))} | {fmt(paired(hybrid, r, docs, 'rr', False))} |"
            )
        lines.append("")
    (OUT / "route-test.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("choose", "test"))
    args = parser.parse_args()
    choose() if args.command == "choose" else test()


if __name__ == "__main__":
    main()
