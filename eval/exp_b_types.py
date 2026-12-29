"""Experiment B: the page-type mix of the top 5, and nDCG@5 graded by page type.

    uv run --extra qdrant exp_b_types.py report --half test --out results/expB/types-test.md \\
        --run prod=results/step1-baseline.jsonl --run sent-dense=results/step1-sent-dense-stella.jsonl
    uv run --extra qdrant exp_b_types.py report --half dev --base sent-dense --out results/expB/boost-dev.md \\
        --run sent-dense=results/expB/expB-sent-stella-dense-100.jsonl --run ...

Saved runs are rescored with the current labels (`sweep240.load`, full queries only). Page types are
`searchers_qdrant.page_type` (the mapping lives in `searchers_qdrant.PAGE_TYPES`). Per group (real queries
typed on docs pages, other real queries, offsection) it reports, over every query that returned pages:
the mean count of each type in the top 5, the share with 3 or more tutorials in the top 5, and the share whose
top page is docs or a guide; over answerable queries: MRR@5, binary nDCG@5, graded nDCG@5 (a relevant page's
gain is `GRADE[type]`, the ideal ranks the relevant pages by gain), unjudged@10. With `--base`, each run gets
paired 95% bootstrap intervals against the base run, on the same queries.
"""

import argparse
import math
from pathlib import Path

from searchers_qdrant import TYPE_NAMES, page_type
from sweep240 import fmt, labels_all, load, mean, paired

GRADE = {
    "docs": 1.0,
    "guide": 0.9,
    "integration": 0.8,
    "tutorial": 0.7,
    "course": 0.6,
    "article": 0.5,
    "blog": 0.4,
    "other": 0.4,
}
GROUPS = (("real, docs pages", "real", True), ("real, other pages", "real", False), ("offsection", "offsection", None))
PAIRED = ("rr", "ndcg5", "gndcg5", "tut5", "tut3plus", "top1_docs_guide")


def graded_ndcg5(pages: list[str], relevant: list[str]) -> float:
    rel = {page_type_key(p): GRADE[page_type(p)] for p in relevant}
    dcg = sum(rel.get(p, 0.0) / math.log2(i + 2) for i, p in enumerate(pages[:5]))
    ideal = sum(g / math.log2(i + 2) for i, g in enumerate(sorted(rel.values(), reverse=True)[:5]))
    return dcg / ideal if ideal else 0.0


def page_type_key(path: str) -> str:
    return "/" + path.split("#")[0].strip("/") + "/"


def enrich(run: dict) -> dict:
    """Adds the type counts of the top 5, graded nDCG@5 and the tutorial and top-1 flags to every record."""
    for rec in run.values():
        if "error" in rec:
            continue
        types = [page_type(p) for p in rec["pages"][:5]]
        for name in TYPE_NAMES:
            rec[f"n_{name}"] = types.count(name)
        rec["tut5"] = types.count("tutorial")
        rec["tut3plus"] = float(types.count("tutorial") >= 3)
        rec["top1_docs_guide"] = float(bool(types) and types[0] in ("docs", "guide"))
        rec["gndcg5"] = graded_ndcg5(rec["pages"], rec["relevant"])
    return run


def group_keys(run: dict, set_name: str, docs: bool | None, answerable: bool) -> list:
    out = []
    for k, r in run.items():
        if k[0] != set_name or (answerable and not r.get("relevant")):
            continue
        if docs is not None and (r.get("section") == "documentation") != docs:
            continue
        out.append(k)
    return sorted(out)


def report(args: argparse.Namespace) -> None:
    labels = labels_all()
    runs = {}
    for spec in args.run:
        name, _, path = spec.partition("=")
        runs[name] = enrich(load(path, labels, False, args.half))
    lines = [f"# Page types in the top 5, {args.half} half", ""]
    for title, set_name, docs in GROUPS:
        first = next(iter(runs.values()))
        all_keys, ans_keys = group_keys(first, set_name, docs, False), group_keys(first, set_name, docs, True)
        lines += [
            f"## {title} ({len(all_keys)} queries, {len(ans_keys)} answerable)",
            "",
            "| Run | " + " | ".join(TYPE_NAMES) + " | 3+ tutorials | top 1 docs/guide | MRR@5 | nDCG@5 | graded nDCG@5 "
            "| unjudged@10 |",
            "|---|" + "---|" * (len(TYPE_NAMES) + 6),
        ]
        for name, run in runs.items():
            mix = " | ".join(f"{mean(run, all_keys, f'n_{t}'):.2f}" for t in TYPE_NAMES)
            lines.append(
                f"| {name} | {mix} | {mean(run, all_keys, 'tut3plus'):.1%} | {mean(run, all_keys, 'top1_docs_guide'):.1%} "
                f"| {mean(run, ans_keys, 'rr'):.3f} | {mean(run, ans_keys, 'ndcg5'):.3f} "
                f"| {mean(run, ans_keys, 'gndcg5'):.3f} | {mean(run, ans_keys, 'unjudged10'):.1%} |"
            )
        differ = [k for k in ans_keys if abs(first[k].get("gndcg5", 0) - first[k].get("ndcg5", 0)) > 1e-9]
        multi = [k for k in ans_keys if len(first[k]["relevant"]) > 1]
        lines += [
            "",
            (
                f"Graded vs binary nDCG@5 ({next(iter(runs))}): {len(multi)} of {len(ans_keys)} answerable queries have "
                f"more than one relevant page; graded differs from binary on {len(differ)}, "
                f"by {max((abs(first[k]['gndcg5'] - first[k]['ndcg5']) for k in differ), default=0):.3f} at most; "
                f"the group means differ by {abs(mean(first, ans_keys, 'gndcg5') - mean(first, ans_keys, 'ndcg5')):.3f}."
            ),
            "",
        ]
        if args.base:
            base = runs[args.base]
            lines += [
                (
                    f"Paired differences against {args.base} (95% bootstrap CI; * = excludes 0). MRR, nDCG over "
                    "answerable queries; tutorial counts and top 1 over all queries."
                ),
                "",
                "| Run | MRR@5 | nDCG@5 | graded nDCG@5 | tutorials in top 5 | 3+ tutorials | top 1 docs/guide |",
                "|---|---|---|---|---|---|---|",
            ]
            for name, run in runs.items():
                if name == args.base:
                    continue
                cells = [
                    fmt(paired(base, run, ans_keys if f in ("rr", "ndcg5", "gndcg5") else all_keys, f, False))
                    for f in PAIRED
                ]
                lines.append(f"| {name} | " + " | ".join(cells) + " |")
            lines.append("")
    text = "\n".join(lines)
    Path(args.out).write_text(text + "\n")
    print(text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("report")
    r.add_argument("--run", action="append", required=True, help="name=path.jsonl")
    r.add_argument("--half", choices=("dev", "test"), required=True)
    r.add_argument("--base", help="name of the run to pair the others against")
    r.add_argument("--out", required=True)
    report(parser.parse_args())


if __name__ == "__main__":
    main()
