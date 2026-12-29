"""Typing ceiling: score each prefix as if the search already knew the full query, against the prefix runs.

    uv run exp_c_ceiling.py --out results/expC

The ceiling gives a prefix the pages of its full query's run (Stella dense on the same index, production
filter and boosts: `results/step1-{sent,c240}-dense-stella.jsonl`), scored with the full query's labels as
every typing run is. Each prefix run is compared with the ceiling of its own index, by prefix length
bucket (1-3, 4-6, 7+ characters), on both halves. Paired 95% CIs resample full queries (`sweep240.paired`).
"""

import argparse
import json
from pathlib import Path

from labels import base_set
from sweep240 import BUCKETS, answerable_keys, fmt, labels_all, load, mean, paired

FULL = {"sent": "results/step1-sent-dense-stella.jsonl", "c240": "results/step1-c240-dense-stella.jsonl"}
RUNS = {
    "dev": {
        ("sent", "Nano"): "results/wave3/w3t-sent-nano-dense-100.jsonl",
        ("sent", "Stella"): "results/wave3/w3t-sent-stella-dense-100.jsonl",
        ("c240", "Stella"): "results/wave3/w3t-c240-stella-dense-100.jsonl",
    },
    "test": {
        ("sent", "Nano"): "results/wave6/w6t-sent-nano-dense-100.jsonl",
        ("sent", "Stella"): "results/expC/expCtest-sent-stella-dense-100.jsonl",
        ("c240", "Stella"): "results/sweep240/sw240test-c240-stella-dense-100.jsonl",
    },
}
TSETS = ("real:typing", "offsection:typing")


def ceiling(typing: dict, full: dict) -> dict:
    """Each typing record replaced by its full query's record (same set, section and partition)."""
    by_query = {}
    for k, r in full.items():
        by_query.setdefault((k[0], k[1]), r)
    out = {}
    for k, r in typing.items():
        exact = full.get((base_set(k[0]), k[2], k[3], k[4]))
        rec = exact or by_query.get((base_set(k[0]), k[2]))
        out[k] = rec if rec is not None else {"error": "no full-query record", "relevant": r["relevant"]}
    return out


def report(half: str, labels: dict) -> tuple[list[str], dict]:
    lines = [f"## {half} half", ""]
    rows = {}
    for (index, model), path in RUNS[half].items():
        if not Path(path).exists():
            lines.append(f"- {index} {model}: no run ({path})")
            continue
        run = load(path, labels, True, half)
        ceil = ceiling(run, load(FULL[index], labels, False, half))
        keys = answerable_keys(run, TSETS)
        groups = {"all": keys} | {b: answerable_keys(run, TSETS, (b, lo, hi)) for b, lo, hi in BUCKETS}
        name = f"{index} {model} dense"
        rows[name] = {
            g: {
                "n": len(ks),
                "model": mean(run, ks, "rr"),
                "ceiling": mean(ceil, ks, "rr"),
                "gap": paired(run, ceil, ks, "rr", True),
            }
            for g, ks in groups.items()
        }
    lines += [
        (
            "MRR@5 of the prefix run, of the ceiling (its full query's Stella dense run on the same index), and the gap "
            "ceiling − run with a paired 95% CI (resampling full queries; * = excludes 0)."
        ),
        "",
        "| Run | bucket | records | run MRR | ceiling MRR | gap [95% CI] |",
        "|---|---|---|---|---|---|",
    ]
    for name, groups in rows.items():
        for g, v in groups.items():
            lines.append(f"| {name} | {g} | {v['n']} | {v['model']:.3f} | {v['ceiling']:.3f} | {fmt(v['gap'])} |")
    return lines + [""], rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="results/expC")
    args = parser.parse_args()
    labels = labels_all()
    lines = ["# Typing ceiling (prefix given its full query's results)", ""]
    data = {}
    for half in ("dev", "test"):
        part, data[half] = report(half, labels)
        lines += part
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "ceiling.md").write_text("\n".join(lines))
    (out / "ceiling.json").write_text(json.dumps(data, indent=1) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
