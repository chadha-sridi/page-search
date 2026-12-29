"""Unjudged pages of experiment C's typing runs: unjudged@10 and unjudged (full query, page) pairs per run.

    uv run exp_c_unjudged.py --out results/expC

Pairs are counted as `sweep240_pool.py collect` pools them: per labeled full query and section, pages in a
prefix's top 10 that no judge has seen for the full query.
"""

import argparse
import json
from pathlib import Path

from labels import base_set, lookup, read_jsonl
from metrics import page_key
from sweep240 import answerable_keys, labels_all, load, mean

TSETS = ("real:typing", "offsection:typing")


def pairs(path: Path, labels: dict) -> int:
    found = set()
    for r in read_jsonl(path):
        if "error" in r:
            continue
        label = lookup(labels, r["set"], r["full"], r.get("section") or "")
        if label is None:
            continue
        seen = {page_key(p) for p in label.get("relevant", []) + label.get("judged", [])}
        key = (base_set(r["set"]), label["query"], label.get("section", ""))
        found |= {(key, p) for p in r["pages"][:10] if p not in seen}
    return len(found)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="results/expC")
    args = parser.parse_args()
    labels = labels_all()
    out = Path(args.out)
    rows = {}
    lines = ["| Run | half | unjudged pairs | unjudged@10 |", "|---|---|---|---|"]
    for half, pattern in (("dev", "expCdev-m*-dense-100.jsonl"), ("test", "expCtest-*-dense-100.jsonl")):
        for path in sorted(out.glob(pattern)):
            run = load(path, labels, True, half)
            keys = answerable_keys(run, TSETS)
            rows[path.stem] = {"half": half, "pairs": pairs(path, labels), "unjudged10": mean(run, keys, "unjudged10")}
            r = rows[path.stem]
            lines.append(f"| {path.stem} | {half} | {r['pairs']} | {r['unjudged10']:.1%} |")
    (out / "unjudged.md").write_text("\n".join(lines) + "\n")
    (out / "unjudged.json").write_text(json.dumps(rows, indent=1) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
