"""Score the c240 hybrid tuning sweeps (A: Nano + sparse typing, B: Stella + sparse typing, C: Stella + sparse full).

    uv run sweep240_report.py --out results/sweep240

Dev half only for typing and for real/offsection full queries; generated and handwritten are whole-set
check sets. Selection metric: MRR over all answerable dev records of the sweep (typing: real:typing +
offsection:typing; full: real + offsection). Writes `sweep-tables.md` and `sweep.json`.
"""

import argparse
import json
import re
from pathlib import Path

from sweep240 import BUCKETS, answerable_keys, fmt, labels_all, load, mean, paired

R = "results/sweep240"
OLD_TYPING = "results/baseline-old-prB-typing.jsonl"
OLD_FULL = "results/step1-baseline.jsonl"
SWEEPS = {
    "A": {
        "title": "Nano + sparse, typing prefixes",
        "typing": True,
        "prefix": f"{R}/sw240t-c240-nano-",
        "dense": "results/wave3/w3t-c240-nano-dense-100.jsonl",
        "sparse": f"{R}/sw240t-c240-nano-sparse-100.jsonl",
        "old": OLD_TYPING,
    },
    "B": {
        "title": "Stella + sparse, typing prefixes",
        "typing": True,
        "prefix": f"{R}/sw240t-c240-stella-",
        "dense": "results/wave3/w3t-c240-stella-dense-100.jsonl",
        "sparse": f"{R}/sw240t-c240-nano-sparse-100.jsonl",
        "old": OLD_TYPING,
    },
    "C": {
        "title": "Stella + sparse, full queries",
        "typing": False,
        "prefix": f"{R}/sw240f-c240-stella-",
        "dense": "results/step1-c240-dense-stella.jsonl",
        "sparse": "results/step1-c240-sparse.jsonl",
        "old": OLD_FULL,
    },
}
NAME = re.compile(r"(?P<fusion>rrf(?P<k>\d+)|dbsf)(w(?P<w>\d+))?-(?P<limit>\d+)(-b(?P<b>[\d.]+))?$")


def describe(stem: str) -> tuple[str, tuple]:
    """A readable label and a sort key for a sweep run name."""
    m = NAME.search(stem)
    if not m:
        return stem, (9,)
    w = m["w"] or ""
    wl = f"{w[0]}:{w[1]}" if len(w) == 2 else "1:1"
    nob = " no boost" if m["b"] == "0" else ""
    if m["fusion"] == "dbsf":
        label = "DBSF" + ("" if not w else f" weighted {wl} (client)") + nob
        return label, (3, w, nob)
    k = int(m["k"])
    if wl == "1:1":
        return f"RRF k={k}{nob}", (1, k, nob)
    return f"RRF k={k} {wl}{nob}", (2, k, w, nob)


def sweep_runs(prefix: str) -> list[Path]:
    d = Path(prefix).parent
    stem = Path(prefix).name
    return sorted(p for p in d.glob(f"{stem}*.jsonl") if "sparse" not in p.name and "-dense-" not in p.name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=R)
    parser.add_argument("--only", nargs="+", choices=tuple(SWEEPS), help="score only these sweeps")
    args = parser.parse_args()
    labels = labels_all()
    lines: list[str] = []
    doc: dict = {}
    for sid, sw in SWEEPS.items():
        if args.only and sid not in args.only:
            continue
        typing = sw["typing"]
        # Typing: dev half only. Full queries: load both halves; real and offsection are scored on dev,
        # generated and handwritten (check sets) on the whole set.
        half = "dev" if typing else None
        ld = lambda p, h=half, t=typing: load(p, labels, t, h)
        dense, sparse, old = ld(sw["dense"]), ld(sw["sparse"]), ld(sw["old"])
        runs = {"dense alone": dense, "sparse alone": sparse}
        names = {"dense alone": Path(sw["dense"]).stem, "sparse alone": Path(sw["sparse"]).stem}
        order = []
        for p in sweep_runs(sw["prefix"]):
            label, sk = describe(p.stem)
            runs[label] = ld(str(p))
            names[label] = p.stem
            order.append((sk, label))
        order = ["dense alone", "sparse alone"] + [lab for _, lab in sorted(order)]
        sets = ("real:typing", "offsection:typing") if typing else ("real", "offsection")
        keys = answerable_keys(dense, sets, half="dev")
        kreal = answerable_keys(dense, sets[:1], half="dev")
        koff = answerable_keys(dense, sets[1:], half="dev")
        lines += [f"## Sweep {sid}: {sw['title']} (c240, dev)", ""]
        lines += [
            f"Answerable dev records: {len(keys)} ({sets[0]} {len(kreal)}, {sets[1]} {len(koff)}). "
            f"Primary MRR is over all of them. CIs are paired 95% bootstrap"
            + (", resampling full queries." if typing else ".")
            + f" Dense alone = `{names['dense alone']}`, sparse alone = `{names['sparse alone']}`.",
            "",
        ]
        head = (
            "| Config | MRR | nDCG@10 | nDCG@5 | hit@1 | hit@5 | MRR Δ vs dense [CI] | nDCG@10 Δ vs dense | "
            "hit@5 Δ vs dense | MRR Δ vs old search | real MRR | off MRR | unjudged@10 | unjudged@5 | run |"
        )
        lines += [head, "|" + "---|" * (head.count("|") - 1)]
        rows = {}
        for label in order:
            r = runs[label]
            row = {f: mean(r, keys, f) for f in ("rr", "ndcg10", "ndcg5", "hit1", "hit5", "unjudged10", "unjudged5")}
            row["real_rr"], row["off_rr"] = mean(r, kreal, "rr"), mean(r, koff, "rr")
            cells = [label] + [f"{row[f]:.3f}" for f in ("rr", "ndcg10", "ndcg5", "hit1", "hit5")]
            if label == "dense alone":
                cells += ["-", "-", "-"]
            else:
                for f in ("rr", "ndcg10", "hit5"):
                    t = paired(dense, r, keys, f, typing)
                    row[f"vs_dense_{f}"] = t
                    cells.append(fmt(t))
            t = paired(old, r, keys, "rr", typing)
            row["vs_old_rr"] = t
            cells.append(fmt(t))
            cells += [f"{row['real_rr']:.3f}", f"{row['off_rr']:.3f}"]
            cells += [f"{row['unjudged10']:.1%}", f"{row['unjudged5']:.1%}", f"`{names[label]}`"]
            lines.append("| " + " | ".join(cells) + " |")
            rows[label] = row
        o = {f: mean(old, keys, f) for f in ("rr", "ndcg10", "hit5", "unjudged10", "unjudged5")}
        lines.append(
            f"| old search | {o['rr']:.3f} | {o['ndcg10']:.3f} | - | - | {o['hit5']:.3f} | - | - | - | - | "
            f"{mean(old, kreal, 'rr'):.3f} | {mean(old, koff, 'rr'):.3f} | {o['unjudged10']:.1%} | {o['unjudged5']:.1%} | `{Path(sw['old']).stem}` |"
        )
        fused = [lab for lab in order if lab not in ("dense alone", "sparse alone") and "no boost" not in lab]
        rrf_eq = [lab for lab in fused if re.fullmatch(r"RRF k=\d+", lab)]
        best_k = max(rrf_eq, key=lambda lab: rows[lab]["rr"]) if rrf_eq else None
        best = max(fused, key=lambda lab: rows[lab]["rr"]) if fused else None
        lines += [""]
        if best:
            lines.append(
                f"Best k (equal weights, by MRR): **{best_k}** ({rows[best_k]['rr']:.3f}). "
                f"Best fused config: **{best}** ({rows[best]['rr']:.3f}, vs dense {fmt(rows[best]['vs_dense_rr'])})."
            )
        if typing:
            lines += ["", "By prefix length (real:typing + offsection:typing dev MRR; CI vs dense):", ""]
            bkeys = {b: answerable_keys(dense, sets, (b, lo, hi), half="dev") for b, lo, hi in BUCKETS}
            lines += [
                "| Config | "
                + " | ".join(f"{b} (n={len(bkeys[b])})" for b, _, _ in BUCKETS)
                + " | "
                + " | ".join(f"{b} Δ vs dense" for b, _, _ in BUCKETS)
                + " |",
                "|" + "---|" * (1 + 2 * len(BUCKETS)),
            ]
            for label in order + ["old search"]:
                r = old if label == "old search" else runs[label]
                cells = [label] + [f"{mean(r, bkeys[b], 'rr'):.3f}" for b, _, _ in BUCKETS]
                cells += [
                    "-" if label == "dense alone" else fmt(paired(dense, r, bkeys[b], "rr", True))
                    for b, _, _ in BUCKETS
                ]
                lines.append("| " + " | ".join(cells) + " |")
                if label in rows:
                    rows[label]["buckets"] = {b: mean(r, bkeys[b], "rr") for b, _, _ in BUCKETS}
        else:
            lines += ["", "Check sets (whole set, answerable): generated and handwritten MRR / nDCG@10.", ""]
            g = answerable_keys(dense, ("generated",))
            h = answerable_keys(dense, ("handwritten",))
            lines += [
                f"| Config | generated MRR (n={len(g)}) | generated nDCG@10 | handwritten MRR (n={len(h)}) | handwritten nDCG@10 |",
                "|---|---|---|---|---|",
            ]
            for label in order:
                r = runs[label]
                lines.append(
                    f"| {label} | {mean(r, g, 'rr'):.3f} | {mean(r, g, 'ndcg10'):.3f} | {mean(r, h, 'rr'):.3f} | {mean(r, h, 'ndcg10'):.3f} |"
                )
        lines.append("")
        doc[sid] = {
            "title": sw["title"],
            "best_k": best_k,
            "best": best,
            "best_run": names.get(best),
            "rows": {
                lab: {k: (list(v) if isinstance(v, tuple) else v) for k, v in rows[lab].items()} | {"run": names[lab]}
                for lab in order
            },
        }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "sweep-tables.md").write_text("\n".join(lines) + "\n")
    (out / "sweep.json").write_text(json.dumps(doc, indent=1) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
