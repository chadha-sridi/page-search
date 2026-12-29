"""Score experiment A's sentences sweep (Stella + sparse, full queries, `bench_stella_sentences`), dev half.

    uv run exp_a_sweep_report.py

Mirrors sweep C of `sweep240_report.py` on sentences: real and offsection are scored on the dev half, generated
and handwritten (check sets) on the whole set. Selection metric: MRR@5 over all answerable real + offsection dev
queries. References: Stella dense (`step1-sent-dense-stella`), sparse alone (`step1-sent-sparse`), the old search,
and wave 1's untuned sentences hybrids. Writes `results/expA/sweep-sent.md` and `sweep-sent.json`.
"""

import json
import re
from pathlib import Path

from sweep240 import answerable_keys, fmt, labels_all, load, mean, paired
from sweep240_report import describe

OUT = Path("results/expA")
DENSE = "results/step1-sent-dense-stella.jsonl"
SPARSE = "results/step1-sent-sparse.jsonl"
OLD = "results/step1-baseline.jsonl"
WAVE1 = sorted(Path("results/wave1").glob("step1w1-sent-stella-*-200.jsonl"))
FIELDS = ("rr", "ndcg10", "ndcg5", "hit1", "hit5", "unjudged10", "unjudged5")


def main() -> None:
    labels = labels_all()
    ld = lambda p: load(str(p), labels, False)
    dense = ld(DENSE)
    runs = {"dense alone": dense, "sparse alone": ld(SPARSE)}
    names = {"dense alone": Path(DENSE).stem, "sparse alone": Path(SPARSE).stem}
    order = []
    for p in sorted(OUT.glob("expA-sent-stella-*.jsonl")):
        label, sk = describe(p.stem)
        runs[label], names[label] = ld(p), p.stem
        order.append((sk, label))
    for p in WAVE1:
        label = f"wave 1: {p.stem.removeprefix('step1w1-sent-stella-')} (untuned)"
        runs[label], names[label] = ld(p), p.stem
    order = ["dense alone", "sparse alone"] + [lab for _, lab in sorted(order)]
    order += [lab for lab in runs if lab.startswith("wave 1")]
    old = ld(OLD)
    sets = ("real", "offsection")
    keys = answerable_keys(dense, sets, half="dev")
    kreal, koff = answerable_keys(dense, sets[:1], half="dev"), answerable_keys(dense, sets[1:], half="dev")
    kdocs = [k for k in kreal if k[2] == "documentation"]
    lines = [
        "## Sentences sweep: Stella + sparse, full queries (bench_stella_sentences, dev)",
        "",
        (
            f"Answerable dev queries: {len(keys)} (real {len(kreal)}, of which docs {len(kdocs)}; offsection {len(koff)}). "
            "MRR is MRR@5 over all of them. CIs are paired 95% bootstrap."
        ),
        "",
        (
            "| Config | MRR | nDCG@10 | hit@5 | MRR Δ vs dense [CI] | nDCG@10 Δ vs dense [CI] | real MRR | docs MRR | "
            "off MRR | unjudged@10 | run |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    rows = {}
    for label in order:
        r = runs[label]
        row = {f: mean(r, keys, f) for f in FIELDS}
        row |= {"real_rr": mean(r, kreal, "rr"), "docs_rr": mean(r, kdocs, "rr"), "off_rr": mean(r, koff, "rr")}
        cells = [label] + [f"{row[f]:.3f}" for f in ("rr", "ndcg10", "hit5")]
        if label == "dense alone":
            cells += ["-", "-"]
        else:
            for f in ("rr", "ndcg10"):
                row[f"vs_dense_{f}"] = paired(dense, r, keys, f, False)
                cells.append(fmt(row[f"vs_dense_{f}"]))
        cells += [f"{row[f]:.3f}" for f in ("real_rr", "docs_rr", "off_rr")]
        cells += [f"{row['unjudged10']:.1%}", f"`{names[label]}`"]
        lines.append("| " + " | ".join(cells) + " |")
        rows[label] = row
    o = {f: mean(old, keys, f) for f in ("rr", "ndcg10", "hit5")}
    lines.append(
        f"| old search | {o['rr']:.3f} | {o['ndcg10']:.3f} | {o['hit5']:.3f} | - | - | {mean(old, kreal, 'rr'):.3f} | "
        f"{mean(old, kdocs, 'rr'):.3f} | {mean(old, koff, 'rr'):.3f} | - | `{Path(OLD).stem}` |"
    )
    fused = [
        lab
        for lab in order
        if lab not in ("dense alone", "sparse alone") and not lab.startswith("wave") and "no boost" not in lab
    ]
    rrf_eq = [lab for lab in fused if re.fullmatch(r"RRF k=\d+", lab)]
    best_k = max(rrf_eq, key=lambda lab: rows[lab]["rr"]) if rrf_eq else None
    best = max(fused, key=lambda lab: rows[lab]["rr"]) if fused else None
    if best:
        lines += [
            "",
            (
                f"Best k (equal weights): **{best_k}** ({rows[best_k]['rr']:.3f}). Best fused: **{best}** "
                f"({rows[best]['rr']:.3f}, vs dense {fmt(rows[best]['vs_dense_rr'])}; nDCG@10 {fmt(rows[best]['vs_dense_ndcg10'])})."
            ),
        ]
    g, h = answerable_keys(dense, ("generated",)), answerable_keys(dense, ("handwritten",))
    lines += [
        "",
        (
            f"| Check sets (whole set) | generated MRR (n={len(g)}) | generated nDCG@10 | handwritten MRR (n={len(h)}) | "
            "handwritten nDCG@10 |"
        ),
        "|---|---|---|---|---|",
    ]
    for label in order:
        r = runs[label]
        lines.append(
            f"| {label} | {mean(r, g, 'rr'):.3f} | {mean(r, g, 'ndcg10'):.3f} | {mean(r, h, 'rr'):.3f} | "
            f"{mean(r, h, 'ndcg10'):.3f} |"
        )
    doc = {
        "best_k": best_k,
        "best": best,
        "best_run": names.get(best),
        "rows": {lab: {k: list(v) if isinstance(v, tuple) else v for k, v in rows[lab].items()} for lab in order},
    }
    (OUT / "sweep-sent.md").write_text("\n".join(lines) + "\n")
    (OUT / "sweep-sent.json").write_text(json.dumps(doc, indent=1) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
