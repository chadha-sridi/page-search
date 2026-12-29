"""Two-stage pipelines on c240 from the sweep winners, scored offline per query (dev, or the test half once).

    uv run sweep240_pipelines.py --half dev --out results/sweep240
    uv run sweep240_pipelines.py --half test --out results/sweep240

Typing stages (per prefix), each with its full-text run for switch stability:
  ND  Nano dense            NH  best Nano + sparse (sweep A)
  SD  Stella dense          SH  best Stella + sparse (sweep B)
  NS  Nano dense for 1-3 characters, then Stella (dense or hybrid, whichever is better on dev at 4+ characters)
Final stages (full query): FD Stella dense, FH best Stella + sparse (sweep C).
Current best for comparison: sentences, Nano dense typing -> Stella dense final (sent-ND-FD), and its
Stella-dense-typing variant (sent-SD-FD, dev only: no test-half typing run exists for it).

Selection rule (fixed before scoring): rank c240 pipelines by final-stage dev MRR (real + offsection
answerable dev queries), then typing dev MRR (real:typing + offsection:typing). Top 2 go to the test half.
"""

import argparse
import json
from pathlib import Path

from sweep240 import (
    BUCKETS,
    answerable_keys,
    fmt,
    labels_all,
    load,
    mean,
    paired,
    split_of,
    stability,
    switch,
)

R = "results/sweep240"
CFG = json.loads(Path(f"{R}/winners.json").read_text()) if Path(f"{R}/winners.json").exists() else {}


def typing_paths(half: str) -> dict:
    if half == "dev":
        return {
            "ND": "results/wave3/w3t-c240-nano-dense-100.jsonl",
            "NH": f"{R}/{CFG['A']['run']}.jsonl",
            "SD": "results/wave3/w3t-c240-stella-dense-100.jsonl",
            "SH": f"{R}/{CFG['B']['run']}.jsonl",
            "sent-ND": "results/wave3/w3t-sent-nano-dense-100.jsonl",
            "sent-SD": "results/wave3/w3t-sent-stella-dense-100.jsonl",
            "old": "results/baseline-old-prB-typing.jsonl",
        }
    return {
        "ND": "results/wave6/w6t-c240-nano-dense-100.jsonl",
        "NH": f"{R}/{CFG['A']['run'].replace('sw240t', 'sw240test')}.jsonl",
        "SD": f"{R}/sw240test-c240-stella-dense-100.jsonl",
        "SH": f"{R}/{CFG['B']['run'].replace('sw240t', 'sw240test')}.jsonl",
        "sent-ND": "results/wave6/w6t-sent-nano-dense-100.jsonl",
        "old": "results/baseline-old-prB-typing.jsonl",
    }


FULL = {
    "ND": "results/step1-c240-dense-nano.jsonl",
    "NH": f"{R}/{CFG.get('A', {}).get('full_run', '')}.jsonl",
    "SD": "results/step1-c240-dense-stella.jsonl",
    "SH": f"{R}/{CFG.get('B', {}).get('full_run', '')}.jsonl",
    "FD": "results/step1-c240-dense-stella.jsonl",
    "FH": f"{R}/{CFG.get('C', {}).get('run', '')}.jsonl",
    "sent-ND": "results/step1-sent-dense-nano.jsonl",
    "sent-SD": "results/step1-sent-dense-stella.jsonl",
    "sent-FD": "results/step1-sent-dense-stella.jsonl",
    "old": "results/step1-baseline.jsonl",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--half", choices=("dev", "test"), required=True)
    parser.add_argument("--out", default=R)
    parser.add_argument("--pipelines", nargs="*", help="test half: only these pipelines (plus the references)")
    args = parser.parse_args()
    half = args.half
    labels = labels_all()
    tp = typing_paths(half)
    T = {k: load(p, labels, True, half) for k, p in tp.items() if Path(p).exists()}
    F = {k: load(p, labels, False, half) for k, p in FULL.items()}
    tsets = ("real:typing", "offsection:typing")
    tk = answerable_keys(T["ND"], tsets)
    tk_real, tk_off = answerable_keys(T["ND"], tsets[:1]), answerable_keys(T["ND"], tsets[1:])
    bk = {b: answerable_keys(T["ND"], tsets, (b, lo, hi)) for b, lo, hi in BUCKETS}
    fk = answerable_keys(F["FD"], ("real", "offsection"))
    fk_real, fk_off = answerable_keys(F["FD"], ("real",)), answerable_keys(F["FD"], ("offsection",))
    sk = {s: sorted(k for k in F["FD"] if k[0] == s and split_of(k[1]) == half) for s in ("real", "offsection")}

    # NS: Nano dense below 4 characters, then the better Stella typing stage at 4+ (chosen on dev).
    four = [k for k in tk if len(k[1]) >= 4]
    ns_high = CFG.get("NS_high") or ("SD" if mean(T["SD"], four, "rr") >= mean(T["SH"], four, "rr") else "SH")
    if "SD" in T and ns_high in T:
        T["NS"] = switch(T["ND"], T[ns_high], 4)
    F["NS"] = {k: (F[ns_high].get(k, r) if len(k[1]) >= 4 else r) for k, r in F["ND"].items()}

    pipes = {}
    for t in ("ND", "NH", "SD", "SH", "NS"):
        for f in ("FD", "FH"):
            pipes[f"c240-{t}-{f}"] = (t, f)
    pipes["sent-ND-FD (current best)"] = ("sent-ND", "sent-FD")
    pipes["sent-SD-FD"] = ("sent-SD", "sent-FD")
    pipes["old search"] = ("old", "old")
    if args.pipelines:
        pipes = {n: v for n, v in pipes.items() if n in args.pipelines or not n.startswith("c240")}
    pipes = {n: v for n, v in pipes.items() if v[0] in T}

    rows = {}
    for name, (t, f) in pipes.items():
        tr, fr = T[t], F[f]
        row = {
            "typing": t,
            "final": f,
            "typing_mrr": mean(tr, tk, "rr"),
            "typing_real_mrr": mean(tr, tk_real, "rr"),
            "typing_off_mrr": mean(tr, tk_off, "rr"),
            "typing_hit5": mean(tr, tk, "hit5"),
            "typing_ndcg10": mean(tr, tk, "ndcg10"),
            "final_mrr": mean(fr, fk, "rr"),
            "final_real_mrr": mean(fr, fk_real, "rr"),
            "final_off_mrr": mean(fr, fk_off, "rr"),
            "final_hit5": mean(fr, fk, "hit5"),
            "final_ndcg10": mean(fr, fk, "ndcg10"),
            "final_unjudged10": mean(fr, fk, "unjudged10"),
            "typing_unjudged10": mean(tr, tk, "unjudged10"),
        } | {f"typing_{b}": mean(tr, bk[b], "rr") for b, _, _ in BUCKETS}
        if t != "old":
            full_t = F[t] if t in F else F["ND"]
            for s in ("real", "offsection"):
                ov, same = stability(full_t, fr, sk[s])
                row[f"stab_{s}_overlap5"] = sum(ov) / len(ov) if ov else float("nan")
                row[f"stab_{s}_top1"] = sum(same) / len(same) if same else float("nan")
        rows[name] = row

    c240 = [n for n in rows if n.startswith("c240")]
    ranked = sorted(c240, key=lambda n: (-round(rows[n]["final_mrr"], 3), -round(rows[n]["typing_mrr"], 3)))
    lines = [
        f"# Pipelines on c240 ({half} half)",
        "",
        (
            f"Typing: {len(tk)} answerable prefix records ({len(tk_real)} real, {len(tk_off)} offsection); final: "
            f"{len(fk)} answerable full queries ({len(fk_real)} real, {len(fk_off)} offsection). NS uses {ns_high} from 4 characters."
        ),
        "",
        (
            "| # | Pipeline | typing MRR | real | off | hit@5 | nDCG@10 | 1-3 | 4-6 | 7+ | final MRR | real | off | hit@5 | nDCG@10 "
            "| top-5 overlap real / off | same top-1 real / off |"
        ),
        "|" + "---|" * 17,
    ]
    order = ranked + [n for n in rows if not n.startswith("c240")]
    for i, n in enumerate(order, 1):
        r = rows[n]
        cells = [str(i) if n in ranked else "-", n]
        cells += [
            f"{r[x]:.3f}" for x in ("typing_mrr", "typing_real_mrr", "typing_off_mrr", "typing_hit5", "typing_ndcg10")
        ]
        cells += [f"{r['typing_' + b]:.3f}" for b, _, _ in BUCKETS]
        cells += [f"{r[x]:.3f}" for x in ("final_mrr", "final_real_mrr", "final_off_mrr", "final_hit5", "final_ndcg10")]
        if "stab_real_overlap5" in r:
            cells.append(f"{r['stab_real_overlap5']:.2f} / {r['stab_offsection_overlap5']:.2f}")
            cells.append(f"{r['stab_real_top1']:.2f} / {r['stab_offsection_top1']:.2f}")
        else:
            cells += ["-", "-"]
        lines.append("| " + " | ".join(cells) + " |")

    # Paired CIs vs the current best and the old search.
    ref = "sent-ND-FD (current best)"
    lines += ["", f"Paired 95% CIs (typing CIs resample full queries): pipeline − {ref}, and pipeline − old search", ""]
    lines += [
        (
            "| Pipeline | typing MRR vs current | final MRR vs current | final real MRR vs current | final off MRR vs current "
            "| typing MRR vs old | final MRR vs old |"
        ),
        "|---|---|---|---|---|---|---|",
    ]
    for n in order:
        if n in (ref, "old search"):
            continue
        t, f = pipes[n]
        cells = [n]
        cells.append(fmt(paired(T[pipes[ref][0]], T[t], tk, "rr", True)))
        cells.append(fmt(paired(F[pipes[ref][1]], F[f], fk, "rr", False)))
        cells.append(fmt(paired(F[pipes[ref][1]], F[f], fk_real, "rr", False)))
        cells.append(fmt(paired(F[pipes[ref][1]], F[f], fk_off, "rr", False)))
        cells.append(fmt(paired(T["old"], T[t], tk, "rr", True)))
        cells.append(fmt(paired(F["old"], F[f], fk, "rr", False)))
        lines.append("| " + " | ".join(cells) + " |")

    # Typing-stage head to heads.
    lines += ["", "Typing stage head to heads (B − A, MRR, CIs resample full queries)", ""]
    lines += ["| A | B | all | real | off | 1-3 | 4-6 | 7+ |", "|---|---|---|---|---|---|---|---|"]
    for a, b in (
        ("ND", "SD"),
        ("NH", "SD"),
        ("ND", "NH"),
        ("SD", "SH"),
        ("ND", "NS"),
        ("NS", "SD"),
        ("sent-ND", "SD"),
        ("sent-ND", "NS"),
    ):
        if a not in T or b not in T:
            continue
        cells = [a, b] + [fmt(paired(T[a], T[b], ks, "rr", True)) for ks in (tk, tk_real, tk_off)]
        cells += [fmt(paired(T[a], T[b], bk[x], "rr", True)) for x, _, _ in BUCKETS]
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "Final stage: FH − FD (MRR): all "
        + fmt(paired(F["FD"], F["FH"], fk, "rr", False))
        + ", real "
        + fmt(paired(F["FD"], F["FH"], fk_real, "rr", False))
        + ", off "
        + fmt(paired(F["FD"], F["FH"], fk_off, "rr", False))
        + "; c240 FD − sentences FD: all "
        + fmt(paired(F["sent-FD"], F["FD"], fk, "rr", False)),
    ]

    out = Path(args.out)
    (out / f"pipelines-{half}.md").write_text("\n".join(lines) + "\n")
    (out / f"pipelines-{half}.json").write_text(
        json.dumps(
            {"rule": __doc__.split("Selection rule")[1].strip(), "ns_high": ns_high, "ranked": ranked, "rows": rows},
            indent=1,
        )
        + "\n"
    )
    print("\n".join(lines))


if __name__ == "__main__":
    main()
