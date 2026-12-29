"""Where does hybrid beat dense? Per-query exploration of experiment A on docs queries.

    uv run exp_a_explore.py --half dev    # what the routers were chosen from
    uv run exp_a_explore.py --half all    # descriptive, after the test half was scored once

For each index (c240: Stella dense vs the tuned c240 hybrid; sent: Stella dense vs the best sentences hybrid of
`results/expA/sweep-sent.json`), takes the answerable real queries typed on docs pages (section is exactly
`documentation`), joins the query-time features of `results/expA/features.jsonl`, and reports hybrid − dense
MRR@5 and nDCG@10 per feature bucket with paired 95% bootstrap CIs (`sweep240.paired`), plus the queries where
hybrid wins and loses most. Writes `results/expA/explore-<half>.md`.
"""

import argparse
import json
import statistics
from pathlib import Path

from labels import read_jsonl
from sweep240 import answerable_keys, fmt, labels_all, load, mean, paired

OUT = Path("results/expA")
C240 = ("results/step1-c240-dense-stella.jsonl", "results/sweep240/sw240f-c240-stella-rrf61w12-200-b0.03292.jsonl")
SENT_DENSE = "results/step1-sent-dense-stella.jsonl"
SHOWN = 15


def pairs() -> dict[str, tuple[str, str]]:
    best = json.loads((OUT / "sweep-sent.json").read_text())["best_run"]
    return {"c240": C240, "sent": (SENT_DENSE, str(OUT / f"{best}.jsonl"))}


def features() -> dict:
    return {(r["set"], r["query"], r["section"], r["partition"]): r for r in read_jsonl(OUT / "features.jsonl")}


def tertiles(values: list[float]) -> tuple[float, float]:
    q = statistics.quantiles(values, n=3)
    return q[0], q[1]


def buckets(feats: dict, keys: list, short: str) -> list[tuple[str, list]]:
    """(label, keys) for each feature bucket."""
    f = {k: feats[k] for k in keys}
    out = [("all docs queries", keys)]
    for label, test in (
        ("1 word", lambda r: r["words"] == 1),
        ("2 words", lambda r: r["words"] == 2),
        ("3+ words", lambda r: r["words"] >= 3),
        ("identifier/code/version", lambda r: r["ident"]),
        ("no identifier", lambda r: not r["ident"]),
        ("cut-short word (partial)", lambda r: r["partial"]),
        ("misspelled word (typo)", lambda r: r["typo"]),
        ("all words known", lambda r: not r["partial"] and not r["typo"]),
        ("verbatim in a title/heading", lambda r: r["verbatim"]),
        ("not verbatim in a title/heading", lambda r: not r["verbatim"]),
    ):
        out.append((label, [k for k in keys if test(f[k])]))
    for name, field in (
        ("mean IDF", "idf_mean"),
        ("max IDF", "idf_max"),
        (f"sparse top-1 score ({short})", f"sp_{short}_top1"),
        (f"sparse 1st−2nd margin ({short})", f"sp_{short}_margin"),
    ):
        lo, hi = tertiles([f[k][field] for k in keys])
        out += [
            (f"{name} low (< {lo:.2f})", [k for k in keys if f[k][field] < lo]),
            (f"{name} mid", [k for k in keys if lo <= f[k][field] < hi]),
            (f"{name} high (≥ {hi:.2f})", [k for k in keys if f[k][field] >= hi]),
        ]
    return out


def tags(r: dict, short: str) -> str:
    t = [f"{r['words']}w"]
    t += [name for name in ("ident", "partial", "typo", "verbatim") if r[name]]
    t.append(f"idf {r['idf_mean']:.1f}/{r['idf_max']:.1f}")
    t.append(f"sp {r[f'sp_{short}_top1']:.1f} Δ{r[f'sp_{short}_margin']:.1f}")
    return ", ".join(t)


def rank(rec: dict) -> str:
    return str(rec.get("rank") or "-")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--half", choices=("dev", "test", "all"), default="dev")
    args = parser.parse_args()
    half = None if args.half == "all" else args.half
    labels, feats = labels_all(), features()
    lines = [
        f"# Experiment A: hybrid − dense on docs queries, by query-time feature ({args.half} half)",
        "",
        (
            "Real queries typed on docs pages, answerable. Δ = hybrid − dense, paired 95% bootstrap CI; `*` = CI excludes 0. "
            "W/L = queries where hybrid's MRR@5 is higher / lower. Feature tertiles are cut on these queries. "
            "Tags: words, ident, partial (a word cut short), typo, verbatim (query in a title or heading), "
            "mean/max IDF, sparse top-1 score and 1st−2nd page margin."
        ),
        "",
    ]
    for short, (dpath, hpath) in pairs().items():
        dense, hybrid = load(dpath, labels, False), load(hpath, labels, False)
        keys = [k for k in answerable_keys(dense, ("real",), half=half) if k[2] == "documentation"]
        lines += [
            f"## {short}: `{Path(dpath).stem}` vs `{Path(hpath).stem}`",
            "",
            "| Bucket | n | dense MRR | hybrid MRR | Δ MRR [CI] | Δ nDCG@10 [CI] | W/L |",
            "|---|---|---|---|---|---|---|",
        ]
        for label, ks in buckets(feats, keys, short):
            if not ks:
                continue
            w = sum(hybrid[k]["rr"] > dense[k]["rr"] for k in ks)
            loss = sum(hybrid[k]["rr"] < dense[k]["rr"] for k in ks)
            lines.append(
                f"| {label} | {len(ks)} | {mean(dense, ks, 'rr'):.3f} | {mean(hybrid, ks, 'rr'):.3f} | "
                f"{fmt(paired(dense, hybrid, ks, 'rr', False))} | {fmt(paired(dense, hybrid, ks, 'ndcg10', False))} | "
                f"{w}/{loss} |"
            )
        delta = {k: (hybrid[k]["rr"] - dense[k]["rr"], hybrid[k]["ndcg10"] - dense[k]["ndcg10"]) for k in keys}
        ordered = sorted(keys, key=lambda k: delta[k])
        for title, chosen in (("wins most", ordered[::-1][:SHOWN]), ("loses most", ordered[:SHOWN])):
            chosen = [k for k in chosen if delta[k] != (0.0, 0.0)]
            lines += [
                "",
                f"### {short}: where hybrid {title}",
                "",
                "| Query | rank dense → hybrid | Δ MRR | Δ nDCG@10 | relevant | dense top 3 | hybrid top 3 | tags |",
                "|---|---|---|---|---|---|---|---|",
            ]
            for k in chosen:
                d, h = dense[k], hybrid[k]
                lines.append(
                    f"| `{k[1]}` | {rank(d)} → {rank(h)} | {delta[k][0]:+.2f} | {delta[k][1]:+.2f} | "
                    f"{'<br>'.join(d['relevant'][:3])} | {'<br>'.join(d['pages'][:3])} | {'<br>'.join(h['pages'][:3])} | "
                    f"{tags(feats[k], short)} |"
                )
        lines.append("")
    path = OUT / f"explore-{args.half}.md"
    path.write_text("\n".join(lines) + "\n")
    print("\n".join(line for line in lines if not line.startswith("| `")))


if __name__ == "__main__":
    main()
