"""Wave 6: score the chosen two-stage pipelines and the old search on the held-out TEST half, once.

    uv run wave6_report.py --out results/wave6

Pipelines (from `results/wave5/pipelines.json`, top 3 plus `wave6_extra`):

1. sent-T2-F1  2. sent-T1-F1  3. sent-T2-F3  4. c240-T2-F2

Typing stage: the wave 6 test-half typing runs (`results/wave6/w6t-*`), switched
by prefix length exactly as in wave 5 (`wave5_report.switch`). Final stage: the
Step 1 and wave 1 full-query runs (they cover both halves), routed by section
for F3 (`wave5_report.route`). Old search: `results/baseline-old-prB-typing.jsonl`
and `results/step1-baseline.jsonl`. The same code scores the dev half (wave 3
typing runs `results/wave3/w3t-*`, same names) so dev and test sit side by side.
Nothing is chosen here: the pipelines, thresholds and configs were fixed on dev.
"""

import argparse
import json
import statistics
from pathlib import Path

from compare import key as full_key
from compare import scored, value
from labels import by_query, write_jsonl
from metrics import answerable, split_of
from stats import mean_ci, paired_diff_ci
from wave5_report import route, switch

LABELS = ["data/real.labeled.jsonl", "data/real2.labeled.jsonl", "data/offsection.labeled.jsonl"]
BUCKETS = (("1-3", 1, 3), ("4-6", 4, 6), ("7+", 7, 10_000))
TYPING_DIR = {"dev": ("results/wave3", "w3t"), "test": ("results/wave6", "w6t")}
TYPING_RUNS = {
    "sent-dense": "sent-nano-dense-100",
    "sent-hybrid": "sent-nano-rrf10-50",
    "c240-dense": "c240-nano-dense-100",
    "c240-hybrid": "c240-nano-rrf10-100-b0.2",
}
FULL = {
    "sent-nano-dense": "results/step1-sent-dense-nano.jsonl",
    "sent-nano-hybrid": "results/wave1/step1w1-sent-nano-rrf10-50.jsonl",
    "c240-nano-dense": "results/step1-c240-dense-nano.jsonl",
    "c240-nano-hybrid": "results/wave1/boostcheck/step1w1chk-c240-nano-rrf10-100-b0.2.jsonl",
    "sent-stella-dense": "results/step1-sent-dense-stella.jsonl",
    "sent-stella-hybrid": "results/wave1/step1w1-sent-stella-rrf10w12-50.jsonl",
    "c240-stella-hybrid": "results/wave1/step1w1-c240-stella-dbsfw21-50.jsonl",
}
PIPELINES = ("sent-T2-F1", "sent-T1-F1", "sent-T2-F3", "c240-T2-F2")
OLD = "old search"


def tkey(r: dict) -> tuple:
    return r["set"], r["query"], r.get("full"), r.get("section"), r.get("partition")


def load_typing(path: str, labels, half: str) -> dict:
    return {tkey(r): r for r in scored(path, labels) if split_of(r.get("full") or r["query"]) == half}


def load_full(path: str, labels) -> dict:
    return {full_key(r): r for r in scored(path, labels) if r["set"] in ("real", "offsection")}


def mean(results: dict, keys: list, field: str) -> float:
    return statistics.fmean(value(results.get(k), field) for k in keys) if keys else float("nan")


def fmt_ci(d: float, lo: float, hi: float) -> str:
    return f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]{'*' if lo > 0 or hi < 0 else ''}"


def ci(a: dict, b: dict, keys: list, field: str) -> str:
    keys = [k for k in keys if k in a and k in b]
    return fmt_ci(*paired_diff_ci([value(a[k], field) for k in keys], [value(b[k], field) for k in keys]))


def stab(typing_full: dict, final: dict, keys: list) -> dict:
    """Per query key: (top-5 overlap, same top-1)."""
    out = {}
    for k in keys:
        a, b = typing_full.get(k), final.get(k)
        if not a or not b or "error" in a or "error" in b or not a["pages"] or not b["pages"]:
            continue
        out[k] = (len(set(a["pages"][:5]) & set(b["pages"][:5])) / 5, float(a["pages"][0] == b["pages"][0]))
    return out


def build(half: str, labels) -> dict:
    """Every pipeline and the old search, assembled per query for one half."""
    d, prefix = TYPING_DIR[half]
    t = {name: load_typing(f"{d}/{prefix}-{stem}.jsonl", labels, half) for name, stem in TYPING_RUNS.items()}
    f = {name: load_full(path, labels) for name, path in FULL.items()}
    sent_t2 = switch(t["sent-dense"], t["sent-hybrid"], 9)
    c240_t2 = switch(t["c240-dense"], t["c240-hybrid"], 7)

    def full_switch(dense: dict, hybrid: dict, thr: int) -> dict:
        return {k: (hybrid.get(k, r) if len(k[1]) >= thr else r) for k, r in dense.items()}

    sent_t2_full = full_switch(f["sent-nano-dense"], f["sent-nano-hybrid"], 9)
    c240_t2_full = full_switch(f["c240-nano-dense"], f["c240-nano-hybrid"], 7)
    sent_f3 = route(f["sent-stella-dense"], f["sent-stella-hybrid"])
    systems = {
        "sent-T2-F1": (sent_t2, f["sent-stella-dense"], sent_t2_full),
        "sent-T1-F1": (t["sent-dense"], f["sent-stella-dense"], f["sent-nano-dense"]),
        "sent-T2-F3": (sent_t2, sent_f3, sent_t2_full),
        "c240-T2-F2": (c240_t2, f["c240-stella-hybrid"], c240_t2_full),
        OLD: (
            load_typing("results/baseline-old-prB-typing.jsonl", labels, half),
            load_full("results/step1-baseline.jsonl", labels),
            None,
        ),
    }
    any_t = t["sent-dense"]
    any_f = f["sent-stella-dense"]
    tkeys = {
        s: sorted(k for k, r in any_t.items() if k[0] == s and answerable(r))
        for s in ("real:typing", "offsection:typing")
    }
    keys = {
        "real:typing": tkeys["real:typing"],
        "offsection:typing": tkeys["offsection:typing"],
        **{f"real:typing {b}": [k for k in tkeys["real:typing"] if lo <= len(k[1]) <= hi] for b, lo, hi in BUCKETS},
        **{
            f"offsection:typing {b}": [k for k in tkeys["offsection:typing"] if lo <= len(k[1]) <= hi]
            for b, lo, hi in BUCKETS
        },
        "real": sorted(k for k, r in any_f.items() if k[0] == "real" and split_of(k[1]) == half and answerable(r)),
        "offsection": sorted(
            k for k, r in any_f.items() if k[0] == "offsection" and split_of(k[1]) == half and answerable(r)
        ),
        "stab real": sorted(k for k in any_f if k[0] == "real" and split_of(k[1]) == half),
        "stab offsection": sorted(k for k in any_f if k[0] == "offsection" and split_of(k[1]) == half),
    }
    keys["real non-docs"] = [k for k in keys["real"] if (k[2] or "") != "documentation"]
    return {"systems": systems, "keys": keys}


def metrics(h: dict) -> dict:
    """name -> metric -> value, for one half."""
    out = {}
    K = h["keys"]
    for name, (ty, fi, tf) in h["systems"].items():
        m = {}
        for s in ("real:typing", "offsection:typing"):
            for f in ("rr", "hit5"):
                m[f"{s} {f}"] = mean(ty, K[s], f)
            for b, _, _ in BUCKETS:
                m[f"{s} {b} rr"] = mean(ty, K[f"{s} {b}"], "rr")
        for s in ("real", "offsection"):
            for f in ("rr", "hit5", "ndcg5"):
                m[f"{s} {f}"] = mean(fi, K[s], f)
        if tf is not None:
            for s in ("real", "offsection"):
                st = stab(tf, fi, K[f"stab {s}"])
                m[f"stab {s} overlap5"] = statistics.fmean(v[0] for v in st.values())
                m[f"stab {s} top1"] = statistics.fmean(v[1] for v in st.values())
                m[f"stab {s} n"] = len(st)
        out[name] = m
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="results/wave6")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    labels = by_query(LABELS)
    halves = {h: build(h, labels) for h in ("dev", "test")}
    mets = {h: metrics(halves[h]) for h in halves}
    test = halves["test"]
    S, K = test["systems"], test["keys"]
    names = [*PIPELINES, OLD]
    L: list[str] = []

    L += ["## Test-half counts", ""]
    L += [f"- {k}: {len(v)}" for k, v in K.items()]

    # ---- Main table (test).
    L += ["", "## Test half: pipelines and the old search (means, with 95% bootstrap CI of the mean)", ""]
    cols = [
        ("real:typing rr", "typing real MRR"),
        ("real:typing hit5", "typing real hit@5"),
        ("offsection:typing rr", "typing off MRR"),
        ("offsection:typing hit5", "typing off hit@5"),
        ("real rr", "final real MRR"),
        ("real hit5", "final real hit@5"),
        ("real ndcg5", "final real nDCG@5"),
        ("offsection rr", "final off MRR"),
        ("offsection hit5", "final off hit@5"),
    ]
    L += ["| System | " + " | ".join(c[1] for c in cols) + " |", "|---|" + "---|" * len(cols)]
    for n in names:
        L.append("| " + n + " | " + " | ".join(f"{mets['test'][n][c]:.3f}" for c, _ in cols) + " |")

    L += ["", "Mean CIs (test):", ""]
    L += ["| System | typing real MRR | typing off MRR | final real MRR | final off MRR |", "|---|---|---|---|---|"]
    for n in names:
        ty, fi, _ = S[n]
        cells = []
        for res, s in ((ty, "real:typing"), (ty, "offsection:typing"), (fi, "real"), (fi, "offsection")):
            m, lo, hi = mean_ci([value(res.get(k), "rr") for k in K[s]])
            cells.append(f"{m:.3f} [{lo:.3f}, {hi:.3f}]")
        L.append(f"| {n} | " + " | ".join(cells) + " |")

    # ---- Length buckets.
    L += ["", "## Typing MRR by prefix length (test)", ""]
    L += ["| System | real 1-3 | real 4-6 | real 7+ | off 1-3 | off 4-6 | off 7+ |", "|---|---|---|---|---|---|---|"]
    for n in names:
        cells = [
            f"{mets['test'][n][f'{s} {b} rr']:.3f}" for s in ("real:typing", "offsection:typing") for b, _, _ in BUCKETS
        ]
        L.append(f"| {n} | " + " | ".join(cells) + " |")
    L += [
        "",
        "Bucket sizes (test): "
        + ", ".join(
            f"{s} {b} {len(K[f'{s} {b}'])}" for s in ("real:typing", "offsection:typing") for b, _, _ in BUCKETS
        ),
    ]

    # ---- Paired CIs vs old search.
    L += ["", "## Paired 95% CIs vs the old search (test, pipeline − old)", ""]
    head = [
        "typing real MRR",
        "typing real hit@5",
        "typing real 1-3",
        "typing real 4-6",
        "typing real 7+",
        "typing off MRR",
        "typing off hit@5",
        "final real MRR",
        "final real hit@5",
        "final real nDCG@5",
        "final off MRR",
        "final off hit@5",
    ]
    L += ["| Pipeline | " + " | ".join(head) + " |", "|---|" + "---|" * len(head)]
    ot, of, _ = S[OLD]
    for n in PIPELINES:
        ty, fi, _ = S[n]
        cells = [ci(ot, ty, K["real:typing"], f) for f in ("rr", "hit5")]
        cells += [ci(ot, ty, K[f"real:typing {b}"], "rr") for b, _, _ in BUCKETS]
        cells += [ci(ot, ty, K["offsection:typing"], f) for f in ("rr", "hit5")]
        cells += [ci(of, fi, K["real"], f) for f in ("rr", "hit5", "ndcg5")]
        cells += [ci(of, fi, K["offsection"], f) for f in ("rr", "hit5")]
        L.append(f"| {n} | " + " | ".join(cells) + " |")

    # ---- Between pipelines.
    L += ["", "## Paired 95% CIs between pipelines (test, B − A)", ""]
    head = [
        "typing real MRR",
        "typing off MRR",
        "final real MRR",
        "final real hit@5",
        "final off MRR",
        "same top-1 real",
        "top-5 overlap real",
        "same top-1 off",
        "top-5 overlap off",
    ]
    L += ["| A | B | " + " | ".join(head) + " |", "|---|---|" + "---|" * len(head)]
    for a, b in (
        ("sent-T2-F1", "sent-T1-F1"),
        ("c240-T2-F2", "sent-T1-F1"),
        ("sent-T2-F1", "sent-T2-F3"),
        ("sent-T1-F1", "sent-T2-F3"),
    ):
        (ta, fa, sa), (tb, fb, sb) = S[a], S[b]
        cells = [ci(ta, tb, K["real:typing"], "rr"), ci(ta, tb, K["offsection:typing"], "rr")]
        cells += [ci(fa, fb, K["real"], f) for f in ("rr", "hit5")]
        cells.append(ci(fa, fb, K["offsection"], "rr"))
        for s in ("real", "offsection"):
            xa, xb = stab(sa, fa, K[f"stab {s}"]), stab(sb, fb, K[f"stab {s}"])
            common = sorted(xa.keys() & xb.keys())
            for idx in (1, 0):
                cells.append(fmt_ci(*paired_diff_ci([xa[k][idx] for k in common], [xb[k][idx] for k in common])))
        L.append(f"| {a} | {b} | " + " | ".join(cells) + " |")

    # ---- Stability.
    L += ["", "## Switch stability (typing stage on the full text → final stage), test vs dev", ""]
    L += [
        "| Pipeline | top-5 overlap real (test / dev) | same top-1 real | top-5 overlap off | same top-1 off | n real / off (test) |",
        "|---|---|---|---|---|---|",
    ]
    for n in PIPELINES:
        t, d = mets["test"][n], mets["dev"][n]
        cells = [
            f"{t[f'stab {s} {f}']:.2f} / {d[f'stab {s} {f}']:.2f}"
            for s in ("real", "offsection")
            for f in ("overlap5", "top1")
        ]
        cells.append(f"{t['stab real n']} / {t['stab offsection n']}")
        L.append(f"| {n} | " + " | ".join(cells) + " |")

    # ---- Dev vs test.
    L += ["", "## Dev vs test (same code, same labels)", ""]
    cols2 = [
        ("real:typing rr", "typing real MRR"),
        ("offsection:typing rr", "typing off MRR"),
        ("real rr", "final real MRR"),
        ("real hit5", "final real hit@5"),
        ("real ndcg5", "final real nDCG@5"),
        ("offsection rr", "final off MRR"),
    ]
    L += ["| System | " + " | ".join(f"{c[1]} dev → test (Δ)" for c in cols2) + " |", "|---|" + "---|" * len(cols2)]
    for n in names:
        cells = []
        for c, _ in cols2:
            dv, tv = mets["dev"][n][c], mets["test"][n][c]
            cells.append(f"{dv:.3f} → {tv:.3f} ({tv - dv:+.3f})")
        L.append(f"| {n} | " + " | ".join(cells) + " |")
    L += ["", "Gain over the old search, dev vs test:", ""]
    L += ["| Pipeline | " + " | ".join(f"{c[1]} Δ dev / test" for c in cols2) + " |", "|---|" + "---|" * len(cols2)]
    for n in PIPELINES:
        cells = []
        for c, _ in cols2:
            gd = mets["dev"][n][c] - mets["dev"][OLD][c]
            gt = mets["test"][n][c] - mets["test"][OLD][c]
            cells.append(f"{gd:+.3f} / {gt:+.3f}")
        L.append(f"| {n} | " + " | ".join(cells) + " |")
    L += [
        "",
        "Dev counts: "
        + ", ".join(f"{k} {len(v)}" for k, v in halves["dev"]["keys"].items() if " " not in k or k.startswith("stab")),
    ]

    # ---- Per-query files (test).
    stab_rows = []
    for n in names:
        ty, fi, tf = S[n]
        slug = n.replace(" ", "-")
        write_jsonl(out / f"typing-{slug}.jsonl", [ty[k] for k in K["real:typing"] + K["offsection:typing"] if k in ty])
        write_jsonl(out / f"final-{slug}.jsonl", [fi[k] for k in K["stab real"] + K["stab offsection"] if k in fi])
        if tf is not None:
            for s in ("real", "offsection"):
                for k, (ov, same) in stab(tf, fi, K[f"stab {s}"]).items():
                    stab_rows.append(
                        {
                            "pipeline": n,
                            "set": k[0],
                            "query": k[1],
                            "section": k[2],
                            "partition": k[3],
                            "overlap5": ov,
                            "same_top1": bool(same),
                        }
                    )
    write_jsonl(out / "stability.jsonl", stab_rows)
    (out / "metrics.json").write_text(json.dumps(mets, indent=1) + "\n")
    (out / "tables.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
