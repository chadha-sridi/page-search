"""Wave 5: score two-stage pipelines (fast model per keystroke, Stella on pause or submit), offline.

    uv run wave5_report.py --out results/wave5

Every pipeline is assembled per query from runs that already exist, so no
query is sent anywhere:

- Typing stage (dev half of `data/typing.jsonl`, from `results/wave3/w3t-*`):
  T1 Nano dense; T2 Nano dense below a prefix length threshold and the
  collection's best wave 3 Nano hybrid from it on (threshold 5, 7 or 9,
  chosen on real:typing dev MRR).
- Final stage (full real and offsection queries, from Step 1 and wave 1):
  F1 Stella dense; F2 the collection's best wave 1 Stella hybrid (real dev
  MRR, current labels); F3 Stella dense when the query was typed in the
  `documentation` section, the F2 hybrid otherwise (F3r, the reverse, as a check).
- Switch stability: for each full query, the typing stage's full-query run
  (Step 1 Nano dense, or the wave 1 full-query run of the T2 hybrid) against
  the final stage's pages: top-5 overlap and same top-1 page.

Writes `tables.md`, `pipelines.json` and the assembled per-query results
(`typing-*.jsonl`, `final-*.jsonl`, `stability.jsonl`) to `--out`.
"""

import argparse
import itertools
import json
import statistics
from pathlib import Path

from compare import key as full_key
from compare import scored, value
from labels import by_query, write_jsonl
from metrics import answerable, split_of
from stats import paired_diff_ci

LABELS = ["data/real.labeled.jsonl", "data/real2.labeled.jsonl", "data/offsection.labeled.jsonl"]
COLLS = {"sent": "bench_stella_sentences", "c240": "bench_stella_chunks_240", "c450": "bench_stella_chunks_450"}
THRESHOLDS = (5, 7, 9)
BUCKETS = (("1-3", 1, 3), ("4-6", 4, 6), ("7+", 7, 10_000))

# The typing hybrid of each collection: wave 3 best.json's best Nano hybrid, its typing run and its
# full-query run (for switch stability), with its grid.py config.
TYPING_HYBRID = {
    "sent": (
        "rrf:10:50::1",
        "results/wave3/w3t-sent-nano-rrf10-50.jsonl",
        "results/wave1/step1w1-sent-nano-rrf10-50.jsonl",
    ),
    "c240": (
        "rrf:10:100::0.2",
        "results/wave3/w3t-c240-nano-rrf10-100-b0.2.jsonl",
        "results/wave1/boostcheck/step1w1chk-c240-nano-rrf10-100-b0.2.jsonl",
    ),
    "c450": (
        "dbsf::200:2,1:1",
        "results/wave3/w3t-c450-nano-dbsfw21-200.jsonl",
        "results/wave1/step1w1-c450-nano-dbsfw21-200.jsonl",
    ),
}
# Other wave 3 Nano hybrids, to check the switch isn't sensitive to which hybrid is used.
OTHER_HYBRIDS = {
    "sent": ["w3t-sent-nano-rrf10-200", "w3t-sent-nano-rrf10w12-50"],
    "c240": ["w3t-c240-nano-dbsf-100-b2", "w3t-c240-nano-rrf10w12-200"],
    "c450": ["w3t-c450-nano-dbsf-100-b2", "w3t-c450-nano-dbsf-50"],
}
# The final-stage hybrid of each collection: wave 1 best.json's best Stella config.
FINAL_HYBRID = {
    "sent": ("rrf:10:50:1,2:1", "results/wave1/step1w1-sent-stella-rrf10w12-50.jsonl"),
    "c240": ("dbsf::50:2,1:1", "results/wave1/step1w1-c240-stella-dbsfw21-50.jsonl"),
    "c450": ("dbsf::50:2,1:1", "results/wave1/step1w1-c450-stella-dbsfw21-50.jsonl"),
}
DENSE = "dense::100::1"


def tkey(r: dict) -> tuple:
    return r["set"], r["query"], r.get("full"), r.get("section"), r.get("partition")


def load_typing(path: str, labels) -> dict:
    return {tkey(r): r for r in scored(path, labels) if split_of(r.get("full") or r["query"]) == "dev"}


def load_full(path: str, labels) -> dict:
    return {full_key(r): r for r in scored(path, labels) if r["set"] in ("real", "offsection")}


def mean(results: dict, keys: list, field: str) -> float:
    return statistics.fmean(value(results.get(k), field) for k in keys) if keys else float("nan")


def ci(a: dict, b: dict, keys: list, field: str) -> str:
    keys = [k for k in keys if k in a and k in b]
    d, lo, hi = paired_diff_ci([value(a[k], field) for k in keys], [value(b[k], field) for k in keys])
    return f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]{'*' if lo > 0 or hi < 0 else ''}"


def ci_values(xs: list[float], ys: list[float]) -> str:
    d, lo, hi = paired_diff_ci(xs, ys)
    return f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]{'*' if lo > 0 or hi < 0 else ''}"


def switch(dense: dict, hybrid: dict, threshold: int) -> dict:
    """Nano dense for prefixes shorter than `threshold` characters, the hybrid from then on."""
    return {k: (hybrid.get(k, r) if len(k[1]) >= threshold else r) for k, r in dense.items()}


def route(dense: dict, hybrid: dict, reverse: bool = False) -> dict:
    """Dense for queries typed in the documentation section, hybrid elsewhere (or the reverse)."""
    out = {}
    for k, r in dense.items():
        in_docs = (k[2] or "") == "documentation"
        out[k] = r if in_docs != reverse else hybrid.get(k, r)
    return out


def stability(typing_full: dict, final: dict, keys: list) -> tuple[list[float], list[float]]:
    """Per query: |top 5 ∩ top 5| / 5, and 1 if the top page is the same."""
    overlap, same = [], []
    for k in keys:
        a, b = typing_full.get(k), final.get(k)
        if not a or not b or "error" in a or "error" in b or not a["pages"] or not b["pages"]:
            continue
        overlap.append(len(set(a["pages"][:5]) & set(b["pages"][:5])) / 5)
        same.append(float(a["pages"][0] == b["pages"][0]))
    return overlap, same


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="results/wave5")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    labels = by_query(LABELS)
    lines: list[str] = []

    # ---- Baselines and key sets.
    base_typing = load_typing("results/baseline-old-prB-typing.jsonl", labels)
    base_full = load_full("results/step1-baseline.jsonl", labels)
    any_typing = load_typing("results/wave3/w3t-sent-nano-dense-100.jsonl", labels)
    tkeys = {
        s: sorted(k for k, r in any_typing.items() if k[0] == s and answerable(r))
        for s in ("real:typing", "offsection:typing")
    }
    bucket_keys = {b: [k for k in tkeys["real:typing"] if lo <= len(k[1]) <= hi] for b, lo, hi in BUCKETS}
    any_full = load_full("results/step1-sent-dense-stella.jsonl", labels)
    fkeys = {
        "real dev": sorted(
            k for k, r in any_full.items() if k[0] == "real" and split_of(k[1]) == "dev" and answerable(r)
        ),
        "off dev": sorted(
            k for k, r in any_full.items() if k[0] == "offsection" and split_of(k[1]) == "dev" and answerable(r)
        ),
        "off all": sorted(k for k, r in any_full.items() if k[0] == "offsection" and answerable(r)),
        "real all": sorted(k for k, r in any_full.items() if k[0] == "real" and answerable(r)),
    }
    # Stability over every dev query with pages, answerable or not.
    skeys = {
        "real dev": sorted(k for k in any_full if k[0] == "real" and split_of(k[1]) == "dev"),
        "off dev": sorted(k for k in any_full if k[0] == "offsection" and split_of(k[1]) == "dev"),
    }
    real_nondocs = [k for k in fkeys["real dev"] if (k[2] or "") != "documentation"]
    lines += [
        (
            "Dev half, answerable: real:typing "
            f"{len(tkeys['real:typing'])} prefix records, offsection:typing {len(tkeys['offsection:typing'])}; "
            f"real {len(fkeys['real dev'])} full queries ({len(real_nondocs)} typed outside `documentation`), "
            f"offsection {len(fkeys['off dev'])} dev / {len(fkeys['off all'])} whole set. "
            f"Stability over all dev queries with pages: real {len(skeys['real dev'])}, offsection {len(skeys['off dev'])}."
        ),
        "",
    ]

    # ---- Final-stage hybrid check: is wave 1's best Stella config still the best with the final labels?
    lines += ["## Final-stage Stella hybrid per collection (all wave 1 Stella runs, real dev MRR, final labels)", ""]
    lines += ["| Collection | top 3 Stella hybrids (real dev MRR / offsection whole-set MRR) |", "|---|---|"]
    for coll in COLLS:
        paths = sorted(Path("results/wave1").glob(f"step1w1-{coll}-stella-*.jsonl"))
        paths += sorted(Path("results/wave1/boostcheck").glob(f"step1w1chk-{coll}-stella-*.jsonl"))
        rows = []
        for p in paths:
            r = load_full(str(p), labels)
            rows.append((mean(r, fkeys["real dev"], "rr"), mean(r, fkeys["off all"], "rr"), p.stem))
        rows.sort(reverse=True)
        lines.append(f"| {coll} | " + "; ".join(f"{n} {a:.3f} / {b:.3f}" for a, b, n in rows[:3]) + " |")

    # ---- Stages.
    typing_stages: dict[str, dict] = {}  # name -> {"coll", "kind", "threshold", "results", "full"}
    final_stages: dict[str, dict] = {}
    threshold_rows = []
    for coll in COLLS:
        nano_dense = load_typing(f"results/wave3/w3t-{coll}-nano-dense-100.jsonl", labels)
        _hyb_cfg, hyb_typing_path, hyb_full_path = TYPING_HYBRID[coll]
        nano_hybrid = load_typing(hyb_typing_path, labels)
        dense_full = load_full(f"results/step1-{coll}-dense-nano.jsonl", labels)
        hybrid_full = load_full(hyb_full_path, labels)
        typing_stages[f"{coll}/T1"] = {
            "coll": coll,
            "kind": "T1",
            "threshold": None,
            "results": nano_dense,
            "full": dense_full,
        }
        best = None
        for t in THRESHOLDS:
            sw = switch(nano_dense, nano_hybrid, t)
            m = mean(sw, tkeys["real:typing"], "rr")
            threshold_rows.append((coll, Path(hyb_typing_path).stem, t, sw))
            if best is None or m > best[0] + 1e-9:
                best = (m, t, sw)
        _, t, sw = best
        full = {k: (hybrid_full.get(k, r) if len(k[1]) >= t else r) for k, r in dense_full.items()}
        typing_stages[f"{coll}/T2"] = {"coll": coll, "kind": "T2", "threshold": t, "results": sw, "full": full}
        for other in OTHER_HYBRIDS[coll]:
            o = load_typing(f"results/wave3/{other}.jsonl", labels)
            for t2 in THRESHOLDS:
                threshold_rows.append((coll, other, t2, switch(nano_dense, o, t2)))
        threshold_rows.append((coll, "nano dense only (T1)", None, nano_dense))
        threshold_rows.append((coll, Path(hyb_typing_path).stem + " only", None, nano_hybrid))

        stella_dense = load_full(f"results/step1-{coll}-dense-stella.jsonl", labels)
        _fin_cfg, fin_path = FINAL_HYBRID[coll]
        stella_hybrid = load_full(fin_path, labels)
        final_stages[f"{coll}/F1"] = {"coll": coll, "kind": "F1", "results": stella_dense}
        final_stages[f"{coll}/F2"] = {"coll": coll, "kind": "F2", "results": stella_hybrid}
        final_stages[f"{coll}/F3"] = {"coll": coll, "kind": "F3", "results": route(stella_dense, stella_hybrid)}
        final_stages[f"{coll}/F3r"] = {
            "coll": coll,
            "kind": "F3r",
            "results": route(stella_dense, stella_hybrid, reverse=True),
        }

    # ---- Threshold table.
    lines += ["", "## Typing switch: threshold and hybrid (real:typing / offsection:typing dev MRR)", ""]
    lines += [
        (
            "| Collection | Hybrid used from the threshold on | Threshold | real MRR | real hit@5 | off MRR | off hit@5 "
            "| real 1-3 | real 4-6 | real 7+ |"
        ),
        "|" + "---|" * 10,
    ]
    for coll, hyb, t, res in threshold_rows:
        cells = [coll, hyb, str(t) if t else "-"]
        cells += [f"{mean(res, tkeys['real:typing'], f):.3f}" for f in ("rr", "hit5")]
        cells += [f"{mean(res, tkeys['offsection:typing'], f):.3f}" for f in ("rr", "hit5")]
        cells += [f"{mean(res, bucket_keys[b], 'rr'):.3f}" for b, _, _ in BUCKETS]
        lines.append("| " + " | ".join(cells) + " |")

    # ---- Final-stage table (incl. the reverse routing check).
    lines += ["", "## Final stage (full queries, Stella)", ""]
    lines += [
        (
            "| Stage | real dev MRR | hit@5 | nDCG@5 | real dev non-docs MRR (n) | off dev MRR | off dev hit@5 "
            "| off whole MRR | off whole hit@5 | vs baseline real dev MRR | hit@5 | nDCG@5 | vs baseline off whole MRR |"
        ),
        "|" + "---|" * 13,
    ]
    lines.append(
        "| baseline (prod, old-prB) | "
        + " | ".join(
            [f"{mean(base_full, fkeys['real dev'], f):.3f}" for f in ("rr", "hit5", "ndcg5")]
            + [f"{mean(base_full, real_nondocs, 'rr'):.3f} ({len(real_nondocs)})"]
            + [f"{mean(base_full, fkeys['off dev'], f):.3f}" for f in ("rr", "hit5")]
            + [f"{mean(base_full, fkeys['off all'], f):.3f}" for f in ("rr", "hit5")]
            + ["-"] * 4
        )
        + " |"
    )
    for name, st in final_stages.items():
        r = st["results"]
        cells = [name]
        cells += [f"{mean(r, fkeys['real dev'], f):.3f}" for f in ("rr", "hit5", "ndcg5")]
        cells.append(f"{mean(r, real_nondocs, 'rr'):.3f}")
        cells += [f"{mean(r, fkeys['off dev'], f):.3f}" for f in ("rr", "hit5")]
        cells += [f"{mean(r, fkeys['off all'], f):.3f}" for f in ("rr", "hit5")]
        cells += [ci(base_full, r, fkeys["real dev"], f) for f in ("rr", "hit5", "ndcg5")]
        cells.append(ci(base_full, r, fkeys["off all"], "rr"))
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "Paired: F3 − F1 and F2 − F1 per collection (real dev MRR; offsection whole-set MRR).", ""]
    lines += [
        "| Collection | F2 − F1 real | F3 − F1 real | F2 − F1 off | F3 − F1 off | F3 − F2 real |",
        "|---|---|---|---|---|---|",
    ]
    for coll in COLLS:
        f1, f2, f3 = (final_stages[f"{coll}/{k}"]["results"] for k in ("F1", "F2", "F3"))
        lines.append(
            f"| {coll} | {ci(f1, f2, fkeys['real dev'], 'rr')} | {ci(f1, f3, fkeys['real dev'], 'rr')} "
            f"| {ci(f1, f2, fkeys['off all'], 'rr')} | {ci(f1, f3, fkeys['off all'], 'rr')} "
            f"| {ci(f2, f3, fkeys['real dev'], 'rr')} |"
        )

    # ---- Pipelines.
    pipelines = []
    stab_records = []
    for coll in COLLS:
        for tk, fk in itertools.product(("T1", "T2"), ("F1", "F2", "F3")):
            ts, fs = typing_stages[f"{coll}/{tk}"], final_stages[f"{coll}/{fk}"]
            p = {"name": f"{coll}-{tk}-{fk}", "coll": coll, "typing": tk, "final": fk}
            tr, fr = ts["results"], fs["results"]
            p["threshold"] = ts["threshold"]
            p["typing_real_mrr"] = mean(tr, tkeys["real:typing"], "rr")
            p["typing_real_hit5"] = mean(tr, tkeys["real:typing"], "hit5")
            p["typing_off_mrr"] = mean(tr, tkeys["offsection:typing"], "rr")
            p["typing_off_hit5"] = mean(tr, tkeys["offsection:typing"], "hit5")
            for b, _, _ in BUCKETS:
                p[f"typing_{b}"] = mean(tr, bucket_keys[b], "rr")
            p["final_real_mrr"] = mean(fr, fkeys["real dev"], "rr")
            p["final_real_hit5"] = mean(fr, fkeys["real dev"], "hit5")
            p["final_real_ndcg5"] = mean(fr, fkeys["real dev"], "ndcg5")
            p["final_off_dev_mrr"] = mean(fr, fkeys["off dev"], "rr")
            p["final_off_all_mrr"] = mean(fr, fkeys["off all"], "rr")
            p["final_off_all_hit5"] = mean(fr, fkeys["off all"], "hit5")
            for s in ("real dev", "off dev"):
                ov, same = stability(ts["full"], fr, skeys[s])
                tag = s.replace(" ", "_")
                p[f"stab_{tag}_overlap5"] = statistics.fmean(ov)
                p[f"stab_{tag}_top1"] = statistics.fmean(same)
                p[f"stab_{tag}_n"] = len(ov)
            for k in skeys["real dev"] + skeys["off dev"]:
                a, b = ts["full"].get(k), fr.get(k)
                if a and b and "error" not in a and "error" not in b and a["pages"] and b["pages"]:
                    stab_records.append(
                        {
                            "pipeline": p["name"],
                            "set": k[0],
                            "query": k[1],
                            "section": k[2],
                            "partition": k[3],
                            "overlap5": len(set(a["pages"][:5]) & set(b["pages"][:5])) / 5,
                            "same_top1": a["pages"][0] == b["pages"][0],
                        }
                    )
            p["_t"], p["_f"], p["_tfull"] = tr, fr, ts["full"]
            pipelines.append(p)

    # Ranking rule, fixed before looking: real final dev MRR, then real typing dev MRR, then offsection
    # whole-set final MRR, then real dev top-1 stability.
    pipelines.sort(
        key=lambda p: (
            -round(p["final_real_mrr"], 3),
            -round(p["typing_real_mrr"], 3),
            -round(p["final_off_all_mrr"], 3),
            -round(p["stab_real_dev_top1"], 3),
        )
    )
    lines += ["", "## Pipelines (dev half), ranked", ""]
    head = [
        "#",
        "Pipeline",
        "thr",
        "typing real MRR",
        "hit@5",
        "1-3",
        "4-6",
        "7+",
        "typing off MRR",
        "hit@5",
        "final real MRR",
        "hit@5",
        "nDCG@5",
        "final off dev MRR",
        "off whole MRR",
        "off whole hit@5",
        "top-5 overlap real",
        "same top-1 real",
        "top-5 overlap off",
        "same top-1 off",
    ]
    lines += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for i, p in enumerate(pipelines, 1):
        cells = [str(i), p["name"], str(p["threshold"] or "-")]
        cells += [
            f"{p[f]:.3f}" for f in ("typing_real_mrr", "typing_real_hit5", "typing_1-3", "typing_4-6", "typing_7+")
        ]
        cells += [f"{p[f]:.3f}" for f in ("typing_off_mrr", "typing_off_hit5")]
        cells += [f"{p[f]:.3f}" for f in ("final_real_mrr", "final_real_hit5", "final_real_ndcg5")]
        cells += [f"{p[f]:.3f}" for f in ("final_off_dev_mrr", "final_off_all_mrr", "final_off_all_hit5")]
        cells += [
            f"{p[f]:.2f}"
            for f in ("stab_real_dev_overlap5", "stab_real_dev_top1", "stab_off_dev_overlap5", "stab_off_dev_top1")
        ]
        lines.append("| " + " | ".join(cells) + " |")

    # Baseline CIs per pipeline (both stages).
    lines += ["", "## Paired 95% CIs vs the old search (baseline), per pipeline", ""]
    lines += [
        (
            "| Pipeline | typing real MRR Δ | typing real hit@5 Δ | typing off MRR Δ | final real MRR Δ | final real hit@5 Δ "
            "| final real nDCG@5 Δ | final off whole MRR Δ |"
        ),
        "|" + "---|" * 8,
    ]
    for p in pipelines:
        cells = [p["name"]]
        cells += [ci(base_typing, p["_t"], tkeys["real:typing"], f) for f in ("rr", "hit5")]
        cells.append(ci(base_typing, p["_t"], tkeys["offsection:typing"], "rr"))
        cells += [ci(base_full, p["_f"], fkeys["real dev"], f) for f in ("rr", "hit5", "ndcg5")]
        cells.append(ci(base_full, p["_f"], fkeys["off all"], "rr"))
        lines.append("| " + " | ".join(cells) + " |")

    # Between the top pipelines and the next ones.
    lines += ["", "## Paired 95% CIs between pipelines (B − A)", ""]
    lines += [
        (
            "| A | B | typing real MRR | typing off MRR | final real MRR | final real hit@5 | final off whole MRR "
            "| same top-1 real | top-5 overlap real |"
        ),
        "|" + "---|" * 9,
    ]
    top = pipelines[:6]
    pairs = [(top[0], q) for q in top[1:]] + [(top[1], top[2])]
    by_name = {p["name"]: p for p in pipelines}
    for extra in (("sent-T1-F1", "c240-T1-F3"), ("sent-T1-F1", "c450-T1-F3"), ("sent-T1-F1", "sent-T2-F1")):
        pairs.append((by_name[extra[0]], by_name[extra[1]]))
    for a, b in pairs:
        cells = [a["name"], b["name"]]
        cells.append(ci(a["_t"], b["_t"], tkeys["real:typing"], "rr"))
        cells.append(ci(a["_t"], b["_t"], tkeys["offsection:typing"], "rr"))
        cells += [ci(a["_f"], b["_f"], fkeys["real dev"], f) for f in ("rr", "hit5")]
        cells.append(ci(a["_f"], b["_f"], fkeys["off all"], "rr"))
        for f in ("top1", "overlap5"):
            xs, ys = [], []
            for k in skeys["real dev"]:
                sa = stability(a["_tfull"], a["_f"], [k])
                sb = stability(b["_tfull"], b["_f"], [k])
                if sa[0] and sb[0]:
                    idx = 1 if f == "top1" else 0
                    xs.append(sa[idx][0])
                    ys.append(sb[idx][0])
            cells.append(ci_values(xs, ys))
        lines.append("| " + " | ".join(cells) + " |")

    # ---- Write assembled per-query results.
    for name, st in typing_stages.items():
        coll, kind = name.split("/")
        write_jsonl(out / f"typing-{coll}-{kind}.jsonl", list(st["results"].values()))
        write_jsonl(out / f"typing-full-{coll}-{kind}.jsonl", list(st["full"].values()))
    for name, st in final_stages.items():
        coll, kind = name.split("/")
        write_jsonl(out / f"final-{coll}-{kind}.jsonl", list(st["results"].values()))
    write_jsonl(out / "stability.jsonl", stab_records)

    # ---- pipelines.json
    def typing_spec(p: dict) -> dict:
        spec = {"kind": p["typing"], "model": "nano", "dev_typing_set": "data/typing.jsonl"}
        if p["typing"] == "T1":
            spec |= {"grid_config": DENSE, "rule": "Nano dense on every prefix"}
        else:
            spec |= {
                "threshold_chars": p["threshold"],
                "below_threshold": {"grid_config": DENSE},
                "from_threshold": {"grid_config": TYPING_HYBRID[p["coll"]][0]},
                "rule": f"len(prefix) < {p['threshold']}: Nano dense; else Nano hybrid",
            }
        return spec

    def final_spec(p: dict) -> dict:
        hyb = FINAL_HYBRID[p["coll"]][0]
        spec = {"kind": p["final"], "model": "stella"}
        if p["final"] == "F1":
            spec |= {"grid_config": DENSE, "rule": "Stella dense"}
        elif p["final"] == "F2":
            spec |= {"grid_config": hyb, "rule": "Stella hybrid"}
        else:
            spec |= {
                "routing": "section",
                "section_documentation": {"grid_config": DENSE},
                "other_sections": {"grid_config": hyb},
                "rule": "query's section == 'documentation': Stella dense; else Stella hybrid",
            }
        return spec

    keep = ("typing_real_mrr", "typing_off_mrr", "final_real_mrr", "final_real_hit5", "final_real_ndcg5")
    keep += ("final_off_dev_mrr", "final_off_all_mrr", "stab_real_dev_overlap5", "stab_real_dev_top1")
    keep += ("stab_off_dev_overlap5", "stab_off_dev_top1")
    doc = {
        "rule": (
            "rank by real final dev MRR, then real typing dev MRR, then offsection whole-set final MRR, "
            "then real dev same-top-1 stability (each rounded to 3 decimals)"
        ),
        "grid_config_format": "fusion:k:limit:weights:boost_scale for grid.py run --config (model per stage)",
        "top3": [p["name"] for p in pipelines[:3]],
        "wave6_extra": {
            "name": next(p["name"] for p in pipelines if p["coll"] != "sent"),
            "why": (
                "the rule's top 3 are all on sentences and differ only within noise; the best chunk pipeline is "
                "the only kind that beats the baseline on offsection typing, so it is worth testing as a contrast"
            ),
        },
        "pipelines": [
            {
                "rank": i,
                "name": p["name"],
                "collection": COLLS[p["coll"]],
                "collection_short": p["coll"],
                "typing": typing_spec(p),
                "final": final_spec(p),
                "dev": {k: round(p[k], 4) for k in keep},
            }
            for i, p in enumerate(pipelines, 1)
        ],
    }
    (out / "pipelines.json").write_text(json.dumps(doc, indent=2) + "\n")
    (out / "tables.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
