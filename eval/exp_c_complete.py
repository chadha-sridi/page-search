"""Word completion for typing prefixes, without training: finish the last partial word from the site's own words.

    uv run exp_c_complete.py vocab
    uv run exp_c_complete.py build --half dev                       # every variant, and the union to search
    uv run exp_c_complete.py build --half test --variant m3-keep-cf # one variant, every test prefix
    uv run exp_c_complete.py assemble --half dev                    # per-variant runs from the union's results
    uv run exp_c_complete.py assemble --half test --variant m3-keep-cf
    uv run exp_c_complete.py report --half dev
    uv run exp_c_complete.py report --half test --variant m3-keep-cf

Searches go through `grid.py encode` / `grid.py run` on the files `build` writes (`query` is the completed
text, `prefix` the original one). The vocabulary is every word of the cached page texts (`data/pages/**/index.md`,
the shared header and link targets removed) plus page titles and descriptions (`data/docs-manifest.json`),
lowercased, words `[a-z0-9][a-z0-9_]*`. A prefix's partial word is its trailing word, when the prefix doesn't
end in a space. It is replaced by the most frequent vocabulary word that starts with it and is longer.

Variants `m{2,3}-{keep,all}-{cf,df}`: complete only partial words of at least 2 or 3 characters; `keep` leaves
a partial word alone when it is already a vocabulary word; rank candidates by occurrences (`cf`) or by pages
containing them (`df`).

Runs are re-keyed by the ORIGINAL prefix, so they pair with the runs without completion. Paired 95% CIs
resample full queries (`sweep240.paired`).
"""

import argparse
import itertools
import json
import random
import re
from collections import Counter
from pathlib import Path

from labels import read_jsonl, write_jsonl
from metrics import split_of
from sweep240 import BUCKETS, answerable_keys, fmt, labels_all, load, mean, paired, tkey

OUT = Path("results/expC")
WORD = re.compile(r"[a-z0-9][a-z0-9_]*")
TRAIL = re.compile(r"[a-z0-9][a-z0-9_]*$")
VARIANTS = [f"m{m}-{k}-{w}" for m, k, w in itertools.product((2, 3), ("keep", "all"), ("cf", "df"))]
MODELS = {"sent-nano": ("sent", "nano"), "sent-stella": ("sent", "stella"), "c240-stella": ("c240", "stella")}
# Added after the variant was chosen on dev: tested on the test half only, with the chosen variant.
TEST_ONLY = {"c240-nano": ("c240", "nano"), "sent-zero": ("sent", "zero"), "c240-zero": ("c240", "zero")}
BASE = {
    "dev": {
        "sent-nano": "results/wave3/w3t-sent-nano-dense-100.jsonl",
        "sent-stella": "results/wave3/w3t-sent-stella-dense-100.jsonl",
        "c240-stella": "results/wave3/w3t-c240-stella-dense-100.jsonl",
    },
    "test": {
        "sent-nano": "results/wave6/w6t-sent-nano-dense-100.jsonl",
        "sent-stella": "results/expC/expCtest-sent-stella-dense-100.jsonl",
        "c240-stella": "results/sweep240/sw240test-c240-stella-dense-100.jsonl",
        "c240-nano": "results/wave6/w6t-c240-nano-dense-100.jsonl",
        "sent-zero": "results/expC/expCtest-sent-zero-dense-100.jsonl",
        "c240-zero": "results/expC/expCtest-c240-zero-dense-100.jsonl",
    },
}


def models(half: str) -> dict:
    return MODELS | TEST_ONLY if half == "test" else MODELS


TSETS = ("real:typing", "offsection:typing")
CHECK_UNCHANGED = 60  # unchanged dev prefixes searched again, to check the runs are reproducible


def page_text(path: Path) -> str:
    lines = path.read_text(errors="ignore").splitlines()
    while lines and (lines[0].startswith(">") or not lines[0].strip()):
        lines.pop(0)  # the header every cached page carries
    text = "\n".join(lines)
    text = re.sub(r"https?://\S+", " ", text)
    return re.sub(r"\]\([^)]*\)", "] ", text)


def vocab() -> dict:
    path = OUT / "vocab.json"
    if path.exists():
        return json.loads(path.read_text())
    cf, df = Counter(), Counter()
    texts = [page_text(p) for p in sorted(Path("data/pages").rglob("index.md"))]
    for page in json.loads(Path("data/docs-manifest.json").read_text())["pages"]:
        texts.append(f"{page.get('title', '')} {page.get('description', '')}")
    for text in texts:
        words = WORD.findall(text.lower())
        cf.update(words)
        df.update(set(words))
    data = {"pages": len(texts), "cf": dict(cf.most_common()), "df": dict(df.most_common())}
    OUT.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    print(f"{len(texts)} texts, {len(cf)} distinct words, {sum(cf.values())} occurrences")
    return data


class Completer:
    def __init__(self, data: dict, variant: str):
        m, keep, weight = variant.split("-")
        self.min_len, self.keep = int(m[1:]), keep == "keep"
        self.freq = data[weight]
        self.words = data["cf"]
        self.cache: dict = {}

    def best(self, partial: str) -> str | None:
        if partial not in self.cache:
            found = [w for w in self.words if w.startswith(partial) and len(w) > len(partial)]
            self.cache[partial] = max(found, key=lambda w: (self.freq.get(w, 0), -len(w), w)) if found else None
        return self.cache[partial]

    def __call__(self, prefix: str) -> tuple[str, str | None, str | None]:
        """The completed text, the partial word and its completion (None when nothing changed)."""
        low = prefix.lower()
        m = TRAIL.search(low)
        if not m or len(m.group()) < self.min_len:
            return prefix, None, None
        partial = m.group()
        if self.keep and partial in self.words:
            return prefix, partial, None
        word = self.best(partial)
        if word is None:
            return prefix, partial, None
        return prefix[: m.start()] + word, partial, word


def target_word(prefix: str, full: str) -> str | None:
    """The word of `full` at the position of the prefix's last word."""
    n = len(WORD.findall(prefix.lower()))
    words = WORD.findall(full.lower())
    return words[n - 1] if 0 < n <= len(words) else None


def typing(half: str) -> list[dict]:
    return [r for r in read_jsonl("data/typing.jsonl") if split_of(r["full"]) == half]


def completed(records: list[dict], variant: str, data: dict) -> list[dict]:
    comp = Completer(data, variant)
    out = []
    for r in records:
        text, partial, word = comp(r["query"])
        out.append(r | {"query": text, "prefix": r["query"], "partial": partial, "completion": word})
    return out


def build(args: argparse.Namespace) -> None:
    data = vocab()
    records = typing(args.half)
    if args.half == "test":
        rows = completed(records, args.variant, data)
        write_jsonl(OUT / f"typing-test-{args.variant}.jsonl", rows)
        print(f"{sum(r['completion'] is not None for r in rows)}/{len(rows)} test prefixes changed")
        return
    union = {}
    for variant in VARIANTS:
        rows = completed(records, variant, data)
        write_jsonl(OUT / f"typing-dev-{variant}.jsonl", rows)
        for r in rows:
            if r["completion"] is not None:
                union.setdefault((r["set"], r["query"], r["full"], r["section"], r["partition"]), r)
        print(f"{variant}: {sum(r['completion'] is not None for r in rows)}/{len(rows)} dev prefixes changed")
    changed = {r["prefix"] for r in union.values()}
    same = [r for r in records if r["query"] not in changed]
    for r in random.Random(7).sample(same, CHECK_UNCHANGED):
        union.setdefault((r["set"], r["query"], r["full"], r["section"], r["partition"]), r | {"prefix": r["query"]})
    write_jsonl(OUT / "typing-dev-union.jsonl", list(union.values()))
    print(f"union: {len(union)} records to search (incl. {CHECK_UNCHANGED} unchanged, as a reproducibility check)")


def ukey(r: dict) -> tuple:
    return r["set"], r["query"], r.get("full"), r.get("section") or "", r.get("partition") or ""


def assemble(args: argparse.Namespace) -> None:
    variants = VARIANTS if args.half == "dev" else [args.variant]
    for name in models(args.half):
        base = list(read_jsonl(BASE[args.half][name]))
        if args.half == "dev":
            new = {ukey(r): r for r in read_jsonl(OUT / f"expCdevU-{name}-dense-100.jsonl")}
            check = [r for r in read_jsonl(OUT / "typing-dev-union.jsonl") if r.get("completion") is None]
            by_base = {ukey(r): r for r in base}
            same = sum(by_base[ukey(r)]["pages"][:10] == new[ukey(r)]["pages"][:10] for r in check)
            print(f"{name}: reproducibility, same top 10 on {same}/{len(check)} unchanged prefixes")
        for variant in variants:
            rows = list(read_jsonl(OUT / f"typing-{args.half}-{variant}.jsonl"))
            if args.half == "test":
                # grid.py keeps the input order (one result per record), so results pair with rows by position.
                results = list(read_jsonl(OUT / f"expCtestC-{name}-dense-100.jsonl"))
                assert len(results) == len(rows) and all(a["query"] == b["query"] for a, b in zip(results, rows))
                by_base = {ukey(r): r for r in base}
                same = sum(
                    by_base[ukey(r | {"query": r["prefix"]})]["pages"][:10] == x["pages"][:10]
                    for r, x in zip(rows, results)
                    if r["completion"] is None
                )
                n_same = sum(r["completion"] is None for r in rows)
                print(f"{name}: reproducibility, same top 10 on {same}/{n_same} unchanged test prefixes")
            out = []
            for i, r in enumerate(rows):
                if args.half == "test":
                    rec = results[i]
                elif r["completion"] is None:
                    rec = next(b for b in base if ukey(b) == ukey(r | {"query": r["prefix"]}))
                else:
                    rec = new[ukey(r)]
                out.append(rec | {"query": r["prefix"], "completed": r["query"], "completion": r["completion"]})
            write_jsonl(OUT / f"expC{args.half}-{variant}-{name}-dense-100.jsonl", out)


def rates(rows: list[dict], keys: set) -> dict:
    rows = [r for r in rows if tkey(r | {"query": r["prefix"]}) in keys]
    changed = [r for r in rows if r["completion"] is not None]
    right = [r for r in changed if r["completion"] == target_word(r["prefix"], r["full"])]
    return {"records": len(rows), "changed": len(changed), "right": len(right)}


def report(args: argparse.Namespace) -> None:
    labels = labels_all()
    half = args.half
    variants = VARIANTS if half == "dev" else [args.variant]
    names = models(half)
    base = {n: load(BASE[half][n], labels, True, half) for n in names}
    keys = answerable_keys(base["sent-nano"], TSETS)
    groups = {"all": keys} | {b: answerable_keys(base["sent-nano"], TSETS, (b, lo, hi)) for b, lo, hi in BUCKETS}
    lines = [
        f"# Word completion, {half} half",
        "",
        (
            f"{len(keys)} answerable prefix records (real:typing + offsection:typing). MRR@5; Δ = completion − same model "
            "without completion, paired 95% CI resampling full queries (* = excludes 0)."
        ),
        "",
    ]
    data = {}
    lines += ["| Variant | changed | right word | " + " | ".join(f"{n} Δ {g}" for n in names for g in ("all",)) + " |"]
    lines += ["|---|---|---|" + "---|" * len(names)]
    detail = []
    for variant in variants:
        rows = list(read_jsonl(OUT / f"typing-{half}-{variant}.jsonl"))
        rt = rates(rows, set(keys))
        rt_b = {g: rates(rows, set(ks)) for g, ks in groups.items()}
        runs = {n: load(OUT / f"expC{half}-{variant}-{n}-dense-100.jsonl", labels, True, half) for n in names}
        res = {
            n: {
                g: {
                    "base": mean(base[n], ks, "rr"),
                    "new": mean(runs[n], ks, "rr"),
                    "d": paired(base[n], runs[n], ks, "rr", True),
                }
                for g, ks in groups.items()
            }
            for n in names
        }
        data[variant] = {
            "rates": rt_b,
            "mrr": res,
            "mean_delta_all": sum(res[n]["all"]["d"][0] for n in names) / len(names),
        }
        lines.append(
            f"| {variant} | {rt['changed'] / rt['records']:.1%} | {rt['right'] / max(rt['changed'], 1):.1%} | "
            + " | ".join(fmt(res[n]["all"]["d"]) for n in names)
            + " |"
        )
        detail += [
            f"### {variant}",
            "",
            "| Model | bucket | changed | right word | MRR without | MRR with | Δ [95% CI] |",
            "|---|---|---|---|---|---|---|",
        ]
        for n in names:
            for g in groups:
                r, v = rt_b[g], res[n][g]
                detail.append(
                    f"| {n} | {g} | {r['changed'] / r['records']:.1%} | {r['right'] / max(r['changed'], 1):.1%} | "
                    f"{v['base']:.3f} | {v['new']:.3f} | {fmt(v['d'])} |"
                )
        detail.append("")
    if half == "dev":
        best = max(VARIANTS, key=lambda v: data[v]["mean_delta_all"])
        lines += ["", f"Chosen on dev (largest mean Δ over the three models, all buckets): **{best}**"]
        data["chosen"] = best
    lines += [""] + detail
    name = f"completion-{half}"
    (OUT / f"{name}.md").write_text("\n".join(lines))
    (OUT / f"{name}.json").write_text(json.dumps(data, indent=1) + "\n")
    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("vocab")
    for cmd in ("build", "assemble", "report"):
        p = sub.add_parser(cmd)
        p.add_argument("--half", choices=("dev", "test"), required=True)
        p.add_argument("--variant", choices=VARIANTS)
    args = parser.parse_args()
    if args.command != "vocab" and args.half == "test" and not args.variant:
        raise SystemExit("--half test needs --variant (chosen on dev)")
    {"vocab": lambda a: vocab(), "build": build, "assemble": assemble, "report": report}[args.command](args)


if __name__ == "__main__":
    main()
