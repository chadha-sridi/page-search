"""Pool the unjudged top-10 pages of the c240 sweep runs, for judging against the full query.

    uv run sweep240_pool.py collect --half dev --depth 10 --tag sweep240 --runs <run.jsonl ...>
    uv run sweep240_pool.py chunk --tag sweep240 --chunks 12

`collect` writes `data/pool-<tag>-{real,off}.jsonl` (one record per labeled query and section, with the
unjudged pages, the runs that returned them and the prefixes that reached them), in the format
`pool.py apply` reads. `chunk` splits both into `data/pool-<tag>-chunks/chunkNN.jsonl` for the judges,
with the page title, description and cached text file of every candidate.
"""

import argparse
from collections import defaultdict
from pathlib import Path

from labels import base_set, lookup, read_jsonl, write_jsonl
from metrics import page_key, split_of
from sweep240 import labels_all


def collect(args: argparse.Namespace) -> None:
    from fetch import manifest

    meta = {p["path"]: p for p in manifest()}
    labels = labels_all()
    pooled: dict = defaultdict(lambda: defaultdict(set))
    prefixes: dict = defaultdict(set)
    for run in args.runs:
        stem = Path(run).stem
        for r in read_jsonl(run):
            text = r.get("full") or r["query"]
            if "error" in r or base_set(r["set"]) not in ("real", "offsection"):
                continue
            if args.half and split_of(text) != args.half:
                continue
            label = lookup(labels, r["set"], text, r.get("section") or "")
            if label is None:
                continue
            seen = {page_key(p) for p in label.get("relevant", []) + label.get("judged", [])}
            key = (base_set(r["set"]), label["query"], label.get("section", ""))
            for page in r["pages"][: args.depth]:
                if page not in seen:
                    pooled[key][page].add(stem)
                    if r.get("full"):
                        prefixes[(key, page)].add(r["query"])
    for set_name, tag in (("real", "real"), ("offsection", "off")):
        records = []
        for key, found in sorted(pooled.items()):
            if key[0] != set_name:
                continue
            label = lookup(labels, key[0], key[1], key[2])
            records.append(
                {
                    "set": key[0],
                    "query": key[1],
                    "section": label.get("section", ""),
                    "partition": label.get("partition", ""),
                    "relevant": label.get("relevant", []),
                    "note": label.get("note", ""),
                    "uncertain": label.get("uncertain", False),
                    "pages": [
                        {
                            "path": p,
                            "title": meta.get(p, {}).get("title", "(not in manifest)"),
                            "description": meta.get(p, {}).get("description", ""),
                            "runs": sorted(runs),
                            "prefixes": sorted(prefixes.get((key, p), [])),
                        }
                        for p, runs in sorted(found.items())
                    ],
                }
            )
        path = Path(f"data/pool-{args.tag}-{tag}.jsonl")
        write_jsonl(path, records)
        print(f"{path}: {len(records)} queries, {sum(len(r['pages']) for r in records)} (query, page) pairs")


def chunk(args: argparse.Namespace) -> None:
    records = []
    for tag in ("real", "off"):
        for r in read_jsonl(f"data/pool-{args.tag}-{tag}.jsonl"):
            records.append(
                {
                    "pool": tag,
                    "query": r["query"],
                    "section": r["section"],
                    "partition": r["partition"],
                    "existing_relevant": r["relevant"],
                    "existing_note": r.get("note", ""),
                    "existing_uncertain": r.get("uncertain", False),
                    "candidates": [
                        {
                            "path": p["path"],
                            "title": p["title"],
                            "description": p["description"],
                            "text_file": f"data/pages{p['path']}index.md",
                        }
                        for p in r["pages"]
                    ],
                }
            )
    # Balance chunks by candidate count, keeping each query whole.
    records.sort(key=lambda r: -len(r["candidates"]))
    bins: list[list] = [[] for _ in range(args.chunks)]
    loads = [0] * args.chunks
    for r in records:
        i = loads.index(min(loads))
        bins[i].append(r)
        loads[i] += len(r["candidates"])
    out = Path(f"data/pool-{args.tag}-chunks")
    out.mkdir(parents=True, exist_ok=True)
    for i, b in enumerate(bins):
        write_jsonl(out / f"chunk{i:02d}.jsonl", sorted(b, key=lambda r: (r["pool"], r["query"])))
    print(f"{len(records)} queries in {args.chunks} chunks, candidates per chunk: {loads}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--runs", nargs="+", required=True)
    c.add_argument("--half", choices=("dev", "test"))
    c.add_argument("--depth", type=int, default=10)
    c.add_argument("--tag", required=True)
    k = sub.add_parser("chunk")
    k.add_argument("--tag", required=True)
    k.add_argument("--chunks", type=int, default=12)
    args = parser.parse_args()
    collect(args) if args.command == "collect" else chunk(args)


if __name__ == "__main__":
    main()
