"""Sparse-only search that keeps scores, for the sparse-confidence features of experiment A (test cluster, read only).

    set -a; . ~/.page-search-test.env; set +a
    uv run --extra qdrant --with fastembed==0.10.0 exp_a_sparse.py --cache <enc dir> --collection sent \\
        data/real.labeled.jsonl data/real2.labeled.jsonl data/offsection.labeled.jsonl

For every query, one at a time: the cached opensearch sparse vector is searched alone on the collection with
production's section filter (docs-only on docs pages) and no boosts, 200 points, then kept one score per page
(the best point). Writes `results/expA/sparse-<collection>.jsonl` with, per (set, query, section, partition):
`top1` and `top2` (the best two page scores), `margin` (top1 − top2), `ratio` (top2 / top1), `n_terms` (non-zero
query terms) and `idf_max` / `idf_mean` (the query vector's values, which are the model's IDF weights).
"""

import argparse
import json
import pickle
from pathlib import Path

from grid import COLLECTIONS
from metrics import page_key
from run import read_queries

LIMIT = 200


def main() -> None:
    from qdrant_client import models

    from searchers_qdrant import scope, test_client

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+")
    parser.add_argument("--cache", required=True)
    parser.add_argument("--collection", required=True, choices=tuple(COLLECTIONS))
    parser.add_argument("--out", default="results/expA")
    args = parser.parse_args()
    collection = COLLECTIONS[args.collection]
    sparse = pickle.loads((Path(args.cache) / "sparse.pkl").read_bytes())
    client = test_client(30)
    client.get_collection(collection)
    out = []
    for q in read_queries(args.files, False, None):
        vector, _ = sparse[q["query"]]
        rec = {k: q.get(k, "") for k in ("set", "query", "section", "partition")}
        if vector is None:
            out.append(rec | {"top1": 0.0, "top2": 0.0, "margin": 0.0, "ratio": 1.0, "n_terms": 0})
            continue
        conditions, _ = scope(q, "none")
        flt = models.Filter(must=conditions) if conditions else None
        points = client.query_points(
            collection, query=vector, using="sparse", query_filter=flt, limit=LIMIT, with_payload=["url"]
        ).points
        best: dict[str, float] = {}
        for p in points:
            page = page_key(p.payload.get("url", ""))
            best[page] = max(best.get(page, 0.0), p.score)
        scores = sorted(best.values(), reverse=True) + [0.0, 0.0]
        top1, top2 = scores[0], scores[1]
        out.append(
            rec
            | {
                "top1": top1,
                "top2": top2,
                "margin": top1 - top2,
                "ratio": top2 / top1 if top1 else 1.0,
                "n_terms": len(vector.indices),
                "idf_max": max(vector.values),
                "idf_mean": sum(vector.values) / len(vector.values),
                "top_page": max(best, key=best.get) if best else None,
            }
        )
    path = Path(args.out) / f"sparse-{args.collection}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in out))
    print(f"{path}: {len(out)} queries")


if __name__ == "__main__":
    main()
