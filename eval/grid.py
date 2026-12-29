"""Run a grid of hybrid configurations against the test cluster, encoding each query once.

    set -a; . ~/.page-search-test.env; set +a
    uv run --extra qdrant --with fastembed==0.10.0 grid.py encode --cache enc/ data/real.labeled.jsonl ...
    uv run --extra qdrant --with fastembed==0.10.0 grid.py run --cache enc/ --collection bench_stella_chunks_240 \\
        --model nano --config rrf:10:100 --config dbsf::50 --out results/wave1 data/real.labeled.jsonl ...

`encode` embeds every query text with each query model (Zero, Nano, prompted
Stella) and the sparse IDF model, and keeps the vectors and the time each
took. `run` sends them to Qdrant with `searchers_qdrant.search_points`, one
query at a time, and writes run.py's files (`<name>.jsonl`, `<name>.summary.json`).

A config is `fusion:k:limit[:weights[:boost_scale[:type_boost]]]`, e.g. `rrf:60:200`,
`dbsf::100`, `dense::100` (dense only, Step 1's dense runs), `sparse::100` (sparse only, Step 1's sparse runs), `rrf:10:100:2,1`, `rrf:60:100::0.0333` (section and partition
boosts multiplied by 0.0333; the run name gets `-b0.0333`), `dense::100:::docs=0.05/guide=0.05` (page-type
boosts, `searchers_qdrant.type_boosts`; the run name gets `-tdocs0.05-guide0.05`). `ms` in the results is the query's encoding time (dense and
sparse) plus the cluster round trip, so it matches run.py's end-to-end time.

`--pure` searches the whole site with no section filter and no section or
partition boosts (`searchers_qdrant.scope(..., "pure")`); its run names must
start with `pure-` (`--prefix pure-...`). Without it, runs keep production's
filter and boosts, as before.

Each call has a hard deadline: a call that hasn't returned after `--deadline`
seconds is abandoned, the client is replaced, and the query is retried, up to
`--attempts` times. Runs whose output exists are skipped, so a killed run can
be started again.
"""

import argparse
import json
import pickle
import statistics
import threading
import time
from collections import deque
from pathlib import Path

from metrics import score, summarize
from run import KEPT_PAGES, PASSED_FIELDS, markdown, read_queries

COLLECTIONS = {"sent": "bench_stella_sentences", "c240": "bench_stella_chunks_240", "c450": "bench_stella_chunks_450"}
WARMUP = 5


def encode(args: argparse.Namespace) -> None:
    from searchers_qdrant import Encoder

    texts = sorted({q["query"] for q in read_queries(args.files, False, args.split)})
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    for model in args.models:
        path = cache / f"{model}.pkl"
        if path.exists():
            continue
        encoder = Encoder(model, "hybrid" if model == "nano" else "dense")
        for text in texts[:5]:
            encoder.encode_dense(text)
        out = {}
        for text in texts:
            start = time.perf_counter()
            vector = encoder.encode_dense(text)
            out[text] = (vector, (time.perf_counter() - start) * 1000)
        path.write_bytes(pickle.dumps(out))
        print(f"{model}: {len(out)} texts")
        if model == "nano":  # the sparse encoder rides along with any model
            sparse = {}
            for text in texts:
                start = time.perf_counter()
                vector = encoder.encode_sparse(text)
                sparse[text] = (vector, (time.perf_counter() - start) * 1000)
            (cache / "sparse.pkl").write_bytes(pickle.dumps(sparse))
            print(f"sparse: {len(sparse)} texts")


def parse_config(spec: str) -> dict:
    parts = spec.split(":")
    fusion, k, limit = parts[:3]
    weights = parts[3] if len(parts) > 3 else ""
    scale = float(parts[4]) if len(parts) > 4 and parts[4] else 1.0
    cfg = {"fusion": fusion, "k": k, "limit": int(limit), "weights": weights, "boost_scale": scale}
    if len(parts) > 5 and parts[5]:
        from searchers_qdrant import parse_type_boost

        cfg["type_boost"] = parse_type_boost(parts[5])
    return cfg


def config_name(prefix: str, short: str, model: str, cfg: dict) -> str:
    fusion = cfg["fusion"] if cfg["fusion"] in ("dbsf", "dense", "sparse") else f"rrf{cfg['k'] or 'def'}"
    if cfg["weights"]:
        fusion += "w" + cfg["weights"].replace(",", "").replace(".0", "")
    suffix = f"-b{cfg['boost_scale']:g}" if cfg["boost_scale"] != 1.0 else ""
    if cfg.get("type_boost"):
        suffix += "-t" + "-".join(f"{t}{w:g}" for t, w in cfg["type_boost"].items())
    return f"{prefix}-{short}-{model}-{fusion}-{cfg['limit']}{suffix}"


class Guarded:
    """A test-cluster client whose calls are abandoned after a deadline, and replaced.

    The client is also replaced when its connection turns slow (median of the
    last 20 calls over `slow_ms`): on the test cluster, some connections land on
    a node that answers in about 800 ms while a new one answers in about 100 ms.
    """

    def __init__(self, timeout: int, deadline: float, slow_ms: float = 400):
        from searchers_qdrant import test_client

        self.make = lambda: test_client(timeout)
        self.client = self.make()
        self.deadline = deadline
        self.slow_ms = slow_ms
        self.recent = deque(maxlen=20)
        self.replaced = 0
        self.reconnected = 0

    def call(self, fn):
        box = {}

        def target():
            try:
                box["value"] = fn(self.client)
            except Exception as e:  # noqa: BLE001 - re-raised in the caller
                box["error"] = e

        thread = threading.Thread(target=target, daemon=True)
        start = time.perf_counter()
        thread.start()
        thread.join(self.deadline)
        if thread.is_alive():
            self.client = self.make()
            self.replaced += 1
            raise TimeoutError(f"no answer after {self.deadline:.0f} s")
        if "error" in box:
            raise box["error"]
        self.recent.append(time.perf_counter() - start)
        if len(self.recent) == self.recent.maxlen and statistics.median(self.recent) * 1000 > self.slow_ms:
            self.client = self.make()
            self.recent.clear()
            self.reconnected += 1
        return box["value"]


def run(args: argparse.Namespace) -> None:
    from searchers_qdrant import fusion_query, search_points

    if args.pure != args.prefix.startswith("pure-"):
        raise SystemExit("--pure runs, and only they, need a --prefix starting with pure-")
    collection = COLLECTIONS.get(args.collection, args.collection)
    short = next((s for s, c in COLLECTIONS.items() if c == collection), collection)
    # --split keeps the half of the full query (`full`) for typing prefixes, so a prefix and its query stay together.
    queries = read_queries(args.files, False, args.split)
    cache = Path(args.cache)
    dense_cache = pickle.loads((cache / f"{args.model}.pkl").read_bytes())
    sparse_cache = pickle.loads((cache / "sparse.pkl").read_bytes())
    guarded = Guarded(args.timeout, args.deadline)
    guarded.call(lambda c: c.get_collection(collection))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = out / "progress.log"

    for spec in args.config:
        cfg = parse_config(spec)
        if args.pure and cfg["boost_scale"] != 1.0:
            raise SystemExit(f"{spec}: a boost scale means nothing with --pure")
        name = config_name(args.prefix, short, args.model, cfg)
        if (out / f"{name}.summary.json").exists():
            print(f"skip {name}")
            continue
        mode = cfg["fusion"] if cfg["fusion"] in ("dense", "sparse") else "hybrid"
        fused = None if mode != "hybrid" else fusion_query(cfg["fusion"], cfg["k"], cfg["weights"])

        def one(query: dict, cfg: dict = cfg, fused=fused, mode: str = mode) -> dict:
            text = query["query"]
            dense, dense_ms = dense_cache[text] if mode != "sparse" else (None, 0.0)
            sparse, sparse_ms = sparse_cache[text] if mode != "dense" else (None, 0.0)
            result = {k: query[k] for k in PASSED_FIELDS if k in query}
            error = None
            for attempt in range(1, args.attempts + 1):
                start = time.perf_counter()
                try:
                    pages = guarded.call(
                        lambda c: search_points(
                            c,
                            collection,
                            query,
                            dense,
                            sparse,
                            mode,
                            cfg["limit"],
                            "pure" if args.pure else "prod",
                            fused,
                            cfg["boost_scale"],
                            args.tie_safe,
                            cfg.get("type_boost"),
                        )
                    )
                except Exception as e:  # noqa: BLE001 - retried, then counted as an error
                    error = repr(e)
                    time.sleep(2 * attempt)
                    continue
                cluster_ms = (time.perf_counter() - start) * 1000
                pages = pages[:KEPT_PAGES]
                return (
                    result
                    | {
                        "pages": pages,
                        "ms": dense_ms + sparse_ms + cluster_ms,
                        "server_ms": None,
                        "cluster_ms": cluster_ms,
                        "encode_ms": dense_ms + sparse_ms,
                        "attempts": attempt,
                    }
                    | score(pages, query.get("relevant", []), query.get("judged"))
                )
            return result | {"error": error, "attempts": args.attempts}

        started = time.time()
        for query in queries[:WARMUP]:
            one(query)
        results = []
        for i, query in enumerate(queries, 1):
            results.append(one(query))
            if i % 200 == 0:
                with log.open("a") as f:
                    f.write(f"{time.strftime('%H:%M:%S')} {name} {i}/{len(queries)}\n")
        rows = summarize(results)
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results))
        (out / f"{name}.summary.json").write_text(json.dumps(rows, indent=2))
        errors = sum("error" in r for r in results)
        retried = sum(r.get("attempts", 1) > 1 for r in results)
        with log.open("a") as f:
            f.write(
                f"{time.strftime('%H:%M:%S')} done {name} in {time.time() - started:.0f} s, "
                f"errors {errors}, retried {retried}, clients replaced {guarded.replaced}, "
                f"reconnected when slow {guarded.reconnected}\n"
            )
        print(f"## {name}\n\n{markdown(rows)}\n", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    enc = sub.add_parser("encode")
    enc.add_argument("files", nargs="+")
    enc.add_argument("--cache", required=True)
    enc.add_argument("--models", nargs="+", default=["zero", "nano", "stella"])
    enc.add_argument("--split", choices=("dev", "test"), help="only the dev or test half (by the full query)")
    grid = sub.add_parser("run")
    grid.add_argument("files", nargs="+")
    grid.add_argument("--cache", required=True)
    grid.add_argument("--collection", required=True, help="sent, c240, c450, or a collection name")
    grid.add_argument("--model", required=True, choices=("zero", "nano", "stella"))
    grid.add_argument(
        "--config", action="append", required=True, help="fusion:k:limit[:weights[:boost_scale[:type_boost]]]"
    )
    grid.add_argument("--prefix", required=True, help="run name prefix, e.g. sweep240 or pure-c240")
    grid.add_argument("--out", required=True, help="output folder, e.g. results/sweep240")
    grid.add_argument("--timeout", type=int, default=30, help="client timeout per request, seconds")
    grid.add_argument("--deadline", type=float, default=35, help="hard deadline per call, seconds")
    grid.add_argument("--attempts", type=int, default=4)
    grid.add_argument("--split", choices=("dev", "test"), help="only the dev or test half (by the full query)")
    grid.add_argument(
        "--tie-safe",
        action="store_true",
        help="hybrid: keep every fused candidate and order equal scores by point id (searchers_qdrant.search_points)",
    )
    grid.add_argument("--pure", action="store_true", help="no section filter and no boosts (whole site)")
    args = parser.parse_args()
    encode(args) if args.command == "encode" else run(args)


if __name__ == "__main__":
    main()
