"""Searchers that query the Stella benchmark collections on the test cluster directly.

    set -a; . ~/.page-search-test.env; set +a
    uv run --extra qdrant --with fastembed==0.10.0 run.py --searcher searchers_qdrant.py:make \\
        --option collection=bench_stella_chunks_240 --option model=nano --option mode=hybrid \\
        --name step1-c240-hybrid-nano data/real.labeled.jsonl

Options (all strings, from `--option key=value`):

- `collection`: a collection with a dense `stella` and a sparse `sparse` vector
- `model`: the dense query encoder, `zero`, `nano` or `stella`
- `mode`: `dense`, `sparse`, or `hybrid` (dense and sparse fused with RRF)
- `limit`: points fetched before keeping one per page (default 100); in
  hybrid mode, also the size of each prefetch
- `fusion`: `rrf` (default) or `dbsf`, for hybrid
- `k`: the RRF constant (default: the server's, 2)
- `weights`: RRF weights for the dense and sparse prefetches, like `2,1`
  (default: equal). Qdrant scores a point `1 / (k - 1 + rank / weight)` per
  list, with `rank` counted from 1, so a weight divides the rank.
- `timeout`: seconds per request to the cluster (default 60)

Qdrant can't weight DBSF, so `fusion=dbsf` with `weights` fuses on the client
(`ClientDbsf`): the two prefetch lists are fetched in one batch, each is
normalized as Qdrant does (`(s - (mean - 3 sd)) / 6 sd`, sample sd), and the
normalized scores are summed with the weights scaled to sum to 2, so the fused
range, and the weight of the boosts, stay those of plain DBSF.
- `boost`: `prod` re-ranks with the section and partition boosts of
  `/api/search`, `none` keeps only its documentation filter, `pure` searches
  the whole site with neither the filter nor the boosts
- `type_boost`: page-type boosts added to the score, like `docs=0.05/guide=0.05/tutorial=-0.02`
  (default: none). The types are `PAGE_TYPES` (`page_type` gives a path's type); a page gets
  the weight of its type, added the same way as the section boosts.

Section handling follows `service/src/search.rs`: on docs pages (`section`
is exactly `documentation`) results are filtered to the docs; elsewhere
results in the page's section get +0.2, and results in the page's
partition +0.1. Those are added to the cosine score (dense) or the RRF score
(hybrid). Sparse scores are unbounded dot products, so sparse-only runs
multiply the score by 1.4 and 1.2 instead, about the share +0.2 and +0.1 are
of a typical cosine score.

Refuses any host but the test cluster, and only reads.
"""

import os
import statistics
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client import QdrantClient, models

from metrics import page_key
from searchers import Hits, dedupe

TEST_CLUSTER_PREFIX = "34f82a80-"
MODEL_DIR = Path(os.environ.get("STEP1_MODEL_DIR", Path.home() / ".cache/step1-models"))

# Pinned Hugging Face revisions.
MODELS = {
    "zero": ("Qdrant/constella-zero", "dab54be76ae231edda54cc8cf1e3f2e302ff8e7c"),
    "nano": ("Qdrant/constella-nano", "842909dc6ee94062a2a3410d61918d903662dac7"),
    "stella": ("Qdrant/stella-en-400M-v5-doc-onnx", "6f5fd8d461a6c09efdbbd206f8f10cd53c6f9f50"),
}
SPARSE = ("opensearch-project/opensearch-neural-sparse-encoding-doc-v3-gte", "8ea969ac53f825df88ddd015de2d19ff67b7b897")
SPARSE_REPO = "Qdrant/opensearch-neural-sparse-encoding-doc-v3-gte"
# Stella's s2p_query prompt; FastEmbed doesn't add it.
STELLA_PROMPT = "Instruct: Given a web search query, retrieve relevant passages that answer the query.\nQuery: "

# Page types, by the `sections` payload (the URL path hierarchy). Proposed, not yet confirmed:
# `docs` is any other page under /documentation/, `other` any page outside these groups.
PAGE_TYPES = {
    "guide": [
        "documentation/search-tuning",
        "documentation/search-design",
        "documentation/search-precision",
        "documentation/search-evaluation",
        "documentation/migration-guidance",
        "documentation/capacity-planning",
        "documentation/production-checklist",
    ],
    "tutorial": [
        "documentation/tutorials-and-examples",
        "documentation/tutorials-basics",
        "documentation/tutorials-build-essentials",
        "documentation/tutorials-develop",
        "documentation/tutorials-ecosystem",
        "documentation/tutorials-lp-overview",
        "documentation/tutorials-operations",
        "documentation/tutorials-search-engineering",
        "documentation/examples",
        "learn",
    ],
    "integration": ["documentation/frameworks", "documentation/platforms", "documentation/embeddings"],
    "course": ["course"],
    "article": ["articles"],
    "blog": ["blog"],
}
TYPE_NAMES = ("docs", *PAGE_TYPES, "other")


def page_type(path: str) -> str:
    """The page type of a site path such as `/documentation/search-tuning/x/`."""
    parts = path.strip("/").split("/")
    sections = {parts[0], "/".join(parts[:2])}
    for name, members in PAGE_TYPES.items():
        if sections & set(members):
            return name
    return "docs" if parts[0] == "documentation" else "other"


def parse_type_boost(spec: str) -> dict[str, float]:
    """`docs=0.05/guide=0.05/tutorial=-0.02` as a dict. `other` can't be boosted: it has no section to match."""
    weights = {}
    for item in filter(None, (s.strip() for s in spec.split("/"))):
        name, _, value = item.partition("=")
        if name not in TYPE_NAMES or name == "other":
            raise SystemExit(f"bad page type in type_boost: {name}")
        weights[name] = float(value)
    return weights


def type_boosts(weights: dict[str, float]) -> list[tuple[models.FieldCondition, float]]:
    """Boosts that add `weights[t]` to every page of type t, as (condition, weight) pairs on `sections`.

    Every docs page matches `documentation`, so a type inside the docs gets its weight minus the docs weight.
    """
    docs = weights.get("docs", 0.0)
    boosts = [(any_of("sections", ["documentation"]), docs)] if docs else []
    for name, members in PAGE_TYPES.items():
        inside = [m for m in members if m.startswith("documentation/")]
        outside = [m for m in members if not m.startswith("documentation/")]
        weight = weights.get(name, 0.0)
        if inside and weight - docs:
            boosts.append((any_of("sections", inside), weight - docs))
        if outside and weight:
            boosts.append((any_of("sections", outside), weight))
    return boosts


SECTION_BOOST = 0.2
PARTITION_BOOST = 0.1
# Sparse-only: multiply instead of add, since sparse scores are unbounded.
SPARSE_FACTOR = 2.0


def snapshot(repo: str, revision: str) -> str:
    path = MODEL_DIR / f"models--{repo.replace('/', '--')}" / "snapshots" / revision
    if not (path / "model.onnx").exists() or (
        repo.endswith("constella-zero") and not (path / "model.safetensors").exists()
    ):
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo,
            revision=revision,
            cache_dir=str(MODEL_DIR),
            allow_patterns=["*.json", "*.txt", "model.onnx", "model.safetensors", "README.md"],
        )
    return str(path)


def test_client(timeout: int = 60) -> QdrantClient:
    endpoint = os.environ["QDRANT_ENDPOINT"]
    host = urlparse(endpoint if "://" in endpoint else f"https://{endpoint}").hostname or ""
    if not host.startswith(TEST_CLUSTER_PREFIX) or "search.qdrant.tech" in endpoint:
        raise SystemExit("QDRANT_ENDPOINT isn't the test cluster; refusing")
    return QdrantClient(url=endpoint, api_key=os.environ["QDRANT_API_KEY"], timeout=timeout)


def split_list(value: str | None) -> list[str]:
    return [s.strip() for s in (value or "").split(",") if s.strip()]


def any_of(key: str, values: list[str]) -> models.FieldCondition:
    match = models.MatchValue(value=values[0]) if len(values) == 1 else models.MatchAny(any=values)
    return models.FieldCondition(key=key, match=match)


def scope(query: dict, boost: str) -> tuple[list, list[tuple[models.FieldCondition, float]]]:
    """The filter conditions and the boosts of `/api/search` for the query's section and partition.

    `boost="pure"` drops both: the whole site, ranked by the search alone.
    """
    if boost == "pure":
        return [], []
    sections, partitions = split_list(query.get("section")), split_list(query.get("partition"))
    conditions, boosts = [], []
    if sections == ["documentation"]:
        conditions.append(any_of("sections", sections))
    elif sections:
        boosts.append((any_of("sections", sections), SECTION_BOOST))
    if partitions:
        boosts.append((any_of("partition", partitions), PARTITION_BOOST))
    return conditions, boosts if boost == "prod" else []


class Encoder:
    def __init__(self, model: str, mode: str):
        self.model, self.mode = model, mode
        self.dense = None
        self.sparse = None
        if mode in ("dense", "hybrid"):
            repo, revision = MODELS[model]
            self.dense = TextEmbedding(model_name=repo, specific_model_path=snapshot(repo, revision))
        if mode in ("sparse", "hybrid"):
            self.sparse = SparseTextEmbedding(
                model_name=SPARSE[0], specific_model_path=snapshot(SPARSE_REPO, SPARSE[1])
            )

    def encode_dense(self, text: str) -> list[float]:
        if self.model == "stella":
            text = STELLA_PROMPT + text
        return next(iter(self.dense.embed([text]))).tolist()

    def encode_sparse(self, text: str) -> models.SparseVector | None:
        vector = next(iter(self.sparse.query_embed(text)))
        if len(vector.indices) == 0:
            return None
        return models.SparseVector(indices=vector.indices.tolist(), values=vector.values.tolist())


@dataclass
class ClientDbsf:
    """Weighted DBSF, computed on the client: dense and sparse weights."""

    weights: tuple[float, float]


def fusion_query(fusion: str = "rrf", k: str = "", weights: str = ""):
    """The query that fuses the dense and sparse prefetches. Plain `rrf` keeps the server's default, as in Step 1."""
    if fusion == "dbsf":
        if k:
            raise SystemExit("k is for rrf only")
        if weights:
            dense_w, sparse_w = (float(w) for w in split_list(weights))
            total = dense_w + sparse_w
            return ClientDbsf((2 * dense_w / total, 2 * sparse_w / total))
        return models.FusionQuery(fusion=models.Fusion.DBSF)
    if fusion != "rrf":
        raise SystemExit(f"bad fusion: {fusion}")
    if not k and not weights:
        return models.FusionQuery(fusion=models.Fusion.RRF)
    parsed = [float(w) for w in split_list(weights)] or None
    return models.RrfQuery(rrf=models.Rrf(k=int(k) if k else None, weights=parsed))


def search_points(
    client: QdrantClient,
    collection: str,
    query: dict,
    dense: list[float] | None,
    sparse: models.SparseVector | None,
    mode: str,
    n: int,
    boost: str = "prod",
    fusion=None,
    boost_scale: float = 1.0,
    tie_safe: bool = False,
    type_weights: dict[str, float] | None = None,
) -> list[str]:
    """Pages for one query, from its encoded vectors. `boost_scale` multiplies the section and partition boosts.

    `type_weights`: page-type boosts (`type_boosts`), added after the section and partition boosts, unscaled.

    `tie_safe`: in hybrid mode, keep every fused candidate (up to 2 × `n`, the union of the two prefetches)
    instead of cutting the fused list at `n`, and order points by score, then point id, so equal fused
    scores (common in RRF at low k) give the same order on every run.
    """
    conditions, boosts = scope(query, boost)
    boosts = [(c, b * boost_scale) for c, b in boosts]
    if type_weights:
        boosts += type_boosts(type_weights)
    flt = models.Filter(must=conditions) if conditions else None
    if isinstance(fusion, ClientDbsf) and mode == "hybrid" and sparse is not None:
        return client_dbsf(client, collection, dense, sparse, flt, boosts, n, fusion.weights, tie_safe)
    outer = 2 * n if tie_safe and mode == "hybrid" and sparse is not None else n

    if mode == "dense" or (mode == "hybrid" and sparse is None):
        base = {"query": dense, "using": "stella"}
        additive = True
    elif mode == "sparse":
        if sparse is None:
            return []
        base = {"query": sparse, "using": "sparse"}
        additive = False
    else:
        base = {
            "prefetch": [
                models.Prefetch(query=dense, using="stella", filter=flt, limit=n),
                models.Prefetch(query=sparse, using="sparse", filter=flt, limit=n),
            ],
            "query": fusion or models.FusionQuery(fusion=models.Fusion.RRF),
        }
        additive = True

    if not boosts:
        kwargs = base | ({"query_filter": flt} if "prefetch" not in base else {})
        points = client.query_points(collection, limit=outer, with_payload=["url"], **kwargs).points
    else:
        inner = models.Prefetch(**base, limit=outer, filter=None if "prefetch" in base else flt)
        if additive:
            terms = [models.MultExpression(mult=[b, c]) for c, b in boosts]
            formula = models.SumExpression(sum=["$score", *terms])
        else:
            factor = models.SumExpression(
                sum=[1.0, *(models.MultExpression(mult=[b * SPARSE_FACTOR, c]) for c, b in boosts)]
            )
            formula = models.MultExpression(mult=["$score", factor])
        points = client.query_points(
            collection,
            prefetch=inner,
            query=models.FormulaQuery(formula=formula),
            limit=outer,
            with_payload=["url"],
        ).points
    if tie_safe:
        points = sorted(points, key=lambda p: (-p.score, id_key(p.id)))
    return dedupe(page_key(p.payload.get("url", "")) for p in points)


def id_key(pid) -> tuple:
    """Point ids in ascending order, integers before UUIDs."""
    return (0, pid, "") if isinstance(pid, int) else (1, 0, str(pid))


def dbsf_normalized(points: list) -> dict:
    """Qdrant's DBSF normalization of one result list: mean ± 3 sample standard deviations to 0..1, not clamped."""
    scores = [p.score for p in points]
    if len(scores) < 2:
        return {p.id: 0.5 for p in points}
    mean, sd = statistics.fmean(scores), statistics.stdev(scores)
    low, high = mean - 3 * sd, mean + 3 * sd
    return {p.id: (p.score - low) / (high - low) if high > low else 0.5 for p in points}


def matches(condition: models.FieldCondition, payload: dict) -> bool:
    match = condition.match
    wanted = {match.value} if isinstance(match, models.MatchValue) else set(match.any)
    have = payload.get(condition.key)
    have = set(have) if isinstance(have, list) else {have}
    return bool(wanted & have)


def client_dbsf(client, collection, dense, sparse, flt, boosts, n, weights, tie_safe: bool = False) -> list[str]:
    """Weighted DBSF of the dense and sparse lists, then the boosts, as the server would do them."""
    payload = ["url", "sections", "partition"]
    lists = client.query_batch_points(
        collection,
        [
            models.QueryRequest(query=dense, using="stella", filter=flt, limit=n, with_payload=payload),
            models.QueryRequest(query=sparse, using="sparse", filter=flt, limit=n, with_payload=payload),
        ],
    )
    fused, payloads = {}, {}
    for weight, response in zip(weights, lists, strict=True):
        for pid, value in dbsf_normalized(response.points).items():
            fused[pid] = fused.get(pid, 0.0) + weight * value
        payloads |= {p.id: p.payload for p in response.points}
    if tie_safe:
        top = sorted(fused, key=lambda pid: (-fused[pid], id_key(pid)))
    else:
        top = sorted(fused, key=lambda pid: -fused[pid])[:n]
    final = {pid: fused[pid] + sum(b for c, b in boosts if matches(c, payloads[pid])) for pid in top}
    ranked = sorted(top, key=lambda pid: (-final[pid], id_key(pid)) if tie_safe else -final[pid])
    return dedupe(page_key(payloads[pid].get("url", "")) for pid in ranked)


def make(
    collection: str,
    model: str = "nano",
    mode: str = "dense",
    limit: str = "100",
    boost: str = "prod",
    fusion: str = "rrf",
    k: str = "",
    weights: str = "",
    timeout: str = "60",
    type_boost: str = "",
) -> "callable":
    if mode not in ("dense", "sparse", "hybrid") or model not in MODELS or boost not in ("prod", "none", "pure"):
        raise SystemExit(f"bad options: model={model} mode={mode} boost={boost}")
    fused = fusion_query(fusion, k, weights)
    client = test_client(int(timeout))
    client.get_collection(collection)  # fails early on a wrong name
    encoder = Encoder(model, mode)
    n = int(limit)
    type_weights = parse_type_boost(type_boost) or None

    def search(query: dict) -> Hits:
        text = query["query"]
        dense = encoder.encode_dense(text) if encoder.dense else None
        sparse = encoder.encode_sparse(text) if encoder.sparse else None
        return Hits(
            search_points(client, collection, query, dense, sparse, mode, n, boost, fused, type_weights=type_weights)
        )

    return search
