"""Embed the whole site with Stella and the opensearch sparse model for one
chunking strategy, and upload it to the test cluster as a new collection.

Reads the crawl in `data/abstracts.jsonl`. Writes only to the cluster in
`TEST_QDRANT_HOST`, which must be the test cluster, and only to a collection
that doesn't exist yet: `bench_stella_<strategy>`.

    TEST_QDRANT_HOST=... TEST_QDRANT_API_KEY=... python -m indexer.bench_index --strategy chunks-240
"""

import argparse
import os
import time

from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client import QdrantClient, models

from indexer.bench_embed import STELLA, STRATEGIES, sentence_points, stella_counter, strategy_chunks
from indexer.config import DATA_DIR

SPARSE = "opensearch-project/opensearch-neural-sparse-encoding-doc-v3-gte"
TEST_CLUSTER_PREFIX = "34f82a80-"
BATCH_SIZE = 64


def test_client() -> QdrantClient:
    """A client for the test cluster. Refuses any other host."""
    host = os.environ["TEST_QDRANT_HOST"].removeprefix("https://").removeprefix("http://").split(":")[0].split("/")[0]
    if not host.startswith(TEST_CLUSTER_PREFIX):
        raise SystemExit("TEST_QDRANT_HOST isn't the test cluster; refusing to write")
    return QdrantClient(host=host, port=6333, https=True, api_key=os.environ["TEST_QDRANT_API_KEY"], timeout=120)


def create_collection(client: QdrantClient, name: str) -> None:
    """A new collection with a Stella and a sparse vector, and encode.py's payload indexes."""
    if client.collection_exists(name):
        raise SystemExit(f"{name} already exists; delete it first or pick another strategy")
    client.create_collection(
        name,
        vectors_config={"stella": models.VectorParams(size=1024, distance=models.Distance.COSINE)},
        sparse_vectors_config={"sparse": models.SparseVectorParams()},
    )
    for field in ("sections", "tag", "partition"):
        client.create_payload_index(name, field, models.PayloadSchemaType.KEYWORD, wait=True)
    client.create_payload_index(
        name,
        "text",
        models.TextIndexParams(
            type="text", tokenizer=models.TokenizerType.PREFIX, min_token_len=1, max_token_len=20, lowercase=True
        ),
        wait=True,
    )


def batches(items: list, size: int):
    for start in range(0, len(items), size):
        yield start, items[start : start + size]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--strategy", choices=list(STRATEGIES), required=True)
    args = parser.parse_args()

    client = test_client()
    name = f"bench_stella_{args.strategy.replace('-', '_')}"
    chunks = strategy_chunks(
        sentence_points(os.path.join(DATA_DIR, "abstracts.jsonl")), STRATEGIES[args.strategy], stella_counter()
    )
    texts = [chunk.embed_text for chunk in chunks]
    print(f"{args.strategy}: {len(chunks)} points into {name}", flush=True)
    create_collection(client, name)

    # Stella first, uploading points as they're embedded; then the sparse vectors.
    stella = TextEmbedding(model_name=STELLA)
    start = time.perf_counter()
    embed_s = 0.0
    vectors = stella.embed(texts)
    for offset, batch in batches(chunks, BATCH_SIZE):
        t = time.perf_counter()
        dense = [next(vectors).tolist() for _ in batch]
        embed_s += time.perf_counter() - t
        client.upsert(name, wait=True, points=[
            models.PointStruct(id=offset + i, vector={"stella": v}, payload=chunk.payload)
            for i, (chunk, v) in enumerate(zip(batch, dense))
        ])
        if offset % (BATCH_SIZE * 50) == 0:
            print(f"stella {offset}/{len(chunks)}, {embed_s / 60:.1f} min embedding", flush=True)
    stella_total = time.perf_counter() - start
    stella_embed = embed_s
    del stella

    sparse_model = SparseTextEmbedding(model_name=SPARSE)
    start = time.perf_counter()
    embed_s = 0.0
    vectors = sparse_model.embed(texts)
    for offset, batch in batches(chunks, BATCH_SIZE):
        t = time.perf_counter()
        sparse = [next(vectors) for _ in batch]
        embed_s += time.perf_counter() - t
        client.update_vectors(name, wait=True, points=[
            models.PointVectors(
                id=offset + i,
                vector={"sparse": models.SparseVector(indices=s.indices.tolist(), values=s.values.tolist())},
            )
            for i, s in enumerate(sparse)
        ])
        if offset % (BATCH_SIZE * 50) == 0:
            print(f"sparse {offset}/{len(chunks)}, {embed_s / 60:.1f} min embedding", flush=True)
    sparse_total = time.perf_counter() - start

    count = client.count(name, exact=True).count
    print(f"\n| Strategy | Points | Stella embedding (min) | Sparse embedding (min) | Total with upload (min) |")
    print("|---|---|---|---|---|")
    print(f"| {args.strategy} | {count} | {stella_embed / 60:.1f} | {embed_s / 60:.1f} "
          f"| {(stella_total + sparse_total) / 60:.1f} |")
    if count != len(chunks):
        raise SystemExit(f"uploaded {count} points, expected {len(chunks)}")


if __name__ == "__main__":
    main()
