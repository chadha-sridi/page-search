"""Time embedding the whole site with the planned models, for each chunking strategy.

Reads the records the crawler wrote (`data/abstracts.jsonl`), splits them into
sentences the way `encode.py` does, builds the points of each chunking
strategy with `bench_chunking.py`, embeds a random sample of each with each
model, and estimates the time for all of them. Connects to no Qdrant cluster.

    python -m indexer.bench_embed --sample 600
"""

import argparse
import json
import os
import platform
import random
import statistics
import time
from collections import defaultdict

import fastembed
from blingfire import text_to_sentences
from fastembed import SparseTextEmbedding, TextEmbedding
from tokenizers import Tokenizer

from indexer.bench_chunking import Chunk, Settings, page_chunks
from indexer.config import DATA_DIR

STELLA = "Qdrant/stella-en-400M-v5-doc-onnx"
MODELS = (
    (STELLA, TextEmbedding),
    ("opensearch-project/opensearch-neural-sparse-encoding-doc-v3-gte", SparseTextEmbedding),
)
# Chunk sizes in Stella tokens; None keeps one point per sentence, as today.
STRATEGIES = {"sentences": None, "chunks-240": 240, "chunks-450": 450}
SEED = 7


def sentence_points(path: str) -> list[list[dict]]:
    """Each page's sentences in crawl order, with the payload encode.py stores."""
    pages: dict[str, list[dict]] = defaultdict(list)
    with open(path) as f:
        for line in f:
            record = json.loads(line)
            for sentence in text_to_sentences(record["text"]).split("\n"):
                pages[record["url"]].append({**record, "text": sentence})
    return list(pages.values())


def strategy_chunks(pages: list[list[dict]], max_tokens: int | None, count) -> list[Chunk]:
    """The points of one strategy, each with a "Page title / Heading / " prefix."""
    settings = Settings(max_tokens=max_tokens, context=True)
    return [chunk for page in pages for chunk in page_chunks(page, settings, count)]


def strategy_texts(pages: list[list[dict]], max_tokens: int | None, count) -> list[str]:
    return [chunk.embed_text for chunk in strategy_chunks(pages, max_tokens, count)]


def stella_counter():
    """Counts tokens with Stella's tokenizer, without truncating."""
    tokenizer = Tokenizer.from_pretrained(STELLA)
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return lambda text: len(tokenizer.encode(text).ids)


def time_model(model, texts: list[str], parallel: int | None) -> float:
    """Texts per second."""
    list(model.embed(texts[:16]))  # warm up
    start = time.perf_counter()
    count = sum(1 for _ in model.embed(texts, parallel=parallel))
    return count / (time.perf_counter() - start)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=int, default=600, help="texts timed per strategy")
    parser.add_argument("--parallel", type=int, nargs="*", default=[0, 4],
                        help="0 runs in one process; 4 is what encode.py uses")
    args = parser.parse_args()

    count = stella_counter()
    print(f"fastembed {fastembed.__version__}, Python {platform.python_version()}, {os.cpu_count()} CPUs")
    pages = sentence_points(os.path.join(DATA_DIR, "abstracts.jsonl"))
    texts = {name: strategy_texts(pages, size, count) for name, size in STRATEGIES.items()}
    for name, items in texts.items():
        tokens = [count(t) for t in random.Random(SEED).sample(items, min(2000, len(items)))]
        print(f"{name}: {len(items)} points, Stella tokens per point: median {statistics.median(tokens):.0f}, "
              f"mean {statistics.mean(tokens):.0f}, max {max(tokens)}")
    print()

    rows = []
    for model_name, loader in MODELS:
        start = time.perf_counter()
        model = loader(model_name=model_name)
        print(f"{model_name} loaded in {time.perf_counter() - start:.0f} s", flush=True)
        for name, items in texts.items():
            sample = random.Random(SEED).sample(items, min(args.sample, len(items)))
            for parallel in args.parallel:
                per_s = time_model(model, sample, parallel or None)
                row = {"model": model_name, "strategy": name, "points": len(items), "parallel": parallel or 1,
                       "per_s": round(per_s, 2), "full_site_min": round(len(items) / per_s / 60, 1)}
                rows.append(row)
                print(json.dumps(row), flush=True)

    print("\n| Model | Strategy | Points | Parallel | Points/s | Full site (min) |\n|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['model'].split('/')[-1]} | {r['strategy']} | {r['points']} | {r['parallel']} "
              f"| {r['per_s']} | {r['full_site_min']} |")


if __name__ == "__main__":
    main()
