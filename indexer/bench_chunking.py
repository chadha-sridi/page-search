"""Chunking strategies for the embedding benchmark (copied from the December
experiments, `experiments/chunking.py`, with `/` as the separator).

The input is one page's sentence points in crawl order, with the payload
`encode.py` builds: `text`, `tag`, `location`, `titles`, `url`.
`titles` is `[page title]` for headings and `[page title, current heading]`
for body text.

The rules, each a parameter so the strategy can change:

1. Headings stay points of their own, so the search's heading tiers work.
2. Body text (`p`, `li`) is packed into chunks of up to `max_tokens` tokens,
   counted with the model's tokenizer, including the prefixes. Without
   `max_tokens`, every sentence stays its own point.
3. A chunk never crosses a heading: it holds text of one section only.
4. Chunks are made of whole elements (consecutive sentences with the same
   `location`); an element is split, between sentences, only if it doesn't
   fit in a chunk by itself.
5. No overlap between chunks.
6. With `context`, the embedded text starts with `Page title / Heading / `.
   The stored `text` stays as it is, for display and highlighting.
7. A chunk's payload is its first sentence's, so `location` scrolls to the
   start of the chunk. `sentences` keeps the sentences it's made of.
"""

from dataclasses import dataclass
from typing import Callable, Iterable

HEADING_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
# Same separator as encode.py.
CONTEXT_SEPARATOR = " / "


@dataclass
class Settings:
    max_tokens: int | None = None
    context: bool = False
    # Put before every document text, such as `passage: ` for e5 models.
    doc_prefix: str = ""


@dataclass
class Chunk:
    payload: dict
    # The text that's embedded: prefixes, then the text.
    embed_text: str
    tokens: int


def context_prefix(payload: dict) -> str:
    titles = [t.strip() for t in payload.get("titles") or [] if t and t.strip()]
    return CONTEXT_SEPARATOR.join(titles) + CONTEXT_SEPARATOR if titles else ""


def _prefixes(payload: dict, settings: Settings) -> str:
    return settings.doc_prefix + (context_prefix(payload) if settings.context else "")


def _elements(points: list[dict]) -> Iterable[list[dict]]:
    """Consecutive points with the same `location`: the sentences of one element."""
    element: list[dict] = []
    for point in points:
        if element and point["location"] != element[-1]["location"]:
            yield element
            element = []
        element.append(point)
    if element:
        yield element


def _sections(points: list[dict]) -> Iterable[tuple[str, list[dict]]]:
    """Runs of points, each a single heading ("heading") or the body text
    under one heading ("body")."""
    body: list[dict] = []
    for point in points:
        if point["tag"] in HEADING_TAGS:
            if body:
                yield "body", body
                body = []
            yield "heading", [point]
        else:
            if body and point.get("titles") != body[-1].get("titles"):
                yield "body", body
                body = []
            body.append(point)
    if body:
        yield "body", body


def _chunk(sentences: list[dict], settings: Settings, count: Callable[[str], int]) -> Chunk:
    text = " ".join(s["text"] for s in sentences)
    embed_text = _prefixes(sentences[0], settings) + text
    payload = {**sentences[0], "text": text}
    if len(sentences) > 1:
        payload["sentences"] = [s["text"] for s in sentences]
    return Chunk(payload=payload, embed_text=embed_text, tokens=count(embed_text))


def _pack(body: list[dict], settings: Settings, count: Callable[[str], int]) -> list[Chunk]:
    """Pack the body text under one heading into chunks of at most
    `settings.max_tokens` tokens, by whole elements when they fit."""
    limit = settings.max_tokens
    chunks: list[Chunk] = []
    current: list[dict] = []

    def fits(sentences: list[dict]) -> bool:
        return _chunk(sentences, settings, count).tokens <= limit

    def flush() -> None:
        nonlocal current
        if current:
            chunks.append(_chunk(current, settings, count))
            current = []

    for element in _elements(body):
        if fits(current + element):
            current += element
            continue
        flush()
        if fits(element):
            current = list(element)
            continue
        # The element is too long on its own: split it between sentences.
        # A single sentence longer than the limit stays whole, and the model
        # truncates it.
        for sentence in element:
            if current and not fits(current + [sentence]):
                flush()
            current.append(sentence)
    flush()
    return chunks


def page_chunks(points: list[dict], settings: Settings, count: Callable[[str], int]) -> list[Chunk]:
    """The points of a variant for one page's sentence points, in page order."""
    chunks: list[Chunk] = []
    for kind, run in _sections(points):
        if kind == "heading" or settings.max_tokens is None:
            chunks += [_chunk([point], settings, count) for point in run]
        else:
            chunks += _pack(run, settings, count)
    return chunks
