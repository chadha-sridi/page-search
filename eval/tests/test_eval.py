import json

import pytest

import agreement
import build_typing
import compare
import pool
from labels import lookup, rescore
from metrics import page_key, score, split_of, summarize
from run import cut
from stats import mean_ci, paired_diff_ci


def test_page_key_ignores_slashes_anchors_and_queries():
    assert page_key("documentation/x") == page_key("/documentation/x/#y") == page_key("/documentation/x/?a=1")


def test_score_first_relevant_rank():
    s = score(["/a/", "/b/", "/c/"], ["/b/"])
    assert (s["rank"], s["rr"], s["hit1"], s["hit5"]) == (2, 0.5, False, True)


def test_score_relevant_below_top5_counts_as_miss():
    s = score(["/a/", "/b/", "/c/", "/d/", "/e/", "/f/"], ["/f/"])
    assert s["rank"] is None and s["rr"] == 0 and s["ndcg5"] == 0


def test_ndcg_is_one_when_all_relevant_pages_lead():
    assert score(["/a/", "/b/", "/c/"], ["/a/", "/b/"])["ndcg5"] == pytest.approx(1.0)


def test_unjudged_share_counts_pages_no_judge_saw():
    s = score(["/a/", "/b/", "/c/", "/d/"], ["/a/"], judged=["/b/"])
    assert s["unjudged5"] == 0.5


def test_split_is_stable_and_ignores_case_and_spaces():
    assert split_of("Hybrid  Search") == split_of("hybrid search")
    assert {split_of(f"query {i}") for i in range(50)} == {"dev", "test"}


def test_cut_keeps_labels_of_full_query():
    parts = cut({"query": "quantization", "set": "real", "relevant": ["/q/"]})
    assert [p["query"] for p in parts] == ["qua", "quant", "quantiza"]
    assert all(p["full"] == "quantization" and p["relevant"] == ["/q/"] for p in parts)


def test_summarize_skips_errors_in_means():
    results = [
        {"set": "real", "ms": 10, "relevant": ["/a/"], **score(["/a/"], ["/a/"])},
        {"set": "real", "error": "timeout"},
    ]
    row = summarize(results)[0]
    assert (row["queries"], row["errors"], row["mrr"]) == (2, 1, 1.0)


def test_paired_interval_excludes_zero_for_consistent_gain():
    diff, low, _ = paired_diff_ci([0.0] * 50, [1.0] * 40 + [0.0] * 10)
    assert diff == pytest.approx(0.8) and low > 0


def test_mean_interval_contains_mean():
    mean, low, high = mean_ci([0.0, 1.0] * 20)
    assert low < mean < high


def test_paired_rejects_unequal_lengths():
    with pytest.raises(ValueError):
        paired_diff_ci([1.0], [1.0, 2.0])


def test_rescore_uses_new_labels():
    result = {"set": "real", "query": "x", "pages": ["/a/", "/b/"], "relevant": ["/b/"]}
    labels = {("real", "x", ""): {"query": "x", "relevant": ["/a/"], "judged": ["/a/", "/b/"]}}
    assert rescore([result], labels)[0]["rank"] == 1


def test_rescore_scores_partials_with_full_query_labels():
    result = {"set": "real:first-3", "query": "qua", "full": "quant", "pages": ["/q/"], "relevant": []}
    assert rescore([result], {("real", "quant", ""): {"query": "quant", "relevant": ["/q/"]}})[0]["rr"] == 1.0


def test_compare_scores_old_runs_from_saved_pages(tmp_path):
    path = tmp_path / "old.jsonl"
    path.write_text(json.dumps({"set": "real", "query": "x", "pages": ["/a/"], "relevant": ["/a/"], "hit@1": True}))
    assert compare.scored(str(path), None)[0]["hit1"] is True


def test_pool_collects_only_unjudged_pages(tmp_path):
    run = tmp_path / "new.jsonl"
    run.write_text(json.dumps({"set": "real", "query": "x", "pages": ["/a/", "/b/", "/c/"]}))
    labels = {("real", "x", ""): {"query": "x", "relevant": ["/a/"], "judged": ["/b/"]}}
    assert pool.unjudged_pages([str(run)], labels, 5) == {("real", "x", ""): {"/c/": ["new"]}}


def test_labels_match_section_before_text():
    real = {"query": "sharding", "section": "documentation", "relevant": ["/doc/"]}
    course = {"query": "sharding", "section": "course", "relevant": ["/course/"]}
    labels = {("real", "sharding", "documentation"): real, ("real", "sharding", "course"): course}
    assert lookup(labels, "real", "sharding", "course") is course
    assert lookup(labels, "real", "sharding", "blog") is None
    assert lookup({("real", "sharding", "course"): course}, "real", "sharding", "blog") is course


def test_labels_of_one_set_never_score_another():
    real = {"set": "real", "query": "api key", "relevant": ["/real/"]}
    handwritten = {"set": "handwritten", "query": "api key", "relevant": ["/hand/"]}
    labels = {("real", "api key", ""): real, ("handwritten", "api key", ""): handwritten}
    assert lookup(labels, "real", "api key") is real
    assert lookup(labels, "real:typing", "api key") is real
    assert lookup({("handwritten", "api key", ""): handwritten}, "real", "api key") is None


def test_typing_sequences_split_on_unrelated_query_and_gap():
    rows = [
        {"ua": "u", "ts": 0, "q": "qu", "status": 200},
        {"ua": "u", "ts": 300, "q": "quant", "status": 200},
        {"ua": "u", "ts": 600, "q": "quantizatoin", "status": 200},
        {"ua": "u", "ts": 900, "q": "quantization", "status": 200},
        {"ua": "u", "ts": 1200, "q": "sharding", "status": 200},
        {"ua": "u", "ts": 60_000, "q": "sharding key", "status": 200},
    ]
    seqs = build_typing.sequences(rows)
    assert [[r["q"] for r in s] for s in seqs] == [
        ["qu", "quant", "quantizatoin", "quantization"],
        ["sharding"],
        ["sharding key"],
    ]


def test_typing_records_take_labels_and_pauses_of_final_query():
    seq = [
        {"ts": 0, "q": "qu", "qs": "section=documentation"},
        {"ts": 2500, "q": "quantization", "qs": "section=documentation"},
    ]
    labels = {"quantization": {"set": "real", "relevant": ["/q/"], "judged": ["/q/", "/r/"]}}
    [record] = build_typing.typing_records([seq], labels)
    assert record == {
        "query": "qu",
        "full": "quantization",
        "set": "real:typing",
        "section": "documentation",
        "partition": "",
        "relevant": ["/q/"],
        "judged": ["/q/", "/r/"],
        "pause_ms": 2500,
        "count": 1,
    }


def test_agreement_counts_exact_and_overlap():
    first = {"a": {"relevant": ["/x/"]}, "b": {"relevant": ["/x/", "/y/"]}, "c": {"relevant": []}}
    second = {"a": {"relevant": ["/x/"]}, "b": {"relevant": ["/y/"]}, "c": {"relevant": ["/z/"]}}
    result = agreement.compare(first, second)
    assert result["queries"] == 3
    assert result["exact"] == pytest.approx(1 / 3)
    assert result["overlap"] == pytest.approx(2 / 3)


def test_rescore_keeps_own_labels_for_unlabeled_queries():
    result = {"set": "generated", "query": "y", "pages": ["/a/"], "relevant": ["/a/"]}
    assert rescore([result], {})[0]["hit1"] is True


def test_summarize_leaves_out_queries_without_relevant_pages():
    results = [
        {"set": "real", "ms": 1, "relevant": ["/a/"], **score(["/a/"], ["/a/"])},
        {"set": "real", "ms": 1, "relevant": [], **score(["/a/"], [])},
    ]
    row = summarize(results)[0]
    assert (row["queries"], row["answerable"], row["mrr"]) == (2, 1, 1.0)


def test_pool_skips_partial_queries_unless_asked(tmp_path):
    run = tmp_path / "new.jsonl"
    run.write_text(json.dumps({"set": "real:typing", "query": "x", "full": "xy", "pages": ["/c/"]}))
    labels = {("real", "xy", ""): {"query": "xy", "relevant": ["/a/"]}}
    assert pool.unjudged_pages([str(run)], labels, 5) == {}
    assert pool.unjudged_pages([str(run)], labels, 5, partials=True) == {("real", "xy", ""): {"/c/": ["new"]}}


def test_typing_keeps_only_partials_on_the_way_to_the_final_query():
    assert build_typing.on_the_way("quant", "quantization")
    assert build_typing.on_the_way("quantz", "quantization")
    assert not build_typing.on_the_way("asyncclien", "async")
    assert not build_typing.on_the_way("hybrid", "quantization")


def test_pure_scope_drops_the_docs_filter_and_every_boost():
    searchers_qdrant = pytest.importorskip("searchers_qdrant")
    docs = {"query": "q", "section": "documentation", "partition": "cloud"}
    blog = {"query": "q", "section": "blog", "partition": "cloud"}
    assert searchers_qdrant.scope(docs, "pure") == ([], [])
    assert searchers_qdrant.scope(blog, "pure") == ([], [])
    # The other options are unchanged: `none` keeps the docs filter, `prod` adds the boosts.
    conditions, boosts = searchers_qdrant.scope(docs, "none")
    assert len(conditions) == 1 and boosts == []
    conditions, boosts = searchers_qdrant.scope(blog, "prod")
    assert conditions == [] and [b for _, b in boosts] == [0.2, 0.1]


def test_pure_search_sends_no_filter_and_no_formula():
    searchers_qdrant = pytest.importorskip("searchers_qdrant")

    class Point:
        def __init__(self, pid, url):
            self.id, self.score, self.payload = pid, 1.0, {"url": url}

    class Client:
        def __init__(self):
            self.calls = []

        def query_points(self, collection, **kwargs):
            self.calls.append(kwargs)
            return type("R", (), {"points": [Point(1, "/documentation/a/"), Point(2, "/blog/b/")]})()

    client = Client()
    docs = {"query": "q", "section": "documentation", "partition": "cloud"}
    pages = searchers_qdrant.search_points(client, "c", docs, [0.1], None, "dense", 10, "pure")
    assert pages == ["/documentation/a/", "/blog/b/"]
    call = client.calls[-1]
    assert call.get("query_filter") is None and "prefetch" not in call
    searchers_qdrant.search_points(client, "c", docs, [0.1], None, "dense", 10, "prod")
    # Production on a docs page: the docs filter inside a prefetch, and a boost formula on top.
    prod = client.calls[-1]
    assert prod["prefetch"].filter is not None and prod["query"].formula is not None


def test_page_types_and_type_boosts_add_each_type_its_weight():
    searchers_qdrant = pytest.importorskip("searchers_qdrant")
    types = {
        "/documentation/concepts/x/": "docs",
        "/documentation/search-tuning/hybrid-search/": "guide",
        "/documentation/tutorials-basics/x/": "tutorial",
        "/learn/": "tutorial",
        "/documentation/frameworks/x/": "integration",
        "/course/a/b/": "course",
        "/blog/x/": "blog",
        "/pricing/": "other",
    }
    assert {p: searchers_qdrant.page_type(p) for p in types} == types
    weights = searchers_qdrant.parse_type_boost("docs=0.05/guide=0.05/tutorial=-0.02/blog=-0.01")
    boosts = searchers_qdrant.type_boosts(weights)

    def added(path: str) -> float:
        parts = path.strip("/").split("/")
        payload = {"sections": ["/".join(parts[: i + 1]) for i in range(len(parts))]}
        return sum(b for c, b in boosts if searchers_qdrant.matches(c, payload))

    expected = {"docs": 0.05, "guide": 0.05, "tutorial": -0.02, "integration": 0.0, "blog": -0.01, "other": 0.0}
    for path, kind in types.items():
        assert added(path) == pytest.approx(expected.get(kind, 0.0)), path
    with pytest.raises(SystemExit):
        searchers_qdrant.parse_type_boost("other=0.1")


def test_grid_configs_without_a_type_boost_keep_their_names():
    grid = pytest.importorskip("grid")
    plain = grid.parse_config("dense::100")
    assert "type_boost" not in plain
    assert grid.config_name("x", "sent", "stella", plain) == "x-sent-stella-dense-100"
    pytest.importorskip("searchers_qdrant")
    boosted = grid.parse_config("dense::100:::docs=0.05/tutorial=-0.02")
    assert grid.config_name("x", "sent", "stella", boosted) == "x-sent-stella-dense-100-tdocs0.05-tutorial-0.02"
