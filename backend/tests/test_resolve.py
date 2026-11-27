import json
import math
from collections import Counter
from types import SimpleNamespace

from backend.app.embeddings import unit
from backend.app.ingest.resolve import (
    LLMJudge,
    aliases_for,
    collect_mentions,
    is_acronym_pair,
    resolve_mentions,
    write_merges,
)
from backend.app.ontology import ChunkExtraction, Entity


def vec(angle_degrees: float) -> list[float]:
    """2-D unit vector. cos(angle between two of these) is their similarity."""
    rad = math.radians(angle_degrees)
    return unit([math.cos(rad), math.sin(rad)])


def fake_embedder(angles: dict[str, float]):
    """Map "Type: name" texts to fixed vectors; records every batch it was asked for."""
    calls: list[list[str]] = []

    def embed(texts: list[str]) -> list[list[float]]:
        calls.append(texts)
        return [vec(angles[text]) for text in texts]

    embed.calls = calls
    return embed


# cos(10 deg) = 0.985 (merge), cos(30 deg) = 0.866 (grey zone), cos(60 deg) = 0.5 (separate)
def run(mentions, angles, judge=None):
    return resolve_mentions(
        Counter(mentions),
        embed=fake_embedder(angles),
        threshold=0.90,
        grey_low=0.80,
        judge=judge,
    )


def test_collect_mentions_counts_per_type_and_name():
    extractions = [
        ChunkExtraction(entities=[Entity(type="Method", name="BERT", confidence=0.9)]),
        ChunkExtraction(
            entities=[
                Entity(type="Method", name="BERT", confidence=0.9),
                Entity(type="Dataset", name="BERT", confidence=0.9),
            ]
        ),
    ]
    assert collect_mentions(extractions) == Counter({("Method", "BERT"): 2, ("Dataset", "BERT"): 1})


def test_same_normalised_name_merges_into_most_frequent_form():
    result = run(
        {("Method", "BERT"): 5, ("Method", "bert"): 2},
        {"Method: BERT": 0, "Method: bert": 80},  # vectors far apart: normalization wins
    )
    assert result.canonical("Method", "bert") == "BERT"
    [merge] = result.merges
    assert (merge.score, merge.reason) == (1.0, "same-normalised-name")


def test_embedding_above_threshold_merges():
    result = run(
        {("Method", "Retrieval-Augmented Generation"): 3, ("Method", "RAG"): 1},
        {"Method: Retrieval-Augmented Generation": 0, "Method: RAG": 10},
    )
    assert result.canonical("Method", "RAG") == "Retrieval-Augmented Generation"
    assert result.merges[0].reason == "embedding"


def test_grey_zone_asks_judge_and_follows_its_answer():
    mentions = {("Method", "GPT-3"): 2, ("Method", "GPT-4"): 1}
    angles = {"Method: GPT-3": 0, "Method: GPT-4": 30}
    asked = []

    def says_no(node_type, name, canonical):
        asked.append((node_type, name, canonical))
        return False

    separate = run(mentions, angles, judge=says_no)
    assert asked == [("Method", "GPT-4", "GPT-3")]
    assert separate.canonical("Method", "GPT-4") == "GPT-4"
    assert separate.judge_calls == 1

    merged = run(mentions, angles, judge=lambda *_: True)
    assert merged.canonical("Method", "GPT-4") == "GPT-3"
    assert merged.merges[0].reason == "llm"


def test_grey_zone_without_judge_stays_separate():
    result = run({("Method", "A"): 2, ("Method", "B"): 1}, {"Method: A": 0, "Method: B": 30})
    assert result.merges == []
    assert result.entity_count == 2


def test_judge_error_counts_as_different():
    def broken(*_):
        raise RuntimeError("model rejected the request")

    result = run(
        {("Method", "A"): 2, ("Method", "B"): 1}, {"Method: A": 0, "Method: B": 30}, broken
    )
    assert result.merges == [] and result.judge_errors == 1


def test_far_names_are_never_judged():
    calls = []
    run(
        {("Method", "A"): 2, ("Method", "B"): 1},
        {"Method: A": 0, "Method: B": 60},
        judge=lambda *args: calls.append(args) or True,
    )
    assert calls == []


def test_types_are_resolved_separately():
    result = run(
        {("Method", "BERT"): 1, ("Dataset", "BERT"): 1},
        {"Method: BERT": 0, "Dataset: BERT": 0},  # identical vectors, still not merged
    )
    assert result.merges == [] and result.entity_count == 2


def test_no_chaining_through_merged_variants():
    # B merges into A (10 deg). C is 10 deg from B but 20 deg from A (0.94 -> still a merge
    # into A); D is 10 deg from C but 30 deg from A: it must be compared with A only.
    result = run(
        {("Method", "A"): 4, ("Method", "B"): 3, ("Method", "C"): 2, ("Method", "D"): 1},
        {"Method: A": 0, "Method: B": 10, "Method: C": 20, "Method: D": 30},
    )
    assert result.canonical("Method", "B") == "A"
    assert result.canonical("Method", "C") == "A"
    assert result.canonical("Method", "D") == "D"  # 0.866 vs A: grey zone, no judge


def test_order_is_count_then_alphabetical():
    embed = fake_embedder({"Task: b": 0, "Task: a": 90, "Task: c": 180})
    resolve_mentions(
        Counter({("Task", "b"): 1, ("Task", "c"): 2, ("Task", "a"): 1}),
        embed=embed,
        threshold=0.9,
        grey_low=0.8,
    )
    assert embed.calls == [["Task: c", "Task: a", "Task: b"]]


def test_aliases_and_merge_log(tmp_path):
    result = run(
        {("Method", "BERT"): 5, ("Method", "bert"): 2, ("Method", "Bert"): 1},
        {"Method: BERT": 0, "Method: bert": 0, "Method: Bert": 0},
    )
    assert aliases_for(result) == {("Method", "BERT"): ["Bert", "bert"]}

    path = tmp_path / "merges.jsonl"
    write_merges(result.merges, path)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert {row["name"] for row in rows} == {"bert", "Bert"}
    assert set(rows[0]) == {"type", "name", "canonical", "score", "reason"}


def test_llm_judge_parses_answer_and_caches(tmp_path):
    requests = []

    def create(**kwargs):
        requests.append(kwargs)
        content = json.dumps({"same": True, "reason": "acronym"})
        message = SimpleNamespace(content=content)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    cache_path = tmp_path / "judgements.json"
    judge = LLMJudge(client, "strong", cache_path=cache_path)

    assert judge("Method", "RAG", "Retrieval-Augmented Generation") is True
    assert judge("Method", "Retrieval-Augmented Generation", "RAG") is True  # same pair
    assert len(requests) == 1
    assert "temperature" not in requests[0]
    assert requests[0]["response_format"]["type"] == "json_schema"

    reloaded = LLMJudge(client, "strong", cache_path=cache_path)  # cache survives re-runs
    assert reloaded("Method", "RAG", "Retrieval-Augmented Generation") is True
    assert len(requests) == 1


def test_is_acronym_pair():
    assert is_acronym_pair("RAG", "Retrieval-Augmented Generation")
    assert is_acronym_pair("Retrieval Augmented Generation", "rag")
    assert not is_acronym_pair("RAG", "Retrieval")  # one word: not an expansion
    assert not is_acronym_pair("MASS-RAG", "RAG")
    assert not is_acronym_pair("RAG", "Reinforcement Agent")


def test_acronym_pair_is_judged_even_when_embeddings_are_far():
    mentions = {("Method", "Retrieval-Augmented Generation"): 2, ("Method", "RAG"): 1}
    angles = {"Method: Retrieval-Augmented Generation": 0, "Method: RAG": 80}

    merged = run(mentions, angles, judge=lambda *_: True)
    assert merged.canonical("Method", "RAG") == "Retrieval-Augmented Generation"
    assert merged.merges[0].reason == "acronym-llm"

    assert run(mentions, angles).merges == []  # no judge: never merged on initials alone
