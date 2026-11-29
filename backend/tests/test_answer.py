from types import SimpleNamespace

from backend.app.query.answer import (
    REDIRECT_MARKER,
    build_context,
    extract_citations,
    fact_to_statement,
    generate_answer,
    strip_citations,
    validate_citations,
)


def fact(src, rel, dst, chunks, src_label="Method", dst_label="Method"):
    return {
        "src": src,
        "src_label": src_label,
        "rel": rel,
        "dst": dst,
        "dst_label": dst_label,
        "chunks": chunks,
    }


def passage(chunk_id, text="some text"):
    return {"chunk_id": chunk_id, "doc_id": chunk_id.split(":")[0], "text": text}


def fetcher(log):
    def fetch(ids):
        log.append(list(ids))
        return [passage(i, f"text of {i}") for i in ids]

    return fetch


# ---------------------------------------------------------------------------
# 2D assemble context
# ---------------------------------------------------------------------------
def test_fact_statement_format_and_long_names():
    line = fact_to_statement(fact("Self-RAG", "IMPROVES_ON", "RAG", []), ["2310.1:0"])
    assert line == "Self-RAG (Method) -[IMPROVES_ON]-> RAG (Method) (evidence: 2310.1:0)"
    title = "A" * 200
    assert len(fact_to_statement(fact(title, "PROPOSES", "X", []), []).split(" (")[0]) == 80


def test_vector_hits_first_then_fact_chunks_deduped_and_capped():
    log = []
    facts = [
        fact("A", "USES", "B", ["v:0", "f:1", "f:2", "f:3"]),  # only first 3 considered
        fact("C", "USES", "D", ["f:1", "f:4"]),
    ]
    ctx = build_context(facts, [passage("v:0")], fetcher(log), max_fact_chunks=2)
    assert log == [["f:1", "f:2"]]  # v:0 already present; capped at 2
    assert [p["chunk_id"] for p in ctx.passages] == ["v:0", "f:1", "f:2"]


def test_only_included_chunks_are_citable_or_shown():  # 2D.5 closed
    facts = [fact("A", "USES", "B", ["f:1", "f:2", "f:3"])]
    ctx = build_context(facts, [], fetcher([]), max_fact_chunks=1)
    assert ctx.allowed_ids == {"f:1"}
    assert "(evidence: f:1)" in ctx.text and "f:2" not in ctx.text


def test_layout_and_empty_blocks():
    ctx = build_context([], [passage("v:0", "hello")], None)
    assert ctx.text == "PASSAGES:\n[v:0] hello"
    both = build_context([fact("A", "USES", "B", ["v:0"])], [passage("v:0")], None)
    assert both.text.index("GRAPH FACTS:") < both.text.index("PASSAGES:")


# ---------------------------------------------------------------------------
# 2E.2 citations
# ---------------------------------------------------------------------------
def test_extracts_single_combined_and_repeated_citations():
    text = "A [2401.1:0]. B [2401.1:0, cs_0112017:1; 2402.2:3]. See [Table 1]."
    assert extract_citations(text) == ["2401.1:0", "cs_0112017:1", "2402.2:3"]


def test_validation_flags_invalid_and_uncited_answers():
    allowed = {"2401.1:0"}
    assert validate_citations("Yes [2401.1:0].", allowed).ok
    bad = validate_citations("Yes [2401.1:0] [9999.9:9].", allowed)
    assert bad.invalid == ["9999.9:9"] and not bad.ok
    assert validate_citations("Yes, it does.", allowed).uncited  # 2E.2.4 closed
    refusal = validate_citations("The indexed papers do not answer this.", allowed)
    assert refusal.uncited and not refusal.ok  # refusals are no longer accepted


def test_strip_keeps_sentences_and_valid_ids():
    text = "A [x:1]. B [x:1, bad:2]. C [bad:2]. D [Table 1]."
    assert strip_citations(text, {"bad:2"}) == "A [x:1]. B [x:1]. C. D [Table 1]."


# ---------------------------------------------------------------------------
# 2E.1 / 2E.3 generate and repair
# ---------------------------------------------------------------------------
class FakeClient:
    def __init__(self, *answers):
        self.answers, self.requests = list(answers), []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        message = SimpleNamespace(content=self.answers.pop(0))
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def run(*answers):
    client = FakeClient(*answers)
    result = generate_answer("q", [], [passage("2401.1:0")], client=client, model="m")
    return result, client


def test_valid_answer_needs_one_call():
    result, client = run("RAG helps [2401.1:0].")
    assert result.citations_ok and result.cited_ids == ["2401.1:0"] and not result.repaired
    assert len(client.requests) == 1
    assert "[2401.1:0] some text" in client.requests[0]["messages"][1]["content"]


def test_invalid_citation_is_repaired_once():
    result, client = run("RAG helps [9999.9:9].", "RAG helps [2401.1:0].")
    assert result.citations_ok and result.repaired
    repair_message = client.requests[1]["messages"][-1]["content"]
    assert "9999.9:9" in repair_message and "2401.1:0" in repair_message


def test_second_failure_strips_and_flags():
    result, _ = run("A [9999.9:9].", "A [9999.9:9] and B [2401.1:0].")
    assert not result.citations_ok
    assert result.text == "A and B [2401.1:0]."
    assert result.cited_ids == ["2401.1:0"] and result.invalid_ids == ["9999.9:9"]


def test_uncited_answer_gets_a_repair_attempt():
    result, client = run("RAG helps.", "RAG helps [2401.1:0].")
    assert result.citations_ok and result.repaired
    assert "no citations" in client.requests[1]["messages"][-1]["content"]


def test_prompt_allows_partial_answers():
    from backend.app.query.answer import ANSWER_SYSTEM

    assert "answer the covered parts" in ANSWER_SYSTEM
    assert "never fill gaps from general knowledge" in ANSWER_SYSTEM
    # a partial answer has citations, so it passes the check without a repair
    result, client = run("Graph RAG uses graphs [2401.1:0]. The papers do not cover hybrid RAG.")
    assert result.citations_ok and not result.repaired and len(client.requests) == 1


def test_refusal_is_repaired_into_a_cited_redirect():
    redirect = (
        "That's a reasonable question, but I answer only from the indexed RAG papers, and "
        "they don't cover hybrid RAG.\n"
        f'{REDIRECT_MARKER} "How does graph RAG work?"\n'
        "Graph RAG models relations between knowledge pieces [2401.1:0]."
    )
    result, client = run("The indexed papers do not answer this.", redirect)
    assert result.citations_ok and result.repaired and result.redirected
    repair = client.requests[1]["messages"][-1]["content"]
    assert "Do not refuse" in repair


def test_prompt_requires_redirect_instead_of_refusal():
    from backend.app.query.answer import ANSWER_SYSTEM

    assert "Never refuse" in ANSWER_SYSTEM and REDIRECT_MARKER in ANSWER_SYSTEM
    assert "do not answer this" not in ANSWER_SYSTEM
