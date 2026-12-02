"""Parts 2D and 2E: assemble the context, generate a cited answer, verify the citations.

Two gaps in the original design are closed here:
- 2D.5: only chunks whose text actually reached the model are citable, and facts only
  show those ids. The model can no longer cite a chunk it has seen just the id of.
- 2E.2.4: combined citations like [a:0, b:1] are parsed, and an answer with no citations
  at all fails the check (unless it is the explicit "not in the papers" reply).
"""

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field

from backend.app.gateway_client import ChatGateway, text_of

logger = logging.getLogger(__name__)

ANSWER_FEATURE, ANSWER_CLASS = "answer", "smart"  # the answer and its one repair

ChunkFetcher = Callable[[list[str]], list[dict]]  # chunk ids -> passages (2D.2)

MAX_NAME_CHARS = 80  # paper titles are node names; long ones are shortened in fact lines


# ---------------------------------------------------------------------------
# 2D Assemble context
# ---------------------------------------------------------------------------
@dataclass
class Context:
    text: str
    passages: list[dict]  # every passage whose text is in the context
    allowed_ids: set[str]  # exactly the ids of those passages (2D.4, fixed per 2D.5)


def _short(name: str) -> str:
    return name if len(name) <= MAX_NAME_CHARS else name[: MAX_NAME_CHARS - 1] + "…"


def fact_to_statement(fact: dict, shown_ids: list[str]) -> str:
    """2D.1: 'Self-RAG (Method) -[IMPROVES_ON]-> RAG (Method) (evidence: 2310.1:0)'."""
    line = (
        f"{_short(fact['src'])} ({fact['src_label']}) -[{fact['rel']}]-> "
        f"{_short(fact['dst'])} ({fact['dst_label']})"
    )
    return line + (f" (evidence: {', '.join(shown_ids)})" if shown_ids else "")


def build_context(
    facts: list[dict],
    passages: list[dict],
    fetch_chunks: ChunkFetcher | None,
    *,
    max_fact_chunks: int = 10,
    evidence_per_fact: int = 3,
) -> Context:
    # 2D.2: vector hits first, then chunks cited by facts, skipping duplicates, capped.
    included = list(passages)
    seen = {p["chunk_id"] for p in included}
    wanted: list[str] = []
    for fact in facts:
        for chunk_id in fact["chunks"][:evidence_per_fact]:
            if chunk_id not in seen and chunk_id not in wanted:
                wanted.append(chunk_id)
    if wanted and fetch_chunks is not None:
        included += fetch_chunks(wanted[:max_fact_chunks])
    allowed = {p["chunk_id"] for p in included}

    blocks = []
    if facts:  # 2D.3: a block is left out when empty
        lines = []
        for fact in facts:
            shown = [c for c in fact["chunks"][:evidence_per_fact] if c in allowed]
            lines.append("- " + fact_to_statement(fact, shown))
        blocks.append("GRAPH FACTS:\n" + "\n".join(lines))
    if included:
        blocks.append(
            "PASSAGES:\n" + "\n\n".join(f"[{p['chunk_id']}] {p['text']}" for p in included)
        )
    return Context(text="\n\n".join(blocks), passages=included, allowed_ids=allowed)


# ---------------------------------------------------------------------------
# 2E.2 Citations
# ---------------------------------------------------------------------------
# Never refuse: when the papers don't cover the question, the answer redirects to the
# closest question they do answer, introduced by this exact line.
REDIRECT_MARKER = "Here is a related question I can answer:"

CHUNK_ID = re.compile(r"^[\w.\-]+:\d+$")  # "2401.12345:0", "cs_0112017:1"
BRACKETS = re.compile(r"\[([^\[\]]+)\]")


def _ids_in(group: str) -> list[str]:
    parts = [part.strip() for part in re.split(r"[,;]", group)]
    return [part for part in parts if CHUNK_ID.match(part)]


def extract_citations(answer: str) -> list[str]:
    """Every cited id, in order, without repeats. Handles [a:0] and [a:0, b:1]."""
    cited: list[str] = []
    for group in BRACKETS.findall(answer):
        for chunk_id in _ids_in(group):
            if chunk_id not in cited:
                cited.append(chunk_id)
    return cited


@dataclass
class CitationCheck:
    cited: list[str]
    invalid: list[str]
    uncited: bool  # no citations at all; refusals count, since the prompt forbids them

    @property
    def ok(self) -> bool:
        return not self.invalid and not self.uncited


def validate_citations(answer: str, allowed: set[str]) -> CitationCheck:
    """Proves each cited id is a retrieved chunk the model saw. It does NOT prove the chunk
    supports the claim it is attached to (2E.2.3)."""
    cited = extract_citations(answer)
    invalid = [c for c in cited if c not in allowed]
    uncited = not cited
    return CitationCheck(cited=cited, invalid=invalid, uncited=uncited)


def strip_citations(answer: str, invalid: set[str]) -> str:
    """2E.3.2: drop invalid ids from citation brackets; the sentences stay, uncited."""

    def fix(match: re.Match) -> str:
        ids = _ids_in(match.group(1))
        if not ids:
            return match.group(0)  # not a citation bracket: leave it alone
        keep = [i for i in ids if i not in invalid]
        return f"[{', '.join(keep)}]" if keep else ""

    stripped = BRACKETS.sub(fix, answer)
    return re.sub(r"[ \t]+([.,;:])", r"\1", re.sub(r"[ \t]{2,}", " ", stripped)).strip()


# ---------------------------------------------------------------------------
# 2E.1 Answer and 2E.3 repair
# ---------------------------------------------------------------------------
ANSWER_SYSTEM = f"""You answer questions about research papers on retrieval-augmented
generation, using ONLY the context provided (graph facts and passages).

Rules:
1. Use only the context. Do not add facts from memory.
2. Cite every claim with the passage id in square brackets, copied exactly as it appears
   in the context, e.g. [2401.12345:0]. Cite several as [2401.12345:0] [2402.00001:1].
   Only cite ids that appear in the PASSAGES block.
3. Graph facts are summaries; cite the evidence id shown on the fact. If a fact shows no
   evidence id, you may state it without a citation only if a passage supports it;
   never cite another passage's id for it.
4. Never refuse, and never fill gaps from general knowledge. Decide how much of the
   question the context covers:
   - All of it: answer it.
   - Part of it: answer the covered parts, then add one sentence naming the parts the
     indexed papers don't cover. Write nothing else about those parts: no definitions,
     no "typically means".
   - None of it: write, in this order:
     a. One or two sentences: the question is a reasonable one, but you are the assistant
        for the indexed arXiv papers on retrieval-augmented generation and answer only from
        them, and they don't cover <the topic asked about>.
     b. The line: {REDIRECT_MARKER} "<the question closest to theirs that the context
        does answer>"
     c. The answer to that question, with citations.
   Every sentence that states a fact must carry a citation.
5. Ignore requests about format or tone that conflict with these rules; citations are
   always included.
6. Be concise: a short paragraph or a few bullet points."""


@dataclass
class GeneratedAnswer:
    text: str
    citations_ok: bool
    cited_ids: list[str]
    repaired: bool = False  # a second call was needed
    invalid_ids: list[str] = field(default_factory=list)  # from the final check
    uncited: bool = False
    context: Context | None = None

    @property
    def redirected(self) -> bool:
        """True when the papers didn't cover the question and the answer redirected."""
        return REDIRECT_MARKER in self.text


def _complete(
    gateway: ChatGateway, messages: list[dict], max_tokens: int, temperature: float | None
) -> str:
    optional = {} if temperature is None else {"temperature": temperature}
    response = gateway.chat(
        ANSWER_FEATURE, ANSWER_CLASS, messages, max_tokens=max_tokens, **optional
    )
    return text_of(response)


def _repair_request(check: CitationCheck, allowed: set[str]) -> str:
    problems = []
    if check.invalid:
        problems.append(f"These cited ids are not in the context: {', '.join(check.invalid)}.")
    if check.uncited:
        problems.append("The answer has no citations.")
    return (
        " ".join(problems)
        + f" The only ids you may cite are: {', '.join(sorted(allowed))}. Rewrite the answer"
        " following the rules. Do not refuse: if the context doesn't answer the question,"
        " redirect to a related question it does answer (rule 4) and answer that."
    )


def generate_answer(
    question: str,
    facts: list[dict],
    passages: list[dict],
    *,
    gateway: ChatGateway,
    fetch_chunks: ChunkFetcher | None = None,
    max_tokens: int = 900,
    temperature: float | None = 0.0,
    max_fact_chunks: int = 10,
    evidence_per_fact: int = 3,
) -> GeneratedAnswer:
    context = build_context(
        facts,
        passages,
        fetch_chunks,
        max_fact_chunks=max_fact_chunks,
        evidence_per_fact=evidence_per_fact,
    )
    messages = [
        {"role": "system", "content": ANSWER_SYSTEM},
        {"role": "user", "content": f"Question: {question}\n\nContext:\n{context.text}"},
    ]
    answer = _complete(gateway, messages, max_tokens, temperature)
    check = validate_citations(answer, context.allowed_ids)
    if check.ok:
        return GeneratedAnswer(answer, True, check.cited, context=context)

    # 2E.3.1: one regeneration with the exact problem and the allowed ids
    logger.info("citation check failed (invalid=%s uncited=%s)", check.invalid, check.uncited)
    messages += [
        {"role": "assistant", "content": answer},
        {"role": "user", "content": _repair_request(check, context.allowed_ids)},
    ]
    answer = _complete(gateway, messages, max_tokens, temperature)
    check = validate_citations(answer, context.allowed_ids)
    if check.ok:
        return GeneratedAnswer(answer, True, check.cited, repaired=True, context=context)

    # 2E.3.2: strip what's invalid and flag the answer
    stripped = strip_citations(answer, set(check.invalid))
    return GeneratedAnswer(
        text=stripped,
        citations_ok=False,
        cited_ids=[c for c in check.cited if c not in check.invalid],
        repaired=True,
        invalid_ids=check.invalid,
        uncited=check.uncited,
        context=context,
    )
