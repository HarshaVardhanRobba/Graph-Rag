"""Part 1D: resolve raw entity names into canonical nodes.

Runs once, after extraction, over every mention: a name can only be matched against the
names it can see. Without it "BERT", "bert" and "BERT-base" would become three nodes.

Each name, most frequent first, is compared only against canonical names found so far:
    1. same normalized name                     -> merge (score 1.0)
    2. cosine similarity >= threshold           -> merge (embedding)
    3. grey_low <= similarity < threshold       -> ask the judge model (llm)
    4. otherwise                                -> new canonical
"""

import hashlib
import json
import logging
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path

from backend.app.embeddings import dot
from backend.app.gateway_client import ChatGateway, text_of
from backend.app.ontology import LLM_NODE_TYPES, ChunkExtraction, normalize_name

logger = logging.getLogger(__name__)

MERGES_PATH = Path("data/merges.jsonl")
JUDGE_CACHE_PATH = Path("data/resolve_judgements.json")

Mention = tuple[str, str]  # (node type, raw name)
Embedder = Callable[[list[str]], list[list[float]]]  # texts -> unit vectors
Judge = Callable[[str, str, str], bool]  # (node type, name, canonical) -> same thing?


# ---------------------------------------------------------------------------
# 1D.1 Collect mentions
# ---------------------------------------------------------------------------
def collect_mentions(extractions: Iterable[ChunkExtraction]) -> Counter[Mention]:
    """(type, raw name) -> number of chunks mentioning it. Only LLM types are resolved:
    Paper and Author come from metadata with stable ids (1D.1.2)."""
    mentions: Counter[Mention] = Counter()
    for extraction in extractions:
        for entity in extraction.entities:
            if entity.type in LLM_NODE_TYPES:
                mentions[(entity.type, entity.name)] += 1
    return mentions


# ---------------------------------------------------------------------------
# 1D.4 - 1D.5 Decide merges and pick canonical names
# ---------------------------------------------------------------------------
@dataclass
class Merge:
    type: str
    name: str
    canonical: str
    score: float
    reason: str  # same-normalised-name | embedding | llm


@dataclass
class Resolution:
    mapping: dict[Mention, Mention] = field(default_factory=dict)  # every raw name, 1D.5.2
    merges: list[Merge] = field(default_factory=list)
    judge_calls: int = 0
    judge_errors: int = 0

    def canonical(self, node_type: str, name: str) -> str:
        return self.mapping.get((node_type, name), (node_type, name))[1]

    @property
    def entity_count(self) -> int:
        return len(set(self.mapping.values()))


def _ordered_names(counts: list[tuple[str, int]]) -> list[str]:
    """Most mentioned first, ties alphabetical: deterministic, and the most frequent
    form of a name becomes its canonical (1D.2.2, 1D.5.1)."""
    return [name for name, _ in sorted(counts, key=lambda item: (-item[1], item[0]))]


def resolve_mentions(
    mentions: Counter[Mention],
    *,
    embed: Embedder,
    threshold: float,
    grey_low: float,
    judge: Judge | None = None,
) -> Resolution:
    resolution = Resolution()

    by_type: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for (node_type, name), count in mentions.items():
        by_type[node_type].append((name, count))

    for node_type in sorted(by_type):  # 1D.2.1: one pool per type
        names = _ordered_names(by_type[node_type])
        vectors = embed([f"{node_type}: {name}" for name in names])  # 1D.3

        canonicals: list[str] = []
        canonical_vectors: list[list[float]] = []
        canonical_by_norm: dict[str, str] = {}

        for name, vector in zip(names, vectors, strict=True):
            target, score, reason = _match(
                node_type,
                name,
                vector,
                canonicals,
                canonical_vectors,
                canonical_by_norm,
                threshold,
                grey_low,
                judge,
                resolution,
            )
            if target is None:  # 1D.4.3: new canonical
                canonicals.append(name)
                canonical_vectors.append(vector)
                canonical_by_norm.setdefault(normalize_name(name), name)
                resolution.mapping[(node_type, name)] = (node_type, name)
                continue
            resolution.mapping[(node_type, name)] = (node_type, target)
            resolution.merges.append(Merge(node_type, name, target, round(score, 4), reason))

    return resolution


def _match(
    node_type: str,
    name: str,
    vector: list[float],
    canonicals: list[str],
    canonical_vectors: list[list[float]],
    canonical_by_norm: dict[str, str],
    threshold: float,
    grey_low: float,
    judge: Judge | None,
    resolution: Resolution,
) -> tuple[str | None, float, str]:
    """Return (canonical to merge into or None, score, reason). Compares against canonicals
    only, never against merged variants, so merges can't chain (1D.4.4)."""
    same_norm = canonical_by_norm.get(normalize_name(name))
    if same_norm is not None:  # 1D.4.1
        return same_norm, 1.0, "same-normalised-name"
    if not canonicals:
        return None, 0.0, ""

    scores = [dot(vector, other) for other in canonical_vectors]

    # Acronym pairs ("RAG" / "Retrieval-Augmented Generation") embed far apart (~0.36), so
    # the embedding check can't find them. Ask the judge about them regardless of score.
    if judge is not None:
        for i, candidate in enumerate(canonicals):
            if is_acronym_pair(name, candidate) and _ask(
                judge, node_type, name, candidate, resolution
            ):
                return candidate, scores[i], "acronym-llm"

    best = max(range(len(scores)), key=scores.__getitem__)
    score, candidate = scores[best], canonicals[best]

    if score >= threshold:  # 1D.4.2
        return candidate, score, "embedding"
    if judge is not None and score >= grey_low:  # grey zone: ask the strong model
        if _ask(judge, node_type, name, candidate, resolution):
            return candidate, score, "llm"
    return None, score, ""


def _ask(judge: Judge, node_type: str, name: str, candidate: str, resolution: Resolution) -> bool:
    resolution.judge_calls += 1
    try:
        return judge(node_type, name, candidate)
    except Exception as exc:  # a failed judgement never merges: stay conservative
        resolution.judge_errors += 1
        logger.warning("judge failed for %s %r vs %r: %s", node_type, name, candidate, exc)
        return False


def _initials(normalized: str) -> str:
    return "".join(word[0] for word in normalized.split())


def is_acronym_pair(a: str, b: str) -> bool:
    """True when one name is the initials of the other: "RAG" / "Retrieval-Augmented
    Generation" (normalize_name turns the hyphen into a space, so each part counts)."""
    first, second = normalize_name(a), normalize_name(b)
    for short, long in ((first, second), (second, first)):
        words = long.split()
        if " " not in short and len(short) >= 2 and len(words) >= 2 and short == _initials(long):
            return True
    return False


# ---------------------------------------------------------------------------
# Grey-zone judge: one small call to RESOLVE_MODEL per borderline pair
# ---------------------------------------------------------------------------
JUDGE_SYSTEM = """You decide whether two entity names from research paper abstracts refer to
the same thing. Answer by returning JSON.

Same: spelling or formatting variants ("BERT" / "bert"), an acronym and its expansion
("RAG" / "Retrieval-Augmented Generation"), singular and plural.
Different: different versions or sizes ("GPT-3" / "GPT-4", "BERT-base" / "BERT-large"),
related but distinct models ("BERT" / "RoBERTa"), a general approach and a specific named
method built on it ("RAG" / "Self-RAG"), different datasets that share a word.
If unsure, answer different."""

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "same": {"type": "boolean"},
        "reason": {"type": "string", "description": "One short sentence."},
    },
    "required": ["same", "reason"],
    "additionalProperties": False,
}


JUDGE_FEATURE = "entity-resolution"


class LLMJudge:
    """Callable judge with a small on-disk cache, so re-runs don't pay for the same pair.
    Asks through the gateway; `request_class` replaces the model name in the cache key."""

    def __init__(
        self,
        gateway: ChatGateway,
        request_class: str,
        max_tokens: int = 2000,
        cache_path: Path | None = JUDGE_CACHE_PATH,
    ) -> None:
        self.gateway = gateway
        self.model = request_class
        self.max_tokens = max_tokens
        self.cache_path = cache_path
        self.cache: dict[str, dict] = {}
        if cache_path is not None and cache_path.exists():
            self.cache = json.loads(cache_path.read_text(encoding="utf-8"))

    def _key(self, node_type: str, a: str, b: str) -> str:
        first, second = sorted((a, b))
        raw = f"{self.model}|{node_type}|{first}|{second}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def __call__(self, node_type: str, name: str, canonical: str) -> bool:
        key = self._key(node_type, name, canonical)
        if key not in self.cache:
            self.cache[key] = {
                "pair": [node_type, name, canonical],
                **self._ask(node_type, name, canonical),
            }
            self._save()
        return bool(self.cache[key]["same"])

    def _ask(self, node_type: str, name: str, canonical: str) -> dict:
        # No temperature: newer reasoning models may reject it.
        response = self.gateway.chat(
            JUDGE_FEATURE,
            self.model,
            max_tokens=self.max_tokens,
            messages=[
                {"role": "system", "content": JUDGE_SYSTEM},
                {
                    "role": "user",
                    "content": f"Type: {node_type}\nA: {name}\nB: {canonical}\n"
                    f"Do A and B refer to the same {node_type}?",
                },
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "same_entity", "strict": True, "schema": JUDGE_SCHEMA},
            },
        )
        answer = json.loads(text_of(response) or "")
        logger.info("judge %s %r vs %r: %s", node_type, name, canonical, answer)
        return {"same": bool(answer["same"]), "reason": str(answer.get("reason", ""))}

    def _save(self) -> None:
        if self.cache_path is None:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(self.cache, indent=1), encoding="utf-8")


# ---------------------------------------------------------------------------
# 1D.6 Aliases and 1D.7 merge log
# ---------------------------------------------------------------------------
def aliases_for(resolution: Resolution) -> dict[Mention, list[str]]:
    """Canonical -> sorted other raw names. Written onto the canonical node in 1E."""
    aliases: dict[Mention, set[str]] = defaultdict(set)
    for (_, raw), canonical in resolution.mapping.items():
        if raw != canonical[1]:
            aliases[canonical].add(raw)
    return {canonical: sorted(names) for canonical, names in aliases.items()}


def write_merges(merges: list[Merge], path: Path = MERGES_PATH) -> None:
    """Overwritten each run: the file reflects the latest resolution, not a history."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as out:
        for merge in sorted(merges, key=lambda m: (m.score, m.type, m.name)):  # lowest first
            out.write(json.dumps(asdict(merge), ensure_ascii=False) + "\n")
