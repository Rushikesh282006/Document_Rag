from dataclasses import dataclass
import math
from typing import Dict, Iterable, List, Optional, Sequence


@dataclass(frozen=True, slots=True)
class RelevanceTarget:
    """UUID-independent ground-truth chunk specification."""

    target_id: str
    filename: str
    page_number: Optional[int]
    content_substring: str
    relevance: int = 1


def match_chunk_target(
    filename: str,
    page_number: Optional[int],
    content: str,
    targets: Sequence[RelevanceTarget],
) -> Optional[RelevanceTarget]:
    """Match a retrieved chunk against deterministic ground-truth targets."""
    norm_content = " ".join((content or "").lower().split())
    for target in targets:
        if target.filename != filename:
            continue
        if target.page_number is not None and page_number != target.page_number:
            continue
        needle = " ".join(target.content_substring.lower().split())
        if needle in norm_content:
            return target
    return None


def recall_at_k(ranked_target_ids: Sequence[Optional[str]], relevant_ids: set[str], k: int) -> float:
    """Fraction of relevant targets retrieved within the top K unique positions."""
    if not relevant_ids or k <= 0:
        return 0.0
    hits = {tid for tid in ranked_target_ids[:k] if tid is not None and tid in relevant_ids}
    return len(hits) / len(relevant_ids)


def precision_at_k(ranked_target_ids: Sequence[Optional[str]], relevant_ids: set[str], k: int) -> float:
    """Fraction of top K retrieved results that are relevant."""
    if k <= 0:
        return 0.0
    top_k = ranked_target_ids[:k]
    if not top_k:
        return 0.0
    seen: set[str] = set()
    relevant_hits = 0
    for tid in top_k:
        if tid is not None and tid in relevant_ids and tid not in seen:
            seen.add(tid)
            relevant_hits += 1
    return relevant_hits / k


def reciprocal_rank(ranked_target_ids: Sequence[Optional[str]], relevant_ids: set[str]) -> float:
    """1 / rank of the first relevant item (0.0 if none found)."""
    for idx, tid in enumerate(ranked_target_ids, start=1):
        if tid is not None and tid in relevant_ids:
            return 1.0 / idx
    return 0.0


def mean_reciprocal_rank(per_query_rr: Iterable[float]) -> float:
    values = list(per_query_rr)
    return sum(values) / len(values) if values else 0.0


def ndcg_at_k(
    ranked_target_ids: Sequence[Optional[str]],
    relevance_grades: Dict[str, int],
    k: int,
) -> float:
    """Normalized Discounted Cumulative Gain at K using exponential gain (2^rel - 1)."""
    if k <= 0 or not relevance_grades:
        return 0.0

    dcg = 0.0
    seen: set[str] = set()
    for idx, tid in enumerate(ranked_target_ids[:k], start=1):
        if tid is None or tid in seen:
            continue
        seen.add(tid)
        rel = relevance_grades.get(tid, 0)
        if rel > 0:
            dcg += ((2**rel) - 1) / math.log2(idx + 1)

    ideal_rels = sorted((r for r in relevance_grades.values() if r > 0), reverse=True)[:k]
    idcg = sum(((2**rel) - 1) / math.log2(idx + 1) for idx, rel in enumerate(ideal_rels, start=1))
    if idcg == 0.0:
        return 0.0
    return dcg / idcg
