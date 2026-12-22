from dataclasses import dataclass
import math
from typing import Any, Dict, Iterable, List, Optional, Sequence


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


def wilson_confidence_interval(
    successes: int,
    total: int,
    z: float = 1.96,
) -> tuple[float, float]:
    """Compute a 95% Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    z2 = z * z
    denom = 1.0 + (z2 / total)
    center = (p + z2 / (2.0 * total)) / denom
    half_width = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return (round(max(0.0, center - half_width), 4), round(min(1.0, center + half_width), 4))


def abstention_metrics(
    answerable_abstained_flags: Sequence[bool],
    unanswerable_abstained_flags: Sequence[bool],
) -> Dict[str, Any]:
    """Compute answerability detection precision, recall, FAR, FRR, confusion matrix, and Wilson 95% CIs.

    Positive class = "answerable" (i.e., abstained == False).
    - False Acceptance Rate (FAR): fraction of unanswerable queries answered (not abstained).
    - False Rejection Rate (FRR): fraction of answerable queries wrongly abstained.
    """
    tp = sum(1 for abst in answerable_abstained_flags if not abst)
    fn = sum(1 for abst in answerable_abstained_flags if abst)
    fp = sum(1 for abst in unanswerable_abstained_flags if not abst)
    tn = sum(1 for abst in unanswerable_abstained_flags if abst)

    total_ans = tp + fn
    total_unans = fp + tn

    far = (fp / total_unans) if total_unans > 0 else 0.0
    frr = (fn / total_ans) if total_ans > 0 else 0.0
    det_precision = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    det_recall = (tp / total_ans) if total_ans > 0 else 0.0

    return {
        "answerable_total": total_ans,
        "unanswerable_total": total_unans,
        "true_positives_answered": tp,
        "false_negatives_abstained": fn,
        "false_positives_answered": fp,
        "true_negatives_abstained": tn,
        "confusion_matrix": {"tp": tp, "fn": fn, "fp": fp, "tn": tn},
        "false_acceptance_rate": round(far, 4),
        "false_rejection_rate": round(frr, 4),
        "answerable_detection_precision": round(det_precision, 4),
        "answerable_detection_recall": round(det_recall, 4),
        "confidence_intervals_95": {
            "false_acceptance_rate": list(wilson_confidence_interval(fp, total_unans)),
            "false_rejection_rate": list(wilson_confidence_interval(fn, total_ans)),
            "answerable_detection_precision": list(wilson_confidence_interval(tp, tp + fp)),
            "answerable_detection_recall": list(wilson_confidence_interval(tp, total_ans)),
        },
    }


def citation_support_metrics(
    per_query_citation_matches: Sequence[Sequence[bool]],
) -> Dict[str, Any]:
    """Measure whether kept citations actually support the answerable query vs distractors."""
    total_answered = len(per_query_citation_matches)
    total_citations = sum(len(flags) for flags in per_query_citation_matches)
    supported_citations = sum(sum(1 for f in flags if f) for flags in per_query_citation_matches)
    queries_all_supported = sum(
        1 for flags in per_query_citation_matches if flags and all(flags)
    )
    queries_any_supported = sum(
        1 for flags in per_query_citation_matches if any(flags)
    )
    return {
        "answered_queries": total_answered,
        "total_citations": total_citations,
        "supported_citations": supported_citations,
        "unsupported_distractor_citations": total_citations - supported_citations,
        "citation_support_precision": (
            round(supported_citations / total_citations, 4) if total_citations > 0 else 0.0
        ),
        "queries_with_all_citations_supported_rate": (
            round(queries_all_supported / total_answered, 4) if total_answered > 0 else 0.0
        ),
        "queries_with_any_supported_citation_rate": (
            round(queries_any_supported / total_answered, 4) if total_answered > 0 else 0.0
        ),
        "avg_citations_per_answered_query": (
            round(total_citations / total_answered, 3) if total_answered > 0 else 0.0
        ),
    }


def _tokenize_claim(text: str) -> set[str]:
    import re
    return {
        tok
        for tok in re.findall(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*", (text or "").lower())
        if len(tok) > 1
    }


def align_unassisted_claims(
    gt_claims: Sequence[Dict[str, Any]],
    pred_claims: Sequence[Any],
) -> Dict[str, Any]:
    """Align unassisted extracted claims against ground-truth labelled claims via lexical overlap.

    Separates claim extraction coverage (how many ground-truth claims were extracted)
    from claim verdict accuracy on aligned pairs.
    """
    gt_tokens = [(_tokenize_claim(c.get("text", "")), c) for c in gt_claims]
    pred_tokens = [(_tokenize_claim(getattr(p, "text", "")), p) for p in pred_claims]

    matched_pairs: List[Dict[str, str]] = []
    used_pred: set[int] = set()
    for gt_toks, gt_obj in gt_tokens:
        best_idx = None
        best_jaccard = 0.0
        for p_idx, (p_toks, _) in enumerate(pred_tokens):
            if p_idx in used_pred or not gt_toks or not p_toks:
                continue
            inter = len(gt_toks & p_toks)
            union = len(gt_toks | p_toks)
            jacc = inter / union if union else 0.0
            # Require meaningful token overlap (>= 0.25 Jaccard or >= 3 shared tokens)
            if (jacc >= 0.25 or inter >= 3) and jacc > best_jaccard:
                best_jaccard = jacc
                best_idx = p_idx
        if best_idx is not None:
            used_pred.add(best_idx)
            matched_pairs.append(
                {
                    "claim_id": str(gt_obj.get("claim_id", "")),
                    "expected_label": str(gt_obj.get("label", "unsupported")),
                    "predicted_label": str(getattr(pred_tokens[best_idx][1], "verdict", "unsupported")),
                }
            )
        else:
            matched_pairs.append(
                {
                    "claim_id": str(gt_obj.get("claim_id", "")),
                    "expected_label": str(gt_obj.get("label", "unsupported")),
                    "predicted_label": "unsupported",
                }
            )

    return {
        "gt_claim_count": len(gt_claims),
        "extracted_claim_count": len(pred_claims),
        "matched_gt_claims": len(used_pred),
        "extra_unmatched_claims": max(0, len(pred_claims) - len(used_pred)),
        "aligned_claims": matched_pairs,
    }


def claim_faithfulness_metrics(case_records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute claim-level support, contradiction detection, citation correctness, and answer faithfulness.

    Metric definitions (kept separate and explicit):
    - citation_precision: fraction of emitted_citation_pairs in required_citation_pairs.
    - citation_recall / required_evidence_coverage: fraction of required_citation_pairs identified
      in verifier supporting_chunk_indices across all evaluated answers.
    - evidence_coverage_on_faithful: fraction of required_citation_pairs covered specifically
      on expected_faithful == True answers (excludes contradictory answers whose supporting union is empty).
    - emitted_citation_recall: fraction of required_citation_pairs covered by emitted_citation_pairs.
    """
    claim_tp = 0
    claim_fn = 0
    claim_fp = 0
    claim_tn = 0

    gt_contradictory = 0
    pred_contradictory_on_gt = 0

    ans_tp = 0
    ans_fn = 0
    ans_fp = 0
    ans_tn = 0

    total_gt_req_cites = 0
    matched_gt_req_cites = 0
    faithful_req_cites = 0
    faithful_matched_cites = 0
    total_emitted_cites = 0
    accurate_emitted_cites = 0
    emitted_covered_req_cites = 0
    cite_completeness_correct = 0

    ext_gt_total = 0
    ext_matched_total = 0
    ext_pred_total = 0
    ext_extra_total = 0

    for rec in case_records:
        expected_faithful = bool(rec.get("expected_faithful"))
        pred_faithful = bool(rec.get("predicted_faithful"))
        if expected_faithful:
            if pred_faithful:
                ans_tp += 1
            else:
                ans_fn += 1
        else:
            if pred_faithful:
                ans_fp += 1
            else:
                ans_tn += 1

        if bool(rec.get("expected_citations_complete")) == bool(rec.get("predicted_citations_complete")):
            cite_completeness_correct += 1

        req_pairs = {tuple(p) for p in (rec.get("required_citation_pairs") or [])}
        pred_pairs = {tuple(p) for p in (rec.get("predicted_citation_pairs") or [])}
        emitted_pairs = {tuple(p) for p in (rec.get("emitted_citation_pairs") or [])}
        total_gt_req_cites += len(req_pairs)
        matched_gt_req_cites += len(req_pairs & pred_pairs)
        emitted_covered_req_cites += len(req_pairs & emitted_pairs)
        if expected_faithful:
            faithful_req_cites += len(req_pairs)
            faithful_matched_cites += len(req_pairs & pred_pairs)
        total_emitted_cites += len(emitted_pairs)
        accurate_emitted_cites += len(emitted_pairs & req_pairs)

        ext = rec.get("extraction_stats")
        if isinstance(ext, dict):
            ext_gt_total += int(ext.get("gt_claim_count", 0))
            ext_matched_total += int(ext.get("matched_gt_claims", 0))
            ext_pred_total += int(ext.get("extracted_claim_count", 0))
            ext_extra_total += int(ext.get("extra_unmatched_claims", 0))

        for cl in rec.get("claims") or []:
            gt = str(cl.get("expected_label", "unsupported")).lower()
            pr = str(cl.get("predicted_label", "unsupported")).lower()
            if gt == "supported":
                if pr == "supported":
                    claim_tp += 1
                else:
                    claim_fn += 1
            else:
                if pr == "supported":
                    claim_fp += 1
                else:
                    claim_tn += 1
                if gt == "contradictory":
                    gt_contradictory += 1
                    if pr == "contradictory":
                        pred_contradictory_on_gt += 1

    total_claims = claim_tp + claim_fn + claim_fp + claim_tn
    non_supported_total = claim_fp + claim_tn
    total_answers = len(case_records)
    faithful_total = ans_tp + ans_fn
    unfaithful_total = ans_fp + ans_tn

    claim_prec = (claim_tp / (claim_tp + claim_fp)) if (claim_tp + claim_fp) else 0.0
    claim_rec = (claim_tp / (claim_tp + claim_fn)) if (claim_tp + claim_fn) else 0.0
    unsupported_leakage = (claim_fp / non_supported_total) if non_supported_total else 0.0
    pred_unsupported_error = (claim_fp / (claim_tp + claim_fp)) if (claim_tp + claim_fp) else 0.0
    contradiction_det = (pred_contradictory_on_gt / gt_contradictory) if gt_contradictory else 0.0

    ans_acc = ((ans_tp + ans_tn) / total_answers) if total_answers else 0.0
    ans_far = (ans_fp / unfaithful_total) if unfaithful_total else 0.0
    ans_frr = (ans_fn / faithful_total) if faithful_total else 0.0

    cite_precision = (accurate_emitted_cites / total_emitted_cites) if total_emitted_cites else 0.0
    cite_recall = (matched_gt_req_cites / total_gt_req_cites) if total_gt_req_cites else 0.0
    emitted_cite_recall = (emitted_covered_req_cites / total_gt_req_cites) if total_gt_req_cites else 0.0
    faithful_cov = (faithful_matched_cites / faithful_req_cites) if faithful_req_cites else 0.0
    cite_comp_acc = (cite_completeness_correct / total_answers) if total_answers else 0.0

    out: Dict[str, Any] = {
        "total_answers": total_answers,
        "total_claims": total_claims,
        "claim_confusion_matrix": {
            "tp": claim_tp,
            "fn": claim_fn,
            "fp": claim_fp,
            "tn": claim_tn,
        },
        "claim_support_precision": round(claim_prec, 4),
        "claim_support_recall": round(claim_rec, 4),
        "unsupported_claim_rate": round(unsupported_leakage, 4),
        "predicted_supported_error_rate": round(pred_unsupported_error, 4),
        "contradiction_detection_rate": round(contradiction_det, 4),
        "contradiction_counts": {"detected": pred_contradictory_on_gt, "total": gt_contradictory},
        "citation_correctness": {
            "citation_precision": round(cite_precision, 4),
            "citation_recall": round(cite_recall, 4),
            "emitted_citation_recall": round(emitted_cite_recall, 4),
            "required_evidence_coverage": round(cite_recall, 4),
            "evidence_coverage_on_faithful": round(faithful_cov, 4),
            "completeness_detection_accuracy": round(cite_comp_acc, 4),
        },
        "answer_confusion_matrix": {"tp": ans_tp, "fn": ans_fn, "fp": ans_fp, "tn": ans_tn},
        "answer_level_faithfulness_accuracy": round(ans_acc, 4),
        "answer_level_false_acceptance_rate": round(ans_far, 4),
        "answer_level_false_rejection_rate": round(ans_frr, 4),
        "confidence_intervals_95": {
            "claim_support_precision": list(wilson_confidence_interval(claim_tp, claim_tp + claim_fp)),
            "claim_support_recall": list(wilson_confidence_interval(claim_tp, claim_tp + claim_fn)),
            "answer_faithfulness_accuracy": list(wilson_confidence_interval(ans_tp + ans_tn, total_answers)),
            "answer_false_acceptance_rate": list(wilson_confidence_interval(ans_fp, unfaithful_total)),
        },
    }
    if ext_gt_total > 0:
        out["claim_extraction_quality"] = {
            "gt_claim_total": ext_gt_total,
            "extracted_claim_total": ext_pred_total,
            "matched_gt_claims": ext_matched_total,
            "extra_unmatched_claims": ext_extra_total,
            "claim_extraction_recall": round(ext_matched_total / ext_gt_total, 4),
            "claim_count_ratio": round(ext_pred_total / ext_gt_total, 4),
        }
    return out
