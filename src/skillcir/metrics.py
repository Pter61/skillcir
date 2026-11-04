"""Retrieval metrics for caller-supplied ground truth.

Recall is the fraction of relevant gallery IDs retrieved. AP@k normalizes by
min(k, number of relevant IDs), as commonly used for truncated CIRCO mAP.
No benchmark split or dataset-specific protocol is inferred by these helpers.
"""

from numbers import Integral
from typing import Iterable, Sequence, Set, Tuple

from .core import _ids


def _inputs(
    ranked_ids: Sequence[str], relevant_ids: Iterable[str], k: int
) -> Tuple[Tuple[str, ...], Set[str]]:
    if isinstance(k, bool) or not isinstance(k, Integral) or k <= 0:
        raise ValueError("k must be a positive integer")
    ranked = _ids(ranked_ids, "ranked_ids")
    if isinstance(relevant_ids, (str, bytes)):
        raise ValueError("relevant_ids must be a collection of IDs")
    try:
        relevant_list = tuple(relevant_ids)
    except TypeError as exc:
        raise ValueError("relevant_ids must be a collection of IDs") from exc
    if any(not isinstance(item, str) or not item for item in relevant_list):
        raise ValueError("relevant_ids must contain nonempty string IDs")
    relevant = set(relevant_list)
    if not relevant:
        raise ValueError("relevant_ids must contain at least one relevant item")
    return ranked[: int(k)], relevant


def recall_at_k(ranked_ids: Sequence[str], relevant_ids: Iterable[str], k: int) -> float:
    """Return ordinary recall in [0, 1]; single-target recall is a hit indicator."""
    ranked, relevant = _inputs(ranked_ids, relevant_ids, k)
    return len(set(ranked).intersection(relevant)) / len(relevant)


def average_precision_at_k(
    ranked_ids: Sequence[str], relevant_ids: Iterable[str], k: int
) -> float:
    """Return AP@k using denominator min(k, number of relevant IDs)."""
    ranked, relevant = _inputs(ranked_ids, relevant_ids, k)
    hits = 0
    precision_sum = 0.0
    for rank, item_id in enumerate(ranked, start=1):
        if item_id in relevant:
            hits += 1
            precision_sum += hits / rank
    return precision_sum / min(int(k), len(relevant))


def _mean_metric(metric, rankings, ground_truths, k: int) -> float:
    ranked_batches = tuple(rankings)
    truth_batches = tuple(ground_truths)
    if not ranked_batches or len(ranked_batches) != len(truth_batches):
        raise ValueError("rankings and ground_truths must have equal, nonzero query counts")
    return sum(metric(ranked, truth, k) for ranked, truth in zip(ranked_batches, truth_batches)) / len(ranked_batches)


def mean_recall_at_k(
    rankings: Sequence[Sequence[str]], ground_truths: Sequence[Iterable[str]], k: int
) -> float:
    """Return the unweighted mean recall across aligned queries."""
    return _mean_metric(recall_at_k, rankings, ground_truths, k)


def mean_average_precision_at_k(
    rankings: Sequence[Sequence[str]], ground_truths: Sequence[Iterable[str]], k: int
) -> float:
    """Return the unweighted mean AP@k across aligned queries."""
    return _mean_metric(average_precision_at_k, rankings, ground_truths, k)
