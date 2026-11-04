"""Transparent signed-cosine retrieval on caller-provided features.

Each active skill scores every gallery candidate along one evidence channel,
and the signed scores are summed into a single ranking. All query and gallery
features must come from the same encoder's joint embedding space.
"""

from dataclasses import dataclass
from numbers import Integral
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from .skills import BUILTIN_SKILLS


def _normalized_array(value: object, ndim: int, name: str) -> np.ndarray:
    try:
        array = np.array(value, dtype=np.float64, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain numeric features") from exc
    if array.ndim != ndim or any(size == 0 for size in array.shape):
        raise ValueError(f"{name} must be a nonempty {ndim}D array")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite features")
    # Scaling first avoids overflow/underflow when valid inputs have a large
    # dynamic range. Both operations together are ordinary L2 normalization.
    scale = np.max(np.abs(array), axis=-1, keepdims=True)
    if np.any(scale == 0):
        raise ValueError(f"{name} contains a zero vector")
    array /= scale
    array /= np.sqrt(np.sum(array * array, axis=-1, keepdims=True))
    array.setflags(write=False)
    return array


def _ids(values: Sequence[str], name: str) -> Tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be a sequence of IDs, not a single string")
    try:
        result = tuple(values)
    except TypeError as exc:
        raise ValueError(f"{name} must be a sequence of IDs") from exc
    if any(not isinstance(value, str) or not value for value in result):
        raise ValueError(f"{name} must contain nonempty string IDs")
    if len(result) != len(set(result)):
        raise ValueError(f"{name} contains duplicate IDs")
    return result


@dataclass(frozen=True)
class Gallery:
    """Gallery IDs and unit-length features, copied and normalized once.

    ``encoder`` is descriptive metadata. Dimension checks cannot establish
    whether separately generated vectors use the same semantic space.
    """

    ids: Sequence[str]
    features: np.ndarray
    encoder: str = "unspecified"

    def __post_init__(self) -> None:
        ids = _ids(self.ids, "gallery.ids")
        if not ids:
            raise ValueError("gallery must contain at least one item")
        features = _normalized_array(self.features, 2, "gallery.features")
        if features.shape[0] != len(ids):
            raise ValueError("gallery IDs and feature rows must have equal length")
        if not isinstance(self.encoder, str) or not self.encoder:
            raise ValueError("gallery.encoder must be a nonempty string")
        object.__setattr__(self, "ids", ids)
        object.__setattr__(self, "features", features)


@dataclass(frozen=True)
class QueryFeatures:
    """Unit-length target and optional skill inputs in one embedding space."""

    target: np.ndarray
    instruction: Optional[np.ndarray] = None
    reference: Optional[np.ndarray] = None
    remove: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        target = _normalized_array(self.target, 1, "query.target")
        object.__setattr__(self, "target", target)
        for field in ("instruction", "reference", "remove"):
            value = getattr(self, field)
            if value is not None:
                vector = _normalized_array(value, 1, f"query.{field}")
                if vector.shape != target.shape:
                    raise ValueError(f"query.{field} dimension differs from query.target")
                object.__setattr__(self, field, vector)


@dataclass(frozen=True)
class RankedItem:
    id: str
    score: float
    contributions: Mapping[str, float]


@dataclass(frozen=True)
class RetrievalResult:
    active_skills: Tuple[str, ...]
    rankings: Tuple[RankedItem, ...]

    def to_dict(self) -> Dict[str, object]:
        """Return JSON-compatible values without rounding scores."""
        return {
            "active_skills": list(self.active_skills),
            "rankings": [
                {
                    "id": item.id,
                    "score": item.score,
                    "contributions": dict(item.contributions),
                }
                for item in self.rankings
            ],
        }


def retrieve(
    gallery: Gallery,
    query: QueryFeatures,
    active_skills: Optional[Sequence[str]] = None,
    top_k: int = 5,
    exclude_ids: Sequence[str] = (),
) -> RetrievalResult:
    """Rank by the sum of signed cosine scores from selected public skills.

    TextSkill is always active. Omitting ``active_skills`` selects TextSkill
    alone. Optional inputs do not activate skills implicitly. EntityNeg
    subtracts the removal-feature cosine once. Ties retain gallery order.
    Unknown exclusions raise an error; excluding the entire gallery returns
    an empty ranking. Asking for more than the available items returns all.
    """
    if not isinstance(gallery, Gallery) or not isinstance(query, QueryFeatures):
        raise TypeError("retrieve expects Gallery and QueryFeatures instances")
    if isinstance(top_k, bool) or not isinstance(top_k, Integral) or top_k <= 0:
        raise ValueError("top_k must be a positive integer")
    selected = () if active_skills is None else _ids(active_skills, "active_skills")
    unknown = [name for name in selected if name not in BUILTIN_SKILLS]
    if unknown:
        raise ValueError(f"unknown skills: {', '.join(unknown)}")
    names = ("TextSkill",) + tuple(name for name in selected if name != "TextSkill")
    excluded = _ids(exclude_ids, "exclude_ids")
    unknown_ids = set(excluded).difference(gallery.ids)
    if unknown_ids:
        raise ValueError(f"excluded IDs are absent from gallery: {sorted(unknown_ids)}")
    if query.target.shape[0] != gallery.features.shape[1]:
        raise ValueError("query and gallery feature dimensions must match")

    total = np.zeros(len(gallery.ids), dtype=np.float64)
    signed_scores = {}
    for name in names:
        skill = BUILTIN_SKILLS[name]
        contribution = skill.sign * skill.score(gallery.features, query)
        signed_scores[name] = contribution
        total += contribution

    excluded_set = set(excluded)
    candidates = np.array(
        [index for index, item_id in enumerate(gallery.ids) if item_id not in excluded_set],
        dtype=np.int64,
    )
    ordered = candidates[np.argsort(-total[candidates], kind="stable")][: int(top_k)]
    rankings = tuple(
        RankedItem(
            id=gallery.ids[index],
            score=float(total[index]),
            contributions={name: float(scores[index]) + 0.0 for name, scores in signed_scores.items()},
        )
        for index in ordered
    )
    return RetrievalResult(active_skills=names, rankings=rankings)
