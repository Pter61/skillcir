"""SkillCIR: typed retrieval skills combined by signed score composition."""

__version__ = "0.1.0"

from .core import Gallery, QueryFeatures, RankedItem, RetrievalResult, retrieve
from .metrics import (
    average_precision_at_k,
    mean_average_precision_at_k,
    mean_recall_at_k,
    recall_at_k,
)
from .skills import EntityNeg, InstSkill, RefSkill, TextSkill

__all__ = [
    "Gallery", "QueryFeatures", "RankedItem", "RetrievalResult", "retrieve",
    "TextSkill", "InstSkill", "RefSkill", "EntityNeg",
    "recall_at_k", "average_precision_at_k", "mean_recall_at_k",
    "mean_average_precision_at_k",
]
