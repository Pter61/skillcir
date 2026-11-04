"""Cosine-based retrieval skills.

Every scorer returns an unsigned cosine vector. The outer sign is applied
exactly once by :func:`skillcir.retrieve`.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .core import QueryFeatures


@dataclass(frozen=True)
class CosineSkill:
    """A named cosine scorer over one normalized query feature."""

    name: str
    query_field: str
    sign: int = 1

    def score(self, gallery_features: np.ndarray, query: "QueryFeatures") -> np.ndarray:
        vector = getattr(query, self.query_field)
        if vector is None:
            raise ValueError(f"{self.name} requires query.{self.query_field}")
        return np.clip(gallery_features @ vector, -1.0, 1.0)


TextSkill = CosineSkill("TextSkill", "target")
InstSkill = CosineSkill("InstSkill", "instruction")
RefSkill = CosineSkill("RefSkill", "reference")
EntityNeg = CosineSkill("EntityNeg", "remove", sign=-1)

# More skills will be added in a future update.
BUILTIN_SKILLS = {
    skill.name: skill for skill in (TextSkill, InstSkill, RefSkill, EntityNeg)
}
