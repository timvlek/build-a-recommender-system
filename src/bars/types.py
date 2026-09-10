from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

type UserId = int | str
type ItemId = int | str
type Rating = float

type Testset = Sequence[
    tuple[
        UserId, 
        ItemId, 
        Rating
    ]
]

__all__ = [
    "ItemId",
    "Rating",
    "Testset",
    "UserId",
]

type CandidateStrategy = Literal[
    "full",
    "random",
    "popular",
    "hybrid",
]
