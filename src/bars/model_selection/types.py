from __future__ import annotations

from surprise import Prediction


type Recommendations = dict[int | str, list[Prediction]]
type RelevantItems = dict[int | str, set[int | str]]
