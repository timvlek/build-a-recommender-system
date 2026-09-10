from collections import defaultdict
from collections.abc import Sequence

from .types import RelevantItems

type Testset = Sequence[tuple[int | str, int | str, float]]


def get_relevant_items(
    testset: Testset,
    *,
    threshold: float = 4.0,
    ) -> RelevantItems:
    """
    Map each user to the items they rated at or above the threshold.

    Parameters
    ----------
    testset:
        Held-out Surprise ratings as ``(user_id, item_id, rating)`` tuples.

    threshold:
        Minimum rating for an item to be considered relevant.

    Returns
    -------
    RelevantItems
        Mapping from raw user IDs to sets of relevant raw item IDs.
    """

    relevant_items = defaultdict(set)

    for raw_uid, raw_iid, rating in testset:

        if rating >= threshold:
            relevant_items[raw_uid].add(raw_iid)

    return dict(relevant_items)
