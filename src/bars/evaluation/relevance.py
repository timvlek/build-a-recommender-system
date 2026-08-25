from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from typing import AbstractSet, TypeAlias
from ..types import Testset, UserId, ItemId


# @dataclass(frozen=True)
# class RelevantItems(Mapping):
#     """
#     Ground-truth relevant items for each user.

#     Attributes
#     ----------
#     items:
#         Mapping from user IDs to relevant item IDs.
#     """

#     items: dict[UserId, set[ItemId]]

#     def __getitem__(
#         self,
#         user_id: int |str,
#     ) -> set[int | str]:
#         return self.items.get(
#             user_id,
#             set(),
#         )

#     def __len__(self) -> int:
#         """
#         Return the number of users with relevant items.
#         """

#         return len(self.items)

#     def for_user(
#         self,
#         uid: int | str,
#     ) -> AbstractSet[int | str]:
#         """
#         Return relevant items for a user.
#         """

#         return self.items.get(
#             uid,
#             frozenset(),
#         )

type RelevantItems = dict[UserId, set[ItemId]]


def get_relevant_items(
    testset: Testset,
    *,
    threshold: float = 4.0,
) -> RelevantItems:
    """
    Identify the relevant items for each user.

    An item is considered relevant if its observed rating is greater than
    or equal to the specified relevance threshold.

    Parameters
    ----------
    testset:
        Held-out Surprise test set.

    threshold:
        Minimum rating required for an item to be considered relevant.

    Returns
    -------
    RelevantItems
        Mapping of user IDs to sets of relevant item IDs.

    """

    # relevant_items: defaultdict[
    #     UserId,
    #     set[ItemId],
    # ]

    relevant_items = defaultdict(set)

    for uid, iid, rating in testset:

        if rating >= threshold:
            relevant_items[uid].add(iid)

    return relevant_items
    # return RelevantItems(
    #     items={
    #         uid: frozenset(items)
    #         for uid, items in relevant_items.items()
    #     }
    # )