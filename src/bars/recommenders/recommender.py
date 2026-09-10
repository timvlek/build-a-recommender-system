import sys
from collections import Counter
from heapq import nsmallest
from types import ModuleType
from typing import Self

from surprise import (
    AlgoBase,
    Prediction,
    Trainset,
)


_WRAPPER_CACHE = {}


def _wrapper_module(algorithm_class: type) -> ModuleType:
    """Return the namespace used for generated wrapper classes."""

    # Mirror the algorithm's module name inside a dedicated namespace, so
    # generated classes never shadow real classes of the same name.
    module_name = (
        f"{__package__}._wrappers."
        f"{algorithm_class.__module__.rsplit('.', maxsplit=1)[-1]}"
    )

    # Reuse the namespace if it was already created.
    module = sys.modules.get(module_name)

    if module is None:

        # Create an in-memory module for this algorithm family.
        module = ModuleType(module_name)
        module.__package__ = module_name.rpartition(".")[0]

        # Register the module with Python, so it can resolve the path.
        sys.modules[module_name] = module

    return module


def _wrapper_class(algorithm_class: type) -> type:
    """Create and cache a wrapper class for a Surprise algorithm."""

    # Check whether a class has previously been generated.
    if algorithm_class not in _WRAPPER_CACHE:


        module = _wrapper_module(algorithm_class)
        class_name = algorithm_class.__name__

        # Build a Recommender subclass with the algorithm's public name.
        wrapper_class = type(
            class_name,
            (Recommender,),
            {
                # Make repr() and introspection show the generated module.
                "__module__": module.__name__,
                "__qualname__": class_name,
            },
        )

        # Expose the class through its generated module namespace.
        setattr(module, class_name, wrapper_class)

        # 'Register' the class.
        _WRAPPER_CACHE[algorithm_class] = wrapper_class

    return _WRAPPER_CACHE[algorithm_class]


def _rebuild_recommender(state: dict) -> "Recommender":
    """Recreate a recommender whose generated class is not importable."""

    # Regenerate the wrapper class for the pickled algorithm.
    instance = object.__new__(_wrapper_class(type(state["_algorithm"])))

    # Restore the pickled attributes.
    instance.__dict__.update(state)

    return instance


class Recommender:
    """
    Recommendation wrapper around a fitted Surprise algorithm.

    Parameters
    ----------
    algorithm : AlgoBase
        Surprise prediction algorithm to fit and use for recommendations.
    """

    @property
    def algorithm(self) -> AlgoBase:
        return self._algorithm

    @property
    def trainset(self) -> Trainset:
        return self._algorithm.trainset
    
    def __new__(cls, algorithm: AlgoBase | None = None):
        if cls is Recommender:
            if algorithm is None:
                raise TypeError(
                    "algorithm is required when creating a Recommender."
                )

            wrapper_class = _wrapper_class(type(algorithm))
            return object.__new__(wrapper_class)

        # Pickle creates an existing generated subclass without arguments.
        return object.__new__(cls)

    def __init__(self, algorithm: AlgoBase):
        self._algorithm = algorithm
        self._all_items = set()
        self._user_items = {}
        self._candidate_items = {}
        self._popular_items = []

    def __reduce__(self):
        return _rebuild_recommender, (self.__dict__,)

    def fit(self, trainset: Trainset) -> Self:
        """
        Fit the algorithm and prepare recommendation candidate pools.

        Parameters
        ----------
        trainset : Trainset
            Surprise training set. Its user and item collections contain
            inner IDs, which are converted to raw IDs before storage.

        Returns
        -------
        Self
            The fitted recommender.
        """

        # Fit the underlying algorithm.
        self._algorithm.fit(trainset)

        # Identify all items in the trainset.
        self._all_items = {
            trainset.to_raw_iid(inner_iid)
            for inner_iid in trainset.all_items()
        }

        # Identify seen items for each user.
        self._user_items = {
            trainset.to_raw_uid(inner_uid): {
                trainset.to_raw_iid(inner_iid)
                for inner_iid, _
                in trainset.ur[inner_uid]
            }
            for inner_uid in trainset.all_users()
        }

        # Identify unseen items for each user.
        self._candidate_items = {
            raw_uid: (
                self._all_items
                - user_items
            )
            for raw_uid, user_items
            in self._user_items.items()
        }

        # Count the ratingt.
        popularity = Counter(
            trainset.to_raw_iid(inner_iid)
            for _, inner_iid, _ in trainset.all_ratings()
        )

        # Identify popular items.
        self._popular_items = [
            raw_iid
            for raw_iid, _ in popularity.most_common()
        ]

        return self
    
    def recommend(
        self,
        raw_uid: int | str,
        *,
        candidate_items: set[int | str] | None = None,
        n: int | None = None,
    ) -> list[Prediction]:
        """Recommend unseen items for a user.

        Parameters
        ----------
        raw_uid : int | str
            Raw user ID for whom to generate recommendations.
        candidate_items : set[int | str] or None, default=None
            Raw item IDs to consider. 
            If None, uses every item unseen by the user; 
            for an unknown user, all fitted items are considered.
        n : int or None, default=None
            Maximum number of recommendations to return. 
            If None, returns all eligible candidate items.

        Returns
        -------
        list[Prediction]
            Surprise predictions ordered by descending estimated rating.
            Ties are resolved by the string representation of the item ID.
        """

        # Identify the items seen by the user.
        seen_items = self._user_items.get(raw_uid, set())

        # Identify the candidate items.
        candidate_items = (
            self._candidate_items.get(raw_uid, self._all_items)
            if candidate_items is None 
            else candidate_items - seen_items
        )

        # Determine the number of recommendations to return.
        n = len(candidate_items) if n is None else n

        # Validate the n parameter.
        if n < 1:
            raise ValueError("n must be positive and non-zero.")

        # Store the prediction method to avoid repeated lookups.
        predict = self._algorithm.predict

        # Score all candidate item.
        recommendations = (
            predict(raw_uid, raw_iid)
            for raw_iid in candidate_items
        )

        # Order items by descending score and ascending item ID.
        recommendations = nsmallest(
            n=n,
            iterable=recommendations,
            key=lambda p: (-p.est, str(p.iid)),
        )

        return recommendations