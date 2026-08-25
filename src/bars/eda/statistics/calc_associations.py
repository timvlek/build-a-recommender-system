from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Callable, TypeAlias

import numpy as np
import pandas as pd

from scipy.stats import (
    f_oneway,
    pearsonr,
    spearmanr,
    kendalltau,
    pointbiserialr,
    chi2_contingency,
)
from scipy.stats.contingency import association

# ============================================================
# Types
# ============================================================

AssociationFunction: TypeAlias = Callable[
    [np.ndarray, np.ndarray],
    tuple[float, float],
]

@dataclass
class AssociationResult:
    stats: pd.DataFrame
    pvals: pd.DataFrame
    methods: pd.DataFrame

@dataclass(frozen=True)
class AssociationSpec:
    name: str
    fn: AssociationFunction
    order: tuple[str, str]

# ============================================================
# Association functions
# ============================================================

def assoc_pearson(
    x: np.ndarray,
    y: np.ndarray,
):
    return pearsonr(x, y)

def assoc_spearman(
    x: np.ndarray,
    y: np.ndarray,
):
    return spearmanr(x, y)

def assoc_kendall(
    x: np.ndarray,
    y: np.ndarray,
):
    return kendalltau(x, y)

def assoc_point_biserial(
    x: np.ndarray,
    y: np.ndarray,
):
    return pointbiserialr(x, y)

def assoc_cramers_v(
    x: np.ndarray,
    y: np.ndarray,
):

    table = pd.crosstab(index=x, columns=y)

    # Check for insufficient data for calculation.
    if (table.shape[0] < 2 or table.shape[1] < 2):
        return np.nan, np.nan

    stat = association(observed=table, method="cramer")
    _, p, _, _ = chi2_contingency(observed=table)

    return stat, p


def assoc_eta(
    x: np.ndarray,
    y: np.ndarray,
):

    categories = pd.Categorical(values=x)
    values = y.astype(dtype=float)
    grand_mean = values.mean()
    ss_between = 0
    groups = []

    for category in categories.categories:

        mask = categories == category
        group = values[mask]
        groups.append(group)
        ss_between += (len(group) * (group.mean() - grand_mean) ** 2)

    ss_total = np.sum((values - grand_mean) ** 2)

    if ss_total == 0:
        return np.nan, np.nan

    eta = np.sqrt(ss_between / ss_total)
    _, p = f_oneway(*groups)

    return eta, p


RULES = {
    ("boolean", "boolean"):
        AssociationSpec(
            name="cramers_v",
            fn=assoc_cramers_v,
            order=("boolean", "boolean"),
        ),
    ("boolean", "nominal"):
        AssociationSpec(
            name="cramers_v",
            fn=assoc_cramers_v,
            order=("boolean", "nominal"),
        ),
    ("boolean", "numeric"):
        AssociationSpec(
            name="point_biserial",
            fn=assoc_point_biserial,
            order=("boolean", "numeric"),
        ),
    ("boolean", "ordinal"):
        AssociationSpec(
            name="point_biserial",
            fn=assoc_point_biserial,
            order=("boolean", "ordinal"),
        ),
    ("nominal", "nominal"):
        AssociationSpec(
            name="cramers_v",
            fn=assoc_cramers_v,
            order=("nominal", "nominal"),
        ),
    ("numeric", "nominal"):
        AssociationSpec(
            name="eta",
            fn=assoc_eta,
            order=("nominal", "numeric"),
        ),
    ("numeric", "numeric"):
        AssociationSpec(
            name="pearson",
            fn=assoc_pearson,
            order=("numeric", "numeric"),
        ),
    ("numeric", "ordinal"):
        AssociationSpec(
            name="spearman",
            fn=assoc_spearman,
            order=("numeric", "ordinal"),
        ),
    ("ordinal", "nominal"):
        AssociationSpec(
            name="cramers_v",
            fn=assoc_cramers_v,
            order=("ordinal", "nominal"),
        ),
    ("ordinal", "ordinal"):
        AssociationSpec(
            name="kendalltau",
            fn=assoc_kendall,
            order=("ordinal", "ordinal"),
        ),
}

TYPE_ORDER = {
    "boolean": 0,
    "numeric": 1,
    "ordinal": 2,
    "nominal": 3,
}





# ============================================================
# Feature typing
# ============================================================

def get_feature_type(s: pd.Series) -> str:

    dtype = s.dtype

    if pd.api.types.is_bool_dtype(dtype):
        return "boolean"

    if pd.api.types.is_numeric_dtype(dtype):
        return "numeric"

    if isinstance(dtype, pd.CategoricalDtype):

        if dtype.ordered:
            return "ordinal"

        return "nominal"

    return "unsupported"


# ============================================================
# Cleaning
# ============================================================

def clean_pair(
    x: pd.Series,
    y: pd.Series,
    type_x: str,
    type_y: str,
):

    mask = x.notna() & y.notna()
    x = x.loc[mask]
    y = y.loc[mask]

    if type_x == "boolean":
        x = x.astype("int8")

    if type_y == "boolean":
        y = y.astype("int8")

    if type_x in {"nominal", "ordinal"}:
        x = pd.Categorical(x).codes

    if type_y in {"nominal", "ordinal"}:
        y = pd.Categorical(y).codes

    else:
        return

    return np.asarray(x), np.asarray(y)

# ============================================================
# Rule selection
# ============================================================

def canonicalize_pair(
    type_x: str,
    type_y: str,
):
    if TYPE_ORDER[type_x] <= TYPE_ORDER[type_y]:
        return ((type_x, type_y), False)

    return ((type_y, type_x), True)

def get_association_spec(
    type_x: str,
    type_y: str,
):

    pair, swapped = canonicalize_pair(type_x, type_y)
    spec = RULES.get(pair)

    if spec is None:
        return None, False

    expected_swap = pair != spec.order

    return (spec, swapped ^ expected_swap)

# ============================================================
# Main calculation
# ============================================================

def calc_associations(
    data: pd.DataFrame,
):
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")

    if data.empty:
        raise ValueError("DataFrame is empty")

    columns = (
        data
        .select_dtypes(
            include=["boolean", "number", "category"]
        )
        .columns.tolist()
    )

    types = {
        col: get_feature_type(data[col]) 
        for col in columns
    }

    stats = pd.DataFrame(
        data=np.nan,
        index=columns,
        columns=columns,
    )

    pvals = pd.DataFrame(
        data=np.nan,
        index=columns,
        columns=columns,
    )

    methods = pd.DataFrame(
        data="",
        index=columns,
        columns=columns,
    )

    for c1, c2 in combinations(columns, 2):

        t1 = types[c1]
        t2 = types[c2]
        spec, swap = get_association_spec(t1, t2)

        if spec is None:
            continue

        x, y = clean_pair(data[c1], data[c2], t1, t2)

        if len(x) < 2:
            continue

        if swap:
            x, y = y, x

        stat, p = spec.fn(x, y)

        stats.loc[c1,c2] = stat
        stats.loc[c2,c1] = stat

        pvals.loc[c1,c2] = p
        pvals.loc[c2,c1] = p

        methods.loc[c1,c2] = spec.name
        methods.loc[c2,c1] = spec.name

    for col in columns:

        stats.loc[col,col] = 1.0
        pvals.loc[col,col] = 0.0
        methods.loc[col,col] = "self"

    return AssociationResult(
        stats=stats,
        pvals=pvals,
        methods=methods,
    )