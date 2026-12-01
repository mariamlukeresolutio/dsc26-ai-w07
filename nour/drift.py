"""Population Stability Index and a drift report. You write this file."""
from __future__ import annotations

import numpy as np
import pandas as pd


def psi(reference, current, n_bins: int = 10, eps: float = 1e-4) -> float:
    """Population Stability Index between two 1-D numeric samples.

    Drop NaNs from both; `ValueError` if either is then empty. Interior bin edges are
    `np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1))[1:-1])`; a value's bin is
    `np.searchsorted(edges, x, side="right")`. Compute the proportion of each side in each bin,
    floor each proportion at `eps`, then return `sum((c - r) * ln(c / r))` over the bins.
    """
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref = ref[~np.isnan(ref)]
    cur = cur[~np.isnan(cur)]
    if ref.size == 0 or cur.size == 0:
        raise ValueError("reference and current must each contain a non-missing value")

    edges = np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1))[1:-1])
    ref_bins = np.searchsorted(edges, ref, side="right")
    cur_bins = np.searchsorted(edges, cur, side="right")
    n_categories = len(edges) + 1
    ref_proportions = np.bincount(ref_bins, minlength=n_categories) / ref.size
    cur_proportions = np.bincount(cur_bins, minlength=n_categories) / cur.size
    ref_proportions = np.maximum(ref_proportions, eps)
    cur_proportions = np.maximum(cur_proportions, eps)
    return float(np.sum((cur_proportions - ref_proportions) *
                        np.log(cur_proportions / ref_proportions)))


def categorical_psi(reference, current, eps: float = 1e-4) -> float:
    """PSI for a categorical column.

    Drop missing values, compare as strings. Categories are the union of both sides (so a
    category that is new in `current` still counts). Same flooring and formula as `psi`.
    """
    ref = pd.Series(reference).dropna().astype(str)
    cur = pd.Series(current).dropna().astype(str)
    if ref.empty or cur.empty:
        raise ValueError("reference and current must each contain a non-missing value")

    categories = set(ref) | set(cur)
    ref_proportions = np.asarray([np.count_nonzero(ref.to_numpy() == category) / len(ref)
                                  for category in categories], dtype=float)
    cur_proportions = np.asarray([np.count_nonzero(cur.to_numpy() == category) / len(cur)
                                  for category in categories], dtype=float)
    ref_proportions = np.maximum(ref_proportions, eps)
    cur_proportions = np.maximum(cur_proportions, eps)
    return float(np.sum((cur_proportions - ref_proportions) *
                        np.log(cur_proportions / ref_proportions)))


def drift_report(ref_df, cur_df, numeric: list[str], categorical: list[str],
                 threshold: float = 0.2) -> dict:
    """Drift report over the given numeric and categorical columns.

    Returns `{"columns": {col: {"psi", "missing_rate_ref", "missing_rate_cur", "drifted"}},
    "drifted_columns": [...]}`. `drifted` is true when `psi >= threshold` or the column's
    missing rate changed by 0.1 or more (absolute). `drifted_columns` is sorted.
    """
    columns = {}
    drifted_columns = []
    for col in numeric + categorical:
        ref = ref_df[col]
        cur = cur_df[col]
        missing_rate_ref = float(ref.isna().mean())
        missing_rate_cur = float(cur.isna().mean())
        column_psi = (psi(ref, cur) if col in numeric
                      else categorical_psi(ref, cur))
        drifted = (column_psi >= threshold or
                   abs(missing_rate_cur - missing_rate_ref) >= 0.1)
        columns[col] = {
            "psi": column_psi,
            "missing_rate_ref": missing_rate_ref,
            "missing_rate_cur": missing_rate_cur,
            "drifted": drifted,
        }
        if drifted:
            drifted_columns.append(col)
    return {"columns": columns, "drifted_columns": sorted(drifted_columns)}
