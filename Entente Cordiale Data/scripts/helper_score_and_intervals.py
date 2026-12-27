# helper for 05-11: the score, confidence intervals + loading the data

import numpy as np
import pandas as pd
from scipy.stats import binomtest, chi2

OUT = "out"
WEEKS = 31 / 7                       # both months have 31 days
WEEKLY, MONTHLY = 4, 1               # flags in July that equal about 1 a week and 1 a month
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#777777"

# +1 means high is suspicious, -1 means low is suspicious
FEATURES = {"duration_s": 1, "sog_min": -1, "rel_speed": -1, "own_drop": 1,
            "status_mismatch": 1, "cog_change_deg": 1, "max_gap_s": 1}


def tail_share(ref, x, sign):
    """share of reference crossings at least as extreme as x (an empirical p-value). Missing gives 1."""
    ref = np.sort(sign * ref.dropna().values.astype(float))
    x = sign * np.asarray(x, dtype=float)
    share = 1 - np.searchsorted(ref, x) / len(ref)
    return np.where(np.isnan(x), 1, np.maximum(share, 1 / (len(ref) + 1)))


def score(ref, d, features=FEATURES):
    """sum of -log10(p) over the features: 1 point for a 1-in-10 value, 2 for 1-in-100, and so on."""
    return sum(-np.log10(tail_share(ref[f], d[f], s)) for f, s in features.items())


def cutoff(scores, k):
    """score that flags the k most unusual crossings."""
    return np.sort(scores)[-k]


def wilson(k, n):
    ci = binomtest(int(k), int(n)).proportion_ci(method="wilson")
    return ci.low, ci.high


def poisson_ci(k, exposure):
    """exact 95% interval for a rate, from k events in a given exposure."""
    low = chi2.ppf(0.025, 2 * k) / 2 if k else 0
    return low / exposure, chi2.ppf(0.975, 2 * k + 2) / 2 / exposure


def load(month="2022-07"):
    """crossings for a month, always scored against July 2022."""
    july = pd.read_parquet(f"{OUT}/crossings_2022-07.parquet")
    d = pd.read_parquet(f"{OUT}/crossings_{month}.parquet")
    d["score"] = score(july, d)
    return d
