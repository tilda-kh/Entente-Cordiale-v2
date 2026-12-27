# what score would give 1 false alarm a week / month / year?
# one month is too short to just count these, so fit a generalised pareto (extreme value theory) to the top scores
# spoiler: doesn't really work for the yearly one, it goes above the max possible score
# run: python scripts/06_estimate_rare_alarm_thresholds.py

import numpy as np
import pandas as pd
from scipy.stats import genpareto
from helper_score_and_intervals import *

scores = load().score.values
per_day = len(scores) / 31
DAYS = {"1 a week": 7, "1 a month": 30.4, "1 a year": 365}


def thresholds(s, tail):
    start = np.quantile(s, 1 - tail)
    shape, _, scale = genpareto.fit(s[s > start] - start, floc=0)
    return {"shape": shape, **{k: start + genpareto.isf(1 / (d * per_day * tail), shape, scale=scale)
                               for k, d in DAYS.items()}}


rng = np.random.default_rng(1)
boot = pd.DataFrame([thresholds(rng.choice(scores, len(scores)), 0.05) for _ in range(1000)])
table = pd.DataFrame({"top 5%": thresholds(scores, 0.05), "95% low": boot.quantile(0.025),
                      "95% high": boot.quantile(0.975), "top 2%": thresholds(scores, 0.02),
                      "top 10%": thresholds(scores, 0.10)}).round(2)
print(table.to_string())
print(f"\nHighest possible score: {len(FEATURES) * np.log10(len(scores) + 1):.1f}")
