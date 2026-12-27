# how many innocent ships get flagged? and does the threshold still work on a month it hasn't seen?
# threshold is set on july, then tested on december
# we assume no real drags happened in either month, so every flag = false alarm
# run: python scripts/05_set_alarm_thresholds_and_test_them.py

import json
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import chi2, poisson
from helper_score_and_intervals import *

july, december = load("2022-07"), load("2021-12")
n = len(july)

print("1. Thresholds from July")
limits = {"weekly": cutoff(july.score, WEEKLY), "monthly": cutoff(july.score, MONTHLY)}
for name, k in [("weekly", WEEKLY), ("monthly", MONTHLY)]:
    low, high = wilson(k, n)
    print(f"  {name}: score >= {limits[name]:.2f} flags {k} of {n:,} = {k / WEEKS:.2f} a week "
          f"(95% Wilson {low * n / WEEKS:.2f} to {high * n / WEEKS:.2f})")

print("\n2. Same thresholds on unseen data (December 2021)")
for name, k in [("weekly", WEEKLY), ("monthly", MONTHLY)]:
    hits = (december.score >= limits[name]).sum()
    low, high = poisson_ci(hits, WEEKS)
    p = min(1, 2 * min(poisson.cdf(hits, k), poisson.sf(hits - 1, k)))
    print(f"  {name}: {hits} of {len(december):,} flagged = {hits / WEEKS:.2f} a week "
          f"(95% Poisson {low:.2f} to {high:.2f}); two-sided p against the target = {p:.3f}")

print("\n3. Same ships cross many times, so resample ships instead of crossings (July, weekly threshold)")
rng = np.random.default_rng(1)
per_ship = (july.score >= limits["weekly"]).groupby(july.mmsi).sum().values
boot = [rng.choice(per_ship, len(per_ship)).sum() / WEEKS for _ in range(5000)]
print("  95%% interval: %.2f to %.2f flags a week" % tuple(np.percentile(boot, [2.5, 97.5])))

print("\n4. Are the seven features independent? (Fisher: if so, 2 ln(10) x score follows chi-squared, 14 df)")
expected = n * chi2.sf(2 * np.log(10) * limits["weekly"], 14)
print(f"  crossings above the weekly threshold: {WEEKLY} seen, {expected:.0e} expected if independent")
print("  rank correlations:")
print(july[list(FEATURES)].corr("spearman").round(2).to_string())

json.dump(limits, open(f"{OUT}/thresholds.json", "w"))
for d, colour, name in [(july, BLUE, "July 2022"), (december, ORANGE, "December 2021")]:
    s = np.sort(d.score)
    plt.step(s, np.arange(len(s), 0, -1), color=colour, label=name)
plt.axvline(limits["weekly"], color=GREY, ls="--")
plt.text(limits["weekly"] - 0.2, 4000, "about 1 a week", rotation=90, ha="right", va="top", color=GREY)
plt.yscale("log")
plt.xlabel("suspicion score")
plt.ylabel("crossings with at least this score")
plt.legend(frameon=False)
plt.savefig(f"{OUT}/05_score_tail.png", dpi=150, bbox_inches="tight")
