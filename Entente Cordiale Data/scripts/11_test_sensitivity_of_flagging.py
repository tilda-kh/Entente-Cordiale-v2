# Bayes test: likelihood of flagged ship actually dragging anchor 

from helper_score_and_intervals import *

rng = np.random.default_rng(1)
july, december = load("2022-07"), load("2021-12")
flags = (december.score >= cutoff(july.score, WEEKLY)).sum()       # false alarms

# Before: yearly rates with a jeffreys prior.
real = rng.gamma(3 + 0.5, 1 / 5, 100_000)
false = rng.gamma(flags + 0.5, 365 / 31, 100_000)
low, mid, high = np.percentile(100 * real / (real + false), [2.5, 50, 97.5])
print(f"before a break, even if we caught every real drag: {mid:.2f}% of flags are real (95% {low:.2f} to {high:.2f})")

# After: count other ships crossing the same cable within an hour of a random moment
others = []
for _, g in [*july.groupby("cable_id"), *december.groupby("cable_id")]:
    t = np.sort((g.t_in - g.t_in.min()).dt.total_seconds() / 3600)
    when = rng.uniform(0, t[-1], 5000)
    others.extend(np.searchsorted(t, when + 1) - np.searchsorted(t, when - 1))
n = np.array(others) + 1                                           
f = flags / len(december)                # chance innocent crossing flagged
print(f"\nafter a break: {n.mean() - 1:.1f} other ships were there on average. chance it was this ship:")

# ASSUMPTIONS: ship = chance a ship broke the cable at all, caught = share of real drags the score catches

for ship in [0.5, 0.8, 0.95]:
    for caught in [0.1, 0.5, 0.9]:
        this_one = ship / n * caught
        another = ship * (n - 1) / n * (1 - caught) * f / (1 - f)
        guilty = this_one / (this_one + another + (1 - ship) * f)
        print(f"  ship={ship}, caught={caught}: just being there {np.mean(ship / n):.1%}, only one flagged {guilty.mean():.1%}")
