# SIMULATED TEST to see how much s ship has to slow down before flagged. compare with ML. 
# Use 500 real crossings and pretends the ship is dragging an anchor
# every detector is set to the same false alarm rate (about 1 a week) to make it a fair comparison


import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from helper_score_and_intervals import *

july = load()
moving = july[july.cls.isin(["cargo", "tanker"]) & (july.sog_min >= 1)]   
speed_only = {f: FEATURES[f] for f in ["duration_s", "sog_min", "rel_speed", "own_drop"]}


def isolation_forest(normal, features):
    """ML detector trained on normal crossings. Higher = more unusual."""
    middle = normal[list(features)].median()
    model = IsolationForest(n_estimators=500, random_state=1).fit(normal[list(features)].fillna(middle))
    return lambda d: -model.score_samples(d[list(features)].fillna(middle))


detectors = {"seven-feature score": (lambda d: score(july, d), july),
             "speed-only score": (lambda d: score(moving, d, speed_only), moving),
             "isolation forest, seven features": (isolation_forest(july, FEATURES), july),
             "isolation forest, speed only": (isolation_forest(moving, speed_only), moving)}

ships = moving.dropna(subset=["rel_speed", "own_drop"]).sample(500, random_state=42)


def drag(d, knots):
    """slow the ship by x knots (longer over the cable, slower than others and than before)"""
    new = (d.sog_mean - knots).clip(lower=1)
    lost = d.sog_mean - new
    return d.assign(duration_s=d.duration_s * d.sog_mean / new, sog_min=(d.sog_min - knots).clip(lower=1),
                    rel_speed=d.rel_speed - lost, own_drop=d.own_drop + lost)


slowdowns = np.arange(0, 11.5, 0.5)
caught = pd.DataFrame({name: [(f(drag(ships, k)) >= cutoff(f(normal), WEEKLY)).mean() * 100 for k in slowdowns]
                       for name, (f, normal) in detectors.items()}, index=slowdowns)
print("% of 500 simulated drags caught, by knots of slowdown")
print(caught.loc[[1, 2, 3, 4, 5, 6, 8, 10]].round(1).to_string())
for name in caught:
    k = round(caught.loc[3, name] * 5)
    print(f"{name}: {k} of 500 caught at 3 knots, 95% Wilson {wilson(k, 500)[0]:.1%} to {wilson(k, 500)[1]:.1%}")

for name, colour in zip(caught, [BLUE, ORANGE, GREY, "#2a9d5c"]):
    plt.plot(caught.index, caught[name], "o-", ms=4, color=colour, label=name)
plt.axvline(3, color=GREY, ls="--", lw=1)
plt.text(3.1, 50, "Eagle S\n(reported)", color=GREY)
plt.xlabel("simulated slowdown over the cable (knots)")
plt.ylabel("% of simulated drags caught at 1 false alarm a week")
plt.legend(frameon=False)
plt.savefig(f"{OUT}/09_simulated_drags.png", dpi=150, bbox_inches="tight")
