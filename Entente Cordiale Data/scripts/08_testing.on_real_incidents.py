# would our score have caught the samus swan or the eagle s?
# samus swan = real AIS. eagle s = rebuilt from the speeds reported in court, bc there's no free track for it
# run: python scripts/08_score_real_incidents.py

import json
import numpy as np
import pandas as pd
from helper_score_and_intervals import *

july = load()
weekly = json.load(open(f"{OUT}/thresholds.json"))["weekly"]
SAMUS_SWAN = 248363000


def eagle_s(speed, drop, slower_than_others):
    # 2 km corridor crossed at right angles; 1 knot = 0.5144 m/s. Turns and AIS gaps were not reported.
    return dict(duration_s=2000 / (speed * 0.5144), sog_min=speed, own_drop=drop, rel_speed=-slower_than_others,
                status_mismatch=0, cog_change_deg=np.nan, max_gap_s=np.nan)


swan = pd.read_parquet(f"{OUT}/crossings_bornholm.parquet").query("mmsi == @SAMUS_SWAN")
cases = pd.concat([swan, pd.DataFrame([eagle_s(9, 3, 3), eagle_s(9, 3, 0), eagle_s(7.6, 4.4, 4.4)])])[list(FEATURES)]
cases.index = ["Samus Swan (real AIS)", "Eagle S, 12 to 9 kn", "Eagle S, other ships slowed too", "Eagle S, 7.6 kn drag"]
print(cases.round(1).to_string(), "\n")

cases["score"] = score(july, cases)
cases["flagged"] = cases.score >= weekly
share = np.array([(july.score >= s).mean() for s in cases.score])
cases["innocent_as_high_%"] = 100 * share
cases["false_alarms_a_week_to_catch_it"] = share * len(july) / WEEKS
print(f"Weekly threshold: {weekly:.2f}")
print(cases.iloc[:, -4:].round(1).to_string())

# after the damage: which ships were over the Bornholm cable within an hour of the power cut (05:17 UTC)?
d = pd.read_parquet(f"{OUT}/crossings_bornholm.parquet")
minutes = (d.t_in - pd.Timestamp("2022-02-26 05:17")).dt.total_seconds() / 60
d = d.assign(minutes_from_cut=minutes.round(1), score=score(july, d))[minutes.abs() <= 60]
print(f"\nShips over the Bornholm cable within an hour of the power cut: {len(d)}")
print(d.sort_values("minutes_from_cut", key=abs)[["mmsi", "minutes_from_cut", "sog_mean", "score"]].round(1).to_string(index=False))
