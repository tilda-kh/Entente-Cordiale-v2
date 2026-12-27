# different idea: instead of single crossings, look for big ships that suddenly go slower for hours + cross cables
# counts how many innocent ships set it off, then SIMULATES 3 hour drags to see how many it would catch
# needs the raw data from script 01
# run: python scripts/10_test_sustained_slowdown_rule.py

import duckdb
import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer
from helper_find_crossings import load_cables
from helper_score_and_intervals import *

# lon, lat of the main ports (approximate): ships slow down near them for ordinary reasons
PORTS = [(24.95, 60.16), (25.19, 60.21), (25.55, 60.30), (24.00, 60.04), (22.97, 59.82), (26.95, 60.46),
         (27.18, 60.55), (24.77, 59.45), (25.00, 59.50), (24.05, 59.35), (26.53, 59.52), (27.73, 59.40)]
to_m = Transformer.from_crs(4326, 3067, always_xy=True).transform
ports = shapely.multipoints(np.column_stack(to_m(*np.array(PORTS).T)))
cables = load_cables("gulf", 3067)


def load_tracks(month):
    """big cargo ships and tankers in 5-minute steps, with their steady speed over the 2 hours before."""
    d = duckdb.sql(f"""
        with big as (select mmsi from read_parquet('data/abo_{month}/*-metadata.parquet') group by mmsi
            having arg_max(shipType, timestamp) between 70 and 89 and arg_max(pointA + pointB, timestamp) >= 50)
        select mmsi, timestampExternal // 300000 as step, round(median(sog)::double, 3) as sog, median(lon) as lon, median(lat) as lat
        from read_parquet('data/abo_{month}/*-location.parquet')
        where sog < 102.3 and mmsi in (select mmsi from big) group by all order by mmsi, step""").df()
    d["time"] = pd.to_datetime(d.step * 300, unit="s")
    d["x"], d["y"] = to_m(d.lon.values, d.lat.values)
    points = shapely.points(d.x, d.y)
    d["at_sea"] = shapely.distance(points, ports) >= 15_000
    d["over_cable"] = np.any([shapely.distance(points, c) <= 1000 for c in cables.values()], axis=0)
    past = d.set_index("time").groupby("mmsi").sog.rolling("120min", closed="left")
    steady = (past.min().values >= 5) & (past.count().values >= 18)
    d["before"] = np.where(steady, past.median().values, np.nan).round(3)     # rounding keeps ties exact
    return d


def slow_length(sog, step, at_sea, limit):
    """steps in a row that stay at or below the speed limit, still moving, at sea, no gap over 15 minutes."""
    ok = (sog <= limit) & (sog >= 1) & at_sea
    ok[1:] &= np.diff(step) <= 3
    return len(ok) if ok.all() else int(ok.argmin())


def find_episodes(d, drop):
    """every time a steadily cruising ship becomes at least `drop` knots slower for 30 minutes or more."""
    rows = []
    for mmsi, g in d.groupby("mmsi"):
        sog, step, sea, before = (g[c].values for c in ["sog", "step", "at_sea", "before"])
        i = 0
        while i < len(g):
            limit = round(before[i] - drop, 3)
            n = slow_length(sog[i:], step[i:], sea[i:], limit) if sog[i] <= limit else 0
            hours = (step[i + n - 1] - step[i] + 1) / 12 if n else 0
            if hours >= 0.5:
                path = g[["x", "y"]].values[i:i + n]
                line = shapely.linestrings(path) if n > 1 else shapely.points(path[0])
                rows.append((mmsi, hours, sum(shapely.distance(line, c) <= 1000 for c in cables.values())))
            i += max(n, 1)
    return pd.DataFrame(rows, columns=["mmsi", "hours", "cables"])


def share_caught(d, knots, drop):
    """SIMULATED: from the moment a cruising ship reaches a cable, sail `knots` slower for 3 hours."""
    caught = []
    for _, g in d.groupby("mmsi"):
        start = np.flatnonzero(g.over_cable & g.at_sea & g.before.notna())
        if len(start) and len(g) >= start[0] + 36:
            w = g.iloc[start[0]:start[0] + 36]
            if w.step.iloc[-1] - w.step.iloc[0] <= 40 and w.at_sea.all():      # 3 hours at sea without big gaps
                sog = np.maximum(w.sog.values - knots, 1).round(3)
                caught.append(slow_length(sog, w.step.values, w.at_sea.values, round(w.before.iloc[0] - drop, 3)) >= 24)
    return sum(caught), len(caught)


if __name__ == "__main__":
    months = {m: load_tracks(m) for m in ["2022-07", "2021-12"]}
    episodes = {(m, k): find_episodes(d, k) for m, d in months.items() for k in [2, 3, 4]}
    rows = []
    for drop, n_cables in [(2, 1), (3, 1), (3, 2), (4, 1), (4, 2)]:
        july, december = [((e.hours >= 2) & (e.cables >= n_cables)).sum()
                          for e in (episodes[m, drop] for m in months)]
        low, high = poisson_ci(july + december, 2 * WEEKS)
        rows.append((drop, n_cables, july, december, (july + december) / (2 * WEEKS), low, high))
    table = pd.DataFrame(rows, columns=["knots_slower", "cables", "july", "december", "per_week", "low", "high"])
    table.to_csv(f"{OUT}/10_sustained_rule.csv", index=False)
    print("Innocent alarms for 'slower for 2+ hours' (95% Poisson interval, both months)")
    print(table.round(1).to_string(index=False))

    print("\nSIMULATED 3-hour drags at 3 knots slower, like the Eagle S: share each rule catches (95% Wilson)")
    for drop in [2, 3, 4]:
        k, n = np.sum([share_caught(d, 3, drop) for d in months.values()], axis=0)
        low, high = wilson(k, n)
        print(f"  '{drop} knots slower for 2+ hours': {k:,} of {n:,} = {k / n:.0%} ({low:.0%} to {high:.0%})")
