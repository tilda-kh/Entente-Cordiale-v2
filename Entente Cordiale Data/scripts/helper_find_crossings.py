# helper for 04 + 10: finds every time a ship passes over a cable and works out the 7 features

import json
import duckdb
import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer
from shapely.geometry import shape

CORRIDOR, NEARBY, HALF_HOUR = 1_000, 10_000, 1_800      # metres, metres, seconds


def load_cables(region, epsg):
    """cable routes in metres. region is 'gulf' or 'bornholm'."""
    to_m = Transformer.from_crs(4326, epsg, always_xy=True).transform
    features = json.load(open("data/cables/cables.geojson"))["features"]
    lines = {f["properties"]["cable_id"]: shape(f["geometry"]) for f in features}
    return {k: shapely.transform(g, lambda p: np.column_stack(to_m(*p.T)))
            for k, g in lines.items() if (k == "bornholm") == (region == "bornholm")}


def load_positions(files, line, epsg):
    """cleaned positions within 11 km of a cable. Message gaps are measured on each ship's whole track."""
    to_deg = Transformer.from_crs(epsg, 4326, always_xy=True).transform_bounds
    x0, y0, x1, y1 = to_deg(*shapely.buffer(line, 15_000).bounds)
    d = duckdb.sql(f"""
        with tracks as (select mmsi, timestampExternal / 1000.0 as t, lon, lat, sog, cog, navStat,
                t - lag(t) over w as gap_before, lead(t) over w - t as gap_after
            from read_parquet('{files}') where mmsi between 200000000 and 799999999
            window w as (partition by mmsi order by timestampExternal))
        select mmsi, t, first(lon) as lon, first(lat) as lat, first(case when sog < 102.3 then sog end) as sog,
            first(case when cog < 360 then cog end) as cog, first(navStat) as navStat,
            max(gap_before) as gap_before, max(gap_after) as gap_after      -- one row per duplicated message
        from tracks where lon between {x0} and {x1} and lat between {y0} and {y1}
        group by mmsi, t order by mmsi, t""").df()
    d["x"], d["y"] = Transformer.from_crs(4326, epsg, always_xy=True).transform(d.lon.values, d.lat.values)
    d["dist"] = np.concatenate([shapely.distance(shapely.points(part.x, part.y), line)      # in parts to save memory
                                for part in (d[i:i + 1_000_000] for i in range(0, len(d), 1_000_000))])
    return d[d.dist <= CORRIDOR + NEARBY].reset_index(drop=True)


def line_crossings(d, line):
    """times at which each ship's track cuts the cable line."""
    xy = d[["x", "y"]].values
    step = np.hypot(*np.diff(xy, axis=0).T)
    i = np.flatnonzero((np.diff(d.mmsi) == 0) & (np.diff(d.t) <= HALF_HOUR)
                       & (np.minimum(d.dist[1:].values, d.dist[:-1].values) <= step + 1))
    hit = i[shapely.intersects(shapely.linestrings(np.stack([xy[i], xy[i + 1]], axis=1)), line)]
    return d.iloc[hit].groupby("mmsi").t.apply(np.array).to_dict()


def measure(p, track, movers, cuts):
    """features of one passage p, given the ship's track, nearby moving ships and its line crossings."""
    start, end, sog = p.t.iloc[0], p.t.iloc[-1], p.sog
    a, b = np.searchsorted(movers.t, [start - HALF_HOUR, end + HALF_HOUR])
    m = movers.iloc[a:b]
    m = m[(m.mmsi != p.mmsi.iloc[0]) & (np.hypot(m.x - p.x.mean(), m.y - p.y.mean()) <= NEARBY)]
    before = track.sog[(track.t < start) & (track.t >= start - HALF_HOUR)]
    turn = p.cog[(sog >= 1) & p.cog.notna()].diff().abs() % 360
    return dict(
        mmsi=p.mmsi.iloc[0], t_in=start, sog_mean=sog.mean(),
        duration_s=end - start,
        sog_min=sog.min(),
        rel_speed=sog.mean() - m.groupby("mmsi").sog.median().median(),     # vs other moving ships within 10 km
        own_drop=before.median() - sog.min(),                               # vs its own speed 30 min earlier
        status_mismatch=((p.navStat.isin([1, 5, 6]) & (sog >= 1)) | (p.navStat.isin([0, 8]) & (sog < 0.5))).mean(),
        cog_change_deg=np.minimum(turn, 360 - turn).sum(),
        max_gap_s=max(p.gap_before.max(), p.gap_after.iloc[-1]),
        n_cross=((cuts >= start - HALF_HOUR) & (cuts <= end + HALF_HOUR)).sum())


def find_crossings(files, region, epsg):
    rows = []
    for name, line in load_cables(region, epsg).items():
        near = load_positions(files, line, epsg)
        inside = near[near.dist <= CORRIDOR]
        passage = ((inside.mmsi != inside.mmsi.shift()) | (inside.t.diff() > HALF_HOUR)).cumsum()
        movers = near[near.sog >= 1].sort_values("t")
        tracks, cuts = dict(list(near.groupby("mmsi"))), line_crossings(near, line)
        for _, p in inside.groupby(passage):
            ship = p.mmsi.iloc[0]
            rows.append({"cable_id": name, **measure(p, tracks[ship], movers, cuts.get(ship, np.array([])))})
    d = pd.DataFrame(rows)
    d["t_in"] = pd.to_datetime(d.t_in, unit="s")
    return d[d.n_cross > 0].reset_index(drop=True)       # keep real crossings, not ships running alongside
