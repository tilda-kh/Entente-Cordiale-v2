# turns the raw positions into one row per cable crossing (speed, time over the cable, turning etc)
# does july 2022, december 2021 + the samus swan day. takes a few mins
# run: python scripts/04_measure_every_cable_crossing.py

from pathlib import Path
import pandas as pd
from helper_find_crossings import find_crossings

Path("out").mkdir(parents=True, exist_ok=True)


def ship_class(code):
    if 70 <= code <= 79: return "cargo"
    if 80 <= code <= 89: return "tanker"
    if 60 <= code <= 69: return "passenger"
    if 31 <= code <= 35 or 50 <= code <= 59: return "tug/service"
    return "other"


for month in ["2022-07", "2021-12"]:
    d = find_crossings(f"data/abo_{month}/*-location.parquet", "gulf", 3067)
    ships = pd.concat(map(pd.read_parquet, Path(f"data/abo_{month}").glob("*-metadata.parquet")))
    ships = ships.sort_values("timestamp").groupby("mmsi").last()
    ships["length_m"] = ships.pointA + ships.pointB
    d = d.join(ships[["name", "imo", "shipType", "length_m"]], on="mmsi")
    d["cls"] = d.shipType.map(ship_class)
    d.to_parquet(f"out/crossings_{month}.parquet", index=False)
    print(f"\n{month}: {len(d):,} crossings by {d.mmsi.nunique()} ships")
    print(pd.crosstab(d.cls, d.cable_id, margins=True))

d = find_crossings("data/incidents/bornholm_2022-02-26.parquet", "bornholm", 25833)
d.to_parquet("out/crossings_bornholm.parquet", index=False)
print(f"\nBornholm, 26 Feb 2022: {len(d)} crossings by {d.mmsi.nunique()} ships")
