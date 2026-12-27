# downloads one month of ship positions (AIS) from the åbo akademi archive, only keeps the gulf of finland
# we used july 2022 + december 2021. ok to run again if it stops, it skips the days you already have
# source: zenodo doi:10.5281/zenodo.8112336 (CC BY 4.0)
# run: python scripts/01_download_ais_month.py 2022-07

import sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd
from remotezip import RemoteZip

URL = "https://zenodo.org/api/records/8112336/files/AIS_Dataset.zip/content"
AGENT = {"User-Agent": "research-script/1.0"}
LOCATION = "timestamp timestampExternal mmsi lon lat sog cog navStat rot posAcc raim heading".split()
KEEP = ["timestampExternal", "mmsi", "lon", "lat", "sog", "cog", "navStat"]


def read_location(f):
    chunks = pd.read_csv(f, names=LOCATION, usecols=KEEP, chunksize=1_000_000, on_bad_lines="skip")
    return pd.concat(c[c.lat.between(59, 60.6) & c.lon.between(22, 28)] for c in chunks)


def read_metadata(f):
    # ship names can contain commas, so split into 13 fields and keep the rest as the name
    rows = [line.decode("utf-8", "replace").strip().split(",", 13) for line in f]
    d = pd.DataFrame([r for r in rows if len(r) == 14])[[0, 2, 4, 5, 9, 10, 13]]
    d.columns = ["timestamp", "mmsi", "imo", "shipType", "pointA", "pointB", "name"]
    d[d.columns[:6]] = d[d.columns[:6]].apply(pd.to_numeric, errors="coerce")
    return d.sort_values("timestamp").drop_duplicates("mmsi", keep="last")


def save(member):
    out = folder / Path(member).with_suffix(".parquet").name
    if out.exists():
        return f"{out.name} already there"
    for attempt in range(6):                      # Zenodo often drops long connections
        try:
            with RemoteZip(URL, headers=AGENT) as z, z.open(member) as f:
                d = (read_location if "location" in member else read_metadata)(f)
            d.to_parquet(f"{out}.part", index=False, compression="zstd")
            Path(f"{out}.part").rename(out)       # a stopped download never leaves a broken file
            return f"{out.name} {len(d):,} rows"
        except Exception as e:
            print("retrying", out.name, repr(e)[:80], flush=True)
            time.sleep(20 * (attempt + 1))
    return f"{out.name} FAILED, run the script again"


month = sys.argv[1]
folder = Path(f"data/abo_{month}")
folder.mkdir(parents=True, exist_ok=True)
with RemoteZip(URL, headers=AGENT) as z:
    members = [n for n in z.namelist() if n.startswith(f"AIS_Dataset/{month}/") and n.endswith(".csv")]
with ThreadPoolExecutor(3) as pool:
    for message in pool.map(save, members):
        print(message, flush=True)
