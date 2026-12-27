# downloads danish AIS around bornholm for 26 feb 2022, the day the samus swan hit the power cable
# saved in the same layout as script 01 so the next scripts can read both
# source: danish maritime authority, http://aisdata.ais.dk
# run: python scripts/03_download_samus_swan_day.py

from pathlib import Path
import pandas as pd
from remotezip import RemoteZip

URL = "http://aisdata.ais.dk.s3.eu-central-1.amazonaws.com/2022/aisdk-2022-02.zip"
COLUMNS = {"# Timestamp": "time", "MMSI": "mmsi", "Longitude": "lon", "Latitude": "lat", "SOG": "sog",
           "COG": "cog", "Navigational status": "status", "Type of mobile": "mobile", "Name": "name"}
STATUS = {"Under way using engine": 0, "At anchor": 1, "Moored": 5, "Aground": 6, "Under way sailing": 8}

parts = []
with RemoteZip(URL) as z, z.open(next(n for n in z.namelist() if "2022-02-26" in n)) as f:
    for c in pd.read_csv(f, usecols=list(COLUMNS), chunksize=1_000_000, on_bad_lines="skip"):
        c = c.rename(columns=COLUMNS)
        parts.append(c[c.lon.between(13, 17.5) & c.lat.between(54.5, 56.2) & c.mobile.isin(["Class A", "Class B"])])
d = pd.concat(parts)
d["timestampExternal"] = pd.to_datetime(d.time, format="%d/%m/%Y %H:%M:%S").astype("datetime64[ms]").astype("int64")
d["navStat"] = d.status.map(STATUS).fillna(15).astype(int)     # 15 = not defined
Path("data/incidents").mkdir(parents=True, exist_ok=True)
d.drop(columns=["time", "status", "mobile"]).to_parquet("data/incidents/bornholm_2022-02-26.parquet", index=False)
print(f"{len(d):,} positions from {d.mmsi.nunique()} ships")
