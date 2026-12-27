# gets the cable routes from the official map servers + puts them all in one file (bornholm is from openstreetmap)
# the gulf of finland ones are rough planning lines, so fine for counting ships but not for exact positions
# run: python scripts/02_download_cable_routes.py

import json
from pathlib import Path
import requests

EMODNET = "https://ows.emodnet-humanactivities.eu/wfs"
ESTONIA = "https://gsavalik.envir.ee/geoserver/ows"
OSM = "https://api.openstreetmap.org/api/0.6/way/168326669/full.json"
FINNISH = {"FI01001vi2000": "estlink1_fi", "FI01001vi2001": "estlink2_fi", "FI01001vi2003": "balticconnector_fi"}


def get(url, **params):
    r = requests.get(url, params=params, headers={"User-Agent": "research-script/1.0"}, timeout=180)
    r.raise_for_status()
    return r.json()


def layer(url, name, **extra):
    return get(url, service="WFS", version="2.0.0", request="GetFeature", typeNames=name,
               outputFormat="application/json", srsName="EPSG:4326", **extra)["features"]


routes = {}
for f in layer(EMODNET, "emodnet:mspzoningline", bbox="59.0,22,60.6,28,urn:ogc:def:crs:EPSG::4326"):
    if f["properties"]["localid"] in FINNISH:
        routes[FINNISH[f["properties"]["localid"]]] = f["geometry"]
for f in layer(ESTONIA, "ttja:ttja_hoonestusload_kiudopt"):
    if f["properties"].get("taotluse_n") == "Kakumäe-EEZ":
        routes["elisa_fec_ee"] = f["geometry"]
osm = get(OSM)["elements"]
points = {e["id"]: [e["lon"], e["lat"]] for e in osm if e["type"] == "node"}
way = next(e for e in osm if e["type"] == "way")
routes["bornholm"] = {"type": "LineString", "coordinates": [points[n] for n in way["nodes"]]}

features = [{"type": "Feature", "properties": {"cable_id": k}, "geometry": g} for k, g in routes.items()]
Path("data/cables").mkdir(parents=True, exist_ok=True)
Path("data/cables/cables.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": features}))
print("saved", *routes)
