"""Extract the study-area boundary and OpenStreetMap vector layers from a Geofabrik-style
.osm.pbf extract (download: https://download.openstreetmap.fr/extracts/europe/turkey/black_sea-latest.osm.pbf).

Output (data/layers/osm/*.gpkg, EPSG:4326):
  boundary, roads, schools, hospitals, parks, transit, water, places
"""
import sys
import osmium
import shapely.wkb as wkblib
from shapely.geometry import box
import geopandas as gpd
from config import RAW, LAYERS, WGS84

PBF = RAW / "black_sea.osm.pbf"
OUT = LAYERS / "osm"
OUT.mkdir(parents=True, exist_ok=True)
BBOX = box(32.50, 41.08, 33.06, 41.58)  # boundary bbox + ~5 km margin
fab = osmium.geom.WKBFactory()

MAIN = {"motorway", "trunk", "primary", "secondary", "motorway_link", "trunk_link",
        "primary_link", "secondary_link"}
ROADS = MAIN | {"tertiary", "tertiary_link", "unclassified", "residential", "living_street",
                "service", "track", "road"}


def poi_kind(t):
    a, l, h = t.get("amenity"), t.get("leisure"), t.get("healthcare")
    if a in ("school", "kindergarten", "college", "university"):
        return "schools"
    if a in ("hospital", "clinic", "doctors") or h in ("hospital", "clinic", "centre"):
        return "hospitals"
    if l in ("park", "garden", "playground", "recreation_ground") or t.get("landuse") == "recreation_ground":
        return "parks"
    if (t.get("highway") == "bus_stop" or t.get("public_transport") in ("platform", "stop_position", "station")
            or t.get("railway") in ("station", "halt", "tram_stop") or a == "bus_station"):
        return "transit"
    return None


class H(osmium.SimpleHandler):
    def __init__(self):
        super().__init__()
        self.rows = {k: [] for k in ("boundary", "roads", "schools", "hospitals", "parks",
                                     "transit", "water", "places")}

    def add(self, layer, geom, **attrs):
        if geom.intersects(BBOX):
            self.rows[layer].append({"geometry": geom, **attrs})

    def node(self, n):
        t = n.tags
        if not len(t):
            return
        k = poi_kind(t)
        if k is None and t.get("place") not in ("city", "town", "village", "suburb", "neighbourhood", "quarter"):
            return
        g = wkblib.loads(fab.create_point(n), hex=True)
        if k:
            self.add(k, g, name=t.get("name", ""), tag=k)
        else:
            self.add("places", g, name=t.get("name", ""), place=t.get("place"))

    def way(self, w):
        t = w.tags
        hw = t.get("highway")
        try:
            if hw in ROADS:
                g = wkblib.loads(fab.create_linestring(w), hex=True)
                self.add("roads", g, highway=hw, main=int(hw in MAIN), name=t.get("name", ""))
            elif t.get("waterway") in ("river", "stream", "canal"):
                g = wkblib.loads(fab.create_linestring(w), hex=True)
                self.add("water", g, kind=t.get("waterway"), name=t.get("name", ""))
            elif t.get("railway") == "rail":
                g = wkblib.loads(fab.create_linestring(w), hex=True)
                self.add("transit", g, name=t.get("name", ""), tag="railway")
        except Exception:
            pass

    def area(self, a):
        t = a.tags
        k = poi_kind(t)
        is_bnd = t.get("boundary") == "administrative" and t.get("name") == "Safranbolu" and t.get("admin_level") == "6"
        is_water = t.get("natural") == "water" or t.get("landuse") == "reservoir"
        if not (k in ("schools", "hospitals", "parks") or is_bnd or is_water):
            return
        try:
            g = wkblib.loads(fab.create_multipolygon(a), hex=True)
        except Exception:
            return
        if is_bnd:
            self.rows["boundary"].append({"geometry": g, "name": "Safranbolu"})
        elif is_water:
            self.add("water", g.boundary, kind="lake", name=t.get("name", ""))
        else:
            self.add(k, g.representative_point(), name=t.get("name", ""), tag=k)


if __name__ == "__main__":
    if not PBF.exists():
        sys.exit(f"Missing {PBF}; download the OSM extract first (see docstring).")
    h = H()
    h.apply_file(str(PBF), locations=True, idx="flex_mem")
    for k, rows in h.rows.items():
        gdf = gpd.GeoDataFrame(rows, geometry="geometry", crs=WGS84)
        gdf.to_file(OUT / f"{k}.gpkg", driver="GPKG")
        print(f"{k:10s} {len(gdf):6d}")
