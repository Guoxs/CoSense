#!/usr/bin/env python3
"""Download fine-grained boundary polygons for Beijing T-Drive ROI from Overpass API.

Layers
------
- residential: OSM landuse=residential (typical 小区/居住区 compound polygons, ~1k+ in ROI)
- subdistrict: OSM boundary=administrative admin_level=8 (街道/乡镇级, sparse names in Beijing)

Output: GeoJSON FeatureCollection under paper/data/.

Example:
  python paper/scripts/fetch_beijing_osm_boundaries.py --layer residential
  python paper/scripts/fetch_beijing_osm_boundaries.py --layer subdistrict --force
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import requests

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO))
from src.config import DATASETS  # noqa: E402

OVERPASS_URLS = [
    "https://lz4.overpass-api.de/api/interpreter",
    "https://z.overpass-api.de/api/interpreter",
    "https://overpass-api.de/api/interpreter",
]

LAYER_QUERIES = {
    "residential": """
  way["landuse"="residential"]({bbox});
  relation["landuse"="residential"]({bbox});
""",
    "subdistrict": """
  relation["boundary"="administrative"]["admin_level"="8"]({bbox});
  way["boundary"="administrative"]["admin_level"="8"]({bbox});
""",
}

OUTPUT_NAMES = {
    "residential": "beijing_residential_osm.geojson",
    "subdistrict": "beijing_subdistrict_osm.geojson",
}


def build_query(roi: Sequence[float], layer: str, timeout: int = 180) -> str:
    south, north, west, east = roi[0], roi[1], roi[2], roi[3]
    bbox = f"{south},{west},{north},{east}"
    inner = LAYER_QUERIES[layer].format(bbox=bbox)
    return f"[out:json][timeout:{timeout}];\n(\n{inner}\n);\nout geom qt;"


def query_overpass(query: str, timeout: int = 200) -> dict:
    headers = {"User-Agent": "MAPUS/1.0 (research; contact local admin)"}
    last_err: Optional[Exception] = None
    for url in OVERPASS_URLS:
        for attempt in range(3):
            try:
                resp = requests.post(
                    url, data={"data": query}, timeout=timeout, headers=headers
                )
                if resp.status_code == 429:
                    wait = 30 * (attempt + 1)
                    print(f"  rate limited on {url}, sleep {wait}s")
                    time.sleep(wait)
                    continue
                resp.raise_for_status()
                return resp.json()
            except Exception as exc:
                last_err = exc
                print(f"  {url} attempt {attempt + 1} failed: {exc}")
                time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"Overpass failed on all mirrors: {last_err}")


def _ring_from_geometry(geom: List[dict]) -> Optional[List[List[float]]]:
    if not geom or len(geom) < 3:
        return None
    ring = [[float(pt["lon"]), float(pt["lat"])] for pt in geom]
    if ring[0] != ring[-1]:
        ring.append(ring[0])
    if len(ring) < 4:
        return None
    return ring


def element_to_feature(el: dict) -> Optional[dict]:
    ring = _ring_from_geometry(el.get("geometry") or [])
    if ring is None:
        return None
    tags = el.get("tags") or {}
    name = (
        tags.get("name")
        or tags.get("name:zh")
        or tags.get("name:zh-Hans")
        or tags.get("addr:housename")
        or f"{el['type']}_{el['id']}"
    )
    props: Dict[str, Any] = {
        "name": name,
        "osm_id": el["id"],
        "osm_type": el["type"],
    }
    for key in ("landuse", "boundary", "admin_level", "place"):
        if key in tags:
            props[key] = tags[key]
    return {
        "type": "Feature",
        "properties": props,
        "geometry": {"type": "Polygon", "coordinates": [ring]},
    }


def elements_to_geojson(elements: List[dict]) -> dict:
    features = []
    for el in elements:
        if el.get("type") not in ("way", "relation"):
            continue
        feat = element_to_feature(el)
        if feat is not None:
            features.append(feat)
    return {"type": "FeatureCollection", "features": features}


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch OSM boundary polygons for Beijing ROI")
    parser.add_argument(
        "--layer",
        choices=sorted(LAYER_QUERIES),
        default="residential",
        help="Boundary granularity (default: residential ≈ 小区)",
    )
    parser.add_argument("--dataset", default="T-Drive", help="Dataset key in src.config DATASETS")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=_REPO / "paper" / "data",
        help="Directory for GeoJSON output",
    )
    parser.add_argument("--force", action="store_true", help="Re-download even if cache exists")
    parser.add_argument("--cache-json", type=Path, default=None, help="Optional raw Overpass JSON cache")
    args = parser.parse_args()

    roi = DATASETS[args.dataset]["roi_range"]
    out_path = args.out_dir / OUTPUT_NAMES[args.layer]
    cache_path = args.cache_json or (args.out_dir / f"overpass_{args.layer}_cache.json")

    if out_path.exists() and not args.force:
        geo = json.loads(out_path.read_text(encoding="utf-8"))
        print(f"Exists: {out_path} ({len(geo.get('features', []))} features). Use --force to refresh.")
        return

    query = build_query(roi, args.layer)
    print(f"Layer: {args.layer}")
    print(f"ROI: {roi}")
    print(f"Querying Overpass ...")

    if cache_path.exists() and not args.force:
        print(f"Loading cache {cache_path}")
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
    else:
        payload = query_overpass(query)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        print(f"Cached raw response -> {cache_path}")

    elements = payload.get("elements", [])
    geojson = elements_to_geojson(elements)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(geojson, ensure_ascii=False), encoding="utf-8")

    named = sum(1 for f in geojson["features"] if f["properties"].get("name", "").startswith(("way_", "relation_")) is False)
    print(f"Saved {out_path}")
    print(f"  features: {len(geojson['features'])} (with human name: {named})")


if __name__ == "__main__":
    main()
