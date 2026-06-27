#!/usr/bin/env python3
"""
Estimate land-use type distribution purely from OpenStreetMap data via Overpass API.

This script:
1. Queries the Overpass API for landuse/amenity/leisure/natural polygons in the ROI
2. Computes polygon-cell area intersections using Shapely + pyproj
3. Assigns unclassified area to residential (default urban assumption)
4. Outputs results to landuse_index/ in the same format as the original landuse pipeline

Usage:
  python get_area_landuse_type_from_poi.py --dataset london_bikes
  python get_area_landuse_type_from_poi.py --dataset citibike_nyc --resume
  python get_area_landuse_type_from_poi.py --all
"""

import os
import re
import json
import math
import time
import argparse
import tempfile
from collections import defaultdict

import numpy as np
import pandas as pd
import requests
from tqdm import tqdm
from shapely.geometry import Polygon, box
from shapely.ops import unary_union
from shapely.validation import make_valid
from pyproj import Geod

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

if load_dotenv:
    for env_path in [
        os.path.join(os.path.dirname(__file__), "..", "..", ".env"),
        os.path.join(os.path.dirname(__file__), ".env"),
        ".env",
    ]:
        if os.path.exists(env_path):
            load_dotenv(env_path, verbose=False)
            break


# ============================================================
# Config
# ============================================================

DATASET_CONFIGS = {
    "T-Drive": {
        "roi": [39.83281, 39.97849, 116.27372, 116.48087],
        "default_grid": [32, 32],
    },
    "Grab-Posisi": {
        "roi": [-6.3701233, -6.093893, 106.6356267, 107.1241535],
        "default_grid": [32, 16],
    },
    "citibike_nyc": {
        "roi": [40.6334, 40.8863, -74.0867, -73.8467],
        "default_grid": [16, 32],
    },
    "divvy_chicago": {
        "roi": [41.6300, 42.1200, -87.8900, -87.4600],
        "default_grid": [16, 32],
    },
    "london_bikes": {
        "roi": [51.4548, 51.5494, -0.2368, -0.0023],
        "default_grid": [32, 32],
    },
}

OVERPASS_URL = "https://overpass-api.de/api/interpreter"

LANDUSE_KEYS = [
    "vegetation_area",
    "industrial_area",
    "institutional_area",
    "medical_area",
    "residential_area",
    "commercial_area",
    "other_area",
]

CATEGORIES = ["vegetation", "industrial", "institutional", "medical",
               "residential", "commercial", "other"]

# ── OSM tag → category mapping ──
TAG_RULES = [
    ("landuse", "forest|farmland|grass|meadow|orchard|vineyard|allotments|plant_nursery|village_green|recreation_ground|flowerbed", "vegetation"),
    ("landuse", "industrial|quarry", "industrial"),
    ("landuse", "institutional|education|religious", "institutional"),
    ("landuse", "residential|garages", "residential"),
    ("landuse", "commercial|retail", "commercial"),
    ("landuse", "construction|landfill|cemetery|military|railway|brownfield|greenfield|depot", "other"),
    ("leisure", "park|garden|nature_reserve|dog_park|golf_course", "vegetation"),
    ("leisure", "playground|pitch|sports_centre|swimming_pool|stadium|fitness_centre", "institutional"),
    ("natural", "wood|grassland|scrub|heath|tree_row", "vegetation"),
    ("natural", "water|wetland|bare_rock|beach|sand|mud|shingle", "other"),
    ("amenity", "school|university|college|kindergarten|library|place_of_worship|townhall|police|fire_station|courthouse|community_centre|social_facility", "institutional"),
    ("amenity", "hospital|clinic|doctors|dentist|pharmacy|veterinary|nursing_home", "medical"),
    ("amenity", "restaurant|cafe|fast_food|bar|pub|marketplace|bank|cinema|theatre|nightclub|food_court|ice_cream|biergarten", "commercial"),
    ("shop", ".*", "commercial"),
    ("building", "industrial|warehouse|manufacture", "industrial"),
    ("building", "school|university|college|church|chapel|cathedral|mosque|synagogue|temple|government|public", "institutional"),
    ("building", "hospital|clinic", "medical"),
    ("building", "residential|apartments|house|detached|terrace|dormitory|bungalow|semidetached_house|farm", "residential"),
    ("building", "commercial|office|retail|supermarket|hotel|kiosk", "commercial"),
    ("waterway", "river|canal|stream|drain|ditch|riverbank", "other"),
]

_TAG_RULES_COMPILED = [(k, re.compile(f"^({v})$"), cat) for k, v, cat in TAG_RULES]

GEOD = Geod(ellps="WGS84")


# ============================================================
# Geo helpers
# ============================================================

def geodetic_area_m2(geometry):
    if geometry.is_empty:
        return 0.0
    area, _ = GEOD.geometry_area_perimeter(geometry)
    return abs(area)


# ============================================================
# Overpass query
# ============================================================

def build_overpass_query(roi, timeout=300):
    south, north, west, east = roi[0], roi[1], roi[2], roi[3]
    bbox = f"{south},{west},{north},{east}"
    return f"""
[timeout:{timeout}][maxsize:1073741824][out:json];
(
  way["landuse"]({bbox});
  relation["landuse"]({bbox});
  way["leisure"~"park|garden|nature_reserve|dog_park|golf_course|playground|pitch|sports_centre|swimming_pool|stadium|fitness_centre"]({bbox});
  relation["leisure"~"park|garden|nature_reserve|dog_park|golf_course"]({bbox});
  way["natural"~"water|wood|wetland|grassland|scrub|heath|bare_rock|beach|sand"]({bbox});
  relation["natural"~"water|wood|wetland"]({bbox});
  way["amenity"~"school|university|college|kindergarten|hospital|clinic|doctors|dentist|pharmacy|restaurant|cafe|fast_food|bar|pub|bank|marketplace|library|place_of_worship|townhall|police|fire_station|courthouse|community_centre|cinema|theatre|nightclub|veterinary|nursing_home|social_facility"]({bbox});
  way["shop"]({bbox});
  way["building"]({bbox});
  way["waterway"~"river|canal|riverbank"]({bbox});
);
out geom qt;
"""


def query_overpass(roi, cache_path=None, timeout=300):
    if cache_path and os.path.exists(cache_path):
        print(f"  Loading cached Overpass data from {cache_path}")
        with open(cache_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data.get("elements", [])

    query = build_overpass_query(roi, timeout=timeout)
    print(f"  Querying Overpass API (timeout={timeout}s)...")

    for attempt in range(3):
        try:
            resp = requests.post(OVERPASS_URL, data={"data": query}, timeout=timeout + 30)
            if resp.status_code == 429:
                wait = 30 * (attempt + 1)
                print(f"  Rate limited, waiting {wait}s...")
                time.sleep(wait)
                continue
            resp.raise_for_status()
            data = resp.json()
            break
        except Exception as e:
            if attempt < 2:
                print(f"  Overpass attempt {attempt + 1} failed: {e}, retrying...")
                time.sleep(10 * (attempt + 1))
            else:
                raise RuntimeError(f"Overpass query failed after 3 attempts: {e}")

    elements = data.get("elements", [])
    print(f"  Received {len(elements)} OSM elements")

    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w", dir=os.path.dirname(cache_path),
            delete=False, suffix=".json", encoding="utf-8"
        ) as tmp:
            json.dump(data, tmp, ensure_ascii=False)
            tmp_path = tmp.name
        os.replace(tmp_path, cache_path)
        print(f"  Cached Overpass response to {cache_path}")

    return elements


# ============================================================
# OSM element → category + polygon
# ============================================================

def classify_element(tags):
    for key, pattern, category in _TAG_RULES_COMPILED:
        val = tags.get(key)
        if val and pattern.match(val):
            return category
    return None


def element_to_polygon(element):
    geom = element.get("geometry", [])
    if not geom or len(geom) < 3:
        return None
    coords = [(pt["lon"], pt["lat"]) for pt in geom]
    if coords[0] != coords[-1]:
        coords.append(coords[0])
    if len(coords) < 4:
        return None
    try:
        poly = Polygon(coords)
        if not poly.is_valid:
            poly = make_valid(poly)
        if poly.is_empty:
            return None
        if poly.geom_type in ("Polygon", "MultiPolygon"):
            return poly
        if poly.geom_type == "GeometryCollection":
            polys = [g for g in poly.geoms if g.geom_type in ("Polygon", "MultiPolygon")]
            if polys:
                return unary_union(polys)
        return None
    except Exception:
        return None


def parse_osm_elements(elements):
    parsed = []
    for el in elements:
        tags = el.get("tags", {})
        category = classify_element(tags)
        if not category:
            continue
        poly = element_to_polygon(el)
        if poly is None:
            continue
        parsed.append((category, poly))
    return parsed


# ============================================================
# Per-cell area computation
# ============================================================

def compute_cell_coverage(cell_box, osm_polys, cell_area_m2_val):
    category_areas = defaultdict(float)
    for category, poly in osm_polys:
        try:
            intersection = cell_box.intersection(poly)
            if intersection.is_empty:
                continue
            area = geodetic_area_m2(intersection)
            category_areas[category] += area
        except Exception:
            continue

    total_covered = sum(category_areas.values())
    coverage = min(total_covered / cell_area_m2_val, 1.0) if cell_area_m2_val > 0 else 0.0

    ratios = {}
    for cat in CATEGORIES:
        ratios[cat] = category_areas.get(cat, 0.0) / cell_area_m2_val if cell_area_m2_val > 0 else 0.0

    return ratios, coverage


def build_spatial_index(osm_polys, lat_grid, lon_grid, n_lat, n_lon):
    cell_polys = defaultdict(list)
    for category, poly in tqdm(osm_polys, desc="  Building spatial index", leave=False):
        pmin_lon, pmin_lat, pmax_lon, pmax_lat = poly.bounds
        row_start = max(0, int(np.searchsorted(lat_grid, pmin_lat) - 1))
        row_end = min(n_lat, int(np.searchsorted(lat_grid, pmax_lat)))
        col_start = max(0, int(np.searchsorted(lon_grid, pmin_lon) - 1))
        col_end = min(n_lon, int(np.searchsorted(lon_grid, pmax_lon)))
        for r in range(row_start, row_end):
            for c in range(col_start, col_end):
                cell_polys[(r, c)].append((category, poly))
    return cell_polys


# ============================================================
# Ratio computation (OSM-only)
# ============================================================

def ratios_to_landuse(osm_ratios):
    """Convert OSM coverage ratios to final landuse percentages (sum to 100).

    Unclassified area is assigned to residential (default for urban areas).
    """
    raw = {}
    for cat in CATEGORIES:
        raw[cat] = osm_ratios.get(cat, 0.0) * 100.0

    unclassified = max(0.0, 100.0 - sum(raw.values()))
    raw["other"] += unclassified
    # raw["residential"] += unclassified

    total = sum(raw.values())
    result = {}
    for cat, key in zip(CATEGORIES, LANDUSE_KEYS):
        result[key] = round(raw[cat] / total * 100.0, 2) if total > 0 else 0.0
    return result


# ============================================================
# Main pipeline
# ============================================================

def estimate_dataset_landuse(dataset_name, resume=False):
    if dataset_name not in DATASET_CONFIGS:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    config = DATASET_CONFIGS[dataset_name]
    roi = config["roi"]
    n_lat, n_lon = config["default_grid"]

    datasets_root = os.path.join(os.path.dirname(__file__), "..")
    dataset_dir = os.path.abspath(os.path.join(datasets_root, dataset_name))

    output_dir = os.path.join(dataset_dir, "landuse_index")
    os.makedirs(output_dir, exist_ok=True)
    output_raw_dir = os.path.join(output_dir, "raw_json")
    os.makedirs(output_raw_dir, exist_ok=True)

    lat_min, lat_max, lon_min, lon_max = roi
    lat_grid = np.linspace(lat_min, lat_max, n_lat + 1)
    lon_grid = np.linspace(lon_min, lon_max, n_lon + 1)

    # ── Step 1: Query Overpass ──
    osm_cache = os.path.join(output_dir, "overpass_cache.json")
    elements = query_overpass(roi, cache_path=osm_cache)

    # ── Step 2: Parse elements ──
    print("  Parsing OSM elements...")
    osm_polys = parse_osm_elements(elements)
    print(f"  Parsed {len(osm_polys)} classified polygons")

    tag_counts = defaultdict(int)
    for cat, _ in osm_polys:
        tag_counts[cat] += 1
    for cat, cnt in sorted(tag_counts.items(), key=lambda x: -x[1]):
        print(f"    {cat}: {cnt}")

    # ── Step 3: Build spatial index ──
    cell_index = build_spatial_index(osm_polys, lat_grid, lon_grid, n_lat, n_lon)

    # ── Step 4: Compute per-cell coverage ──
    records = []
    cached_count = 0

    for i in tqdm(range(n_lat), desc=f"  Processing {dataset_name}"):
        for j in range(n_lon):
            cache_path = os.path.join(output_raw_dir, f"cell_r{i:02d}_c{j:02d}.json")

            if resume and os.path.exists(cache_path):
                with open(cache_path, "r", encoding="utf-8") as f:
                    cached = json.load(f)
                landuse = cached.get("landuse", {})
                record = {k: landuse.get(k, 0.0) for k in LANDUSE_KEYS}
                record["filename"] = f"tile_r{i:02d}_c{j:02d}.png"
                records.append(record)
                cached_count += 1
                continue

            c_lat_min = float(lat_grid[i])
            c_lat_max = float(lat_grid[i + 1])
            c_lon_min = float(lon_grid[j])
            c_lon_max = float(lon_grid[j + 1])
            cell_box_geom = box(c_lon_min, c_lat_min, c_lon_max, c_lat_max)
            cell_area = geodetic_area_m2(cell_box_geom)

            polys_for_cell = cell_index.get((i, j), [])
            osm_ratios, osm_coverage = compute_cell_coverage(
                cell_box_geom, polys_for_cell, cell_area
            )

            landuse = ratios_to_landuse(osm_ratios)

            # Save per-cell cache
            payload = {
                "row": i,
                "col": j,
                "osm_coverage": round(osm_coverage, 4),
                "osm_ratios": {k: round(v, 6) for k, v in osm_ratios.items()},
                "osm_polygon_count": len(polys_for_cell),
                "landuse": landuse,
            }

            with tempfile.NamedTemporaryFile(
                mode="w", dir=output_raw_dir, delete=False,
                encoding="utf-8", suffix=".json"
            ) as tmp:
                json.dump(payload, tmp, ensure_ascii=False, indent=2)
                tmp_path = tmp.name
            os.replace(tmp_path, cache_path)

            record = {k: landuse.get(k, 0.0) for k in LANDUSE_KEYS}
            record["filename"] = f"tile_r{i:02d}_c{j:02d}.png"
            records.append(record)

    # ── Step 5: Save outputs ──
    csv_path = os.path.join(output_dir, "landuse_distribution.csv")
    df = pd.DataFrame(records)
    df = df[LANDUSE_KEYS + ["filename"]]
    df.to_csv(csv_path, index=False)

    json_path = os.path.join(output_dir, "landuse_distribution.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    total = n_lat * n_lon
    computed = total - cached_count
    print(f"\n  Done: {total} cells ({computed} computed, {cached_count} cached)")
    print(f"  CSV: {csv_path}")
    print(f"  JSON: {json_path}")

    return total, df


# ============================================================
# CLI
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Estimate land-use distribution purely from OpenStreetMap via Overpass API"
    )
    parser.add_argument("--dataset", type=str, choices=list(DATASET_CONFIGS.keys()))
    parser.add_argument("--all", action="store_true", help="Process all datasets")
    parser.add_argument("--resume", action="store_true",
                        help="Skip cells with existing cached results")

    args = parser.parse_args()

    if args.all:
        datasets = list(DATASET_CONFIGS.keys())
    elif args.dataset:
        datasets = [args.dataset]
    else:
        datasets = ["london_bikes"]

    results = {}
    for ds in datasets:
        print("\n" + "=" * 60)
        print(f"Processing: {ds}")
        print("=" * 60)
        try:
            total, df = estimate_dataset_landuse(
                dataset_name=ds,
                resume=args.resume,
            )
            results[ds] = {"total": total}
        except Exception as e:
            import traceback
            traceback.print_exc()
            results[ds] = {"error": str(e)}

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    for ds, stats in results.items():
        if "error" in stats:
            print(f"  {ds}: ERROR - {stats['error']}")
        else:
            print(f"  {ds}: {stats['total']} cells")
    print("=" * 60)


if __name__ == "__main__":
    main()
