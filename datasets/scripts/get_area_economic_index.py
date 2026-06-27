#!/usr/bin/env python3
"""
Estimate area-level economic proxy index from Google Places POIs.

This script follows the same framework as the user's satellite-tile downloader:
- dataset configs with ROI and default grid
- iterate over cells
- query Google API for each cell
- save per-cell CSV index

Core idea:
For each grid cell:
1. Use the cell center as query point
2. Query multiple POI categories from Google Places API
3. Compute a proxy economic score from:
   - POI density
   - category diversity
   - bank density
   - high-rating ratio
4. Save all cell-level features to CSV

Usage:
  python get_area_economic_index.py --dataset citibike_nyc
  python get_area_economic_index.py --dataset divvy_chicago --grid 32 16
  python get_area_economic_index.py --all
  python get_area_economic_index.py --dataset citibike_nyc --resume
"""

import os
import sys
import time
import math
import json
import argparse
import tempfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock

import numpy as np
import pandas as pd
from tqdm import tqdm

try:
    import requests
except ImportError:
    print("❌ Error: 'requests' module not found. Install with: pip install requests")
    sys.exit(1)

try:
    from dotenv import load_dotenv
except ImportError:
    print("⚠️  Warning: 'python-dotenv' not found. Install with: pip install python-dotenv")
    print("   Falling back to environment variables only.")
    load_dotenv = None

# Load .env file if available
if load_dotenv:
    # Look for .env in project root and current directory
    env_paths = [
        os.path.join(os.path.dirname(__file__), "..", "..", ".env"),  # datasets/scripts/../../.env
        os.path.join(os.path.dirname(__file__), ".env"),  # datasets/scripts/.env
        ".env",  # Current directory
    ]
    for env_path in env_paths:
        if os.path.exists(env_path):
            load_dotenv(env_path, verbose=True)
            break


# ========================
# Configuration
# ========================

# Read from environment variable only (no hardcoded default)
GOOGLE_MAPS_API_KEY = os.getenv("GOOGLE_MAPS_API_KEY", "")

DATASET_CONFIGS = {
    "T-Drive": {
        "roi": [39.83281, 39.97849, 116.27372, 116.48087],
        "default_grid": [32, 32],
        "dir_name": "economic_index",
    },
    "Grab-Posisi": {
        "roi": [-6.3701233, -6.093893, 106.6356267, 107.1241535],
        "default_grid": [32, 16],
        "dir_name": "economic_index",
    },
    "citibike_nyc": {
        "roi": [40.6334, 40.8863, -74.0867, -73.8467],
        "default_grid": [16, 32],
        "dir_name": "economic_index",
    },
    "divvy_chicago": {
        "roi": [41.6300, 42.1200, -87.8900, -87.4600],
        "default_grid": [16, 32],
        "dir_name": "economic_index",
    },
    "london_bikes": {
        "roi": [51.4548, 51.5494, -0.2368, -0.0023],
        "default_grid": [32, 32],
        "dir_name": "economic_index",
    },
}

# POI categories used as economic activity proxies
POI_TYPES = {
    "restaurant": "restaurant",
    "cafe": "cafe",
    "shopping_mall": "shopping_mall",
    "supermarket": "supermarket",
    "bank": "bank",
    "atm": "atm",
    "lodging": "lodging",
    "transit_station": "transit_station",
}

# Weights for category-specific density
DENSITY_WEIGHTS = {
    "restaurant": 0.22,
    "cafe": 0.14,
    "shopping_mall": 0.18,
    "supermarket": 0.12,
    "bank": 0.16,
    "atm": 0.06,
    "lodging": 0.08,
    "transit_station": 0.04,
}

# Final score weights
FINAL_SCORE_WEIGHTS = {
    "poi_density_score": 0.40,
    "diversity_score": 0.20,
    "bank_density_score": 0.15,
    "high_rating_ratio_score": 0.15,
    "avg_rating_score": 0.10,
}

# Validate weights sum to 1.0
assert abs(sum(FINAL_SCORE_WEIGHTS.values()) - 1.0) < 1e-6, "Weights must sum to 1.0"

# Common API response statuses
VALID_RESPONSE_STATUSES = {"OK", "ZERO_RESULTS"}


# ========================
# Utility Functions
# ========================

def validate_api_key():
    if not GOOGLE_MAPS_API_KEY:
        raise ValueError(
            "GOOGLE_MAPS_API_KEY is empty. Please set it via environment variable:\n"
            "export GOOGLE_MAPS_API_KEY='YOUR_KEY'"
        )


def haversine_km(lat1, lon1, lat2, lon2):
    """Approximate distance in kilometers between two lat/lon points."""
    R = 6371.0
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)

    a = (
        math.sin(dphi / 2) ** 2
        + math.cos(p1) * math.cos(p2) * math.sin(dlambda / 2) ** 2
    )
    return 2 * R * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def cell_area_km2(lat_min, lat_max, lon_min, lon_max):
    """
    Approximate area of a lat/lon rectangular cell in km^2.
    """
    lat_c = (lat_min + lat_max) / 2.0
    height = haversine_km(lat_min, lon_min, lat_max, lon_min)
    width = haversine_km(lat_c, lon_min, lat_c, lon_max)
    return max(height * width, 1e-6)


def normalize_series_minmax(s: pd.Series) -> pd.Series:
    s = s.astype(float)
    s_min = s.min()
    s_max = s.max()
    if pd.isna(s_min) or pd.isna(s_max) or abs(s_max - s_min) < 1e-12:
        return pd.Series(np.zeros(len(s)), index=s.index)
    return (s - s_min) / (s_max - s_min)


def shannon_diversity(counts):
    counts = np.array(counts, dtype=float)
    total = counts.sum()
    if total <= 0:
        return 0.0
    p = counts[counts > 0] / total
    return float(-(p * np.log(p)).sum())


def estimate_search_radius_m(lat_min, lat_max, lon_min, lon_max, scale=0.45, max_radius=500):
    """
    Estimate a radius for Nearby Search based on cell size.
    Google Nearby Search is usually practical within modest radius.
    """
    lat_c = (lat_min + lat_max) / 2.0
    lon_c = (lon_min + lon_max) / 2.0

    half_h = haversine_km(lat_min, lon_c, lat_c, lon_c) * 1000
    half_w = haversine_km(lat_c, lon_min, lat_c, lon_c) * 1000
    radius = int(min(max_radius, max(100, scale * min(half_h, half_w) * 2)))
    return radius


# ========================
# Google Places Queries
# ========================

def places_nearby_search(
    lat,
    lon,
    poi_type,
    radius,
    max_pages=3,
    sleep_between_pages=2.0,
    timeout=15,
):
    """
    Query Google Places Nearby Search for one POI type.

    Returns:
        list[dict]: raw place results
    """
    base_url = "https://maps.googleapis.com/maps/api/place/nearbysearch/json"

    params = {
        "location": f"{lat},{lon}",
        "radius": radius,
        "type": poi_type,
        "key": GOOGLE_MAPS_API_KEY,
    }

    all_results = []
    next_page_token = None

    for page_idx in range(max_pages):
        if next_page_token:
            # Google requires a small delay before next_page_token becomes valid
            time.sleep(sleep_between_pages)
            params = {
                "pagetoken": next_page_token,
                "key": GOOGLE_MAPS_API_KEY,
            }

        response = requests.get(base_url, params=params, timeout=timeout)
        
        if response.status_code != 200:
            raise RuntimeError(f"HTTP {response.status_code}: {response.text[:300]}")

        data = response.json()

        status = data.get("status", "UNKNOWN")

        if status not in VALID_RESPONSE_STATUSES:
            if status == "INVALID_REQUEST" and next_page_token:
                # token not ready yet or transient issue
                time.sleep(2.0)
                response = requests.get(base_url, params=params, timeout=timeout)
                if response.status_code != 200:
                    raise RuntimeError(f"HTTP {response.status_code}: {response.text[:300]}")
                data = response.json()
                status = data.get("status", "UNKNOWN")

            if status not in VALID_RESPONSE_STATUSES:
                raise RuntimeError(f"Places API error: status={status}, body={json.dumps(data)[:500]}")

        results = data.get("results", [])
        all_results.extend(results)

        next_page_token = data.get("next_page_token")
        if not next_page_token:
            break

    # Deduplicate by place_id
    dedup = {}
    for item in all_results:
        pid = item.get("place_id")
        if pid:
            dedup[pid] = item
    return list(dedup.values())


def query_cell_pois(lat, lon, radius, retries=3, delay=1.0):
    """
    Query all POI categories for a grid cell.

    Returns:
        dict containing:
            - raw counts
            - merged place list
            - summary statistics
    """
    category_results = {}
    merged_places = {}

    for category_name, google_type in POI_TYPES.items():
        success = False
        last_err = None

        for attempt in range(1, retries + 1):
            try:
                places = places_nearby_search(
                    lat=lat,
                    lon=lon,
                    poi_type=google_type,
                    radius=radius,
                )
                category_results[category_name] = places
                for p in places:
                    pid = p.get("place_id")
                    if pid:
                        merged_places[pid] = p
                success = True
                break
            except Exception as e:
                last_err = e
                if attempt < retries:
                    time.sleep(delay * attempt)

        if not success:
            raise RuntimeError(f"Failed querying category={category_name}: {last_err}")

        # modest rate limit between categories
        time.sleep(0.2)

    merged_places = list(merged_places.values())

    ratings = [p.get("rating") for p in merged_places if p.get("rating") is not None]
    user_ratings_total = [
        p.get("user_ratings_total")
        for p in merged_places
        if p.get("user_ratings_total") is not None
    ]

    high_rating_count = sum(1 for x in ratings if x >= 4.2)

    summary = {
        "total_unique_pois": len(merged_places),
        "avg_rating": float(np.mean(ratings)) if ratings else 0.0,
        "high_rating_count": int(high_rating_count),
        "high_rating_ratio": float(high_rating_count / len(ratings)) if ratings else 0.0,
        "avg_user_ratings_total": float(np.mean(user_ratings_total)) if user_ratings_total else 0.0,
    }

    # per-category counts
    for category_name, places in category_results.items():
        summary[f"{category_name}_count"] = len(places)

    return {
        "category_results": category_results,
        "merged_places": merged_places,
        "summary": summary,
    }


# ========================
# Feature Engineering
# ========================

def compute_cell_features(row_dict):
    """
    Compute raw features for one cell from POI counts/statistics.
    """
    area = row_dict["area_km2"]
    area = max(area, 1e-6)

    counts = [row_dict[f"{cat}_count"] for cat in POI_TYPES.keys()]
    total_unique = row_dict["total_unique_pois"]

    # category densities
    density_components = {}
    weighted_density = 0.0
    for cat, w in DENSITY_WEIGHTS.items():
        d = row_dict[f"{cat}_count"] / area
        density_components[f"{cat}_density"] = d
        weighted_density += w * d

    diversity = shannon_diversity(counts)
    bank_density = row_dict["bank_count"] / area

    feat = {
        **density_components,
        "poi_density_raw": total_unique / area,
        "weighted_poi_density_raw": weighted_density,
        "diversity_raw": diversity,
        "bank_density_raw": bank_density,
        "high_rating_ratio_raw": row_dict["high_rating_ratio"],
        "avg_rating_raw": row_dict["avg_rating"],
    }
    return feat


def finalize_scores(df):
    """
    Normalize raw features across all cells and compute final proxy score.
    """
    df = df.copy()

    df["poi_density_score"] = normalize_series_minmax(df["weighted_poi_density_raw"])
    df["diversity_score"] = normalize_series_minmax(df["diversity_raw"])
    df["bank_density_score"] = normalize_series_minmax(df["bank_density_raw"])
    df["high_rating_ratio_score"] = normalize_series_minmax(df["high_rating_ratio_raw"])
    df["avg_rating_score"] = normalize_series_minmax(df["avg_rating_raw"])

    df["economic_proxy_score"] = (
        FINAL_SCORE_WEIGHTS["poi_density_score"] * df["poi_density_score"]
        + FINAL_SCORE_WEIGHTS["diversity_score"] * df["diversity_score"]
        + FINAL_SCORE_WEIGHTS["bank_density_score"] * df["bank_density_score"]
        + FINAL_SCORE_WEIGHTS["high_rating_ratio_score"] * df["high_rating_ratio_score"]
        + FINAL_SCORE_WEIGHTS["avg_rating_score"] * df["avg_rating_score"]
    )

    return df


# ========================
# Main Dataset Processing
# ========================

# ========================
# Main Dataset Processing (Multi-threaded)
# ========================

def _process_cell(cell_info):
    """
    Process a single grid cell. Designed to run in parallel threads.

    Returns:
        tuple: (row_dict, success_flag)
    """
    i, j, lat_grid, lon_grid, raw_cache_dir, resume = cell_info

    cell_lat_min = float(lat_grid[i])
    cell_lat_max = float(lat_grid[i + 1])
    cell_lon_min = float(lon_grid[j])
    cell_lon_max = float(lon_grid[j + 1])

    lat_c = (cell_lat_min + cell_lat_max) / 2
    lon_c = (cell_lon_min + cell_lon_max) / 2

    area_km2 = cell_area_km2(cell_lat_min, cell_lat_max, cell_lon_min, cell_lon_max)
    radius_m = estimate_search_radius_m(
        cell_lat_min, cell_lat_max, cell_lon_min, cell_lon_max
    )

    cache_json = os.path.join(raw_cache_dir, f"cell_r{i:02d}_c{j:02d}.json")

    try:
        # Always check cache first (auto-resume on interruption)
        if os.path.exists(cache_json):
            try:
                with open(cache_json, "r", encoding="utf-8") as f:
                    cell_data = json.load(f)
                skipped = True
            except (json.JSONDecodeError, IOError):
                # Cache corrupted, reprocess
                cell_data = query_cell_pois(lat=lat_c, lon=lon_c, radius=radius_m)
                # Write to temp file first, then atomically rename to avoid corruption
                with tempfile.NamedTemporaryFile(
                    mode='w',
                    dir=raw_cache_dir,
                    delete=False,
                    encoding='utf-8',
                    suffix='.json'
                ) as tmp:
                    json.dump(cell_data, tmp, ensure_ascii=False, indent=2)
                    tmp_path = tmp.name
                # Atomic rename
                os.replace(tmp_path, cache_json)
                skipped = False
        else:
            cell_data = query_cell_pois(lat=lat_c, lon=lon_c, radius=radius_m)
            # Write to temp file first, then atomically rename to avoid corruption
            with tempfile.NamedTemporaryFile(
                mode='w',
                dir=raw_cache_dir,
                delete=False,
                encoding='utf-8',
                suffix='.json'
            ) as tmp:
                json.dump(cell_data, tmp, ensure_ascii=False, indent=2)
                tmp_path = tmp.name
            # Atomic rename
            os.replace(tmp_path, cache_json)
            skipped = False

        summary = cell_data["summary"]

        row = {
            "row": i,
            "col": j,
            "lat_min": cell_lat_min,
            "lat_max": cell_lat_max,
            "lon_min": cell_lon_min,
            "lon_max": cell_lon_max,
            "lat_center": float(lat_c),
            "lon_center": float(lon_c),
            "area_km2": float(area_km2),
            "radius_m": int(radius_m),
            **summary,
            "success": True,
            "cache_file": os.path.basename(cache_json),
        }

        row.update(compute_cell_features(row))
        return row, True, skipped

    except Exception as e:
        return {
            "row": i,
            "col": j,
            "lat_min": cell_lat_min,
            "lat_max": cell_lat_max,
            "lon_min": cell_lon_min,
            "lon_max": cell_lon_max,
            "lat_center": float(lat_c),
            "lon_center": float(lon_c),
            "area_km2": float(area_km2),
            "radius_m": int(radius_m),
            "success": False,
            "error": str(e),
            "cache_file": os.path.basename(cache_json),
        }, False, False


def estimate_dataset_economic_index(
    dataset_name,
    roi=None,
    n_lat=None,
    n_lon=None,
    save_dir=None,
    resume=False,
    num_threads=4,
):
    """
    Estimate per-cell economic proxy index for a specific dataset.
    Uses multi-threading for parallel API queries.

    Returns:
        tuple: (success_count, failure_count, records_df)
    """
    validate_api_key()

    if dataset_name not in DATASET_CONFIGS:
        raise ValueError(f"Unknown dataset: {dataset_name}. Available: {list(DATASET_CONFIGS.keys())}")

    config = DATASET_CONFIGS[dataset_name]

    roi = roi or config["roi"]
    n_lat, n_lon = (n_lat, n_lon) if (n_lat and n_lon) else config["default_grid"]

    if save_dir is None:
        save_dir = os.path.join(
            os.path.dirname(__file__),
            "..",
            dataset_name,
            config["dir_name"],
        )

    save_dir = os.path.abspath(save_dir)
    os.makedirs(save_dir, exist_ok=True)

    index_file = os.path.join(save_dir, "economic_index.csv")
    raw_cache_dir = os.path.join(save_dir, "raw_json")
    os.makedirs(raw_cache_dir, exist_ok=True)

    lat_min, lat_max, lon_min, lon_max = roi

    print("\n" + "=" * 70)
    print(f"📊 Estimating economic proxy index for: {dataset_name}")
    print("=" * 70)
    print(f"  ROI: lat=[{lat_min}, {lat_max}], lon=[{lon_min}, {lon_max}]")
    print(f"  Grid: {n_lat} × {n_lon}")
    print(f"  Output: {save_dir}")
    print(f"  Threads: {num_threads}")
    print("  Mode: AUTO-RESUME (cached cells skipped automatically)")
    print("=" * 70)

    lat_grid = np.linspace(lat_min, lat_max, n_lat + 1)
    lon_grid = np.linspace(lon_min, lon_max, n_lon + 1)

    # Prepare all cell coordinates
    cell_list = []
    for i in range(n_lat):
        for j in range(n_lon):
            cell_list.append((i, j, lat_grid, lon_grid, raw_cache_dir, resume))

    records = []
    success_count = 0
    failure_count = 0
    skipped_count = 0

    # Process cells in parallel
    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        futures = {executor.submit(_process_cell, cell): cell for cell in cell_list}

        # Use tqdm for progress bar with multi-threaded processing
        for future in tqdm(as_completed(futures), total=len(cell_list), desc=f"Processing {dataset_name}"):
            row, success, skipped = future.result()
            records.append(row)

            if success:
                success_count += 1
                if skipped:
                    skipped_count += 1
            else:
                failure_count += 1

            # Rate limiting between API calls
            time.sleep(0.1)

    df = pd.DataFrame(records)

    # Only score successful rows
    success_mask = df["success"] == True
    if success_mask.any():
        scored = finalize_scores(df.loc[success_mask].copy())
        for col in scored.columns:
            df.loc[success_mask, col] = scored[col].values

    # Explicitly fill failed records with NaN for score columns
    failed_mask = ~success_mask
    if failed_mask.any():
        score_cols = [
            'poi_density_score', 'diversity_score', 'bank_density_score',
            'high_rating_ratio_score', 'avg_rating_score', 'economic_proxy_score'
        ]
        for col in score_cols:
            df.loc[failed_mask, col] = np.nan

    df.to_csv(index_file, index=False)

    total = n_lat * n_lon

    # Verify counts add up
    assert success_count + skipped_count + failure_count == total, \
        f"Count mismatch: {success_count} + {skipped_count} + {failure_count} != {total}"

    print("\n" + "-" * 70)
    print(f"✅ Estimation complete for {dataset_name}")
    print(f"  Total cells: {total}")
    print(f"  Success: {success_count}")
    print(f"  Skipped: {skipped_count}")
    print(f"  Failed: {failure_count}")
    print(f"  Index file: {index_file}")
    print("-" * 70 + "\n")

    return success_count, failure_count, df


# ========================
# CLI
# ========================

def main():
    parser = argparse.ArgumentParser(
        description="Estimate area economic proxy index from Google Places POIs",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Estimate for citibike_nyc with default grid (4 threads)
  python get_area_economic_index.py --dataset citibike_nyc

  # Estimate with custom grid dimensions and 8 threads
  python get_area_economic_index.py --dataset divvy_chicago --grid 32 16 --threads 8

  # Resume interrupted run with 2 threads
  python get_area_economic_index.py --dataset citibike_nyc --resume --threads 2

  # Estimate for all datasets with 6 threads
  python get_area_economic_index.py --all --threads 6

  # Notes on --threads:
  - 4 threads (default): Balanced, safe for most APIs
  - 2 threads: Conservative, for strict rate-limiting
  - 8 threads: Aggressive, for faster processing (may hit rate limits)
        """
    )

    parser.add_argument(
        "--dataset",
        type=str,
        choices=list(DATASET_CONFIGS.keys()),
        help="Dataset to process"
    )
    parser.add_argument(
        "--grid",
        type=int,
        nargs=2,
        metavar=("N_LAT", "N_LON"),
        help="Grid dimensions (default: dataset-specific)"
    )
    parser.add_argument(
        "--output",
        type=str,
        help="Output directory"
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume interrupted run (reuse existing cached json files)"
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Process all datasets sequentially"
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=6,
        help="Number of threads for parallel processing (default: 4)"
    )

    args = parser.parse_args()

    if args.all:
        datasets_to_process = list(DATASET_CONFIGS.keys())
    elif args.dataset:
        datasets_to_process = [args.dataset]
    else:
        datasets_to_process = ["citibike_nyc"]

    print("\n" + "=" * 70)
    print("🏙️  Area Economic Proxy Estimator (Multi-threaded)")
    print("=" * 70)
    print(f"Datasets to process: {len(datasets_to_process)}")
    for ds in datasets_to_process:
        print(f"  • {ds}")
    print(f"Threads: {args.threads}")
    print("=" * 70)

    results = {}
    total_success = 0
    total_failed = 0

    for dataset_name in datasets_to_process:
        try:
            n_lat, n_lon = None, None
            if args.grid:
                n_lat, n_lon = args.grid

            success_count, failure_count, df = estimate_dataset_economic_index(
                dataset_name=dataset_name,
                n_lat=n_lat,
                n_lon=n_lon,
                save_dir=args.output,
                resume=args.resume,
                num_threads=args.threads,
            )

            results[dataset_name] = {
                "success": success_count,
                "failure": failure_count,
                "total": len(df),
            }
            total_success += success_count
            total_failed += failure_count

        except Exception as e:
            print(f"❌ Error processing {dataset_name}: {e}")
            results[dataset_name] = {
                "success": 0,
                "failure": -1,
                "error": str(e),
            }

    print("\n" + "=" * 70)
    print("📊 FINAL SUMMARY")
    print("=" * 70)
    for dataset_name, stats in results.items():
        if "error" in stats:
            print(f"  ❌ {dataset_name}: {stats['error']}")
        else:
            pct = 100 * stats["success"] / stats["total"] if stats["total"] > 0 else 0
            print(f"  ✅ {dataset_name}: {stats['success']}/{stats['total']} ({pct:.0f}%)")

    print(f"\nTotal: {total_success} successful, {total_failed} failed")
    print("=" * 70 + "\n")

    return 0 if total_failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())