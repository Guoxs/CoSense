#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Process crime data from all datasets to generate crime risk maps.

For each dataset:
1. Read raw_data/crime_data.csv
2. Bin crimes into grid cells (matching landuse/economic grid sizes)
3. Weight crimes by severity (violent > property > other)
4. Output:
   - crime_risk_details.json: per-cell breakdown of crime types and counts
   - crime_risk_map.csv: risk scores (0-1) and counts per cell

Datasets processed:
- T-Drive (Beijing)
- citibike_nyc (New York)
- divvy_chicago (Chicago)
- london_bikes (London)
Note: Grab-Posisi skipped (no crime data available)
"""

import os
import sys
import json
import argparse
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

# ============================================================
# Dataset Configurations
# ============================================================

DATASET_CONFIGS = {
    "T-Drive": {
        "roi": [39.83281, 39.97849, 116.27372, 116.48087],
        "default_grid": [32, 32],
        "dir_name": "crime_index",
        "crime_file": "raw_data/crime_data.csv",
        "lat_col": "latitude",
        "lon_col": "longitude",
        "crime_type_col": "case_type",
    },
    "citibike_nyc": {
        "roi": [40.6334, 40.8863, -74.0867, -73.8467],
        "default_grid": [16, 32],
        "dir_name": "crime_index",
        "crime_file": "raw_data/crime_data.csv",
        "lat_col": "Latitude",
        "lon_col": "Longitude",
        "crime_type_col": "OFNS_DESC",
        "severity_col": "LAW_CAT_CD",  # F=Felony(0.8), M=Misdemeanor(0.4)
    },
    "divvy_chicago": {
        "roi": [41.6300, 42.1200, -87.8900, -87.4600],
        "default_grid": [16, 32],
        "dir_name": "crime_index",
        "crime_file": "raw_data/crime_data.csv",
        "lat_col": "Latitude",
        "lon_col": "Longitude",
        "crime_type_col": "Primary Type",
    },
    "london_bikes": {
        "roi": [51.4548, 51.5494, -0.2368, -0.0023],
        "default_grid": [32, 32],
        "dir_name": "crime_index",
        "crime_file": "raw_data/crime_data.csv",
        "lat_col": "Latitude",
        "lon_col": "Longitude",
        "crime_type_col": "Crime type",
    },
}

# ============================================================
# Crime Severity Weights
# ============================================================

# Base weights for crime types (can be overridden per dataset)
CRIME_SEVERITY_WEIGHTS = {
    # Violent crimes (0.9 - 1.0)
    "RAPE": 1.0,
    "rape": 1.0,
    "RAPE 1": 1.0,
    "RAPE 2": 1.0,
    "RAPE 3": 1.0,
    "强奸罪": 1.0,
    "Murder": 1.0,
    "HOMICIDE": 1.0,
    "ROBBERY": 0.95,
    "抢劫罪": 0.95,
    "Violence and sexual offences": 0.9,
    "FELONY ASSAULT": 0.85,
    "ASSAULT": 0.8,
    "伤害罪": 0.8,
    "人身伤害犯罪": 0.8,

    # Property crimes (0.5 - 0.8)
    "BURGLARY": 0.7,
    "THEFT": 0.65,
    "盗窃罪": 0.65,
    "Other theft": 0.6,
    "Burglary from other buildings": 0.7,
    "CRIMINAL DAMAGE": 0.55,
    "ARSON": 0.75,
    "纵火罪": 0.75,
    "诈骗罪": 0.6,
    "抢夺罪": 0.7,
    "破坏财产": 0.55,

    # Other crimes (0.1 - 0.4)
    "TRESPASS": 0.15,
    "CRIMINAL TRESPASS": 0.15,
    "DRUGS": 0.3,
    "毒品犯罪": 0.3,
    "非法持有枪支": 0.4,
    "Other crimes against society": 0.2,
    "Public order offences": 0.15,
    "Shoplifting": 0.4,
}

# Severity multipliers for NYC felony/misdemeanor
NYC_SEVERITY_MULTIPLIER = {
    "F": 0.8,   # Felony
    "M": 0.4,   # Misdemeanor
    None: 0.5,  # Unknown
}


def get_crime_weight(crime_type: str, dataset: str = None, severity: str = None) -> float:
    """
    Get weight for a crime type, with fallback logic.

    Priority:
    1. Exact match in CRIME_SEVERITY_WEIGHTS
    2. Partial match (substring)
    3. Default weight based on dataset-specific logic
    """
    # Exact match
    if crime_type in CRIME_SEVERITY_WEIGHTS:
        return CRIME_SEVERITY_WEIGHTS[crime_type]

    # Partial match (case-insensitive)
    crime_lower = str(crime_type).lower()
    for key, weight in CRIME_SEVERITY_WEIGHTS.items():
        if key.lower() in crime_lower or crime_lower in key.lower():
            return weight

    # NYC felony/misdemeanor logic
    if dataset == "citibike_nyc" and severity:
        return NYC_SEVERITY_MULTIPLIER.get(severity, 0.5)

    # Default fallback
    return 0.5


# ============================================================
# Processing Functions
# ============================================================

def process_crime_dataset(
    dataset_name: str,
    roi: List[float] = None,
    n_lat: int = None,
    n_lon: int = None,
    save_dir: str = None,
) -> Tuple[int, pd.DataFrame]:
    """
    Process crime data for a single dataset.

    Returns:
        tuple: (total_crimes_processed, results_dataframe)
    """
    if dataset_name not in DATASET_CONFIGS:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    config = DATASET_CONFIGS[dataset_name]
    roi = roi or config["roi"]
    n_lat, n_lon = (n_lat, n_lon) if (n_lat and n_lon) else config["default_grid"]

    # Build path to crime data
    dataset_dir = os.path.join(os.path.dirname(__file__), "..", dataset_name)
    crime_file = os.path.join(dataset_dir, config["crime_file"])

    if not os.path.exists(crime_file):
        print(f"⚠️  Crime data not found: {crime_file}")
        return 0, pd.DataFrame()

    # Output directory
    if save_dir is None:
        save_dir = os.path.join(dataset_dir, config["dir_name"])
    save_dir = os.path.abspath(save_dir)
    os.makedirs(save_dir, exist_ok=True)

    print("\n" + "=" * 72)
    print(f"🚔 Processing crime data for: {dataset_name}")
    print("=" * 72)
    print(f"  Crime data: {crime_file}")
    print(f"  ROI: lat=[{roi[0]}, {roi[1]}], lon=[{roi[2]}, {roi[3]}]")
    print(f"  Grid: {n_lat} x {n_lon}")
    print(f"  Output: {save_dir}")
    print("=" * 72)

    # Read crime data
    print(f"Reading crime data...")
    try:
        df = pd.read_csv(crime_file, low_memory=False)
    except Exception as e:
        print(f"❌ Error reading crime file: {e}")
        return 0, pd.DataFrame()

    print(f"  Total records: {len(df)}")

    # Filter to ROI
    lat_col = config["lat_col"]
    lon_col = config["lon_col"]
    lat_min, lat_max, lon_min, lon_max = roi

    df_roi = df[
        (df[lat_col].astype(float) >= lat_min) &
        (df[lat_col].astype(float) <= lat_max) &
        (df[lon_col].astype(float) >= lon_min) &
        (df[lon_col].astype(float) <= lon_max)
    ].copy()

    print(f"  Records in ROI: {len(df_roi)}")

    # Initialize grid
    lat_grid = np.linspace(lat_min, lat_max, n_lat + 1)
    lon_grid = np.linspace(lon_min, lon_max, n_lon + 1)

    # Initialize cell data storage
    cell_crime_details = {}  # (i, j) -> {crime_type: count, ...}
    cell_totals = {}  # (i, j) -> {total_count, weighted_score}

    # Process each crime record
    crime_type_col = config["crime_type_col"]
    severity_col = config.get("severity_col")

    print(f"Binning crimes into grid...")
    for idx, row in tqdm(df_roi.iterrows(), total=len(df_roi), desc="Processing crimes"):
        try:
            lat = float(row[lat_col])
            lon = float(row[lon_col])
            crime_type = str(row[crime_type_col]).strip()
            severity = str(row[severity_col]).strip() if severity_col and severity_col in row else None

            # Find grid cell
            i = np.searchsorted(lat_grid, lat) - 1
            j = np.searchsorted(lon_grid, lon) - 1

            # Bounds check
            if i < 0 or i >= n_lat or j < 0 or j >= n_lon:
                continue

            cell_key = (i, j)

            # Get crime weight
            weight = get_crime_weight(crime_type, dataset_name, severity)

            # Initialize cell if not seen
            if cell_key not in cell_crime_details:
                cell_crime_details[cell_key] = {}
                cell_totals[cell_key] = {"count": 0, "weighted_score": 0.0}

            # Record crime type count
            cell_crime_details[cell_key][crime_type] = cell_crime_details[cell_key].get(crime_type, 0) + 1

            # Add to totals
            cell_totals[cell_key]["count"] += 1
            cell_totals[cell_key]["weighted_score"] += weight

        except (ValueError, KeyError, TypeError):
            continue

    # Build output records
    records = []
    total_crimes = 0

    for i in range(n_lat):
        for j in range(n_lon):
            cell_lat_min = float(lat_grid[i])
            cell_lat_max = float(lat_grid[i + 1])
            cell_lon_min = float(lon_grid[j])
            cell_lon_max = float(lon_grid[j + 1])
            lat_c = (cell_lat_min + cell_lat_max) / 2.0
            lon_c = (cell_lon_min + cell_lon_max) / 2.0

            cell_key = (i, j)

            if cell_key in cell_totals:
                count = cell_totals[cell_key]["count"]
                weighted_score = cell_totals[cell_key]["weighted_score"]
                total_crimes += count

                # Normalize risk score to [0, 1]
                # Use a sigmoid-like normalization to map weighted score to risk (0-1)
                # Assuming max reasonable weighted score ~50 (e.g., 50 crimes of weight 1.0 each)
                risk_score = min(1.0, weighted_score / (count * 2.0)) if count > 0 else 0.0

                crimes_detail = cell_crime_details.get(cell_key, {})

                record = {
                    "row": i,
                    "col": j,
                    "lat_min": cell_lat_min,
                    "lat_max": cell_lat_max,
                    "lon_min": cell_lon_min,
                    "lon_max": cell_lon_max,
                    "lat_center": lat_c,
                    "lon_center": lon_c,
                    "crime_count": count,
                    "risk_score": float(risk_score),
                    "weighted_score": float(weighted_score),
                    "avg_severity_weight": float(weighted_score / count) if count > 0 else 0.0,
                    "crime_types_json": json.dumps(crimes_detail, ensure_ascii=False),
                }
            else:
                record = {
                    "row": i,
                    "col": j,
                    "lat_min": cell_lat_min,
                    "lat_max": cell_lat_max,
                    "lon_min": cell_lon_min,
                    "lon_max": cell_lon_max,
                    "lat_center": lat_c,
                    "lon_center": lon_c,
                    "crime_count": 0,
                    "risk_score": 0.0,
                    "weighted_score": 0.0,
                    "avg_severity_weight": 0.0,
                    "crime_types_json": json.dumps({}, ensure_ascii=False),
                }

            records.append(record)

    df_result = pd.DataFrame(records)

    # Save CSV (risk map)
    csv_file = os.path.join(save_dir, "crime_risk_map.csv")
    df_result.to_csv(csv_file, index=False)
    print(f"✅ Risk map CSV: {csv_file}")

    # Save detailed JSON
    json_file = os.path.join(save_dir, "crime_risk_details.json")
    details = {
        "dataset": dataset_name,
        "roi": roi,
        "grid_size": [n_lat, n_lon],
        "total_crimes": total_crimes,
        "cells": {}
    }

    for i in range(n_lat):
        for j in range(n_lon):
            cell_key = (i, j)
            cell_data = {
                "crime_count": 0,
                "crime_types": {},
                "risk_score": 0.0,
                "avg_severity_weight": 0.0,
            }
            if cell_key in cell_crime_details:
                cell_data["crime_count"] = cell_totals[cell_key]["count"]
                cell_data["crime_types"] = cell_crime_details[cell_key]
                weighted_score = cell_totals[cell_key]["weighted_score"]
                count = cell_data["crime_count"]
                cell_data["risk_score"] = min(1.0, weighted_score / (count * 2.0)) if count > 0 else 0.0
                cell_data["avg_severity_weight"] = weighted_score / count if count > 0 else 0.0

            details["cells"][f"({i},{j})"] = cell_data

    with open(json_file, "w", encoding="utf-8") as f:
        json.dump(details, f, ensure_ascii=False, indent=2)
    print(f"✅ Details JSON: {json_file}")

    print("\n" + "-" * 72)
    print(f"✅ Crime processing complete for {dataset_name}")
    print(f"  Total crimes processed: {total_crimes}")
    print(f"  Cells with crimes: {len([c for c in cell_crime_details if cell_crime_details[c]])}")
    print(f"  Output CSV: {csv_file}")
    print(f"  Output JSON: {json_file}")
    print("-" * 72 + "\n")

    return total_crimes, df_result


# ============================================================
# CLI
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Process crime data to generate risk maps for all datasets",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process single dataset
  python process_crime_data.py --dataset citibike_nyc

  # Process all datasets
  python process_crime_data.py --all

  # Custom grid size
  python process_crime_data.py --dataset T-Drive --grid 16 16

  # Custom output directory
  python process_crime_data.py --dataset divvy_chicago --output /path/to/output
        """
    )

    parser.add_argument(
        "--dataset",
        type=str,
        choices=[k for k in DATASET_CONFIGS.keys() if k != "Grab-Posisi"],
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
        "--all",
        action="store_true",
        help="Process all datasets"
    )

    args = parser.parse_args()

    # Determine which datasets to process
    if args.all:
        datasets = [k for k in DATASET_CONFIGS.keys() if k != "Grab-Posisi"]
    elif args.dataset:
        datasets = [args.dataset]
    else:
        datasets = ["citibike_nyc"]

    results = {}
    total_crimes_all = 0

    for dataset_name in datasets:
        try:
            n_lat, n_lon = None, None
            if args.grid:
                n_lat, n_lon = args.grid[0], args.grid[1]

            crimes, df = process_crime_dataset(
                dataset_name=dataset_name,
                n_lat=n_lat,
                n_lon=n_lon,
                save_dir=args.output,
            )
            results[dataset_name] = {"crimes": crimes, "cells": len(df)}
            total_crimes_all += crimes
        except Exception as e:
            print(f"❌ Error processing {dataset_name}: {e}")
            import traceback
            traceback.print_exc()
            results[dataset_name] = {"error": str(e)}

    print("\n" + "=" * 72)
    print("FINAL SUMMARY")
    print("=" * 72)
    for dataset, stats in results.items():
        if "error" in stats:
            print(f"❌ {dataset}: {stats['error']}")
        else:
            print(f"✅ {dataset}: {stats['crimes']} crimes, {stats['cells']} cells")
    print(f"\nTotal crimes processed: {total_crimes_all}")
    print("=" * 72)


if __name__ == "__main__":
    main()
