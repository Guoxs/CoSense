#!/usr/bin/env python3
"""
Process raw trajectory/OD data into standardized format.

Input: datasets/{dataset_name}/raw_data/traj_data.csv
Output: datasets/{dataset_name}/processed_data.csv

Output columns: trip_id, start_time, end_time, start_loc, end_loc

Two types of datasets:
1. Trajectory data (T-Drive, Grab-Posisi): Extract trips from trajectory points
2. OD data (citibike_nyc, divvy_chicago, london_bikes): Just rename columns
"""

import os
import sys
import argparse
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path

# ========================
# Configuration
# ========================

TRAJECTORY_DATASETS = ["T-Drive", "Grab-Posisi"]
OD_DATASETS = ["citibike_nyc", "divvy_chicago", "london_bikes"]
ALL_DATASETS = TRAJECTORY_DATASETS + OD_DATASETS

# Time gap threshold (minutes) to separate consecutive trajectory points into different trips
TRIP_GAP_MINUTES = 30


# ========================
# Processing Functions
# ========================

def process_trajectory_data(raw_csv_path: str, dataset_name: str, trip_gap_minutes: int = TRIP_GAP_MINUTES) -> pd.DataFrame:
    """Process trajectory data into trips.

    For trajectory datasets (T-Drive, Grab-Posisi):
    - Raw data: driver_id, time, lng, lat (one point per row)
    - Output: trip_id, start_time, end_time, start_loc, end_loc

    Algorithm:
    1. Group by (driver_id, date)
    2. Sort by time
    3. Each day = one trip for that driver
    4. Extract first/last point of each day as origin/destination
    5. trip_id format: {driver_id}-{YYYYMMDD}
    """
    print(f"  Processing trajectory data: {dataset_name}")

    # Load raw data
    df = pd.read_csv(raw_csv_path)
    print(f"    Loaded {len(df)} trajectory points")

    # Ensure time column is datetime
    df['time'] = pd.to_datetime(df['time'])

    # Extract date from time
    df['date'] = df['time'].dt.date

    # Sort by driver, date, and time
    df = df.sort_values(['driver_id', 'date', 'time']).reset_index(drop=True)

    trips = []

    # Group by driver_id and date
    for (driver_id, trip_date), group in df.groupby(['driver_id', 'date']):
        group = group.reset_index(drop=True)

        if len(group) > 0:
            # Origin: first point, Destination: last point (in time order)
            origin_point = group.iloc[0]
            destination_point = group.iloc[-1]

            start_loc = f"({origin_point['lng']},{origin_point['lat']})"
            end_loc = f"({destination_point['lng']},{destination_point['lat']})"

            # trip_id format: {driver_id}-{YYYYMMDD}
            trip_date_str = trip_date.strftime('%Y%m%d')

            trips.append({
                'trip_id': f"{driver_id}-{trip_date_str}",
                'start_time': origin_point['time'],
                'end_time': destination_point['time'],
                'start_loc': start_loc,
                'end_loc': end_loc,
            })

    result = pd.DataFrame(trips)
    print(f"    Extracted {len(result)} trips from {df['driver_id'].nunique()} drivers")

    return result


def process_od_data(raw_csv_path: str, dataset_name: str) -> pd.DataFrame:
    """Process OD (Origin-Destination) data by renaming columns.

    For OD datasets (citibike_nyc, divvy_chicago, london_bikes):
    - Raw data already has ride/trip information
    - Just rename columns to standardized format
    """
    print(f"  Processing OD data: {dataset_name}")

    # Load raw data
    df = pd.read_csv(raw_csv_path)
    print(f"    Loaded {len(df)} rides")

    # Map dataset-specific column names
    if dataset_name == "citibike_nyc":
        rename_map = {
            'ride_id': 'trip_id',
            'started_at': 'start_time',
            'ended_at': 'end_time',
        }
    elif dataset_name == "divvy_chicago":
        rename_map = {
            'ride_id': 'trip_id',
            'started_at': 'start_time',
            'ended_at': 'end_time',
        }
    elif dataset_name == "london_bikes":
        rename_map = {
            'trip_id': 'trip_id',  # Already named
            'start_date': 'start_time',
            'end_date': 'end_time',
        }
    else:
        raise ValueError(f"Unknown OD dataset: {dataset_name}")

    df = df.rename(columns=rename_map)

    # Ensure time columns are datetime
    # Use format='mixed' to handle different datetime formats (with/without milliseconds)
    df['start_time'] = pd.to_datetime(df['start_time'], format='mixed')
    df['end_time'] = pd.to_datetime(df['end_time'], format='mixed')

    # Create start_loc and end_loc columns
    if dataset_name == "london_bikes":
        # London uses start_latitude, start_longitude, end_latitude, end_longitude
        df['start_loc'] = df.apply(
            lambda row: f"({row['start_longitude']},{row['start_latitude']})",
            axis=1
        )
        df['end_loc'] = df.apply(
            lambda row: f"({row['end_longitude']},{row['end_latitude']})",
            axis=1
        )
    else:
        # Citi Bike and Divvy use start_lng, start_lat, end_lng, end_lat
        df['start_loc'] = df.apply(
            lambda row: f"({row['start_lng']},{row['start_lat']})",
            axis=1
        )
        df['end_loc'] = df.apply(
            lambda row: f"({row['end_lng']},{row['end_lat']})",
            axis=1
        )

    # Select only required columns
    result = df[['trip_id', 'start_time', 'end_time', 'start_loc', 'end_loc']]

    print(f"    Processed {len(result)} rides")

    return result


def process_dataset(dataset_name: str, input_dir: str = None, output_dir: str = None, trip_gap_minutes: int = TRIP_GAP_MINUTES) -> bool:
    """Process a single dataset.

    Args:
        dataset_name: Name of dataset
        input_dir: Input directory (default: datasets/{dataset_name}/raw_data)
        output_dir: Output directory (default: datasets/{dataset_name})

    Returns:
        True if successful, False otherwise
    """
    if dataset_name not in ALL_DATASETS:
        print(f"❌ Unknown dataset: {dataset_name}")
        print(f"   Available: {', '.join(ALL_DATASETS)}")
        return False

    # Set default paths
    if input_dir is None:
        input_dir = os.path.join("datasets", dataset_name, "raw_data")
    if output_dir is None:
        output_dir = os.path.join("datasets", dataset_name)

    # Ensure paths are absolute
    input_dir = os.path.abspath(input_dir)
    output_dir = os.path.abspath(output_dir)

    input_file = os.path.join(input_dir, "traj_data.csv")
    output_file = os.path.join(output_dir, "processed_data.csv")

    print(f"\n{'='*70}")
    print(f"Processing: {dataset_name}")
    print(f"{'='*70}")
    print(f"  Input:  {input_file}")
    print(f"  Output: {output_file}")

    # Check input file exists
    if not os.path.exists(input_file):
        print(f"❌ Input file not found: {input_file}")
        return False

    try:
        # Process based on dataset type
        if dataset_name in TRAJECTORY_DATASETS:
            result = process_trajectory_data(input_file, dataset_name, trip_gap_minutes)
        else:  # OD_DATASETS
            result = process_od_data(input_file, dataset_name)

        # Ensure output directory exists
        os.makedirs(output_dir, exist_ok=True)

        # Save processed data
        result.to_csv(output_file, index=False)

        print(f"✅ Saved {len(result)} records to {output_file}")
        print(f"   Columns: {', '.join(result.columns.tolist())}")

        return True

    except Exception as e:
        print(f"❌ Error processing {dataset_name}: {e}")
        import traceback
        traceback.print_exc()
        return False


# ========================
# CLI
# ========================

def main():
    parser = argparse.ArgumentParser(
        description="Process raw trajectory/OD data into standardized format",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process single dataset
  python process_datasets.py --dataset citibike_nyc
  python process_datasets.py --dataset T-Drive

  # Process all datasets
  python process_datasets.py --all

  # Process with custom input/output paths
  python process_datasets.py --dataset citibike_nyc --input /path/to/raw_data --output /path/to/output
        """
    )

    parser.add_argument(
        "--dataset",
        type=str,
        choices=ALL_DATASETS,
        help="Dataset to process"
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Process all datasets"
    )
    parser.add_argument(
        "--input",
        type=str,
        help="Input directory (default: datasets/{dataset}/raw_data)"
    )
    parser.add_argument(
        "--output",
        type=str,
        help="Output directory (default: datasets/{dataset})"
    )
    parser.add_argument(
        "--gap",
        type=int,
        default=TRIP_GAP_MINUTES,
        help=f"Time gap (minutes) to separate trips (default: {TRIP_GAP_MINUTES})"
    )

    args = parser.parse_args()

    trip_gap_minutes = args.gap

    datasets_to_process = []

    if args.all:
        datasets_to_process = ALL_DATASETS
    elif args.dataset:
        datasets_to_process = [args.dataset]
    else:
        print("Please specify --dataset or use --all")
        parser.print_help()
        return 1

    print("\n" + "="*70)
    print(f"🔄 Processing {len(datasets_to_process)} dataset(s)")
    print("="*70)
    print(f"Trajectory datasets (gap-based extraction): {', '.join(TRAJECTORY_DATASETS)}")
    print(f"OD datasets (column rename): {', '.join(OD_DATASETS)}")
    print(f"Trip gap threshold: {trip_gap_minutes} minutes")

    success_count = 0
    failed_count = 0

    for dataset_name in datasets_to_process:
        if process_dataset(dataset_name, args.input, args.output, trip_gap_minutes):
            success_count += 1
        else:
            failed_count += 1

    print(f"\n{'='*70}")
    print(f"Summary: {success_count} successful, {failed_count} failed")
    print(f"{'='*70}\n")

    return 0 if failed_count == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
