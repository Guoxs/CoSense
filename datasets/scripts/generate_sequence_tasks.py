#!/usr/bin/env python3
"""
Generate long-horizon *sequence tasks* with a fixed participant pool.

Goal
----
For each dataset, generate a sequence of tasks (e.g. 60, 100) with:
- A fixed participant pool size (e.g. 30).
- Each task corresponds to a (date, time window) slot.
- For every task, *all* participants in the pool have a feasible schedule
  inside that task window (i.e., can provide a valid OD + time indices).

Notes on participant identity
-----------------------------
- Trajectory datasets (T-Drive, Grab-Posisi) have stable drivers. We parse
  `driver_id` from processed `trip_id` ("{driver_id}-{YYYYMMDD}") and keep a
  real driver pool fixed across all tasks.
- OD datasets (citibike_nyc, divvy_chicago, london_bikes) do NOT contain a
  stable rider/user id in this repo's raw/processed files (only `ride_id`).
  For these datasets we create a fixed *virtual* participant pool
  ("p000"...), and for each task window we assign one feasible ride to each
  virtual participant. This guarantees schedule feasibility while keeping a
  fixed pool size for long-horizon fairness experiments.

Outputs
-------
Writes JSONL files compatible with `src/problem_sampler.py` format:
{
  "task_settings": {...},
  "worker_infos": { participant_id: [(r,c),(r,c), t_dep, t_arr, travel_speed], ... }
}

Default output folder:
datasets/{dataset}/problem_sets/
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.config import DATASETS


TRAJECTORY_DATASETS = {"T-Drive"}
OD_DATASETS = {"citibike_nyc", "divvy_chicago", "london_bikes"}
ALL_DATASETS = list(TRAJECTORY_DATASETS | OD_DATASETS)

_LOC_RE = re.compile(r"\(\s*([^,]+)\s*,\s*([^)]+)\s*\)")


def _parse_loc_series(loc: pd.Series) -> Tuple[np.ndarray, np.ndarray]:
    """Parse '(lng,lat)' string series -> (lng_array, lat_array), NaN if invalid."""
    # Fast-ish parsing via regex extract (vectorized)
    extracted = loc.astype(str).str.extract(_LOC_RE)
    lng = pd.to_numeric(extracted[0], errors="coerce").to_numpy(dtype=float)
    lat = pd.to_numeric(extracted[1], errors="coerce").to_numpy(dtype=float)
    return lng, lat


def _minute_to_hhmmss(minute: int) -> str:
    h = minute // 60
    m = minute % 60
    return f"{h:02d}:{m:02d}:00"


@dataclass(frozen=True)
class Slot:
    date: str
    start_minute: int

    def window(self, time_period: int) -> Tuple[str, str]:
        return _minute_to_hhmmss(self.start_minute), _minute_to_hhmmss(self.start_minute + time_period)

    def start_timestamp(self) -> pd.Timestamp:
        # used only for sorting
        return pd.to_datetime(f"{self.date} 00:00:00") + pd.Timedelta(minutes=self.start_minute)


def _load_processed_trips(dataset_path: str, roi_range: Sequence[float]) -> pd.DataFrame:
    """Load processed_data.csv and apply ROI filter + parsed coords."""
    usecols = ["trip_id", "start_time", "end_time", "start_loc", "end_loc"]
    df = pd.read_csv(dataset_path, usecols=usecols)

    df["start_time"] = pd.to_datetime(df["start_time"], format="mixed")
    df["end_time"] = pd.to_datetime(df["end_time"], format="mixed")
    df["date_str"] = df["start_time"].dt.strftime("%Y-%m-%d")

    start_lng, start_lat = _parse_loc_series(df["start_loc"])
    end_lng, end_lat = _parse_loc_series(df["end_loc"])

    df["start_lng"] = start_lng
    df["start_lat"] = start_lat
    df["end_lng"] = end_lng
    df["end_lat"] = end_lat

    df = df.dropna(subset=["start_lng", "start_lat", "end_lng", "end_lat"]).copy()

    lat_min, lat_max, lon_min, lon_max = roi_range
    df = df[
        (df["start_lat"] >= lat_min)
        & (df["start_lat"] <= lat_max)
        & (df["start_lng"] >= lon_min)
        & (df["start_lng"] <= lon_max)
        & (df["end_lat"] >= lat_min)
        & (df["end_lat"] <= lat_max)
        & (df["end_lng"] >= lon_min)
        & (df["end_lng"] <= lon_max)
    ].copy()

    return df


def _load_raw_trajectory_points(raw_csv_path: str, roi_range: Sequence[float]) -> pd.DataFrame:
    """Load raw trajectory points: driver_id,time,lng,lat and apply ROI filter."""
    df = pd.read_csv(raw_csv_path, usecols=["driver_id", "time", "lng", "lat"])
    df["time"] = pd.to_datetime(df["time"], format="mixed")
    df["date_str"] = df["time"].dt.strftime("%Y-%m-%d")
    df["minute_of_day"] = (df["time"] - df["time"].dt.normalize()).dt.total_seconds() / 60.0

    lat_min, lat_max, lon_min, lon_max = roi_range
    df = df[
        (df["lat"] >= lat_min)
        & (df["lat"] <= lat_max)
        & (df["lng"] >= lon_min)
        & (df["lng"] <= lon_max)
    ].copy()

    df = df.sort_values(["driver_id", "time"]).reset_index(drop=True)
    return df


def _trajectory_driver_slots(
    points_df: pd.DataFrame,
    *,
    dates: Sequence[str],
    time_period: int,
    stride_minutes: int,
    st_grid_size: Sequence[int],
    roi_range: Sequence[float],
    time_interval: int,
    travel_speed: float,
    min_points_in_window: int = 2,
    max_drivers: int = 3000,
    progress_every: int = 200,
) -> Dict[str, set]:
    """
    Build driver -> set((date, start_minute)) where driver has >=min_points_in_window points
    inside [start_minute, start_minute+time_period].
    """
    driver_slots: Dict[str, set] = {}
    windows = list(range(0, 24 * 60 - time_period + 1, stride_minutes))

    df = points_df[points_df["date_str"].isin(list(dates))].copy()
    if df.empty:
        return driver_slots

    # Heuristic pre-filter to keep runtime manageable:
    # take top-N drivers by point count within selected dates.
    driver_point_counts = df["driver_id"].value_counts()
    keep_driver_ids = set(driver_point_counts.head(max_drivers).index.tolist())
    df = df[df["driver_id"].isin(keep_driver_ids)].copy()

    grouped = df.groupby(["driver_id", "date_str"], sort=False)
    for idx, ((driver_id, date_str), g) in enumerate(grouped):
        if progress_every > 0 and idx % progress_every == 0:
            print(f"    scanning trajectory windows... groups={idx}/{len(grouped)}", flush=True)
        mins = g["minute_of_day"].to_numpy(dtype=float)
        if mins.size < min_points_in_window:
            continue
        # mins are sorted due to global sort.
        lngs = g["lng"].to_numpy(dtype=float)
        lats = g["lat"].to_numpy(dtype=float)
        for start_min in windows:
            left = np.searchsorted(mins, start_min, side="left")
            right = np.searchsorted(mins, start_min + time_period, side="right")
            if right - left >= min_points_in_window:
                # Quick feasibility check matching _trajectory_worker_info_for_driver_slot
                # (grid diff, time indices, min duration, speed constraint)
                grid_r, grid_c, grid_t = int(st_grid_size[0]), int(st_grid_size[1]), int(st_grid_size[2])
                lat_min, lat_max, lon_min, lon_max = roi_range
                lat_step = (lat_max - lat_min) / grid_r
                lng_step = (lon_max - lon_min) / grid_c

                s_r = int(np.clip(int((float(lats[left]) - lat_min) / lat_step), 0, grid_r - 1))
                s_c = int(np.clip(int((float(lngs[left]) - lon_min) / lng_step), 0, grid_c - 1))
                e_r = int(np.clip(int((float(lats[right - 1]) - lat_min) / lat_step), 0, grid_r - 1))
                e_c = int(np.clip(int((float(lngs[right - 1]) - lon_min) / lng_step), 0, grid_c - 1))

                if (s_r == e_r) and (s_c == e_c):
                    continue

                t_dep = int((float(mins[left]) - float(start_min)) / float(time_interval))
                t_arr = int((float(mins[right - 1]) - float(start_min)) / float(time_interval))
                if not (0 <= t_dep < grid_t and 0 <= t_arr < grid_t):
                    continue
                if (t_arr - t_dep) < 2:
                    continue
                manhattan = (abs(s_r - e_r) + abs(s_c - e_c)) / float(travel_speed)
                if (t_arr - t_dep) < manhattan:
                    continue

                driver_slots.setdefault(str(driver_id), set()).add((str(date_str), int(start_min)))

    return driver_slots


def _trajectory_worker_info_for_driver_slot(
    points_df: pd.DataFrame,
    *,
    driver_id: str,
    date: str,
    start_minute: int,
    time_period: int,
    st_grid_size: Sequence[int],
    roi_range: Sequence[float],
    time_interval: int,
    travel_speed: float,
) -> Optional[List]:
    """
    Construct one worker_info entry for a driver within a slot from raw points:
    first point in window -> last point in window.
    Returns None if no valid window segment.
    """
    g = points_df[(points_df["driver_id"].astype(str) == str(driver_id)) & (points_df["date_str"] == date)]
    if g.empty:
        return None

    mins = g["minute_of_day"].to_numpy(dtype=float)
    if mins.size < 2:
        return None
    left = np.searchsorted(mins, start_minute, side="left")
    right = np.searchsorted(mins, start_minute + time_period, side="right")
    if right - left < 2:
        return None

    # Pick first/last points inside window
    row0 = g.iloc[left]
    row1 = g.iloc[right - 1]

    # Compute grid indices + time indices, validate similarly to processed trips path
    grid_r, grid_c, grid_t = int(st_grid_size[0]), int(st_grid_size[1]), int(st_grid_size[2])
    lat_min, lat_max, lon_min, lon_max = roi_range
    lat_step = (lat_max - lat_min) / grid_r
    lng_step = (lon_max - lon_min) / grid_c

    s_r = int(np.clip(int((float(row0["lat"]) - lat_min) / lat_step), 0, grid_r - 1))
    s_c = int(np.clip(int((float(row0["lng"]) - lon_min) / lng_step), 0, grid_c - 1))
    e_r = int(np.clip(int((float(row1["lat"]) - lat_min) / lat_step), 0, grid_r - 1))
    e_c = int(np.clip(int((float(row1["lng"]) - lon_min) / lng_step), 0, grid_c - 1))

    if (s_r == e_r) and (s_c == e_c):
        return None

    t_dep = int((float(mins[left]) - float(start_minute)) / float(time_interval))
    t_arr = int((float(mins[right - 1]) - float(start_minute)) / float(time_interval))

    if not (0 <= t_dep < grid_t and 0 <= t_arr < grid_t):
        return None
    if (t_arr - t_dep) < 2:
        return None

    manhattan = (abs(s_r - e_r) + abs(s_c - e_c)) / float(travel_speed)
    if (t_arr - t_dep) < manhattan:
        return None

    return [(s_r, s_c), (e_r, e_c), t_dep, t_arr, float(travel_speed)]


def _compute_worker_info_for_trips(
    trips: pd.DataFrame,
    *,
    window_start: pd.Timestamp,
    st_grid_size: Sequence[int],
    roi_range: Sequence[float],
    time_interval: int,
    travel_speed: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute (s_rc, e_rc, t_dep, t_arr, valid_mask) for trips inside the given window.
    """
    grid_r, grid_c, grid_t = int(st_grid_size[0]), int(st_grid_size[1]), int(st_grid_size[2])
    lat_min, lat_max, lon_min, lon_max = roi_range

    lat_step = (lat_max - lat_min) / grid_r
    lng_step = (lon_max - lon_min) / grid_c

    s_lat = trips["start_lat"].to_numpy(dtype=float)
    s_lng = trips["start_lng"].to_numpy(dtype=float)
    e_lat = trips["end_lat"].to_numpy(dtype=float)
    e_lng = trips["end_lng"].to_numpy(dtype=float)

    s_r = np.clip(((s_lat - lat_min) / lat_step).astype(int), 0, grid_r - 1)
    s_c = np.clip(((s_lng - lon_min) / lng_step).astype(int), 0, grid_c - 1)
    e_r = np.clip(((e_lat - lat_min) / lat_step).astype(int), 0, grid_r - 1)
    e_c = np.clip(((e_lng - lon_min) / lng_step).astype(int), 0, grid_c - 1)

    dep_min = (trips["start_time"] - window_start).dt.total_seconds().to_numpy(dtype=float) / 60.0
    arr_min = (trips["end_time"] - window_start).dt.total_seconds().to_numpy(dtype=float) / 60.0
    t_dep = (dep_min / time_interval).astype(int)
    t_arr = (arr_min / time_interval).astype(int)

    diff_cell = (s_r != e_r) | (s_c != e_c)
    dep_ok = (t_dep >= 0) & (t_dep < grid_t)
    arr_ok = (t_arr >= 0) & (t_arr < grid_t)
    duration_ok = (t_arr - t_dep) >= 2
    manhattan = (np.abs(s_r - e_r) + np.abs(s_c - e_c)).astype(float) / float(travel_speed)
    speed_ok = (t_arr - t_dep) >= manhattan

    valid = diff_cell & dep_ok & arr_ok & duration_ok & speed_ok
    s_rc = np.stack([s_r, s_c], axis=1)
    e_rc = np.stack([e_r, e_c], axis=1)
    return s_rc, e_rc, t_dep, t_arr, valid


def _valid_trips_in_slot(
    df: pd.DataFrame,
    *,
    date: str,
    start_minute: int,
    time_period: int,
    st_grid_size: Sequence[int],
    roi_range: Sequence[float],
    time_interval: int,
    travel_speed: float,
) -> pd.DataFrame:
    """Filter trips fully inside the slot window and return only valid ones with computed fields."""
    window_start = pd.to_datetime(f"{date} 00:00:00") + pd.Timedelta(minutes=start_minute)
    window_end = window_start + pd.Timedelta(minutes=time_period)

    trips = df[
        (df["date_str"] == date)
        & (df["start_time"] >= window_start)
        & (df["end_time"] <= window_end)
    ].copy()
    if trips.empty:
        return trips

    s_rc, e_rc, t_dep, t_arr, valid = _compute_worker_info_for_trips(
        trips,
        window_start=window_start,
        st_grid_size=st_grid_size,
        roi_range=roi_range,
        time_interval=time_interval,
        travel_speed=travel_speed,
    )
    trips = trips.assign(
        s_r=s_rc[:, 0],
        s_c=s_rc[:, 1],
        e_r=e_rc[:, 0],
        e_c=e_rc[:, 1],
        t_dep=t_dep,
        t_arr=t_arr,
        _valid=valid,
    )
    trips = trips[trips["_valid"]].drop(columns=["_valid"])
    return trips


def _participant_id_from_trip_id(dataset_name: str, trip_id: str) -> str:
    if dataset_name in TRAJECTORY_DATASETS:
        # processed trip_id is "{driver_id}-{YYYYMMDD}" (see datasets/scripts/process_datasets.py)
        return str(trip_id).split("-", 1)[0]
    # OD datasets: no stable id; caller should not use this.
    return str(trip_id)


def _build_virtual_participants(pool_size: int) -> List[str]:
    width = max(3, len(str(pool_size - 1)))
    return [f"p{i:0{width}d}" for i in range(pool_size)]


def _select_sequence_slots(
    *,
    dataset_name: str,
    df: pd.DataFrame,
    dates: Sequence[str],
    sequence_len: int,
    pool_size: int,
    time_period: int,
    st_grid_size: Sequence[int],
    roi_range: Sequence[float],
    time_interval: int,
    travel_speed: float,
    stride_minutes: int,
    consecutive: bool,
    seed: int,
    max_attempts: int,
) -> Tuple[List[Slot], List[str]]:
    """
    Select a list of Slot objects with required feasibility.

    For OD datasets: each slot must have >= pool_size valid trips.
    For trajectory datasets: in addition, there must exist >= pool_size drivers
    who have >= 1 valid trip in *every* slot of the sequence.
    """
    rng = random.Random(seed)

    # Build candidate slots across all dates (minute grid)
    all_slots: List[Slot] = []
    for d in dates:
        for start_min in range(0, 24 * 60 - time_period + 1, stride_minutes):
            all_slots.append(Slot(date=d, start_minute=int(start_min)))
    all_slots.sort(key=lambda s: s.start_timestamp())

    # OD datasets: use processed trips to precompute viable slots.
    if dataset_name not in TRAJECTORY_DATASETS:
        slot_meta: Dict[Tuple[str, int], int] = {}
        for slot in all_slots:
            key = (slot.date, slot.start_minute)
            trips = _valid_trips_in_slot(
                df,
                date=slot.date,
                start_minute=slot.start_minute,
                time_period=time_period,
                st_grid_size=st_grid_size,
                roi_range=roi_range,
                time_interval=time_interval,
                travel_speed=travel_speed,
            )
            if len(trips) >= pool_size:
                slot_meta[key] = int(len(trips))

        viable_slots = [s for s in all_slots if (s.date, s.start_minute) in slot_meta]
        if len(viable_slots) < sequence_len:
            raise RuntimeError(
                f"{dataset_name}: Not enough viable slots ({len(viable_slots)}) for sequence_len={sequence_len}. "
                "Try smaller pool/sequence or increase stride."
            )

        participants = _build_virtual_participants(pool_size)
        if consecutive:
            start_idx = rng.randrange(0, len(viable_slots) - sequence_len + 1)
            return viable_slots[start_idx : start_idx + sequence_len], participants
        seq = rng.sample(viable_slots, k=sequence_len)
        seq.sort(key=lambda s: s.start_timestamp())
        return seq, participants

    # Trajectory datasets: `df` is raw points. Build driver->slots based on feasible window segments.
    driver_slots = _trajectory_driver_slots(
        df,
        dates=dates,
        time_period=time_period,
        stride_minutes=stride_minutes,
        st_grid_size=st_grid_size,
        roi_range=roi_range,
        time_interval=time_interval,
        travel_speed=travel_speed,
        min_points_in_window=2,
    )

    # Candidate drivers must have >= sequence_len available slots
    candidate_drivers = [d for d, ss in driver_slots.items() if len(ss) >= sequence_len]
    if len(candidate_drivers) < pool_size:
        raise RuntimeError(
            f"{dataset_name}: Only {len(candidate_drivers)} drivers have >= {sequence_len} feasible slots; "
            f"cannot form pool_size={pool_size}."
        )

    # Greedy selection with multiple random restarts.
    # Objective: pick pool_size drivers whose *common* feasible slots >= sequence_len.
    cand_sorted = sorted(candidate_drivers, key=lambda d: len(driver_slots[d]), reverse=True)
    start_pool = cand_sorted[: min(len(cand_sorted), 200)]
    start_pool = list(start_pool)
    rng.shuffle(start_pool)

    for _ in range(max_attempts):
        # choose an initial driver (biased toward high coverage)
        init = start_pool[_ % len(start_pool)]
        selected = [init]
        common_slots = set(driver_slots[init])

        while len(selected) < pool_size:
            best_d = None
            best_common = None
            best_size = -1
            for d in cand_sorted[:2000]:  # cap to keep runtime reasonable
                if d in selected:
                    continue
                inter = common_slots & driver_slots[d]
                if len(inter) >= sequence_len and len(inter) > best_size:
                    best_d = d
                    best_common = inter
                    best_size = len(inter)

            if best_d is None or best_common is None:
                break
            selected.append(best_d)
            common_slots = best_common

        if len(selected) < pool_size or len(common_slots) < sequence_len:
            continue

        # Now choose sequence_len slots from common_slots.
        common_slot_objs = [Slot(date=d, start_minute=int(m)) for (d, m) in common_slots]
        common_slot_objs.sort(key=lambda s: s.start_timestamp())
        if consecutive:
            # Take a contiguous slice in chronological order.
            if len(common_slot_objs) < sequence_len:
                continue
            start_idx = rng.randrange(0, len(common_slot_objs) - sequence_len + 1)
            seq = common_slot_objs[start_idx : start_idx + sequence_len]
        else:
            seq = rng.sample(common_slot_objs, k=sequence_len)
            seq.sort(key=lambda s: s.start_timestamp())

        return seq, [str(x) for x in selected]

    raise RuntimeError(
        f"{dataset_name}: Failed to construct a driver pool of size {pool_size} with >= {sequence_len} common feasible slots "
        f"after {max_attempts} attempts. "
        "Try smaller pool/sequence, increase stride, or use non-consecutive with smaller sequence_len."
    )


def _generate_sequence_problem_set(
    *,
    dataset_name: str,
    df: pd.DataFrame,
    dataset_cfg: Dict,
    problem_size: str,
    pool_size: int,
    sequence_slots: Sequence[Slot],
    participants: Optional[Sequence[str]] = None,
    seed: int,
) -> List[Dict]:
    rng = random.Random(seed)

    scale = dataset_cfg["problem_scales"][problem_size]
    st_grid_size = scale["st_grid_size"]
    time_period = int(scale["time_period"])
    time_interval = int(dataset_cfg["time_interval"])
    roi_range = dataset_cfg["roi_range"]
    travel_speed = float(scale["travel_speed"])

    # participant pool ids (fixed across tasks)
    if participants is None:
        if dataset_name in TRAJECTORY_DATASETS:
            raise RuntimeError(
                f"{dataset_name}: internal error: trajectory datasets must pass participants from slot selection."
            )
        participants = _build_virtual_participants(pool_size)
    participants = list(participants)
    if len(participants) != pool_size:
        raise ValueError(f"{dataset_name}: participants size {len(participants)} != pool_size {pool_size}")

    problems: List[Dict] = []
    for slot_idx, s in enumerate(sequence_slots):
        window_start = pd.to_datetime(f"{s.date} 00:00:00") + pd.Timedelta(minutes=s.start_minute)
        w0, w1 = s.window(time_period)

        worker_infos: Dict[str, List] = {}
        if dataset_name in TRAJECTORY_DATASETS:
            for pid in participants:
                info = _trajectory_worker_info_for_driver_slot(
                    df,
                    driver_id=str(pid),
                    date=s.date,
                    start_minute=s.start_minute,
                    time_period=time_period,
                    st_grid_size=st_grid_size,
                    roi_range=roi_range,
                    time_interval=time_interval,
                    travel_speed=travel_speed,
                )
                if info is None:
                    raise RuntimeError(
                        f"{dataset_name}: participant {pid} has no feasible trip in slot #{slot_idx} ({s.date} {w0}-{w1})."
                    )
                worker_infos[str(pid)] = info
        else:
            trips = _valid_trips_in_slot(
                df,
                date=s.date,
                start_minute=s.start_minute,
                time_period=time_period,
                st_grid_size=st_grid_size,
                roi_range=roi_range,
                time_interval=time_interval,
                travel_speed=travel_speed,
            )
            if len(trips) < pool_size:
                raise RuntimeError(f"{dataset_name}: slot {s} unexpectedly has insufficient valid trips.")
            # Assign one distinct trip per virtual participant.
            chosen = trips.sample(n=pool_size, random_state=(seed + slot_idx)).reset_index(drop=True)
            for i, pid in enumerate(participants):
                row = chosen.iloc[i]
                worker_infos[str(pid)] = [
                    (int(row["s_r"]), int(row["s_c"])),
                    (int(row["e_r"]), int(row["e_c"])),
                    int(row["t_dep"]),
                    int(row["t_arr"]),
                    float(travel_speed),
                ]

        task_settings = {
            "date": s.date,
            "task_time_range": [w0, w1],
            "st_grid_size": list(map(int, st_grid_size)),
            # keep compatibility fields; budgets can be from scale even if not used in fairness-only experiments
            "total_budget": float(scale["total_budget"]),
            "worker_num": int(pool_size),
            "time_period": int(time_period),
            "time_interval": int(time_interval),
            "reward_per_step": float(scale["reward_per_step"]),
            "travel_speed": float(travel_speed),
        }

        problems.append({"task_settings": task_settings, "worker_infos": worker_infos})

    return problems


def _write_jsonl(path: Path, rows: Iterable[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate fixed-pool long-horizon sequence tasks (JSONL).")
    parser.add_argument(
        "--datasets",
        type=str,
        default="all",
        help="Comma-separated dataset names, or 'all' (default: all).",
    )
    parser.add_argument(
        "--problem-size",
        type=str,
        default="medium_sequence",
        choices=["small", "medium", "large", "huge", "medium_sequence"],
        help="Which scale config to use for time/grid settings (default: medium).",
    )
    parser.add_argument("--pool-size", type=int, default=30, help="Fixed participant pool size (default: 30).")
    parser.add_argument(
        "--sequence-lens",
        type=str,
        default="60",
        help="Comma-separated sequence lengths (default: 60).",
    )
    parser.add_argument(
        "--consecutive",
        action="store_true",
        help="If set, choose a contiguous sequence in chronological order (default: False).",
    )
    parser.add_argument(
        "--stride-minutes",
        type=int,
        default=15,
        help="Slot start-minute stride when scanning the day (default: 15).",
    )
    parser.add_argument("--seed", type=int, default=2026, help="Random seed (default: 2026).")
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=400,
        help="Max random attempts to find a feasible sequence (default: 400).",
    )
    parser.add_argument(
        "--output-subdir",
        type=str,
        default="problem_sets",
        help="Output subdir under each dataset root (default: problem_sets).",
    )

    args = parser.parse_args()

    if args.datasets.strip().lower() == "all":
        datasets = ALL_DATASETS
    else:
        datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
        unknown = [d for d in datasets if d not in DATASETS]
        if unknown:
            raise SystemExit(f"Unknown datasets: {unknown}. Available: {sorted(DATASETS.keys())}")

    sequence_lens = [int(x.strip()) for x in args.sequence_lens.split(",") if x.strip()]

    for dataset_name in datasets:
        if dataset_name not in DATASETS:
            raise SystemExit(f"Dataset {dataset_name} not found in src.config.DATASETS")

        cfg = DATASETS[dataset_name]
        scale = cfg["problem_scales"].get(args.problem_size)
        if scale is None:
            raise SystemExit(f"{dataset_name}: problem_size={args.problem_size} not available in config.")

        time_period = int(scale["time_period"])
        st_grid_size = scale["st_grid_size"]
        roi_range = cfg["roi_range"]
        time_interval = int(cfg["time_interval"])
        travel_speed = float(scale["travel_speed"])
        dates = cfg["date"]

        print(f"\n{'=' * 80}")
        print(f"Dataset: {dataset_name}")
        print(f"  processed_data: {cfg['dataset_path']}")
        print(f"  pool_size={args.pool_size}, problem_size={args.problem_size}, consecutive={args.consecutive}")
        print(f"  time_period={time_period}min, time_interval={time_interval}min, stride={args.stride_minutes}min")

        if dataset_name in TRAJECTORY_DATASETS:
            raw_path = str(Path(cfg["data_root_path"]) / "raw_data" / "traj_data.csv")
            print(f"  raw_data: {raw_path}")
            df = _load_raw_trajectory_points(raw_path, roi_range=roi_range)
            print(f"  loaded points in ROI: {len(df)}")
        else:
            df = _load_processed_trips(cfg["dataset_path"], roi_range=roi_range)
            print(f"  loaded trips in ROI: {len(df)}")

        out_dir = Path(cfg["data_root_path"]) / args.output_subdir
        for seq_len in sequence_lens:
            print(f"\n  -> generating sequence_len={seq_len}")
            slots, participants = _select_sequence_slots(
                dataset_name=dataset_name,
                df=df,
                dates=dates,
                sequence_len=seq_len,
                pool_size=args.pool_size,
                time_period=time_period,
                st_grid_size=st_grid_size,
                roi_range=roi_range,
                time_interval=time_interval,
                travel_speed=travel_speed,
                stride_minutes=int(args.stride_minutes),
                consecutive=bool(args.consecutive),
                seed=int(args.seed) + (hash(dataset_name) % 10000) + seq_len,
                max_attempts=int(args.max_attempts),
            )

            problems = _generate_sequence_problem_set(
                dataset_name=dataset_name,
                df=df,
                dataset_cfg=cfg,
                problem_size=args.problem_size,
                pool_size=args.pool_size,
                sequence_slots=slots,
                participants=participants,
                seed=int(args.seed) + seq_len,
            )

            # quick sanity checks
            assert len(problems) == seq_len
            p0 = problems[0]["worker_infos"]
            assert len(p0) == args.pool_size
            participant_ids = set(p0.keys())
            for pr in problems[1:]:
                if set(pr["worker_infos"].keys()) != participant_ids:
                    raise RuntimeError(f"{dataset_name}: participant pool changed across tasks (should be fixed).")

            filename = (
                f"{args.problem_size}_validation.jsonl"
            )
            out_path = out_dir / filename
            _write_jsonl(out_path, problems)
            print(f"  saved: {out_path}")

    print("\nDone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
