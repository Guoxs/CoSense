import os
import re
import random
import json
import numpy as np
import pandas as pd

from src.utils import latlng_to_grid  # noqa: F401 — used by callers

random.seed(2025)

# Regex to parse "(lng,lat)" strings from processed_data.csv
_LOC_RE = re.compile(r"\(\s*([^,]+)\s*,\s*([^)]+)\s*\)")


def _parse_loc(loc_str):
    """Parse a '(lng, lat)' string -> (float_lng, float_lat)."""
    m = _LOC_RE.match(str(loc_str))
    if m is None:
        return None, None
    return float(m.group(1)), float(m.group(2))


class ProblemSampler:
    def __init__(self, problem_config=None, logger=None):
        self.cfg = problem_config
        self.logger = logger

        self.mode = self.cfg.get('mode', 'test')
        self.test_id = self.cfg.get('test_problem_id', 0)
        self.problem_size = self.cfg.get('problem_size', 'small')
        self.problem_num = self.cfg.get('problem_num', 20)

        self.logger.info(f"Initialized ProblemSampler with mode={self.mode}, problem_size={self.problem_size}, problem_num={self.problem_num}")

    def _load_data(self):
        """Load processed_data.csv (uniform format for all datasets).

        Columns: trip_id, start_time, end_time, start_loc, end_loc
        start_loc / end_loc are strings like '(lng, lat)'.
        """
        path = self.cfg['dataset_path']
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Dataset not found: {path}\n"
                "All datasets require a processed_data.csv with columns: "
                "trip_id, start_time, end_time, start_loc, end_loc"
            )

        if self.logger:
            self.logger.info(f"Loading dataset from {path}...")

        df = pd.read_csv(path)
        df['start_time'] = pd.to_datetime(df['start_time'], format='mixed')
        df['end_time'] = pd.to_datetime(df['end_time'], format='mixed')

        # Parse location strings -> numeric columns
        start_coords = df['start_loc'].apply(_parse_loc)
        df['start_lng'] = start_coords.apply(lambda x: x[0])
        df['start_lat'] = start_coords.apply(lambda x: x[1])

        end_coords = df['end_loc'].apply(_parse_loc)
        df['end_lng'] = end_coords.apply(lambda x: x[0])
        df['end_lat'] = end_coords.apply(lambda x: x[1])

        # Drop rows with unparseable locations
        df = df.dropna(subset=['start_lng', 'start_lat', 'end_lng', 'end_lat'])

        # Filter to ROI: both start and end must be inside
        lat_min, lat_max, lon_min, lon_max = self.cfg['roi_range']
        df = df[
            (df['start_lat'] >= lat_min) & (df['start_lat'] <= lat_max) &
            (df['start_lng'] >= lon_min) & (df['start_lng'] <= lon_max) &
            (df['end_lat'] >= lat_min) & (df['end_lat'] <= lat_max) &
            (df['end_lng'] >= lon_min) & (df['end_lng'] <= lon_max)
        ].copy()

        # Add date column for fast filtering
        df['date_str'] = df['start_time'].dt.strftime('%Y-%m-%d')

        if self.logger:
            self.logger.info(f"Loaded {len(df)} trips within ROI")

        return df

    def _get_available_dates(self):
        """Return dates to sample from: config dates if they have data, else top dates from data."""
        config_dates = self.cfg['date']
        df = self.raw_data

        # Count trips per config date
        config_counts = {d: int((df['date_str'] == d).sum()) for d in config_dates}
        active_dates = [d for d, c in config_counts.items() if c >= self.cfg['worker_num']]

        if active_dates:
            return active_dates

        # Config dates have insufficient data -- auto-detect top dates
        if self.logger:
            self.logger.warning(
                f"Config dates have too few trips (counts: {config_counts}). "
                "Auto-detecting high-activity dates from data..."
            )
        top_dates = (
            df['date_str'].value_counts()
            .nlargest(7)
            .index.tolist()
        )
        if self.logger:
            self.logger.info(f"Using auto-detected dates: {top_dates}")
        return top_dates

    def _find_viable_windows(self, available_dates):
        """Pre-scan data to find (date, start_minute) pairs with enough trips.

        Returns a list of (date, start_minute) tuples that are likely to yield
        enough valid workers, avoiding the slow blind-retry loop.
        """
        time_period = self.cfg['time_period']
        time_interval = self.cfg['time_interval']
        worker_num = self.cfg['worker_num']
        grid_size = self.cfg['st_grid_size']
        roi = self.cfg['roi_range']
        travel_speed = self.cfg['travel_speed']

        lat_min, lat_max, lon_min, lon_max = roi
        lat_step = (lat_max - lat_min) / grid_size[0]
        lng_step = (lon_max - lon_min) / grid_size[1]

        df = self.raw_data
        viable = []

        # Scan each date with a sliding window (step = time_interval minutes)
        step = max(time_interval, 15)  # scan granularity in minutes
        for date in available_dates:
            day_df = df[df['date_str'] == date]
            if day_df.empty:
                continue

            day_start = pd.to_datetime(f"{date} 00:00:00")

            for start_min in range(0, 24 * 60 - time_period, step):
                w_start = day_start + pd.Timedelta(minutes=start_min)
                w_end = w_start + pd.Timedelta(minutes=time_period)

                trips = day_df[
                    (day_df['start_time'] >= w_start) &
                    (day_df['end_time'] <= w_end)
                ]
                if len(trips) < worker_num:
                    continue

                # Quick validity check (vectorized)
                s_lat = trips['start_lat'].values
                s_lng = trips['start_lng'].values
                e_lat = trips['end_lat'].values
                e_lng = trips['end_lng'].values

                s_r = np.clip(((s_lat - lat_min) / lat_step).astype(int), 0, grid_size[0] - 1)
                s_c = np.clip(((s_lng - lon_min) / lng_step).astype(int), 0, grid_size[1] - 1)
                e_r = np.clip(((e_lat - lat_min) / lat_step).astype(int), 0, grid_size[0] - 1)
                e_c = np.clip(((e_lng - lon_min) / lng_step).astype(int), 0, grid_size[1] - 1)

                dep_min = (trips['start_time'] - w_start).dt.total_seconds().values / 60.0
                arr_min = (trips['end_time'] - w_start).dt.total_seconds().values / 60.0
                t_dep = (dep_min / time_interval).astype(int)
                t_arr = (arr_min / time_interval).astype(int)

                diff_cell = (s_r != e_r) | (s_c != e_c)
                dep_ok = (t_dep >= 0) & (t_dep < grid_size[2])
                arr_ok = (t_arr >= 0) & (t_arr < grid_size[2])
                duration_ok = (t_arr - t_dep) >= 2
                manhattan = (np.abs(s_r - e_r) + np.abs(s_c - e_c)).astype(float) / travel_speed
                speed_ok = (t_arr - t_dep) >= manhattan

                n_valid = int((diff_cell & dep_ok & arr_ok & duration_ok & speed_ok).sum())
                if n_valid >= worker_num:
                    viable.append((date, start_min, n_valid))

        if self.logger:
            self.logger.info(f"Found {len(viable)} viable time windows across {len(available_dates)} dates")

        return viable

    def sample_problems(self):
        problem_sets = []
        problem_num = 1 if self.mode == 'test' else self.problem_num

        # Dataset-specific problem sets path (stored inside each dataset folder)
        problem_sets_path = self.cfg.get('problem_sets_file') or os.path.join(
            self.cfg['data_root_path'], "problem_sets",
            f"{self.problem_size}_{self.mode}.jsonl"
        )

        if os.path.exists(problem_sets_path) and (not self.cfg.get('regenerate_problems', False)):
            if self.logger:
                self.logger.info(f"Loading problem sets from {problem_sets_path}...")

            with open(problem_sets_path, 'r') as f:
                for line in f:
                    problem = json.loads(line.strip())
                    problem_sets.append(problem)

            if self.mode == 'test':
                problem_sets = [problem_sets[self.test_id % len(problem_sets)]]
            else:
                problem_sets = problem_sets[:problem_num]

            return problem_sets

        self.raw_data = self._load_data()
        available_dates = self._get_available_dates()

        if not available_dates:
            raise RuntimeError("No dates with sufficient trip data found in dataset.")

        if self.logger:
            self.logger.info(f"Generating {problem_num} problems of size '{self.problem_size}'...")

        # Pre-scan to find viable time windows
        viable_windows = self._find_viable_windows(available_dates)

        if not viable_windows:
            if self.logger:
                self.logger.warning("No viable time windows found in any date.")
            return problem_sets

        time_period = self.cfg['time_period']
        time_interval = self.cfg['time_interval']

        # Sample from viable windows (with random offset jitter within each window)
        random.shuffle(viable_windows)
        idx = 0
        max_retries = problem_num * 5
        attempts = 0

        while len(problem_sets) < problem_num and attempts < max_retries:
            attempts += 1
            date, base_start_min, _ = viable_windows[idx % len(viable_windows)]
            idx += 1

            # Add small random jitter to the start minute (within step bounds)
            jitter = random.randint(-time_interval, time_interval)
            start_minute = max(0, min(24 * 60 - time_period - 1, base_start_min + jitter))
            end_minute = start_minute + time_period
            task_time_range = [
                f"{start_minute // 60:02d}:{start_minute % 60:02d}:00",
                f"{end_minute // 60:02d}:{end_minute % 60:02d}:00",
            ]

            task_settings = {
                'date': date,
                'task_time_range': task_time_range,
                'st_grid_size': self.cfg['st_grid_size'],
                'total_budget': self.cfg['total_budget'],
                'worker_num': self.cfg['worker_num'],
                'time_period': time_period,
                'time_interval': time_interval,
                'reward_per_step': self.cfg['reward_per_step'],
                'travel_speed': self.cfg['travel_speed'],
            }

            worker_infos = self._sample_workers(task_settings)

            if worker_infos is None or len(worker_infos) < self.cfg['worker_num']:
                continue

            problem = {
                'task_settings': task_settings,
                'worker_infos': worker_infos,
            }
            problem_sets.append(problem)

        if len(problem_sets) < problem_num and self.logger:
            self.logger.warning(
                f"Only generated {len(problem_sets)}/{problem_num} problems "
                f"({len(viable_windows)} viable windows found)"
            )

        os.makedirs(os.path.dirname(problem_sets_path), exist_ok=True)
        with open(problem_sets_path, 'w') as f:
            for problem in problem_sets:
                f.write(json.dumps(problem) + '\n')

        return problem_sets

    def _sample_workers(self, task_settings):
        """Sample workers from trip data for a given date + time window.

        Each trip in processed_data.csv provides one candidate worker with:
        - origin / destination grid cells (from start_loc / end_loc)
        - departure / arrival time indices (from start_time / end_time)
        """
        date = task_settings['date']
        window_start = pd.to_datetime(f"{date} {task_settings['task_time_range'][0]}")
        window_end = pd.to_datetime(f"{date} {task_settings['task_time_range'][1]}")

        # Filter trips on this date whose start_time falls within the window
        # and whose end_time doesn't exceed the window
        df = self.raw_data
        trips = df[
            (df['date_str'] == date) &
            (df['start_time'] >= window_start) &
            (df['end_time'] <= window_end)
        ]

        if trips.empty:
            if self.logger:
                self.logger.warning(f"No trips in window {window_start} -- {window_end}")
            return None

        roi = self.cfg['roi_range']
        grid_size = task_settings['st_grid_size']
        time_interval = self.cfg['time_interval']
        travel_speed = self.cfg['travel_speed']

        # Vectorized grid computation for speed
        s_lat = trips['start_lat'].values
        s_lng = trips['start_lng'].values
        e_lat = trips['end_lat'].values
        e_lng = trips['end_lng'].values

        lat_min, lat_max, lon_min, lon_max = roi
        lat_step = (lat_max - lat_min) / grid_size[0]
        lng_step = (lon_max - lon_min) / grid_size[1]

        s_r = np.clip(((s_lat - lat_min) / lat_step).astype(int), 0, grid_size[0] - 1)
        s_c = np.clip(((s_lng - lon_min) / lng_step).astype(int), 0, grid_size[1] - 1)
        e_r = np.clip(((e_lat - lat_min) / lat_step).astype(int), 0, grid_size[0] - 1)
        e_c = np.clip(((e_lng - lon_min) / lng_step).astype(int), 0, grid_size[1] - 1)

        dep_min = (trips['start_time'] - window_start).dt.total_seconds().values / 60.0
        arr_min = (trips['end_time'] - window_start).dt.total_seconds().values / 60.0
        t_dep = (dep_min / time_interval).astype(int)
        t_arr = (arr_min / time_interval).astype(int)

        # Validity mask
        diff_cell = (s_r != e_r) | (s_c != e_c)
        dep_ok = (t_dep >= 0) & (t_dep < grid_size[2])
        arr_ok = (t_arr >= 0) & (t_arr < grid_size[2])
        duration_ok = (t_arr - t_dep) >= 2
        manhattan = (np.abs(s_r - e_r) + np.abs(s_c - e_c)).astype(float) / travel_speed
        speed_ok = (t_arr - t_dep) >= manhattan

        valid = diff_cell & dep_ok & arr_ok & duration_ok & speed_ok
        valid_idx = np.where(valid)[0]

        if len(valid_idx) < task_settings['worker_num']:
            if self.logger:
                self.logger.warning(
                    f"Not enough valid trips ({len(valid_idx)}) "
                    f"to sample {task_settings['worker_num']} workers."
                )
            return None

        chosen = random.sample(list(valid_idx), task_settings['worker_num'])
        trip_ids = trips['trip_id'].values

        worker_infos = {}
        for i in chosen:
            wid = str(trip_ids[i])
            worker_infos[wid] = [
                (int(s_r[i]), int(s_c[i])),   # origin
                (int(e_r[i]), int(e_c[i])),   # destination
                int(t_dep[i]),                 # t_dep
                int(t_arr[i]),                 # t_arr
                travel_speed,                  # travel speed
            ]

        return worker_infos
