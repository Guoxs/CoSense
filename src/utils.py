import os
import re
import json
from typing import List, Optional, Tuple
import logging
import colorlog
import numpy as np
import pandas as pd
from logging.handlers import TimedRotatingFileHandler


LANDUSE_AREA_KEYS = (
    "vegetation_area",
    "industrial_area",
    "institutional_area",
    "medical_area",
    "residential_area",
    "commercial_area",
    "other_area",
)


def setup_logger(name, output_path=None, level=logging.INFO):
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)

    if not logger.hasHandlers():
        c_handler = colorlog.StreamHandler()
        c_handler.setLevel(level)
        color_fmt = (
            "%(log_color)s%(asctime)s - %(name)s - %(levelname)s - %(reset)s%(message)s"
        )
        colors = {
            'DEBUG': 'blue', 'INFO': 'blue', 'WARNING': 'yellow',
            'ERROR': 'red', 'CRITICAL': 'red',
        }
        c_handler.setFormatter(colorlog.ColoredFormatter(color_fmt, log_colors=colors))
        logger.addHandler(c_handler)

        if output_path:
            os.makedirs(output_path, exist_ok=True)
            log_filename = os.path.join(output_path, f"{name}.log")
            f_handler = TimedRotatingFileHandler(log_filename, when="midnight", interval=1, backupCount=7)
            f_handler.setLevel(logging.DEBUG)
            f_format = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            f_handler.setFormatter(f_format)
            f_handler.suffix = "%Y-%m-%d"
            logger.addHandler(f_handler)

    return logger


def latlng_to_grid(lat, lng, roi_range, grid_size):
    lat_interval = (roi_range[1] - roi_range[0]) / float(grid_size[0])
    lng_interval = (roi_range[3] - roi_range[2]) / float(grid_size[1])
    lat_idx = int((lat - roi_range[0]) // lat_interval)
    lng_idx = int((lng - roi_range[2]) // lng_interval)
    lat_idx = min(lat_idx, grid_size[0] - 1)
    lng_idx = min(lng_idx, grid_size[1] - 1)
    return (lat_idx, lng_idx)


def compute_max_overlap(worker_paths):
    max_overlap = 0.0
    worker_pair = ("", "")
    wids = list(worker_paths.keys())
    for i in range(len(wids)):
        for j in range(i + 1, len(wids)):
            wid1, wid2 = wids[i], wids[j]
            set1 = set(worker_paths[wid1])
            set2 = set(worker_paths[wid2])
            union = len(set1 | set2)
            overlap = len(set1 & set2) / float(union) if union > 0 else 0.0
            if overlap > max_overlap:
                max_overlap = overlap
                worker_pair = (wid1, wid2)
    return worker_pair[0], worker_pair[1], max_overlap


def _economic_proxy_to_float(raw) -> Optional[float]:
    """Parse economic_proxy_score; only finite values in [0, 1] are kept (CSV may use -1 for invalid)."""
    try:
        v = float(str(raw).strip())
    except (TypeError, ValueError):
        return None
    if v != v:  # NaN
        return None
    if 0.0 <= v <= 1.0:
        return v
    return None


def get_land_attr_info(
    landuse_file_path: str,
    crime_file_path: str,
    grid_size: list,
    economic_file_path: Optional[str] = None,
) -> pd.DataFrame:
    if landuse_file_path is None:
        return pd.DataFrame()

    df = pd.read_csv(landuse_file_path)
    num_rows, num_cols = df.tail(1)['filename'].str.extract(r'tile_r(\d+)_c(\d+)\.png').astype(int).values[0] + 1

    data_values = df.drop('filename', axis=1).values
    reshaped_data = data_values.reshape(num_rows, num_cols, -1)

    target_rows, target_cols = grid_size[0], grid_size[1]

    def _source_slice(index: int, source_size: int, target_size: int) -> Tuple[int, int]:
        """Map one target axis index to an inclusive-exclusive source slice."""
        start = int(index * source_size / target_size)
        end = int((index + 1) * source_size / target_size)
        if end <= start:
            end = min(source_size, start + 1)
        return start, end

    scaled_data = np.zeros((target_rows, target_cols, reshaped_data.shape[2]))
    for i in range(target_rows):
        for j in range(target_cols):
            row_start, row_end = _source_slice(i, num_rows, target_rows)
            col_start, col_end = _source_slice(j, num_cols, target_cols)
            block = reshaped_data[row_start:row_end, col_start:col_end, :]
            with np.errstate(all="ignore"):
                scaled_data[i, j, :] = np.nanmean(block, axis=(0, 1))

    dict_grid = pd.DataFrame(index=range(target_rows), columns=range(target_cols))
    column_names = df.columns.values[:-1].tolist()
    for i in range(target_rows):
        for j in range(target_cols):
            cell_data = {column_names[k]: scaled_data[i, j, k] for k in range(len(column_names))}
            dict_grid.at[i, j] = cell_data

    if crime_file_path and os.path.exists(crime_file_path):
        crime_raw = pd.read_csv(crime_file_path)
        crime_metric_col = None
        # ``risk_score`` measures average per-crime severity, so it discards
        # crime frequency and makes nearly every non-empty aggregated grid look
        # high risk.  Use total incidents for the high-crime spatial score;
        # retain risk_score only for legacy files without crime_count.
        for candidate in ("crime_count", "risk_score"):
            if candidate in crime_raw.columns:
                crime_metric_col = candidate
                break
        if crime_metric_col is None:
            numeric_cols = crime_raw.select_dtypes(include="number").columns.tolist()
            for drop in ("row", "col"):
                if drop in numeric_cols:
                    numeric_cols.remove(drop)
            if numeric_cols:
                crime_metric_col = numeric_cols[0]

        if crime_metric_col and {"row", "col"}.issubset(crime_raw.columns):
            crime_pivot = crime_raw.pivot(index="row", columns="col", values=crime_metric_col)
            crime_pivot = crime_pivot.reindex(
                index=range(num_rows),
                columns=range(num_cols),
                fill_value=0.0,
            )
            crime_data = crime_pivot.values.reshape(num_rows, num_cols, 1).astype(float)
        else:
            crime_df = pd.read_csv(crime_file_path, index_col=0)
            if crime_metric_col and crime_metric_col in crime_df.columns:
                crime_df = crime_df[[crime_metric_col]]
            else:
                crime_df = crime_df.select_dtypes(include="number").iloc[:, :1]
            crime_data = crime_df.values.reshape(num_rows, num_cols, -1).astype(float)

        flat = crime_data.reshape(-1)
        cmin, cmax = float(np.min(flat)), float(np.max(flat))
        if cmax <= cmin:
            crime_data = None
        else:
            scaled_crime = np.zeros((target_rows, target_cols, crime_data.shape[2]))
            for i in range(target_rows):
                for j in range(target_cols):
                    row_start, row_end = _source_slice(i, num_rows, target_rows)
                    col_start, col_end = _source_slice(j, num_cols, target_cols)
                    block = crime_data[row_start:row_end, col_start:col_end, :]
                    with np.errstate(all="ignore"):
                        scaled_crime[i, j, :] = np.nanmean(block, axis=(0, 1))
            flat_scaled = scaled_crime.reshape(-1)
            cmin, cmax = float(np.min(flat_scaled)), float(np.max(flat_scaled))
            if cmax > cmin:
                scaled_crime = (scaled_crime - cmin) / (cmax - cmin)
                for i in range(target_rows):
                    for j in range(target_cols):
                        dict_grid.at[i, j]["crime_rate"] = float(scaled_crime[i, j, 0])

    if economic_file_path and os.path.exists(economic_file_path):
        econ_df = pd.read_csv(economic_file_path)
        need = {"row", "col", "economic_proxy_score"}
        if need.issubset(set(econ_df.columns)):
            econ_mat = np.full((num_rows, num_cols), np.nan, dtype=float)
            for _, erow in econ_df.iterrows():
                try:
                    ri, ci = int(erow["row"]), int(erow["col"])
                except (TypeError, ValueError):
                    continue
                if not (0 <= ri < num_rows and 0 <= ci < num_cols):
                    continue
                parsed = _economic_proxy_to_float(erow.get("economic_proxy_score"))
                if parsed is not None:
                    econ_mat[ri, ci] = parsed
            for i in range(target_rows):
                for j in range(target_cols):
                    row_start, row_end = _source_slice(i, num_rows, target_rows)
                    col_start, col_end = _source_slice(j, num_cols, target_cols)
                    block = econ_mat[row_start:row_end, col_start:col_end]
                    with np.errstate(all="ignore"):
                        m = float(np.nanmean(block))
                    if m == m:  # finite
                        dict_grid.at[i, j]["economic_score"] = m

    return dict_grid


def normalize_landuse_type(name: str) -> Optional[str]:
    """
    Map user/LLM land-use labels to cell dict keys from ``get_land_attr_info``.

    Accepts full keys (``vegetation_area``), short names (``vegetation``), or
    coordinator tokens like ``vegetation`` / ``industrial``.
    """
    if not name or not str(name).strip():
        return None
    key = str(name).strip().lower().replace("-", "_").replace(" ", "_")
    if key in LANDUSE_AREA_KEYS:
        return key
    if not key.endswith("_area"):
        candidate = f"{key}_area"
        if candidate in LANDUSE_AREA_KEYS:
            return candidate
    aliases = {
        "veg": "vegetation_area",
        "green": "vegetation_area",
        "park": "vegetation_area",
        "factory": "industrial_area",
        "office": "commercial_area",
        "shop": "commercial_area",
        "hospital": "medical_area",
        "school": "institutional_area",
        "other": "other_area",
        "misc": "other_area",
    }
    return aliases.get(key)


def _landuse_shares(cell: dict) -> dict:
    """Land-use percentages (0–100) present in a cell dict."""
    shares = {}
    for key in LANDUSE_AREA_KEYS:
        if key not in cell:
            continue
        try:
            v = float(cell[key])
        except (TypeError, ValueError):
            continue
        if v == v:
            shares[key] = v
    return shares


def _grids_matching_threshold(
    geo_attr_df: pd.DataFrame,
    metric_key: str,
    *,
    criterion: str,
    predicate,
    sort_desc: bool = True,
    extra_meta: Optional[dict] = None,
) -> Tuple[List[Tuple[int, int, float]], dict]:
    """Collect (x, y, score) cells where predicate(score) is true."""
    if geo_attr_df is None or geo_attr_df.empty:
        return [], {"error": "empty_geo_attr", "criterion": criterion}

    matched: List[Tuple[int, int, float]] = []
    has_metric = False
    for i in range(geo_attr_df.shape[0]):
        for j in range(geo_attr_df.shape[1]):
            cell = geo_attr_df.at[i, j]
            if not isinstance(cell, dict) or metric_key not in cell:
                continue
            has_metric = True
            try:
                score = float(cell[metric_key])
            except (TypeError, ValueError):
                continue
            if score != score:
                continue
            if predicate(score):
                matched.append((int(i), int(j), score))

    if not has_metric:
        return [], {"error": f"no_cells_with_{metric_key}", "criterion": criterion}

    matched.sort(key=lambda t: (-t[2], t[0], t[1]) if sort_desc else (t[2], t[0], t[1]))
    meta = {
        "metric_key": metric_key,
        "criterion": criterion,
        "returned_count": len(matched),
        "grid_size": [geo_attr_df.shape[0], geo_attr_df.shape[1]],
    }
    if extra_meta:
        meta.update(extra_meta)
    return matched, meta


def get_high_crime_area_grids(
    geo_attr_df: pd.DataFrame,
    *,
    threshold: float,
) -> Tuple[List[Tuple[int, int, float]], dict]:
    """All cells with normalized crime_rate > threshold."""
    return _grids_matching_threshold(
        geo_attr_df,
        "crime_rate",
        criterion=f"crime_rate > {threshold}",
        predicate=lambda s, t=threshold: s > t,
        sort_desc=True,
        extra_meta={"threshold": threshold},
    )


def get_low_economic_area_grids(
    geo_attr_df: pd.DataFrame,
    *,
    threshold: float,
) -> Tuple[List[Tuple[int, int, float]], dict]:
    """All cells with economic_score < threshold."""
    return _grids_matching_threshold(
        geo_attr_df,
        "economic_score",
        criterion=f"economic_score < {threshold}",
        predicate=lambda s, t=threshold: s < t,
        sort_desc=False,
        extra_meta={"threshold": threshold},
    )


def get_high_landuse_area_grids(
    geo_attr_df: pd.DataFrame,
    landuse_type: str,
) -> Tuple[List[Tuple[int, int, float]], dict]:
    """
    All cells where ``landuse_type`` has the highest land-use share (dominant type).

    Ties: included if the requested type's share equals the cell maximum.
    Shares are 0–100 (%) from the landuse index.
    """
    metric_key = normalize_landuse_type(landuse_type)
    if metric_key is None:
        return [], {
            "error": "invalid_landuse_type",
            "landuse_type": landuse_type,
            "valid_types": list(LANDUSE_AREA_KEYS),
        }
    if geo_attr_df is None or geo_attr_df.empty:
        return [], {"error": "empty_geo_attr", "criterion": f"dominant {metric_key}"}

    matched: List[Tuple[int, int, float]] = []
    has_landuse = False
    for i in range(geo_attr_df.shape[0]):
        for j in range(geo_attr_df.shape[1]):
            cell = geo_attr_df.at[i, j]
            if not isinstance(cell, dict):
                continue
            shares = _landuse_shares(cell)
            if not shares:
                continue
            has_landuse = True
            if metric_key not in shares:
                continue
            max_share = max(shares.values())
            if shares[metric_key] >= max_share:
                matched.append((int(i), int(j), shares[metric_key]))

    criterion = f"dominant land-use type is {metric_key} (highest share among {', '.join(LANDUSE_AREA_KEYS)})"
    if not has_landuse:
        return [], {"error": "no_landuse_data", "criterion": criterion}

    matched.sort(key=lambda t: (-t[2], t[0], t[1]))
    return matched, {
        "metric_key": metric_key,
        "criterion": criterion,
        "returned_count": len(matched),
        "grid_size": [geo_attr_df.shape[0], geo_attr_df.shape[1]],
        "landuse_type": landuse_type,
        "resolved_landuse_type": metric_key,
        "classification": "dominant_share",
    }


def format_priority_grids_for_llm(
    label: str,
    cells: List[Tuple[int, int, float]],
    meta: dict,
    *,
    score_label: str,
) -> str:
    """Format priority grid list as concise text for LLM tool responses."""
    if meta.get("error"):
        err = meta["error"]
        if err == "empty_geo_attr":
            return "Geographic attribute map is empty."
        if err == "no_landuse_data":
            return "No land-use shares available on this map. Cannot list dominant land-use grids."
        if err == "invalid_landuse_type":
            valid = ", ".join(meta.get("valid_types", LANDUSE_AREA_KEYS))
            return (
                f"Unknown landuse_type {meta.get('landuse_type')!r}. "
                f"Use one of: {valid} (or short names like vegetation, industrial)."
            )
        if isinstance(err, str) and err.startswith("no_cells_with_"):
            metric = err.replace("no_cells_with_", "")
            return f"No {metric} data available for this map. Cannot list {label} grids."
        return f"Could not list {label} grids: {err}."

    criterion = meta.get("criterion", "")
    lines = [
        f"{label} sensing grids ({meta.get('returned_count', len(cells))} cells, {criterion}):",
    ]
    if not cells:
        lines.append("  (none on this map)")
    for x, y, s in cells:
        if score_label.endswith("_area") or score_label.endswith("_area_pct"):
            metric = score_label.replace("_pct", "")
            lines.append(f"  ({x}, {y}): {metric}={s:.2f}%")
        elif score_label == "crime_rate":
            lines.append(f"  ({x}, {y}): crime_rate={s:.4f}")
        elif score_label == "economic_score":
            lines.append(f"  ({x}, {y}): economic_score={s:.4f}")
        else:
            lines.append(f"  ({x}, {y}): {score_label}={s:.4f}")
    lines.append(
        "Route through these cells when feasible and when coordinator instructions ask for this data type."
    )
    return "\n".join(lines)
