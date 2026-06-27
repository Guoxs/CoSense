"""
Region Partition implementation for Sun et al. (MVGCN, arXiv:1903.07789v2).

Pipeline:
1) Rasterize road network into a W x H binary image.
2) Morphological dilation + thinning/skeletonization.
3) Connected component labeling on non-road cells to obtain low-level irregular regions.
4) Optional clustering of low-level regions using Spearman correlation of average flow profiles.

Dependencies:
    pip install geopandas shapely numpy scipy scikit-image scikit-learn pandas
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Tuple, Dict

import numpy as np
import geopandas as gpd
from shapely.geometry import LineString, MultiLineString, Polygon, box
from shapely.ops import unary_union
from scipy import ndimage as ndi
from scipy.stats import spearmanr
from skimage.morphology import binary_dilation, binary_closing, disk, skeletonize, remove_small_objects
from skimage.measure import label, regionprops
from skimage.segmentation import find_boundaries
from sklearn.cluster import AgglomerativeClustering


@dataclass
class PartitionConfig:
    grid_size: Tuple[int, int] = (2400, 2400)   # paper uses 2400 x 2400
    dilation_radius: int = 2                   # tune by road density / city size
    min_region_cells: int = 20                 # remove tiny artifacts
    road_sample_step: float = 1.0              # sample line every N pixels after projection
    connectivity: int = 1                      # 1=4-neighbor, 2=8-neighbor


def _iter_lines(geom):
    if geom is None or geom.is_empty:
        return
    if isinstance(geom, LineString):
        yield geom
    elif isinstance(geom, MultiLineString):
        yield from geom.geoms
    else:
        # Some files may contain GeometryCollection; keep only line-like pieces.
        for g in getattr(geom, "geoms", []):
            yield from _iter_lines(g)


def rasterize_roads(
    roads: gpd.GeoDataFrame,
    boundary: Optional[Polygon] = None,
    config: PartitionConfig = PartitionConfig(),
) -> Tuple[np.ndarray, Tuple[float, float, float, float]]:
    """Rasterize roads to binary image. True means road cell.

    Parameters
    ----------
    roads : GeoDataFrame
        Road centerlines. Use a projected CRS if possible, e.g., EPSG:3857 or a local UTM.
    boundary : Polygon, optional
        City study area. If None, use roads.total_bounds.
    config : PartitionConfig

    Returns
    -------
    road_img : np.ndarray[bool], shape=(H, W)
    bounds : (minx, miny, maxx, maxy)
    """
    W, H = config.grid_size
    if boundary is None:
        minx, miny, maxx, maxy = roads.total_bounds
        boundary = box(minx, miny, maxx, maxy)
    else:
        minx, miny, maxx, maxy = boundary.bounds

    sx = (W - 1) / (maxx - minx)
    sy = (H - 1) / (maxy - miny)
    img = np.zeros((H, W), dtype=bool)

    for geom in roads.geometry:
        if boundary is not None:
            geom = geom.intersection(boundary)
        for line in _iter_lines(geom):
            length_px = max(line.length * max(sx, sy), 1.0)
            n = int(np.ceil(length_px / config.road_sample_step)) + 1
            distances = np.linspace(0, line.length, n)
            for d in distances:
                p = line.interpolate(float(d))
                col = int(round((p.x - minx) * sx))
                row = int(round((maxy - p.y) * sy))  # image row: top to bottom
                if 0 <= row < H and 0 <= col < W:
                    img[row, col] = True
    return img, (minx, miny, maxx, maxy)


def segment_regions_from_road_image(
    road_img: np.ndarray,
    config: PartitionConfig = PartitionConfig(),
) -> Tuple[np.ndarray, np.ndarray]:
    """Map segmentation using dilation, thinning, and CCL.

    Returns
    -------
    labels : int array
        Low-level region labels. 0 is road/background; 1..K are regions.
    skeleton_roads : bool array
        Thinned road skeleton after dilation.
    """
    dilated = binary_dilation(road_img, footprint=disk(config.dilation_radius))
    skeleton_roads = skeletonize(dilated)

    # Regions are connected components of blank/non-road cells.
    region_mask = ~skeleton_roads
    region_mask = remove_small_objects(region_mask, min_size=config.min_region_cells)
    labels = label(region_mask, connectivity=config.connectivity)
    return labels.astype(np.int32), skeleton_roads


def labels_to_polygons(
    labels: np.ndarray,
    bounds: Tuple[float, float, float, float],
    crs=None,
) -> gpd.GeoDataFrame:
    """Convert labeled raster regions to approximate rectangular-cell polygons.

    This creates one polygon per connected component via union of its occupied grid cells.
    For 2400x2400 with many regions this may be slow; use for export/visualization.
    """
    H, W = labels.shape
    minx, miny, maxx, maxy = bounds
    dx = (maxx - minx) / W
    dy = (maxy - miny) / H
    rows = []
    for prop in regionprops(labels):
        lab = int(prop.label)
        coords = prop.coords
        cells = []
        for r, c in coords:
            x0 = minx + c * dx
            x1 = x0 + dx
            y1 = maxy - r * dy
            y0 = y1 - dy
            cells.append(box(x0, y0, x1, y1))
        geom = unary_union(cells)
        rows.append({"region_id": lab, "area_cells": int(prop.area), "geometry": geom})
    return gpd.GeoDataFrame(rows, geometry="geometry", crs=crs)


def _spearman_corr_matrix(X: np.ndarray) -> np.ndarray:
    """Pairwise Spearman correlation matrix between rows of X."""
    K = X.shape[0]
    if K == 0:
        return np.zeros((0, 0), dtype=np.float64)
    if K == 1:
        return np.ones((1, 1), dtype=np.float64)

    # scipy may return a scalar when many rows are constant; build K×K explicitly.
    corr = np.eye(K, dtype=np.float64)
    for i in range(K):
        xi = X[i]
        if np.std(xi) == 0.0:
            continue
        for j in range(i + 1, K):
            xj = X[j]
            if np.std(xj) == 0.0:
                r = 0.0
            else:
                r, _ = spearmanr(xi, xj)
                r = 0.0 if r is None or np.isnan(r) else float(r)
            corr[i, j] = corr[j, i] = r
    return corr


def _region_centroids(labels: np.ndarray, labs: np.ndarray) -> np.ndarray:
    """Return (K, 2) row/col centroids for each label in labs (sorted)."""
    props = {int(p.label): p.centroid for p in regionprops(labels)}
    return np.array([props[int(lab)] for lab in labs], dtype=np.float64)


def cluster_regions_spatial(
    labels: np.ndarray,
    n_clusters: int,
    *,
    spatial_adjacency_only: bool = True,
) -> np.ndarray:
    """Merge nearby low-level regions into high-level regions via centroid clustering.

    Uses agglomerative clustering on normalized region centroids. When
    ``spatial_adjacency_only`` is True, only spatially adjacent regions can merge.
    """
    labs = np.unique(labels)
    labs = labs[labs > 0]
    K = len(labs)
    n_clusters = int(n_clusters)
    if n_clusters <= 0:
        raise ValueError(f"n_clusters must be positive, got {n_clusters}")
    if n_clusters >= K:
        return labels.copy()

    X = _region_centroids(labels, labs)
    h, w = labels.shape
    X[:, 0] /= max(h - 1, 1)
    X[:, 1] /= max(w - 1, 1)

    from scipy.spatial.distance import pdist, squareform

    dist = squareform(pdist(X, metric="euclidean"))
    np.fill_diagonal(dist, 0.0)

    connectivity = _region_adjacency(labels, K) if spatial_adjacency_only else None

    try:
        model = AgglomerativeClustering(
            n_clusters=n_clusters,
            metric="precomputed",
            linkage="average",
            connectivity=connectivity,
        )
    except TypeError:
        model = AgglomerativeClustering(
            n_clusters=n_clusters,
            affinity="precomputed",
            linkage="average",
            connectivity=connectivity,
        )
    cluster_ids = model.fit_predict(dist) + 1

    high = np.zeros_like(labels, dtype=np.int32)
    for old_lab, new_lab in zip(labs, cluster_ids):
        high[labels == old_lab] = int(new_lab)
    return high


def apply_region_clustering(
    labels: np.ndarray,
    n_clusters: Optional[int] = None,
    *,
    spatial_adjacency_only: bool = True,
) -> np.ndarray:
    """Return ``labels`` unchanged when ``n_clusters`` is None, else spatially cluster."""
    if n_clusters is None:
        return labels
    return cluster_regions_spatial(
        labels,
        n_clusters,
        spatial_adjacency_only=spatial_adjacency_only,
    )


def get_interior_region_ids(label_img: np.ndarray, margin: int = 0) -> set:
    """Drop regions touching the segmentation raster border (road bbox frame)."""
    h, w = label_img.shape
    interior = set()
    for prop in regionprops(label_img):
        rmin, cmin, rmax, cmax = prop.bbox
        if rmin <= margin or cmin <= margin or rmax >= h - margin or cmax >= w - margin:
            continue
        interior.add(int(prop.label))
    return interior


def build_cluster_display_labels(
    label_img: np.ndarray,
    interior_rids,
    *,
    closing_radius: int = 2,
) -> np.ndarray:
    """Fill thin road gaps inside each cluster for cluster-level visualization."""
    if closing_radius <= 0:
        return label_img
    out = np.zeros_like(label_img, dtype=np.int32)
    se = disk(int(closing_radius))
    for rid in interior_rids:
        mask = label_img == int(rid)
        if not mask.any():
            continue
        out[binary_closing(mask, se)] = int(rid)
    return out


def cluster_boundary_mask(display_labels: np.ndarray) -> np.ndarray:
    """Boundary pixels between clusters (for white outline drawing)."""
    bnd = find_boundaries(display_labels, mode="thick", background=0)
    return bnd & (display_labels > 0)


def prepare_cluster_display_labels(
    label_img: np.ndarray,
    n_region_clusters: Optional[int] = None,
    *,
    closing_radius: int = 2,
    margin: int = 0,
) -> np.ndarray:
    """Return filled cluster label raster when clustered, else the input labels."""
    if n_region_clusters is None:
        return label_img
    interior = get_interior_region_ids(label_img, margin=margin)
    return build_cluster_display_labels(label_img, interior, closing_radius=closing_radius)


def apply_cluster_boundary_lines(
    heat: np.ndarray,
    display_labels: np.ndarray,
    *,
    linewidth: int = 2,
    boundary_value: float = -1.0,
) -> np.ndarray:
    """Paint cluster boundaries as solid lines (boundary_value, default -1 → white via cmap.set_under)."""
    out = heat.copy()
    bnd = cluster_boundary_mask(display_labels)
    if linewidth > 1:
        bnd = ndi.binary_dilation(bnd, iterations=int(linewidth) - 1)
    out[bnd] = boundary_value
    return out


def cluster_regions_by_flow(
    labels: np.ndarray,
    flow_profiles: np.ndarray,
    n_clusters: int = 100,
    spatial_adjacency_only: bool = True,
) -> np.ndarray:
    """Cluster low-level regions into high-level regions.

    Parameters
    ----------
    labels : int array, shape=(H, W)
        Low-level region labels from segmentation.
    flow_profiles : np.ndarray, shape=(K, T) or (K, T, C)
        Average crowd-flow profile of each low-level region. Row 0 corresponds to label 1.
        For C=2, use inflow/outflow channels; they are flattened internally.
    n_clusters : int
        Target number of high-level regions, e.g. 100 in the paper's taxi experiments.
    spatial_adjacency_only : bool
        If True, clustering connectivity is constrained to adjacent low-level regions.

    Returns
    -------
    high_labels : int array, shape=(H, W)
        High-level region IDs. 0 remains road/background; 1..n_clusters are clustered regions.
    """
    labs = np.unique(labels)
    labs = labs[labs > 0]
    K = len(labs)
    X = np.asarray(flow_profiles)
    if X.shape[0] != K:
        raise ValueError(f"flow_profiles first dimension must equal #regions={K}, got {X.shape[0]}")
    X = X.reshape(K, -1)

    # Spearman correlation -> distance. Undefined correlations become 0.
    corr = _spearman_corr_matrix(X)
    dist = 1.0 - corr
    np.fill_diagonal(dist, 0.0)

    connectivity = None
    if spatial_adjacency_only:
        connectivity = _region_adjacency(labels, K)

    # sklearn >=1.2 uses metric; older versions use affinity.
    try:
        model = AgglomerativeClustering(
            n_clusters=n_clusters,
            metric="precomputed",
            linkage="average",
            connectivity=connectivity,
        )
    except TypeError:
        model = AgglomerativeClustering(
            n_clusters=n_clusters,
            affinity="precomputed",
            linkage="average",
            connectivity=connectivity,
        )
    cluster_ids = model.fit_predict(dist) + 1

    high = np.zeros_like(labels, dtype=np.int32)
    for old_lab, new_lab in zip(labs, cluster_ids):
        high[labels == old_lab] = int(new_lab)
    return high


def _region_adjacency(labels: np.ndarray, K: int):
    """Sparse adjacency between neighboring region IDs."""
    from scipy.sparse import coo_matrix

    pairs = set()
    for shifted in [(labels[:, 1:], labels[:, :-1]), (labels[1:, :], labels[:-1, :])]:
        a, b = shifted
        mask = (a > 0) & (b > 0) & (a != b)
        for i, j in zip(a[mask].ravel(), b[mask].ravel()):
            i, j = int(i) - 1, int(j) - 1
            pairs.add((i, j)); pairs.add((j, i))
    if not pairs:
        return None
    row, col = zip(*pairs)
    data = np.ones(len(row), dtype=np.uint8)
    return coo_matrix((data, (row, col)), shape=(K, K)).tocsr()


def region_partition(
    roads: gpd.GeoDataFrame,
    boundary: Optional[Polygon] = None,
    flow_profiles: Optional[np.ndarray] = None,
    n_clusters: Optional[int] = 100,
    config: PartitionConfig = PartitionConfig(),
):
    """End-to-end Region Partition.

    Returns a dict with road image, skeleton roads, low-level labels, and optionally clustered labels.
    """
    road_img, bounds = rasterize_roads(roads, boundary=boundary, config=config)
    low_labels, skeleton = segment_regions_from_road_image(road_img, config=config)
    out = {
        "road_img": road_img,
        "skeleton_roads": skeleton,
        "low_labels": low_labels,
        "bounds": bounds,
    }
    if flow_profiles is not None and n_clusters is not None:
        out["high_labels"] = cluster_regions_by_flow(low_labels, flow_profiles, n_clusters=n_clusters)
    elif n_clusters is not None:
        out["high_labels"] = cluster_regions_spatial(low_labels, n_clusters)
    return out


if __name__ == "__main__":
    # Minimal usage:
    # roads = gpd.read_file("roads.geojson").to_crs("EPSG:3857")
    # result = region_partition(roads, n_clusters=None,
    #                           config=PartitionConfig(grid_size=(800, 800), dilation_radius=2))
    # regions = labels_to_polygons(result["low_labels"], result["bounds"], crs=roads.crs)
    # regions.to_file("low_level_regions.geojson", driver="GeoJSON")
    pass
