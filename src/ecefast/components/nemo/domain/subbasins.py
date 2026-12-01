#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate ocean subbasin masks for NEMO simulations.

Creates masks for Atlantic, Pacific, Indian, Indo-Pacific, and Global basins. The pipeline runs it for every
bathymetry, with one of three methods chosen by the bathymetry processor:

- ``basins`` set (paleo bathymetries of data version v2.2): each basin is filled from a seed point on the ocean
  mask, with cut lines across the gateways between basins (:func:`fill_basins`). The basins follow the coastline of
  the bathymetry; ocean cut off from every basin (the Eocene Arctic) is in the global mask only.
- ``regional_subbasins`` (default): fixed lon/lat polygons drawn on present-day geography; ocean points outside all
  polygons stay unassigned.
- ``regional_subbasins = False``: the global mask only (paleo bathymetries before v2.2: the present-day polygons do
  not fit their geography, ``notebooks/analysis/eocene-subbasins.ipynb``).
"""

import argparse
import json
import logging
import os
import numpy as np
import shapely
import xarray as xr
from shapely.geometry import Point, Polygon, MultiPolygon

from ecefast.core.logger import setup_logger
from ecefast.components.nemo.bathymetry.base import NORTH_FOLD
from ecefast.components.nemo.bathymetry.geography import label_bodies, side_edges

# explicit name: this file runs as a script (pipeline subprocess), where __name__ is "__main__"
logger = logging.getLogger("ecefast.components.nemo.domain.subbasins")

# basins of fill_basins (keys of the seeds of a bathymetry processor's ``basins``) and their mask in subbasins.nc
BASIN_MASKS = {"atlantic": "atlmsk", "pacific": "pacmsk", "indian": "indmsk"}


def generate_subbasin_masks(
    src_dir: str, tgt_dir: str, name: str, regional: bool = True, basins: dict | None = None
) -> None:
    """Generate subbasin masks from mesh_mask file.

    Args:
        src_dir: Path to directory containing mesh_mask_{name}.nc
        tgt_dir: Path to target directory for output
        name: Bathymetry name to identify the correct mesh_mask_{name}.nc file
        regional: If False, write the global mask (glomsk) only, without the Atlantic, Pacific, Indian and
            Indo-Pacific masks (whose polygons follow present-day geography)
        basins: ``{"seeds": {basin: (lon, lat)}, "cuts": {gateway: [(lon, lat), ...]}}``: fill the Atlantic,
            Pacific and Indian masks from the seeds, across no cut line (:func:`fill_basins`), instead of the
            present-day polygons. Takes precedence over ``regional``.
    """
    mesh_file = f"mesh_mask_{name}.nc"
    logger.info("Generating subbasins from %s", mesh_file)

    # Load mesh_mask
    mesh = xr.open_dataset(os.path.join(src_dir, mesh_file))

    # Debug: show available variables and dimensions
    logger.debug("Available variables: %s", list(mesh.data_vars.keys()))
    logger.debug("Dimensions: %s", dict(mesh.sizes))

    # Extract surface mask and coordinates
    # mesh_mask typically has dimensions (time_counter, z, y, x) or (t, z, y, x)
    tmask = mesh["tmask"][0, 0, :, :].values  # (y, x) - surface layer

    # Coordinates can be stored in different ways:
    # Option 1: glamt/gphit with time dimension (NEMO 4.x)
    # Option 2: nav_lon/nav_lat without time dimension
    # Try both approaches
    if "glamt" in mesh and len(mesh["glamt"].dims) == 3:
        # Has time dimension: (time_counter, y, x)
        navlon = mesh["glamt"][0, :, :].values
        navlat = mesh["gphit"][0, :, :].values
    elif "glamt" in mesh and len(mesh["glamt"].dims) == 2:
        # No time dimension: (y, x)
        navlon = mesh["glamt"].values
        navlat = mesh["gphit"].values
    elif "nav_lon" in mesh:
        # Alternative naming
        navlon = mesh["nav_lon"].values
        navlat = mesh["nav_lat"].values
    else:
        raise ValueError(f"Cannot find longitude/latitude coordinates. Available vars: {list(mesh.data_vars.keys())}")

    logger.info("Grid shape: %s", tmask.shape)
    logger.info("Longitude range: [%.2f, %.2f]", navlon.min(), navlon.max())
    logger.info("Latitude range: [%.2f, %.2f]", navlat.min(), navlat.max())
    logger.info("Ocean points: %d", np.sum(tmask == 1))

    if basins:
        filled = fill_basins(tmask == 1, navlon, navlat, basins["seeds"], basins["cuts"])
        ds = basin_masks(tmask, *(filled[basin].astype(int) for basin in BASIN_MASKS), navlon, navlat)
        log_statistics(ds, tmask)
        write_subbasins(ds, tgt_dir)
        return

    if not regional:
        logger.info(
            "Global mask only for %s: the regional basin polygons follow present-day geography "
            "(see notebooks/analysis/eocene-subbasins.ipynb)",
            name,
        )
        glomsk = np.zeros_like(tmask, dtype=int)
        glomsk[tmask == 1] = 1
        ds = xr.Dataset(
            data_vars={"glomsk": (("y", "x"), glomsk)},
            coords={"navlon": (("y", "x"), navlon), "navlat": (("y", "x"), navlat)},
        )
        ds["glomsk"].attrs = {"long_name": "Global ocean mask", "units": "1"}
        write_subbasins(ds, tgt_dir)
        return

    # Initialize mask arrays
    atlmsk = np.zeros_like(tmask, dtype=int)
    pacmsk = np.zeros_like(tmask, dtype=int)
    indmsk = np.zeros_like(tmask, dtype=int)

    # Define ocean basin polygons
    # NOTE: Polygons are defined in (longitude, latitude) coordinates

    # Atlantic Ocean (including Mediterranean and Arctic connections)
    atlantic_poly = Polygon(
        [
            (-100.0, 66.0),  # Arctic/North America
            (-85.0, 66.0),
            (-84.0, 71.0),
            (-83.0, 74.0),
            (-82.0, 79.0),
            (-80.0, 84.0),
            (-55.0, 89.0),  # Arctic
            (85.0, 87.0),  # Barents Sea
            (89.0, 85.0),
            (93.0, 72.0),  # Norwegian Sea
            (44.0, 35.0),  # Mediterranean/Red Sea boundary
            (20.0, 14.0),  # East Africa
            (28.0, -81.0),  # Southern Ocean (east)
            (-66.0, -81.0),  # Southern Ocean (west)
            (-74.0, 7.5),  # South America east coast
            (-84.0, 7.8),  # Panama
            (-86.0, 12.0),  # Central America
            (-92.0, 15.8),  # Mexico
            (-96.0, 15.8),
            (-102.0, 21.48),  # Mexico west coast
            (-100.0, 66.0),  # Close loop
        ]
    )

    # Pacific Ocean - Eastern part (Americas side)
    # Extends from dateline to Central American coast
    pacific_east = Polygon(
        [
            (-180.1, 66.0),  # Bering Strait area
            (-158.0, 65.0),
            (-120.0, 58.0),  # Alaska
            (-115.0, 45.0),  # Pacific Northwest
            (-108.0, 21.0),  # Baja California
            (-102.0, 21.48),
            (-96.0, 15.8),  # Central America west coast
            (-92.0, 15.8),
            (-86.0, 12.0),
            (-84.0, 7.8),  # Panama Pacific side
            (-74.0, 7.5),  # Colombia
            (-66.0, -81.0),  # Southern Ocean (west)
            (-180.1, -81.0),  # Southern Ocean at dateline
            (-180.1, 66.0),  # Close loop at dateline
        ]
    )

    # Pacific Ocean - Western part (Asia/Australia side)
    # Extends from Asian coast to dateline
    pacific_west = Polygon(
        [
            (180.0, 66.0),  # Bering Strait area at dateline
            (99.0, 48.0),  # East Asia
            (100.0, 1.0),  # Malaysia/Indonesia boundary
            (104.0, -6.0),  # Java
            (112.0, -7.8),  # Indonesia
            (120.0, -9.0),  # Timor Sea
            (142.0, -27.0),  # East Australia
            (150.0, -81.0),  # Southern Ocean (east of Australia)
            (180.0, -81.0),  # Southern Ocean at dateline
            (180.0, 66.0),  # Close loop at dateline
        ]
    )

    # Combine Pacific polygons
    pacific_poly = MultiPolygon([pacific_east, pacific_west])

    # Indian Ocean
    # From East Africa to Indonesia
    indian_poly = Polygon(
        [
            (44.0, 35.0),  # Red Sea/Persian Gulf
            (20.0, 14.0),  # East Africa
            (28.0, -81.0),  # Southern Ocean (west)
            (150.0, -81.0),  # Southern Ocean (east)
            (142.0, -27.0),  # East Australia
            (120.0, -9.0),  # Timor Sea
            (112.0, -7.8),  # Indonesia
            (104.0, -6.0),  # Java
            (100.0, 1.0),  # Malaysia/Sumatra
            (96.0, 16.0),  # Bay of Bengal
            (96.0, 35.0),  # Arabian Sea
            (44.0, 35.0),  # Close loop
        ]
    )

    # Validate polygons
    logger.debug("Validating polygons...")
    for poly_name, poly in [
        ("Atlantic", atlantic_poly),
        ("Pacific_East", pacific_east),
        ("Pacific_West", pacific_west),
        ("Indian", indian_poly),
    ]:
        if not poly.is_valid:
            logger.warning("%s polygon is INVALID!", poly_name)
        else:
            logger.debug("  %s: valid (area=%.2f)", poly_name, poly.area)

    # Build masks by checking each ocean point
    logger.debug("Classifying ocean points into basins...")
    for j in range(navlon.shape[0]):
        for i in range(navlon.shape[1]):
            if tmask[j, i] == 1:  # only ocean cells
                lon = navlon[j, i]
                lat = navlat[j, i]
                point = Point(lon, lat)

                # Use consistent contains() method for all basins
                if atlantic_poly.contains(point):
                    atlmsk[j, i] = 1
                elif pacific_poly.contains(point):  # Check Pacific (MultiPolygon)
                    pacmsk[j, i] = 1
                elif indian_poly.contains(point):
                    indmsk[j, i] = 1
                # If none match, point remains unassigned (0)

    ds = basin_masks(tmask, atlmsk, pacmsk, indmsk, navlon, navlat)
    log_statistics(ds, tmask)
    write_subbasins(ds, tgt_dir)


def basin_masks(
    tmask: np.ndarray,
    atlmsk: np.ndarray,
    pacmsk: np.ndarray,
    indmsk: np.ndarray,
    navlon: np.ndarray,
    navlat: np.ndarray,
) -> xr.Dataset:
    """The dataset of ``subbasins.nc``: the three basin masks, the Indo-Pacific and the global mask.

    Parameters
    ----------
    tmask : numpy.ndarray
        Surface ocean mask (y, x), 1 for ocean.
    atlmsk, pacmsk, indmsk : numpy.ndarray
        Atlantic, Pacific and Indian masks (y, x) of integers, 1 in the basin.
    navlon, navlat : numpy.ndarray
        Longitude and latitude of the T points (y, x).

    Returns
    -------
    xarray.Dataset
        ``atlmsk``, ``pacmsk``, ``indmsk``, ``indpacmsk`` and ``glomsk`` on ``(y, x)``, with ``navlon`` and
        ``navlat`` as coordinates.
    """
    indpacmsk = ((pacmsk == 1) | (indmsk == 1)).astype(int)
    glomsk = np.zeros_like(tmask, dtype=int)
    glomsk[tmask == 1] = 1

    # Create output dataset
    ds = xr.Dataset(
        data_vars={
            "atlmsk": (("y", "x"), atlmsk),
            "pacmsk": (("y", "x"), pacmsk),
            "indmsk": (("y", "x"), indmsk),
            "indpacmsk": (("y", "x"), indpacmsk),
            "glomsk": (("y", "x"), glomsk),
        },
        coords={"navlon": (("y", "x"), navlon), "navlat": (("y", "x"), navlat)},
    )

    # Add metadata
    ds["atlmsk"].attrs = {"long_name": "Atlantic Ocean mask", "units": "1"}
    ds["pacmsk"].attrs = {"long_name": "Pacific Ocean mask", "units": "1"}
    ds["indmsk"].attrs = {"long_name": "Indian Ocean mask", "units": "1"}
    ds["indpacmsk"].attrs = {"long_name": "Indo-Pacific Ocean mask", "units": "1"}
    ds["glomsk"].attrs = {"long_name": "Global ocean mask", "units": "1"}
    return ds


def log_statistics(ds: xr.Dataset, tmask: np.ndarray) -> None:
    """Log the number of ocean points of each basin of ``ds`` and of the unassigned ones."""
    ocean = np.sum(tmask)
    logger.info("Basin statistics:")
    for var, label in (("atlmsk", "Atlantic"), ("pacmsk", "Pacific"), ("indmsk", "Indian")):
        points = int(ds[var].sum())
        logger.info("  %s points: %d (%.1f%%)", label, points, 100 * points / ocean)
    unassigned = ocean - int(ds["atlmsk"].sum() + ds["pacmsk"].sum() + ds["indmsk"].sum())
    logger.info("  Unassigned points: %d (%.1f%%)", unassigned, 100 * unassigned / ocean)


def cut_edges(
    lon: np.ndarray, lat: np.ndarray, edges: tuple[np.ndarray, np.ndarray], cuts: dict[str, list]
) -> np.ndarray:
    """Which side edges of the grid cross a cut line.

    An edge is the segment between the T points of two cells that share a side, drawn the short way round in
    longitude; it is cut when it touches any cut line, or the line shifted by 360 degrees east or west.

    Parameters
    ----------
    lon, lat : numpy.ndarray
        Longitude and latitude of the T points (y, x).
    edges : tuple of numpy.ndarray
        Pairs of flat cell indices that share a side (:func:`.geography.side_edges`).
    cuts : dict of str to list
        Name -> polyline ``[(lon, lat), ...]``.

    Returns
    -------
    numpy.ndarray
        Boolean, one value per edge.
    """
    a, b = edges
    flat_lon, flat_lat = lon.ravel(), lat.ravel()
    east = flat_lon[a] + (flat_lon[b] - flat_lon[a] + 180.0) % 360.0 - 180.0
    segments = shapely.linestrings(
        np.stack([np.stack([flat_lon[a], flat_lat[a]], -1), np.stack([east, flat_lat[b]], -1)], axis=1)
    )
    cut = np.zeros(a.size, dtype=bool)
    for line in cuts.values():
        for shift in (-360.0, 0.0, 360.0):
            cut |= shapely.intersects(segments, shapely.LineString([(x + shift, y) for x, y in line]))
    return cut


def fill_basins(
    ocean: np.ndarray,
    lon: np.ndarray,
    lat: np.ndarray,
    seeds: dict[str, tuple[float, float]],
    cuts: dict[str, list],
    jperio: int = NORTH_FOLD,
) -> dict[str, np.ndarray]:
    """Basins of an ocean mask, each filled from a seed point across no cut line.

    Two ocean cells are connected when they share a side (as in the geography rules) and the segment between
    their T points crosses no cut line. Each basin is the water body of the ocean cell nearest to its seed. A water
    body without a seed (a cell cut off by a diagonal line, a sea behind a cut) joins the basin it touches across
    the cuts if there is exactly one; one that touches two basins or none (the Eocene Arctic, cut from the Atlantic
    and from the Indian Ocean) is in no basin.

    Parameters
    ----------
    ocean : numpy.ndarray
        Boolean ocean mask (y, x).
    lon, lat : numpy.ndarray
        Longitude and latitude of the T points (y, x).
    seeds : dict of str to tuple of float
        Basin -> ``(lon, lat)`` of a point in it.
    cuts : dict of str to list
        Gateway -> polyline ``[(lon, lat), ...]`` across it, from land to land.
    jperio : int, optional
        North fold of the grid (default: the target grid of the domain pipeline).

    Returns
    -------
    dict of str to numpy.ndarray
        Basin -> boolean mask (y, x); the masks do not overlap.

    Raises
    ------
    ValueError
        If two seeds lie in the same water body: a gateway between them has no cut line.
    """
    edges = side_edges(ocean.shape, jperio)
    cut = cut_edges(lon, lat, edges, cuts)
    a, b = edges
    bodies = label_bodies(ocean, (a[~cut], b[~cut]))

    body_basin = {}
    for basin, (x, y) in seeds.items():
        distance = np.where(ocean, (lon - x) ** 2 + (lat - y) ** 2, np.inf)
        body = int(bodies.flat[distance.argmin()])
        if body in body_basin:
            raise ValueError(
                f"Basins {body_basin[body]} and {basin} are one water body: a gateway between them has no cut line"
            )
        body_basin[body] = basin

    # water bodies without a seed: the basins each one touches across a cut
    flat = bodies.ravel()
    touching: dict[int, set[str]] = {}
    ocean_edge = cut & ocean.ravel()[a] & ocean.ravel()[b]
    for p, q in zip(flat[a[ocean_edge]], flat[b[ocean_edge]]):
        for body, other in ((p, q), (q, p)):
            if body not in body_basin and other in body_basin:
                touching.setdefault(int(body), set()).add(body_basin[other])
    for body in sorted(set(np.unique(flat[flat >= 0]).tolist()) - set(body_basin)):
        basins = touching.get(body, set())
        cells = int((flat == body).sum())
        if len(basins) == 1:
            body_basin[body] = basins.pop()
            logger.debug("Water body of %d cells joins the %s basin", cells, body_basin[body])
        else:
            logger.info(
                "Water body of %d cells is in no basin (touches: %s)", cells, ", ".join(sorted(basins)) or "none"
            )

    return {basin: np.isin(bodies, [body for body, name in body_basin.items() if name == basin]) for basin in seeds}


def write_subbasins(ds: xr.Dataset, tgt_dir: str) -> None:
    """Write the masks to ``tgt_dir/subbasins.nc``."""
    os.makedirs(tgt_dir, exist_ok=True)
    output_path = os.path.join(tgt_dir, "subbasins.nc")
    ds.to_netcdf(output_path)
    logger.debug("Written subbasin masks to %s", output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate ocean subbasin masks for NEMO simulations")

    parser.add_argument(
        "--src_dir", type=str, required=True, help="Path to source directory containing mesh_mask_{name}.nc"
    )
    parser.add_argument("--tgt_dir", type=str, required=True, help="Path to target directory for output subbasins.nc")
    parser.add_argument("--name", type=str, required=True, help="Bathymetry name (identifies mesh_mask_{name}.nc)")
    parser.add_argument(
        "--global-only", action="store_true", help="Write the global mask only (no regional basin masks)"
    )
    parser.add_argument(
        "--basins",
        type=json.loads,
        help='basins filled from seeds, as JSON: {"seeds": {basin: [lon, lat]}, "cuts": {gateway: [[lon, lat], ...]}}',
    )
    parser.add_argument("--log-level", type=str, default="INFO", help="Log level (DEBUG, INFO, WARNING, ...)")

    args = parser.parse_args()
    setup_logger(args.log_level)

    generate_subbasin_masks(args.src_dir, args.tgt_dir, args.name, regional=not args.global_only, basins=args.basins)
