#!/usr/bin/env python3
"""Build a NEMO initial state on the WOA grid from the smoothed global zonal mean of a present-day restart.

Usage::

    python scripts/zonal_initial_state.py RESTART [RESTART ...] PRESENT_DOMAIN_CFG WOA_FILE OUTPUT [--sigma 5]

The Eocene ocean can start from a state that is not the present day but looks like it: the temperature and salinity of
a present-day run, averaged along latitude circles over the global ocean. Its file is a copy of the WOA initial state
(``woa13-levitus-L31.nc``: same 1-degree grid, levels, 12 records, variables and attributes), so EC-Earth reads it
with the same interpolation weights; only ``thetao`` and ``so`` change. It depends on latitude and depth only, so it
needs nothing of the Eocene geography.

1. Zonal mean. Each ocean cell of the restart (``tn``: conservative temperature, ``sn``: absolute salinity, as the
   WOA file) is put in the 1-degree latitude band of the WOA row its T point falls in, weighted by its volume
   (``e1t * e2t * e3t_0`` of the domain the restart was written on).
2. Smoothing. The weighted sums and the volumes of each band are smoothed along latitude with a Gaussian of
   ``--sigma`` degrees (default 5, cut at 3 sigma), and their ratio is the smoothed zonal mean: a band with little
   water counts little.
3. Gaps. Bands beyond the southernmost and the northernmost water of a level get no smoothed value: levels below the
   deepest water of a band take the level above, then bands with no water (around the poles) take the nearest band
   with water.
4. Every point of the WOA grid, land included (WOA is filled over land), gets the mean of its row. The two periods
   share the vertical grid (the vertical grid rule of AGENTS.md), so level k of the restart is level k of the WOA
   file.

All 12 records of the file get the same state. The restart is one global file, or the files of all the processors of
one restart (``EXP_<step>_restart_<nnnn>.nc``, put together from their ``DOMAIN_position_first``: the land-only
processors that NEMO leaves out stay land), on the grid of the present-day domain.
"""

import argparse
import logging
import shutil
import sys
from pathlib import Path

import netCDF4
import numpy as np
import xarray as xr

from ecefast.core.io import atomic_write

logger = logging.getLogger("zonal_initial_state")

# width of the Gaussian smoothing along latitude (degrees) and where it is cut (in widths)
DEFAULT_SIGMA = 5.0
TRUNCATE = 3.0
# restart variable -> variable of the WOA file
FIELDS = {"tn": "thetao", "sn": "so"}


def read_restart(files: list[Path]) -> dict[str, np.ndarray]:
    """``tn`` and ``sn`` ``(level, y, x)`` of a restart: one global file, or the files of all its processors.

    Parameters
    ----------
    files : list of Path
        A global restart, or the restart file of each processor (any order).

    Returns
    -------
    dict of str to numpy.ndarray
        The fields of ``FIELDS`` on the global grid; 0 in the land-only processors that have no file.

    Raises
    ------
    ValueError
        If the files of processors are not those of one restart (another global grid or number of processors, a
        processor twice or missing).
    """
    fields: dict[str, np.ndarray] = {}
    seen: set[int] = set()
    total = None
    for path in files:
        with netCDF4.Dataset(path) as ds:
            ds.set_auto_mask(False)
            values = {name: ds[name][0] for name in FIELDS}
            if len(files) == 1:
                return values
            size = tuple(int(n) for n in ds.DOMAIN_size_global)  # (x, y)
            first = [int(n) - 1 for n in ds.DOMAIN_position_first]
            number, number_total = int(ds.DOMAIN_number), int(ds.DOMAIN_number_total)
        if total is None:
            total, global_size = number_total, size
        if (number_total, size) != (total, global_size):
            raise ValueError(f"{path}: not a processor file of the same restart as {files[0]}")
        if number in seen:
            raise ValueError(f"{path}: processor {number} given twice")
        seen.add(number)
        for name, value in values.items():
            out = fields.setdefault(name, np.zeros((value.shape[0], size[1], size[0])))
            out[:, first[1] : first[1] + value.shape[1], first[0] : first[0] + value.shape[2]] = value
    if len(seen) != total:
        raise ValueError(f"{len(seen)} processor files given, the restart has {total}")
    return fields


def band_edges(lat: np.ndarray) -> np.ndarray:
    """Edges of the latitude bands around the row latitudes ``lat`` (ascending): midpoints, and the poles."""
    return np.concatenate([[-90.0], (lat[1:] + lat[:-1]) / 2, [90.0]])


def band_sums(field: np.ndarray, weight: np.ndarray, band: np.ndarray, bands: int) -> tuple[np.ndarray, np.ndarray]:
    """Weighted sum of ``field`` and sum of ``weight`` in each latitude band, per level.

    Parameters
    ----------
    field, weight : numpy.ndarray
        ``(level, y, x)``; ``weight`` is 0 on land.
    band : numpy.ndarray
        Band index of each column ``(y, x)``.
    bands : int
        Number of bands.

    Returns
    -------
    tuple of numpy.ndarray
        Sums ``(level, bands)`` of ``weight * field`` and of ``weight``.
    """
    levels = field.shape[0]
    sums, volumes = np.zeros((levels, bands)), np.zeros((levels, bands))
    flat = band.ravel()
    for k in range(levels):
        w = weight[k].ravel()
        sums[k] = np.bincount(flat, weights=w * np.where(w > 0, field[k].ravel(), 0.0), minlength=bands)
        volumes[k] = np.bincount(flat, weights=w, minlength=bands)
    return sums, volumes


def smooth(values: np.ndarray, lat: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian smoothing of ``values`` ``(level, band)`` along the band latitudes ``lat``; ``sigma`` 0: none."""
    if sigma == 0:
        return values
    distance = lat[:, None] - lat[None, :]
    kernel = np.where(np.abs(distance) <= TRUNCATE * sigma, np.exp(-0.5 * (distance / sigma) ** 2), 0.0)
    return values @ kernel.T


def zonal_mean(sums: np.ndarray, volumes: np.ndarray, lat: np.ndarray, sigma: float) -> np.ndarray:
    """Smoothed zonal mean ``(level, band)``: smoothed sums over smoothed volumes.

    A level has a value between its southernmost and its northernmost band with water: the bands of the 1-degree grid
    between two rows of a coarser ocean grid get the smoothed value. Beyond them (around the poles) it is NaN, and
    :func:`fill_gaps` takes the nearest band: a smoothed value there would be a one-sided mean, warmer than the coast
    around Antarctica.
    """
    smoothed_volumes = smooth(volumes, lat, sigma)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(smoothed_volumes > 0, smooth(sums, lat, sigma) / smoothed_volumes, np.nan)
    index = np.arange(lat.size)
    for k, wet in enumerate(volumes > 0):
        if wet.any():
            mean[k, (index < index[wet][0]) | (index > index[wet][-1])] = np.nan
    return mean


def fill_gaps(profile: np.ndarray) -> np.ndarray:
    """Fill the gaps of a zonal mean ``(level, band)``: the level above, then the nearest band with water.

    Raises
    ------
    ValueError
        If the profile has no water at all.
    """
    out = profile.copy()
    for k in range(1, out.shape[0]):
        gap = np.isnan(out[k])
        out[k, gap] = out[k - 1, gap]
    wet = ~np.isnan(out[0])
    if not wet.any():
        raise ValueError("The restart has no ocean cell")
    index = np.arange(out.shape[1])
    nearest = np.abs(index[:, None] - index[wet][None, :]).argmin(axis=1)
    return out[:, index[wet][nearest]]


def build_initial_state(
    restart: list[Path], domain: Path, woa_file: Path, output: Path, sigma: float = DEFAULT_SIGMA
) -> dict[str, np.ndarray]:
    """Write an initial state on the WOA grid from the smoothed global zonal mean of a present-day restart.

    Parameters
    ----------
    restart : list of Path
        NEMO ocean restart of a present-day run: one global file, or the files of all its processors.
    domain : Path
        ``domain_cfg.nc`` the restart was written on.
    woa_file : Path
        WOA initial state (``woa13-levitus-L31.nc``): the grid and format of the output.
    output : Path
        File to write; it must not exist.
    sigma : float
        Width of the Gaussian smoothing along latitude (degrees); 0: none.

    Returns
    -------
    dict of str to numpy.ndarray
        ``thetao`` and ``so`` zonal means ``(level, row)`` of the WOA grid, as written in every record and column.

    Raises
    ------
    FileExistsError
        If ``output`` exists.
    ValueError
        If the grids or the numbers of levels do not match.
    """
    if output.exists():
        raise FileExistsError(f"{output} exists: remove it or choose another name")
    if sigma < 0:
        raise ValueError(f"sigma must be >= 0, got {sigma}")

    with xr.open_dataset(domain) as ds:
        bottom = ds["bottom_level"].squeeze().values.astype(int)
        thickness = ds["e3t_0"].squeeze().values
        area = (ds["e1t"] * ds["e2t"]).squeeze().values
        lat_t = ds["gphit"].squeeze().values
    levels = thickness.shape[0]
    wet = np.arange(levels)[:, None, None] < bottom[None]
    volume = np.where(wet, thickness * area[None], 0.0)

    with xr.open_dataset(woa_file) as woa:
        lat2d, woa_levels = woa["lat"].values, woa.sizes["z"]
    lat = lat2d[:, 0]
    if not np.allclose(lat2d, lat[:, None]) or not np.all(np.diff(lat) > 0):
        raise ValueError(f"{woa_file}: the rows are not latitude circles in ascending order")
    if woa_levels != levels:
        raise ValueError(f"{woa_file}: {woa_levels} levels, the domain {levels}")
    band = np.clip(np.searchsorted(band_edges(lat), lat_t, side="right") - 1, 0, lat.size - 1)

    fields = read_restart(restart)
    if fields["tn"].shape != thickness.shape:
        raise ValueError(f"{restart[0]}: grid {fields['tn'].shape}, the domain {thickness.shape}")

    profiles = {}
    for name, var in FIELDS.items():
        profiles[var] = fill_gaps(zonal_mean(*band_sums(fields[name], volume, band, lat.size), lat, sigma))
        logger.info("%s: %.3f to %.3f", var, profiles[var].min(), profiles[var].max())

    # a copy of the WOA file with new values: names, order, dtypes, fill values, attributes and encoding stay
    with atomic_write(output) as tmp:
        shutil.copyfile(woa_file, tmp)
        with netCDF4.Dataset(tmp, "a") as ds:
            for var, profile in profiles.items():
                state = np.broadcast_to(profile[:, :, None], ds[var].shape[1:])
                for record in range(ds[var].shape[0]):
                    ds[var][record] = state
            history = getattr(ds, "history", "")
            ds.history = (
                f"{history}\nzonal_initial_state.py: thetao and so from the global zonal mean of {restart[0].name} "
                f"(Gaussian smoothing {sigma} deg in latitude)"
            ).lstrip("\n")
    logger.info("Written %s", output)
    return profiles


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="NEMO initial state on the WOA grid from the smoothed global zonal mean of a present-day restart."
    )
    parser.add_argument(
        "restart",
        type=Path,
        nargs="+",
        help="NEMO ocean restart of a present-day run: one global file, or the files of all its processors",
    )
    parser.add_argument("domain", type=Path, help="domain_cfg.nc the restart was written on")
    parser.add_argument("woa_file", type=Path, help="WOA initial state, e.g. woa13-levitus-L31.nc: grid and format")
    parser.add_argument("output", type=Path, help="initial state to write; it must not exist")
    parser.add_argument(
        "--sigma",
        type=float,
        default=DEFAULT_SIGMA,
        help=f"Gaussian smoothing in latitude, degrees (default {DEFAULT_SIGMA})",
    )
    parser.add_argument("-l", "--loglevel", default="INFO", help="logging level (default: INFO)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=args.loglevel.upper(), format="%(levelname)s %(message)s")
    try:
        build_initial_state(args.restart, args.domain, args.woa_file, args.output, args.sigma)
    except (FileExistsError, ValueError) as error:
        logger.error("%s", error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
