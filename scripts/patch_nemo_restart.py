#!/usr/bin/env python3
"""Patch a NEMO ocean restart for a domain whose bathymetry got deeper in some cells.

Usage::

    python scripts/patch_nemo_restart.py OLD_DOMAIN_CFG NEW_DOMAIN_CFG RESTART_IN RESTART_OUT

A restart written on the old domain has no water in the levels that only the new domain has (for example the cells
that data version v2.1 deepens behind Gibraltar and Bab-el-Mandeb, or the overflow sills that v2.2 deepens: v2.1 to
v2.2). With partial steps, the old bottom cell of a deepened column can also get thicker (v2.2: 591 -> 600 m), with
or without new levels below it. The script copies the restart and changes these cells, and nothing else:

- temperature, salinity, density and the vertical mixing fields (``MEAN_FIELDS``) get the mean of the side
  neighbours that have water at that level, as the bathymetry rule of v2.1 does for the depth. Cells are filled
  outwards from the old water, so a deepened cell next to another deepened cell gets its value in a later pass; a
  cell with no neighbour at its level takes the value of the level above it;
- the reference state of the heat and salt budget diagnostics (``e3t_ini``, ``tmask_ini``, ``hc_loc_ini``,
  ``sc_loc_ini``) is made consistent with the new water, so the diagnostics do not see it as a drift; on a cell that
  only got thicker, ``e3t_ini``, ``hc_loc_ini`` and ``sc_loc_ini`` are scaled by the ratio of the new to the old
  ``e3t_0`` (same temperature and salinity, more water). Its tracers stay as they are;
- velocities on the new cell faces stay at zero, as on land.

The land-sea mask at the surface must be the same in both domains, so the sea-ice restart and the coupler restarts
need no change. A cell that is water in the old domain and land in the new one, or thinner, is an error: this script
only adds water. The east-west period is used to find neighbours; the north fold is not (no neighbour across it).

The restart must be a single global file (not one file per processor) on the grid of the two domains.
"""

import argparse
import logging
import os
import shutil
import sys
from pathlib import Path

import netCDF4
import numpy as np

logger = logging.getLogger("patch_nemo_restart")

# Fields filled with the mean of the wet side neighbours: tracers (before and now), density, and the turbulent
# kinetic energy, mixing coefficients and dissipation length of the vertical mixing scheme
MEAN_FIELDS = ("tb", "tn", "sb", "sn", "rhop", "en", "avt_k", "avm_k", "dissl")
# Reference state of the heat and salt budget diagnostics (NEMO diahsb): thickness, mask, heat and salt content
BUDGET_FIELDS = ("e3t_ini", "tmask_ini", "hc_loc_ini", "sc_loc_ini")


def wet_levels(bottom_level: np.ndarray, levels: int) -> np.ndarray:
    """Mask ``(level, y, x)`` of the cells with water: the first ``bottom_level`` levels of each column."""
    return np.arange(levels)[:, None, None] < bottom_level[None]


def read_domain(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Number of wet levels ``(y, x)`` and reference thickness ``e3t_0`` ``(level, y, x)`` of a ``domain_cfg.nc``."""
    with netCDF4.Dataset(path) as ds:
        bottom_level = np.ma.filled(np.squeeze(ds["bottom_level"][:]), 0).astype(int)
        thickness = np.ma.filled(np.squeeze(ds["e3t_0"][:]), 0.0)
    return bottom_level, thickness


def new_water(old_levels: np.ndarray, new_levels: np.ndarray, levels: int) -> np.ndarray:
    """Mask ``(level, y, x)`` of the cells that have water only in the new domain.

    Raises
    ------
    ValueError
        If the grids differ, the surface mask changes, or a cell loses water.
    """
    if old_levels.shape != new_levels.shape:
        raise ValueError(f"The domains are on different grids: {old_levels.shape} and {new_levels.shape}")
    if ((old_levels > 0) != (new_levels > 0)).any():
        cells = np.argwhere((old_levels > 0) != (new_levels > 0))
        raise ValueError(
            f"The land-sea mask differs in {len(cells)} columns (first (j, i): {tuple(map(int, cells[0]))}): the sea-ice and "
            "coupler restarts would need a patch too, which this script does not do"
        )
    lost = new_levels < old_levels
    if lost.any():
        cells = np.argwhere(lost)
        raise ValueError(
            f"{len(cells)} columns are shallower in the new domain (first (j, i): {tuple(map(int, cells[0]))}): this script "
            "only adds water"
        )
    return wet_levels(new_levels, levels) & ~wet_levels(old_levels, levels)


# Thicknesses (m) closer than this are the same: DOMAINcfg builds round them differently
THICKNESS_TOLERANCE = 1e-6


def thicker_cells(
    old_levels: np.ndarray, new_levels: np.ndarray, old_thickness: np.ndarray, new_thickness: np.ndarray
) -> np.ndarray:
    """Mask ``(level, y, x)`` of the cells that have water in both domains and are thicker in the new one (the old
    bottom cell of a deepened column, with partial steps).

    Raises
    ------
    ValueError
        If a cell with water in both domains is thinner in the new one.
    """
    both = wet_levels(old_levels, len(old_thickness)) & wet_levels(new_levels, len(new_thickness))
    change = np.where(both, new_thickness - old_thickness, 0.0)
    if (change < -THICKNESS_TOLERANCE).any():
        level, j, i = (int(v) for v in np.argwhere(change < -THICKNESS_TOLERANCE)[0])
        raise ValueError(
            f"Cell (level, j, i) = {(level, j, i)} is thinner in the new domain ({old_thickness[level, j, i]:.2f} -> "
            f"{new_thickness[level, j, i]:.2f} m): this script only adds water"
        )
    return change > THICKNESS_TOLERANCE


def fill_from_neighbours(field: np.ndarray, known: np.ndarray, new: np.ndarray) -> np.ndarray:
    """Fill the ``new`` cells of ``field`` ``(level, y, x)`` with the mean of their side neighbours that are known.

    Parameters
    ----------
    field : numpy.ndarray
        The field; its values on ``known`` cells are used.
    known : numpy.ndarray of bool
        Cells with a valid value (the water of the old domain).
    new : numpy.ndarray of bool
        Cells to fill.

    Returns
    -------
    numpy.ndarray
        A copy of ``field`` with the ``new`` cells filled; all other cells unchanged.
    """
    field, known, todo = field.copy(), known.copy(), new.copy()
    while todo.any():
        total = np.zeros(field.shape)
        count = np.zeros(field.shape, dtype=int)
        for shifted_field, shifted_known in _side_neighbours(np.where(known, field, 0.0), known):
            total += shifted_field
            count += shifted_known
        ready = todo & (count > 0)
        if ready.any():
            field[ready] = total[ready] / count[ready]
        else:
            # no neighbour at this level: the level above, starting from the shallowest such cell
            level, j, i = (index[0] for index in np.nonzero(todo))
            if level == 0 or not known[level - 1, j, i]:
                raise ValueError(f"Cell (level, j, i) = {(level, j, i)} has no water beside it or above it")
            field[level, j, i] = field[level - 1, j, i]
            ready = np.zeros_like(todo)
            ready[level, j, i] = True
        known |= ready
        todo &= ~ready
    return field


def _side_neighbours(field: np.ndarray, known: np.ndarray):
    """The field and its mask shifted from the east, west, north and south (east-west periodic)."""
    for shift in (1, -1):
        yield np.roll(field, shift, axis=2), np.roll(known, shift, axis=2)
    for source, target in ((slice(1, None), slice(None, -1)), (slice(None, -1), slice(1, None))):
        shifted_field, shifted_known = np.zeros_like(field), np.zeros_like(known)
        shifted_field[:, target], shifted_known[:, target] = field[:, source], known[:, source]
        yield shifted_field, shifted_known


def patch_restart(old_domain: Path, new_domain: Path, restart_in: Path, restart_out: Path) -> int:
    """Write ``restart_out``: ``restart_in`` with the water that only the new domain has. Returns the cells filled.

    Raises
    ------
    ValueError
        If the domains or the restart do not fit (see :func:`new_water`), or a field to fill is missing.
    """
    old_levels, old_thickness = read_domain(old_domain)
    new_levels, thickness = read_domain(new_domain)
    with netCDF4.Dataset(restart_in) as ds:
        shape = ds["tn"].shape[1:]
        missing = [name for name in MEAN_FIELDS if name not in ds.variables]
    if missing:
        raise ValueError(f"{restart_in}: no variable {', '.join(missing)}")
    if shape[1:] != old_levels.shape:
        raise ValueError(f"{restart_in} is on another grid than the domains: {shape[1:]} and {old_levels.shape}")
    new = new_water(old_levels, new_levels, shape[0])
    thicker = thicker_cells(old_levels, new_levels, old_thickness, thickness)
    old = wet_levels(old_levels, shape[0])
    columns = np.argwhere((new | thicker).any(axis=0))
    logger.info(
        "%d cells have water only in the new domain, %d are thicker, in %d columns",
        int(new.sum()),
        int(thicker.sum()),
        len(columns),
    )
    old_depth = (old_thickness * old).sum(axis=0)
    new_depth = (thickness * wet_levels(new_levels, shape[0])).sum(axis=0)
    for j, i in columns:
        logger.info(
            "  column (j, i) = (%d, %d): %d -> %d levels, %.1f -> %.1f m",
            j,
            i,
            old_levels[j, i],
            new_levels[j, i],
            old_depth[j, i],
            new_depth[j, i],
        )

    temporary = restart_out.with_name(restart_out.name + ".tmp")
    shutil.copyfile(restart_in, temporary)
    try:
        with netCDF4.Dataset(temporary, "r+") as ds:
            ds.set_auto_maskandscale(False)  # raw values in and out: only the new cells may change
            for name in MEAN_FIELDS:
                values = ds[name][0]
                ds[name][0] = np.where(new, fill_from_neighbours(values, old, new), values)
            if all(name in ds.variables for name in (*BUDGET_FIELDS, "ssh_ini")):
                depth = (thickness * wet_levels(new_levels, shape[0])).sum(axis=0)
                stretch = 1.0 + ds["ssh_ini"][0] / np.where(depth > 0, depth, 1.0)
                reference = {"e3t_ini": thickness * stretch[None], "tmask_ini": np.ones(shape)}
                reference["hc_loc_ini"] = reference["e3t_ini"] * ds["tn"][0]
                reference["sc_loc_ini"] = reference["e3t_ini"] * ds["sn"][0]
                for name, values in reference.items():
                    ds[name][0] = np.where(new, values, ds[name][0])
                # a thicker cell holds more water of the same temperature and salinity
                ratio = np.where(thicker, thickness / np.where(thicker, old_thickness, 1.0), 1.0)
                for name in ("e3t_ini", "hc_loc_ini", "sc_loc_ini"):
                    ds[name][0] = np.where(thicker, ds[name][0] * ratio, ds[name][0])
            ds.history = (
                f"{getattr(ds, 'history', '')}\npatch_nemo_restart.py: {int(new.sum())} cells that have water only "
                f"in the new domain ({new_domain.name}) filled from their side neighbours, {int(thicker.sum())} "
                "thicker cells in the budget reference"
            ).strip()
        os.replace(temporary, restart_out)
    finally:
        if temporary.exists():
            temporary.unlink()
    return int(new.sum())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fill the cells of a NEMO restart that only a deeper domain has.")
    parser.add_argument("old_domain", type=Path, help="domain_cfg.nc the restart was written on")
    parser.add_argument("new_domain", type=Path, help="domain_cfg.nc the run continues on")
    parser.add_argument("restart_in", type=Path, help="NEMO ocean restart (one global file)")
    parser.add_argument("restart_out", type=Path, help="patched restart to write; it must not exist")
    parser.add_argument("-l", "--loglevel", default="INFO", help="logging level (default: INFO)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=args.loglevel.upper(), format="%(message)s")

    for path in (args.old_domain, args.new_domain, args.restart_in):
        if not path.is_file():
            parser.error(f"not a file: {path}")
    if args.restart_out.exists():
        parser.error(f"{args.restart_out} exists already: choose another name, the input is never overwritten")
    try:
        cells = patch_restart(args.old_domain, args.new_domain, args.restart_in, args.restart_out)
    except ValueError as error:
        logger.error("%s", error)
        return 1
    logger.info("%s written, %d cells filled", args.restart_out, cells)
    return 0


if __name__ == "__main__":
    sys.exit(main())
