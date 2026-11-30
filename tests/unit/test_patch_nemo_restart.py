"""Self-test of scripts/patch_nemo_restart.py on a tiny synthetic domain and restart.

The grid is 3 levels x 3 rows x 4 columns. In the old domain the cell (j, i) = (1, 1) has one level, in the new one
three: two cells get water. The v2.2 cases add a partial bottom cell that gets thicker.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
import patch_nemo_restart as patch  # noqa: E402

pytestmark = pytest.mark.unit

THICKNESS = np.array([10.0, 20.0, 30.0])


def write_domain(path: Path, levels: np.ndarray, bottom: float | None = None) -> Path:
    """A domain with ``levels`` wet levels per column; ``bottom``: thickness of the last wet level of (1, 1)."""
    thickness = np.broadcast_to(THICKNESS[:, None, None], (3, *levels.shape)).copy()
    if bottom is not None:
        thickness[levels[1, 1] - 1, 1, 1] = bottom
    xr.Dataset(
        {"bottom_level": (("t", "y", "x"), levels[None]), "e3t_0": (("t", "z", "y", "x"), thickness[None])}
    ).to_netcdf(path)
    return path


def levels(corner: int) -> np.ndarray:
    """Wet levels per column: land in the first row, three levels elsewhere, ``corner`` levels at (1, 1)."""
    out = np.full((3, 4), 3)
    out[0] = 0
    out[1, 1] = corner
    return out


def write_restart(path: Path, wet: np.ndarray) -> Path:
    """A restart whose temperature is 10 + the column index, salinity 35 + the level, on the old water."""
    k, _, i = np.indices(wet.shape)
    fields = {
        "tn": np.where(wet, 10.0 + i, 0.0),
        "tb": np.where(wet, 10.0 + i, 0.0),
        "sn": np.where(wet, 35.0 + k, 0.0),
        "sb": np.where(wet, 35.0 + k, 0.0),
        "rhop": np.where(wet, 1026.0, 0.0),
        "en": np.where(wet, 1e-6, 0.0),
        "avt_k": np.where(wet, 1e-5, 0.0),
        "avm_k": np.where(wet, 1e-4, 0.0),
        "dissl": np.where(wet, 0.1, 0.0),
        "un": np.where(wet, 0.5, 0.0),
        "tmask_ini": wet.astype(float),
        "e3t_ini": np.where(wet, THICKNESS[:, None, None], 0.0),
        "hc_loc_ini": np.where(wet, 99.0, 0.0),
        "sc_loc_ini": np.where(wet, 99.0, 0.0),
    }
    ds = xr.Dataset({name: (("time_counter", "nav_lev", "y", "x"), values[None]) for name, values in fields.items()})
    ds["ssh_ini"] = (("time_counter", "y", "x"), np.zeros((1, *wet.shape[1:])))
    ds["kt"] = 42.0
    ds.to_netcdf(path, unlimited_dims=["time_counter"])
    return path


@pytest.fixture
def files(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    old = write_domain(tmp_path / "old.nc", levels(1))
    new = write_domain(tmp_path / "new.nc", levels(3))
    restart = write_restart(tmp_path / "restart.nc", patch.wet_levels(levels(1), 3))
    return old, new, restart, tmp_path / "patched.nc"


def test_new_cells_get_the_mean_of_their_wet_side_neighbours(files) -> None:
    old, new, restart, out = files
    assert patch.main([str(old), str(new), str(restart), str(out)]) == 0
    with xr.open_dataset(restart) as before, xr.open_dataset(out) as after:
        # (1, 1) at levels 1 and 2: neighbours west (i=0), east (i=2) and north (2, 1); land to the south
        np.testing.assert_allclose(after["tn"].values[0, 1:, 1, 1], (10.0 + 12.0 + 11.0) / 3)
        np.testing.assert_allclose(after["sn"].values[0, 1:, 1, 1], [36.0, 37.0])
        np.testing.assert_allclose(after["avt_k"].values[0, 1:, 1, 1], 1e-5)
        # velocities stay at zero on the new cell
        assert (after["un"].values[0, 1:, 1, 1] == 0).all()
        # the budget reference is consistent with the new water
        np.testing.assert_allclose(after["e3t_ini"].values[0, 1:, 1, 1], THICKNESS[1:])
        np.testing.assert_allclose(after["tmask_ini"].values[0, 1:, 1, 1], 1.0)
        np.testing.assert_allclose(after["hc_loc_ini"].values[0, 1:, 1, 1], THICKNESS[1:] * 11.0)
        np.testing.assert_allclose(after["sc_loc_ini"].values[0, 1:, 1, 1], THICKNESS[1:] * [36.0, 37.0])
        # nothing else changes
        new_cells = np.zeros((3, 3, 4), dtype=bool)
        new_cells[1:, 1, 1] = True
        assert list(before.data_vars) == list(after.data_vars)
        for name in before.data_vars:
            if before[name].ndim == 4:
                np.testing.assert_array_equal(before[name].values[0][~new_cells], after[name].values[0][~new_cells])
            else:
                np.testing.assert_array_equal(before[name].values, after[name].values)
        assert "patch_nemo_restart.py: 2 cells" in after.attrs["history"]
    assert not list(out.parent.glob("*.tmp"))


def test_fill_goes_outwards_and_falls_back_to_the_level_above() -> None:
    """Two new cells side by side at the bottom: the first is filled from old water, the second from the first."""
    known = np.zeros((2, 1, 4), dtype=bool)
    known[0] = True  # the surface level
    known[1, 0, 0] = True
    field = np.where(known, [[[1.0, 2.0, 3.0, 4.0]], [[8.0, 0.0, 0.0, 0.0]]], 0.0)
    new = np.zeros_like(known)
    new[1, 0, 1:3] = True
    filled = patch.fill_from_neighbours(field, known, new)
    np.testing.assert_allclose(filled[1, 0], [8.0, 8.0, 8.0, 0.0])
    # a new cell with no water beside it at its level: the level above
    alone = np.zeros_like(known)
    alone[1, 0, 2] = True
    np.testing.assert_allclose(patch.fill_from_neighbours(field, known & ~new, alone)[1, 0, 2], 3.0)


def test_neighbours_across_the_east_west_period() -> None:
    known = np.array([[[True, False, False, True]]])
    field = np.array([[[5.0, 0.0, 0.0, 0.0]]])
    new = np.array([[[False, False, False, False]]])
    new[0, 0, 3], known[0, 0, 3] = True, False
    assert patch.fill_from_neighbours(field, known, new)[0, 0, 3] == 5.0


def test_a_cell_that_loses_water_is_refused(files, caplog) -> None:
    old, new, restart, out = files
    assert patch.main([str(new), str(old), str(restart), str(out)]) == 1
    assert "only adds water" in caplog.text and not out.exists()


def test_a_change_of_the_land_sea_mask_is_refused(tmp_path: Path) -> None:
    opened = levels(3)
    opened[0, 2] = 1  # a land cell becomes water
    with pytest.raises(ValueError, match=r"land-sea mask differs in 1 columns \(first \(j, i\): \(0, 2\)\)"):
        patch.new_water(levels(3), opened, 3)


def test_the_input_is_never_overwritten(files) -> None:
    old, new, restart, _ = files
    with pytest.raises(SystemExit):
        patch.main([str(old), str(new), str(restart), str(restart)])


def test_v22_partial_cell_gets_thicker_and_a_level_is_added(tmp_path: Path) -> None:
    """v2.1 -> v2.2: the old bottom cell (level 1, 12 m of a 20 m level) becomes a full cell, and level 2 is added."""
    old = write_domain(tmp_path / "old.nc", levels(2), bottom=12.0)
    new = write_domain(tmp_path / "new.nc", levels(3))
    wet = patch.wet_levels(levels(2), 3)
    restart = write_restart(tmp_path / "restart.nc", wet)
    with xr.open_dataset(restart) as ds:  # the budget reference of the old run, with the 12 m cell
        ds = ds.load()
    ds["e3t_ini"].values[0, 1, 1, 1] = 12.0
    ds["hc_loc_ini"].values[0, 1, 1, 1] = 12.0 * 11.0
    ds.to_netcdf(restart)
    out = tmp_path / "patched.nc"
    assert patch.main([str(old), str(new), str(restart), str(out)]) == 0
    with xr.open_dataset(out) as after:
        # the thicker cell keeps its tracers, its budget reference is scaled by 20 / 12
        assert after["tn"].values[0, 1, 1, 1] == 11.0
        np.testing.assert_allclose(after["e3t_ini"].values[0, 1, 1, 1], 20.0)
        np.testing.assert_allclose(after["hc_loc_ini"].values[0, 1, 1, 1], 20.0 * 11.0)
        np.testing.assert_allclose(after["sc_loc_ini"].values[0, 1, 1, 1], 99.0 * 20.0 / 12.0)
        # the new level is filled from its neighbours
        np.testing.assert_allclose(after["tn"].values[0, 2, 1, 1], (10.0 + 12.0 + 11.0) / 3)
        np.testing.assert_allclose(after["e3t_ini"].values[0, 2, 1, 1], THICKNESS[2])
        assert "1 thicker cells" in after.attrs["history"]


def test_a_thinner_cell_is_refused(tmp_path: Path, caplog) -> None:
    old = write_domain(tmp_path / "old.nc", levels(2))
    new = write_domain(tmp_path / "new.nc", levels(2), bottom=12.0)
    restart = write_restart(tmp_path / "restart.nc", patch.wet_levels(levels(2), 3))
    assert patch.main([str(old), str(new), str(restart), str(tmp_path / "out.nc")]) == 1
    assert "thinner in the new domain" in caplog.text
