"""Self-test of scripts/zonal_initial_state.py on tiny synthetic files.

The present-day grid is a regular 10-degree grid (2 levels, 18 rows, 36 columns), the WOA grid a regular 20-degree grid
with 2 records: each WOA latitude band holds two present-day rows.
"""

import sys
from pathlib import Path

import netCDF4
import numpy as np
import pytest
import xarray as xr

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
import zonal_initial_state as zonal  # noqa: E402

pytestmark = pytest.mark.unit

LON = np.arange(-175.0, 180.0, 10.0)
LAT = np.arange(-85.0, 90.0, 10.0)
WOA_LON = np.arange(-170.0, 180.0, 20.0)
WOA_LAT = np.arange(-80.0, 90.0, 20.0)
FILL = np.float32(9.96921e36)
# volume-weighted mean of the west (10 degC, twice the area) and the east (20 degC)
WEST_EAST = (2 * 10.0 + 20.0) / 3


def write_inputs(tmp_path: Path) -> dict[str, Path]:
    """Restart (west of 0 E 10 degC / 35 g/kg, east 20 degC / 34 g/kg, plus latitude / 10; second level 1 degC
    colder), domain (west cells twice as large; the 85 N row land, one level in the rows south of 70 S) and WOA."""
    lon, lat = np.meshgrid(LON, LAT)
    temperature = np.where(lon < 0, 10.0, 20.0) + lat / 10
    salinity = np.where(lon < 0, 35.0, 34.0)
    paths = {name: tmp_path / f"{name}.nc" for name in ("restart", "domain", "woa")}
    xr.Dataset(
        {
            "tn": (("time_counter", "nav_lev", "y", "x"), np.stack([temperature, temperature - 1.0])[None]),
            "sn": (("time_counter", "nav_lev", "y", "x"), np.stack([salinity, salinity])[None]),
        }
    ).to_netcdf(paths["restart"])
    bottom = np.full(lon.shape, 2)
    bottom[lat < -70] = 1
    bottom[lat > 80] = 0
    ones = np.ones(lon.shape)
    xr.Dataset(
        {
            "bottom_level": (("t", "y", "x"), bottom[None]),
            "e3t_0": (("t", "z", "y", "x"), np.stack([ones * 10.0, ones * 20.0])[None]),
            "e1t": (("t", "y", "x"), np.where(lon < 0, 2.0, 1.0)[None]),
            "e2t": (("t", "y", "x"), ones[None]),
            "gphit": (("t", "y", "x"), lat[None]),
        }
    ).to_netcdf(paths["domain"])
    woa_lon, woa_lat = np.meshgrid(WOA_LON, WOA_LAT)
    with netCDF4.Dataset(paths["woa"], "w") as ds:
        ds.history = "WOA"
        for dim, size in (("time_counter", None), ("z", 2), ("y", WOA_LAT.size), ("x", WOA_LON.size)):
            ds.createDimension(dim, size)
        ds.createVariable("time_counter", "f4", ("time_counter",))[:] = [1.0, 2.0]
        for var, units in (("thetao", "degC"), ("so", "g/Kg")):
            v = ds.createVariable(var, "f4", ("time_counter", "z", "y", "x"), fill_value=FILL)
            v.units = units
            v.missing_value = FILL
            v[:] = 0.0
        ds.createVariable("lon", "f8", ("y", "x"))[:] = woa_lon
        ds.createVariable("lat", "f8", ("y", "x"))[:] = woa_lat
    return paths


def run(paths: dict[str, Path], tmp_path: Path, sigma: float = 0.0) -> Path:
    output = tmp_path / "out.nc"
    zonal.build_initial_state([paths["restart"]], paths["domain"], paths["woa"], output, sigma=sigma)
    return output


def test_volume_weighted_zonal_mean_in_every_column_and_record(tmp_path: Path) -> None:
    output = run(write_inputs(tmp_path), tmp_path)
    with xr.open_dataset(output) as ds:
        thetao, so = ds["thetao"].values, ds["so"].values
    expected = WEST_EAST + WOA_LAT / 10
    expected[-1] = WEST_EAST + 7.5  # 80 N: only the 75 N row has water
    for record in range(2):
        np.testing.assert_allclose(thetao[record, 0], np.broadcast_to(expected[:, None], thetao.shape[2:]), rtol=1e-6)
        np.testing.assert_allclose(so[record, 1], (2 * 35.0 + 34.0) / 3, rtol=1e-6)
    np.testing.assert_allclose(thetao[0, 1, 1:-1, 0], expected[1:-1] - 1.0, rtol=1e-6)
    np.testing.assert_allclose(thetao[0, 1, 0, 0], expected[0], rtol=1e-6)  # 80 S: no second level, the level above


def test_smoothing_keeps_a_field_without_latitude_dependence(tmp_path: Path) -> None:
    output = run(write_inputs(tmp_path), tmp_path, sigma=15.0)
    with xr.open_dataset(output) as ds:
        np.testing.assert_allclose(ds["so"].values, (2 * 35.0 + 34.0) / 3, rtol=1e-6)
        surface = ds["thetao"].values[0, 0, :, 0]
    assert np.all(np.diff(surface) > 0)  # still warmer to the north
    assert surface[0] > WEST_EAST - 8.0 and surface[-1] < WEST_EAST + 7.5  # pulled towards the middle


def test_format_of_the_woa_file_kept(tmp_path: Path) -> None:
    paths = write_inputs(tmp_path)
    output = run(paths, tmp_path)
    with netCDF4.Dataset(paths["woa"]) as woa, netCDF4.Dataset(output) as out:
        assert list(out.variables) == list(woa.variables)
        for var in woa.variables:
            assert out[var].dtype == woa[var].dtype and out[var].dimensions == woa[var].dimensions
            assert {k: str(v) for k, v in out[var].__dict__.items()} == {
                k: str(v) for k, v in woa[var].__dict__.items()
            }
        assert out.history.startswith("WOA\nzonal_initial_state.py: thetao and so from the global zonal mean")


def test_existing_output_is_refused(tmp_path: Path) -> None:
    paths = write_inputs(tmp_path)
    output = run(paths, tmp_path)
    with pytest.raises(FileExistsError):
        run(paths, tmp_path)
    assert zonal.main([str(paths[k]) for k in ("restart", "domain", "woa")] + [str(output)]) == 1


def test_zonal_mean_is_volume_weighted_and_smoothed() -> None:
    """Smoothing combines the sums and the volumes of the bands: a band with little water counts little; a band
    without water between two with water gets the smoothed value, one beyond the last band with water none."""
    lat = np.array([0.0, 1.0, 2.0, 3.0])
    sums = np.array([[0.0, 10.0, 0.0, 300.0]])  # one level: nothing, 1 m3 at 10 degC, nothing, 10 m3 at 30 degC
    volumes = np.array([[0.0, 1.0, 0.0, 10.0]])
    np.testing.assert_allclose(zonal.zonal_mean(sums, volumes, lat, 0.0), [[np.nan, 10.0, np.nan, 30.0]])
    smoothed = zonal.zonal_mean(sums, volumes, lat, 1.0)
    assert np.isnan(smoothed[0, 0])  # beyond the water
    assert 20.0 < smoothed[0, 1] < smoothed[0, 2] < smoothed[0, 3] < 30.0  # pulled towards the band with more water


def test_fill_gaps_level_above_then_nearest_band() -> None:
    profile = np.array([[np.nan, 1.0, 2.0, np.nan], [np.nan, 3.0, np.nan, np.nan]])
    np.testing.assert_allclose(zonal.fill_gaps(profile), [[1.0, 1.0, 2.0, 2.0], [3.0, 3.0, 2.0, 2.0]])
    with pytest.raises(ValueError, match="no ocean cell"):
        zonal.fill_gaps(np.full((1, 2), np.nan))


def write_tiles(restart: Path, tmp_path: Path, skip: int | None = None) -> list[Path]:
    """Split a global restart into 2 x 3 processor files with the DOMAIN attributes of NEMO; ``skip``: leave one out."""
    with xr.open_dataset(restart) as ds:
        fields = {name: ds[name].values for name in zonal.FIELDS}
    ny, nx = fields["tn"].shape[-2:]
    files = []
    for number, (j0, i0) in enumerate((j, i) for j in (0, ny // 2) for i in (0, nx // 3, 2 * nx // 3)):
        if number == skip:
            continue
        j1, i1 = j0 + ny // 2, i0 + nx // 3
        path = tmp_path / f"EXP_00000010_restart_{number:04d}.nc"
        with netCDF4.Dataset(path, "w") as ds:
            for dim, size in (("time_counter", None), ("nav_lev", 2), ("y", j1 - j0), ("x", i1 - i0)):
                ds.createDimension(dim, size)
            for name, value in fields.items():
                ds.createVariable(name, "f8", ("time_counter", "nav_lev", "y", "x"))[:] = value[:, :, j0:j1, i0:i1]
            ds.DOMAIN_number_total = 6
            ds.DOMAIN_number = number
            ds.DOMAIN_size_global = [nx, ny]
            ds.DOMAIN_position_first = [i0 + 1, j0 + 1]
        files.append(path)
    return files[::-1]  # any order


def test_restart_of_processors_is_put_together(tmp_path: Path) -> None:
    paths = write_inputs(tmp_path)
    whole = zonal.read_restart([paths["restart"]])
    tiles = zonal.read_restart(write_tiles(paths["restart"], tmp_path))
    for name in zonal.FIELDS:
        np.testing.assert_array_equal(tiles[name], whole[name])


def test_restart_with_a_processor_missing_is_refused(tmp_path: Path) -> None:
    paths = write_inputs(tmp_path)
    with pytest.raises(ValueError, match="5 processor files given, the restart has 6"):
        zonal.read_restart(write_tiles(paths["restart"], tmp_path, skip=2))
