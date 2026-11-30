"""Rule-based geography of a NEMO land-sea mask (data versions v2, v2.1 and v2.2).

The rules replace the hand-made strait corrections of v1. They act on a boolean ocean mask on a NEMO grid and
see two cells as connected only when they share a side: the velocity points of the C grid lie on the cell sides,
so water does not flow through a corner. The grid is periodic east-west, and its top row folds onto itself
(``jperio`` 4: T-point pivot, as PALEORCA2 and ORCA2; ``jperio`` 6: F-point pivot, as eORCA1).

:func:`apply_rules` runs them in this order:

1. :func:`open_corner_contacts`: two water bodies that touch only at a corner are joined (the cell opened is at
   the minimum depth in v2, as deep as the mean of the ocean cells beside it in v2.1);
2. :func:`remove_closed_seas`: water not connected to the main ocean becomes land;
3. :func:`remove_inlets`: one-cell-wide dead ends become land;
4. :func:`remove_isolated_islands`: one-cell islands with no land around them become ocean;
5. :func:`preserve_sills` (v2.2, straits listed by the bathymetry processor): a strait is not shallower on the
   target grid than on the source grid. It changes depths only, never the mask.

Corner contacts are opened before closed seas are removed: in a remapped mask, seas such as the Mediterranean or
the Baltic often touch the ocean only at a corner, and would otherwise be removed.

Straits with a fixed sill depth (:func:`open_sills`, :func:`check_sills`) are opened before the rules.

With a T-point pivot the top row holds every cell twice: ``(i, top)`` and ``(-i, top)`` are the same cell, and NEMO
(DOMAINcfg included) overwrites the right half of the row with the mirrored left half. :func:`apply_rules` makes the
row symmetric first (:func:`symmetrize_fold`, left half wins) and every rule changes both copies of a cell, so
DOMAINcfg finds nothing to change.
"""

import heapq
import logging
from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

logger = logging.getLogger(__name__)

# north-fold types of NEMO (namelist parameter jperio)
T_PIVOT, F_PIVOT = 4, 6

Edges = tuple[np.ndarray, np.ndarray]

# Rule 5: the ends of a strait route are the ocean cells nearest to its two points that are at least this deep (m),
# so the route starts in the open basin and not on a shelf cell next to the point ('wetmin' of the sill
# measurement of the v2.2 plan, sill.py)
ROUTE_END_MIN_DEPTH = 200.0
# Rule 5: at most this many cells are deepened per strait (the PALEORCA2 straits need two each)
MAX_SILL_STEPS = 20


@dataclass
class RulesReport:
    """What :func:`apply_rules` changed: cells as ``(j, i)`` indices."""

    opened_corners: list[tuple[int, int]] = field(default_factory=list)
    closed_seas: list[int] = field(default_factory=list)  # size in cells of each water body removed
    removed_inlets: int = 0
    removed_islands: list[tuple[int, int]] = field(default_factory=list)
    fold_cells: int = 0  # cells of the right half of the fold row changed to match the left half
    # rule 5: (strait, cell, depth before, depth after) of each cell deepened
    deepened_sills: list[tuple[str, tuple[int, int], float, float]] = field(default_factory=list)


def side_edges(shape: tuple[int, int], jperio: int) -> Edges:
    """Pairs of flat cell indices that share a side, with the east-west period and the north fold.

    Parameters
    ----------
    shape : tuple of int
        ``(ny, nx)`` of the grid, without halo.
    jperio : int
        North fold: 4 (T-point pivot) or 6 (F-point pivot).

    Returns
    -------
    tuple of numpy.ndarray
        Two arrays of the same length; ``a[k]`` and ``b[k]`` share a side.

    Raises
    ------
    ValueError
        If ``jperio`` is neither 4 nor 6.
    """
    ny, nx = shape
    idx = np.arange(ny * nx).reshape(shape)
    first = [idx.ravel(), idx[:-1].ravel()]
    second = [np.roll(idx, -1, axis=1).ravel(), idx[1:].ravel()]  # east neighbour (periodic), north neighbour
    i, top = np.arange(nx), ny - 1
    if jperio == T_PIVOT:
        # (i, top) is the same cell as (-i, top), and its northern neighbour is (-i, top - 1)
        first += [idx[top, i], idx[top, i]]
        second += [idx[top, (-i) % nx], idx[top - 1, (-i) % nx]]
    elif jperio == F_PIVOT:
        # the northern neighbour of (i, top) is (nx - 1 - i, top)
        first.append(idx[top, i])
        second.append(idx[top, nx - 1 - i])
    else:
        raise ValueError(f"North fold jperio={jperio} is not handled: use {T_PIVOT} (T-point) or {F_PIVOT} (F-point)")
    return np.concatenate(first), np.concatenate(second)


def label_bodies(cells: np.ndarray, edges: Edges) -> np.ndarray:
    """Label the connected groups of ``cells`` (side connectivity); -1 outside ``cells``."""
    flat = cells.ravel()
    a, b = edges
    keep = flat[a] & flat[b]
    graph = coo_matrix((np.ones(keep.sum()), (a[keep], b[keep])), shape=(flat.size, flat.size))
    _, labels = connected_components(graph, directed=False)
    return np.where(flat, labels, -1).reshape(cells.shape)


def side_neighbours(cells: np.ndarray, edges: Edges) -> np.ndarray:
    """Cells that share a side with any of ``cells`` (``cells`` themselves only if they touch each other)."""
    flat = cells.ravel()
    a, b = edges
    out = np.zeros(flat.size, dtype=bool)
    out[b[flat[a]]] = True
    out[a[flat[b]]] = True
    return out.reshape(cells.shape)


def one_cell_wide(ocean: np.ndarray, jperio: int) -> np.ndarray:
    """Ocean cells with land on both sides along one axis and ocean on at least one side of the other.

    The northern neighbour of the top row is taken across the north fold.
    """
    nx = ocean.shape[1]
    west, east = np.roll(ocean, 1, axis=1), np.roll(ocean, -1, axis=1)
    north = np.zeros_like(ocean)
    north[:-1] = ocean[1:]
    i = np.arange(nx)
    north[-1] = ocean[-2, (-i) % nx] if jperio == T_PIVOT else ocean[-1, nx - 1 - i]
    south = np.zeros_like(ocean)
    south[1:] = ocean[:-1]
    return ocean & ((~west & ~east & (north | south)) | (~north & ~south & (west | east)))


def fold_twin(cell: tuple[int, int], shape: tuple[int, int], jperio: int) -> tuple[int, int] | None:
    """The other copy of a top-row cell with a T-point pivot, ``(top, -i)``; None if the cell has no other copy."""
    ny, nx = shape
    j, i = cell
    if jperio != T_PIVOT or j != ny - 1 or (-i) % nx == i:
        return None
    return j, (-i) % nx


def _fold_halves(nx: int) -> tuple[np.ndarray, np.ndarray]:
    """Columns of the left half of a T-point fold row and of their copies in the right half (cells 0 and nx / 2
    are their own copy)."""
    left = np.arange(1, nx // 2 + (nx % 2))
    return left, (-left) % nx


def fold_nodes(shape: tuple[int, int], jperio: int) -> np.ndarray:
    """Flat index of each cell, the two copies of a top-row cell (T-point pivot) sharing the index of the left one.

    Cells with the same number are the same cell of the model, so a count of cells or of neighbours counts them once.
    """
    nodes = np.arange(shape[0] * shape[1]).reshape(shape)
    if jperio == T_PIVOT:
        left, right = _fold_halves(shape[1])
        nodes[-1, right] = nodes[-1, left]
    return nodes


def symmetrize_fold(ocean: np.ndarray, depth: np.ndarray, jperio: int) -> int:
    """Make the top row symmetric with a T-point pivot: the left half wins, as in NEMO. Changes the arrays in place.

    Returns
    -------
    int
        The number of cells of the right half that changed.
    """
    if jperio != T_PIVOT:
        return 0
    left, right = _fold_halves(ocean.shape[1])
    changed = int((ocean[-1, right] != ocean[-1, left]).sum())
    ocean[-1, right] = ocean[-1, left]
    depth[-1, right] = depth[-1, left]
    return changed


def check_fold(ocean: np.ndarray, jperio: int) -> None:
    """Raise ValueError if the two copies of a top-row cell differ (T-point pivot)."""
    if jperio == T_PIVOT:
        nx = ocean.shape[1]
        i = np.arange(nx)
        if (ocean[-1, i] != ocean[-1, (-i) % nx]).any():
            raise ValueError("The two copies of a cell of the north-fold row differ")


def set_cell(ocean: np.ndarray, depth: np.ndarray, cell: tuple[int, int], value: float, jperio: int) -> None:
    """Make ``cell`` ocean with depth ``value`` (land if ``value`` is 0), and its fold twin too."""
    for target in (cell, fold_twin(cell, ocean.shape, jperio)):
        if target is not None:
            ocean[target] = value > 0
            depth[target] = value


def is_only_link(ocean: np.ndarray, cells: np.ndarray, edges: Edges) -> bool:
    """Whether removing ``cells`` splits the water around them in two or more bodies."""
    bodies = label_bodies(ocean & ~cells, edges)
    around = side_neighbours(cells, edges) & ocean & ~cells
    return len(np.unique(bodies[around])) >= 2


def open_corner_contacts(
    ocean: np.ndarray,
    depth: np.ndarray,
    fraction: np.ndarray,
    minimum_depth: float,
    jperio: int,
    edges: Edges,
    deep_corners: bool = False,
) -> list[tuple[int, int]]:
    """Rule 1: join two water bodies that touch only at a corner. Changes ``ocean`` and ``depth`` in place.

    Where two ocean cells touch only at a corner (both cells between them are land) and belong to different water
    bodies, the land cell between them with the larger ocean fraction becomes ocean. A corner between cells of the
    same water body is left alone: opening it would only cut a land bridge, such as a peninsula. The water bodies
    are recomputed after each opening, so a corner joined meanwhile through another one stays closed. Corners
    across the north fold are not searched.

    The opened cell is ``minimum_depth`` deep (data version v2), or with ``deep_corners`` as deep as the mean of the
    ocean cells beside it (v2.1). At ``minimum_depth`` the cell is a sill of its own: the Mediterranean and the Red
    Sea of the present day were joined to the ocean through 30 m of water, behind their fixed sills. Water crosses
    a cell side down to the shallower of the two cells, so the mean never makes the passage deeper than the
    shallower neighbour.

    Returns
    -------
    list of tuple
        The cells opened.
    """
    ny, nx = ocean.shape
    labels = label_bodies(ocean, edges)
    opened = []
    for j in range(ny - 1):
        for i in range(nx):
            for di in (1, -1):
                i2 = (i + di) % nx
                a, b = (j, i2), (j + 1, i)  # the two cells that share a side with both (j, i) and (j + 1, i2)
                if not (ocean[j, i] and ocean[j + 1, i2]) or ocean[a] or ocean[b]:
                    continue
                if labels[j, i] == labels[j + 1, i2]:
                    continue
                cell = a if fraction[a] >= fraction[b] else b
                value = minimum_depth
                if deep_corners:
                    here = np.zeros_like(ocean)
                    here[cell] = True
                    value = max(float(depth[side_neighbours(here, edges) & ocean].mean()), minimum_depth)
                set_cell(ocean, depth, cell, value, jperio)
                labels = label_bodies(ocean, edges)
                opened.append(cell)
    return opened


def remove_closed_seas(ocean: np.ndarray, edges: Edges) -> list[int]:
    """Rule 2: water that is not connected to the largest water body becomes land. Changes ``ocean`` in place.

    Returns
    -------
    list of int
        The size in cells of each water body removed, largest first.
    """
    labels = label_bodies(ocean, edges)
    ids, counts = np.unique(labels[labels >= 0], return_counts=True)
    if ids.size < 2:
        return []
    main = ids[counts.argmax()]
    ocean &= labels == main
    return sorted((int(c) for i, c in zip(ids, counts) if i != main), reverse=True)


def remove_inlets(ocean: np.ndarray, jperio: int, edges: Edges, keep: np.ndarray | None = None) -> int:
    """Rule 3: one-cell-wide dead ends become land, in a single pass. Changes ``ocean`` in place.

    A dead end is a group of one-cell-wide cells (:func:`one_cell_wide`) that touches the rest of the ocean through
    a single cell. Only the dead ends of the mask as it is are removed: the cells that become dead ends afterwards
    stay, so a narrow sea behind a one-cell strait is not eaten away cell by cell. The two copies of a cell of a
    symmetric fold row are one-cell-wide together and share a side, so they are removed together.

    Parameters
    ----------
    keep : numpy.ndarray, optional
        Cells never removed (the straits with a fixed sill).

    Returns
    -------
    int
        The number of cells removed.
    """
    narrow = one_cell_wide(ocean, jperio)
    segments = label_bodies(narrow, edges)
    original = ocean.copy()
    removed = 0
    for s in np.unique(segments[segments >= 0]):
        cells = segments == s
        if keep is not None and (cells & keep).any():
            continue
        if (side_neighbours(cells, edges) & original & ~cells).sum() == 1:
            ocean &= ~cells
            removed += int(cells.sum())
    return removed


def remove_isolated_islands(ocean: np.ndarray, depth: np.ndarray) -> list[tuple[int, int]]:
    """Rule 4: a land cell with no land among its eight neighbours becomes ocean. Changes the arrays in place.

    The new ocean cell gets the mean depth of its neighbours. The first and last rows are not searched.

    Returns
    -------
    list of tuple
        The cells turned into ocean.
    """
    ny, nx = ocean.shape
    land = ~ocean
    islands = []
    for j in range(1, ny - 1):
        for i in range(nx):
            if not land[j, i]:
                continue
            cols = [(i - 1) % nx, i, (i + 1) % nx]
            if land[j - 1 : j + 2][:, cols].sum() == 1:
                neighbours = depth[j - 1 : j + 2][:, cols]
                depth[j, i] = neighbours[neighbours > 0].mean()
                ocean[j, i] = True
                islands.append((j, i))
    return islands


def nearest_cell(
    lon: np.ndarray, lat: np.ndarray, point: tuple[float, float], cells: np.ndarray | None = None
) -> tuple[int, int]:
    """The cell whose centre is nearest to ``point`` = ``(lon, lat)`` in degrees, among ``cells`` if given.

    Raises
    ------
    ValueError
        If ``cells`` is given and holds no cell.
    """
    lon0, lat0 = point
    dlon = (lon - lon0 + 180) % 360 - 180
    distance = np.hypot(dlon * np.cos(np.deg2rad(lat0)), lat - lat0)
    if cells is not None:
        if not cells.any():
            raise ValueError(f"no cell to choose from near {point}")
        distance = np.where(cells, distance, np.inf)
    j, i = np.unravel_index(np.argmin(distance), lon.shape)
    return int(j), int(i)


def open_sills(
    ocean: np.ndarray,
    depth: np.ndarray,
    lon: np.ndarray,
    lat: np.ndarray,
    sills: dict[str, tuple[float, float, float]],
    jperio: int,
) -> dict[str, tuple[int, int]]:
    """Give the cell nearest to each strait its sill depth, opening it if it is land. Changes the arrays in place.

    Parameters
    ----------
    lon, lat : numpy.ndarray
        Cell centres of the grid (degrees).
    sills : dict
        Strait name -> ``(lon, lat, sill depth in m)``.

    Returns
    -------
    dict
        Strait name -> its cell ``(j, i)``.
    """
    cells = {}
    for name, (lon0, lat0, sill) in sills.items():
        cell = nearest_cell(lon, lat, (lon0, lat0))
        logger.debug(
            "Sill %s: cell %s, %s, depth %.0f m -> %.0f m",
            name,
            cell,
            "ocean" if ocean[cell] else "land",
            depth[cell],
            sill,
        )
        set_cell(ocean, depth, cell, sill, jperio)
        cells[name] = cell
    return cells


def check_sills(
    ocean: np.ndarray, cells: dict[str, tuple[int, int]], edges: Edges, depth: np.ndarray | None = None
) -> None:
    """Check that each sill cell is ocean and the only link between two basins, so the sill depth controls the flow.

    With ``depth`` (data version v2.1) the sill must also be the shallowest point of its route: on each side, the
    water that is at least as deep as the sill and touches the sill cell must be the largest such part of that
    basin. It is not when the basin is reached only through a shallower cell, such as a corner cell opened at the
    minimum depth behind the sill.

    Raises
    ------
    ValueError
        If a sill cell is land, water can flow around it, or (with ``depth``) a shallower cell lies behind it.
    """
    for name, cell in cells.items():
        if not ocean[cell]:
            raise ValueError(f"Sill {name}: cell {cell} became land")
        here = np.zeros_like(ocean)
        here[cell] = True
        if not is_only_link(ocean, here, edges):
            raise ValueError(
                f"Sill {name}: cell {cell} is not the only link between two basins, so its sill depth does not "
                "control the flow: water flows around it (the strait is wider than one cell there, or a geography "
                "rule opened another path). Check the sill position against the bathymetry"
            )
        if depth is None:
            continue
        deep = ocean & (depth >= depth[cell]) & ~here
        basins = label_bodies(ocean & ~here, edges)
        beside = side_neighbours(here, edges) & ocean & ~here
        for basin in np.unique(basins[beside]):
            parts = label_bodies(deep & (basins == basin), edges)
            sizes = np.bincount(parts[parts >= 0])
            reached = np.unique(parts[beside & (parts >= 0)])
            if reached.size == 0 or sizes[reached].max() < sizes.max():
                raise ValueError(
                    f"Sill {name}: cell {cell} is {depth[cell]:.0f} m deep, but one of the basins it joins is "
                    "reached only through shallower water behind it, so the sill depth does not control the flow"
                )


def deepest_route(
    depth: np.ndarray,
    ocean: np.ndarray,
    start: tuple[int, int],
    end: tuple[int, int],
    allowed: np.ndarray,
    edges: Edges,
) -> tuple[float | None, tuple[tuple[int, int], tuple[int, int]] | None]:
    """The deepest connected route between two cells, and its bottleneck (widest-path search).

    Water moves between cells that share a side (``edges``); the depth of a side is the shallower of its two
    cells, as with partial steps, where the depth of a velocity point is the smaller of the two columns. The depth
    of a route is that of its shallowest side, and the route found is the one whose shallowest side is deepest.

    Parameters
    ----------
    depth : numpy.ndarray
        Depth (m, positive), 0 on land.
    ocean : numpy.ndarray of bool
        Ocean mask.
    start, end : tuple of int
        The two cells ``(j, i)``.
    allowed : numpy.ndarray of bool
        Cells the route may use (the box of a strait).
    edges : tuple of numpy.ndarray
        Side neighbours of the grid (:func:`side_edges`).

    Returns
    -------
    float or None
        Depth of the route (the sill), or None if no route joins the two cells.
    tuple or None
        The two cells of the shallowest side of the route: the one nearer to ``end`` first. If several sides are
        equally shallow, the one nearest to ``end``. None if there is no route.
    """
    shape = depth.shape
    usable = (ocean & allowed).ravel()
    d = depth.ravel().astype(np.float64)
    first, second = edges
    keep = usable[first] & usable[second]
    src = np.concatenate([first[keep], second[keep]])
    dst = np.concatenate([second[keep], first[keep]])
    order = np.argsort(src, kind="stable")
    src, dst = src[order], dst[order]
    pointer = np.searchsorted(src, np.arange(d.size + 1))

    a, b = np.ravel_multi_index(start, shape), np.ravel_multi_index(end, shape)
    if not (usable[a] and usable[b]):
        return None, None
    best = np.full(d.size, -np.inf)
    previous = np.full(d.size, -1)
    best[a] = d[a]
    heap = [(-d[a], a)]
    while heap:
        width, cell = heapq.heappop(heap)
        width = -width
        if cell == b:
            break
        if width < best[cell]:
            continue
        for k in range(pointer[cell], pointer[cell + 1]):
            other = dst[k]
            through = min(width, d[cell], d[other])
            if through > best[other]:
                best[other] = through
                previous[other] = cell
                heapq.heappush(heap, (-through, other))
    if best[b] == -np.inf:
        return None, None

    bottleneck, side = np.inf, None
    cell = b
    while previous[cell] >= 0:
        before = previous[cell]
        if min(d[cell], d[before]) < bottleneck:
            bottleneck = min(d[cell], d[before])
            side = (np.unravel_index(cell, shape), np.unravel_index(before, shape))
        cell = before
    side = tuple((int(j), int(i)) for j, i in side) if side is not None else None
    return float(best[b]), side


def strait_cells(lon: np.ndarray, lat: np.ndarray, strait: dict) -> np.ndarray:
    """Cells inside the box of a strait and outside its ``exclude`` boxes.

    Parameters
    ----------
    lon, lat : numpy.ndarray
        Cell centres (degrees; longitudes in any range).
    strait : dict
        ``box`` = ``(lon0, lon1, lat0, lat1)``, borders included, and optional ``exclude`` = list of boxes in the
        same form, borders not included. Longitudes from -180 to 180, ``lon0 <= lon1``.

    Returns
    -------
    numpy.ndarray of bool
        The cells a route of the strait may use.
    """
    lon = (lon + 180) % 360 - 180

    def inside(box: tuple[float, float, float, float], strict: bool) -> np.ndarray:
        lon0, lon1, lat0, lat1 = box
        if strict:
            return (lon > lon0) & (lon < lon1) & (lat > lat0) & (lat < lat1)
        return (lon >= lon0) & (lon <= lon1) & (lat >= lat0) & (lat <= lat1)

    cells = inside(strait["box"], strict=False)
    for box in strait.get("exclude", []):
        cells &= ~inside(box, strict=True)
    return cells


def route_ends(
    depth: np.ndarray, ocean: np.ndarray, lon: np.ndarray, lat: np.ndarray, strait: dict, allowed: np.ndarray
) -> tuple[tuple[int, int], tuple[int, int]]:
    """The two end cells of a strait route: the ocean cells of the box nearest to its points ``from`` and ``to``
    that are at least :data:`ROUTE_END_MIN_DEPTH` deep."""
    cells = ocean & allowed & (depth >= ROUTE_END_MIN_DEPTH)
    return nearest_cell(lon, lat, strait["from"], cells), nearest_cell(lon, lat, strait["to"], cells)


def preserve_sills(
    ocean: np.ndarray,
    depth: np.ndarray,
    lon: np.ndarray,
    lat: np.ndarray,
    source_ocean: np.ndarray,
    source_depth: np.ndarray,
    source_lon: np.ndarray,
    source_lat: np.ndarray,
    overflow_sills: dict[str, dict],
    edges: Edges,
    source_edges: Edges,
) -> list[tuple[str, tuple[int, int], float, float]]:
    """Rule 5: a listed strait is not shallower on the target grid than on the source grid. Changes ``depth`` in
    place, never ``ocean``.

    For each strait, the deepest route between its two points inside its box (:func:`deepest_route`) is found on
    the source grid: its depth is the source sill. Then, on the target grid, while the same route is shallower
    than the source sill, the shallower cell of its shallowest side is deepened to the source sill. This deepens the
    fewest cells that make the route as deep as the source; a strait that is already deep enough is left alone.

    The search uses the side neighbours of ``edges`` and ``source_edges``, with the east-west period and the north
    fold; a deepened cell on the fold row would not get its twin changed, but no listed strait reaches that row.

    Parameters
    ----------
    ocean, depth : numpy.ndarray
        Target mask and depth (m, positive, 0 on land), after rules 1-4.
    lon, lat : numpy.ndarray
        Target cell centres (degrees).
    source_ocean, source_depth, source_lon, source_lat : numpy.ndarray
        The same on the source grid.
    overflow_sills : dict
        Strait name -> ``{"from": (lon, lat), "to": (lon, lat), "box": (lon0, lon1, lat0, lat1), "exclude": [...]}``
        (``exclude`` optional): a point in each basin, and the boxes that confine the route (:func:`strait_cells`).
    edges, source_edges : tuple of numpy.ndarray
        Side neighbours of the target and source grids (:func:`side_edges`).

    Returns
    -------
    list of tuple
        ``(strait, cell, depth before, depth after)`` of each cell deepened.

    Raises
    ------
    ValueError
        Naming the strait, if a grid has no route between its points, or the target route is not as deep as the
        source after :data:`MAX_SILL_STEPS` cells.
    """
    deepened = []
    for name, strait in overflow_sills.items():
        allowed = strait_cells(source_lon, source_lat, strait)
        start, end = route_ends(source_depth, source_ocean, source_lon, source_lat, strait, allowed)
        source_sill, _ = deepest_route(source_depth, source_ocean, start, end, allowed, source_edges)
        if source_sill is None:
            raise ValueError(f"Strait {name}: no route between its points on the source grid")

        allowed = strait_cells(lon, lat, strait)
        start, end = route_ends(depth, ocean, lon, lat, strait, allowed)
        before = None
        for step in range(MAX_SILL_STEPS + 1):
            sill, side = deepest_route(depth, ocean, start, end, allowed, edges)
            if sill is None:
                raise ValueError(f"Strait {name}: no route between its points on the target grid")
            before = sill if before is None else before
            if sill >= source_sill:
                break
            if step == MAX_SILL_STEPS:
                raise ValueError(
                    f"Strait {name}: the target route is {sill:.0f} m deep after deepening {MAX_SILL_STEPS} cells, "
                    f"the source sill is {source_sill:.0f} m"
                )
            near_end, other = side
            cell = near_end if depth[near_end] <= depth[other] else other
            deepened.append((name, cell, float(depth[cell]), float(source_sill)))
            depth[cell] = source_sill
        cells = [f"{cell} {d0:.0f}->{d1:.0f} m" for strait_name, cell, d0, d1 in deepened if strait_name == name]
        logger.info(
            "Sill %s: source %.0f m, target %.0f m -> %.0f m; cells deepened: %s",
            name,
            source_sill,
            before,
            sill,
            ", ".join(cells) or "none",
        )
    return deepened


def apply_rules(
    ocean: np.ndarray,
    depth: np.ndarray,
    fraction: np.ndarray,
    minimum_depth: float,
    jperio: int,
    lon: np.ndarray | None = None,
    lat: np.ndarray | None = None,
    sills: dict[str, tuple[float, float, float]] | None = None,
    deep_corners: bool = False,
    overflow_sills: dict[str, dict] | None = None,
    source_ocean: np.ndarray | None = None,
    source_depth: np.ndarray | None = None,
    source_lon: np.ndarray | None = None,
    source_lat: np.ndarray | None = None,
    source_jperio: int = T_PIVOT,
) -> RulesReport:
    """Open the sills, then apply the rules in order. Changes ``ocean`` and ``depth`` in place.

    Parameters
    ----------
    ocean : numpy.ndarray of bool
        Ocean mask.
    depth : numpy.ndarray
        Depth (m, positive), 0 on land.
    fraction : numpy.ndarray
        Ocean fraction of each cell, used by rule 1 to pick the cell to open.
    minimum_depth : float
        Depth of the cells opened by rule 1 (m), and their smallest depth with ``deep_corners``.
    jperio : int
        North fold of the grid (4 or 6).
    lon, lat : numpy.ndarray, optional
        Cell centres, needed with ``sills``.
    sills : dict, optional
        Straits with a fixed sill depth, see :func:`open_sills`.
    deep_corners : bool
        Data version v2.1: the cells opened by rule 1 are as deep as the mean of the ocean cells beside them
        (:func:`open_corner_contacts`), and each sill must be the shallowest point of its route
        (:func:`check_sills`).
    overflow_sills : dict, optional
        Data version v2.2: straits that must be as deep as on the source grid (rule 5, :func:`preserve_sills`).
    source_ocean, source_depth, source_lon, source_lat : numpy.ndarray, optional
        The source bathymetry on its own grid (mask, depth in m with 0 on land, cell centres); needed, all of
        them, with ``overflow_sills``.
    source_jperio : int
        North fold of the source grid (4: ORCA2).

    Returns
    -------
    RulesReport
        What the rules changed.

    Raises
    ------
    ValueError
        If ``overflow_sills`` is given without the source fields, or a rule fails.
    """
    source = (source_ocean, source_depth, source_lon, source_lat)
    if overflow_sills and any(field is None for field in source):
        raise ValueError(
            "overflow_sills need the source bathymetry: source_ocean, source_depth, source_lon, source_lat"
        )
    edges = side_edges(ocean.shape, jperio)
    report = RulesReport()
    fraction = np.nan_to_num(fraction, nan=0.0)  # cells outside the source (e.g. south of ORCA2) have no fraction
    report.fold_cells = symmetrize_fold(ocean, depth, jperio)
    sill_cells = open_sills(ocean, depth, lon, lat, sills, jperio) if sills else {}
    keep = np.zeros_like(ocean)
    for cell in sill_cells.values():
        keep[cell] = True
        twin = fold_twin(cell, ocean.shape, jperio)
        if twin is not None:
            keep[twin] = True

    report.opened_corners = open_corner_contacts(ocean, depth, fraction, minimum_depth, jperio, edges, deep_corners)
    report.closed_seas = remove_closed_seas(ocean, edges)
    report.removed_inlets = remove_inlets(ocean, jperio, edges, keep=keep)
    report.removed_islands = remove_isolated_islands(ocean, depth)
    depth[~ocean] = 0.0
    if overflow_sills:
        source_edges = side_edges(source_ocean.shape, source_jperio)
        report.deepened_sills = preserve_sills(ocean, depth, lon, lat, *source, overflow_sills, edges, source_edges)
    check_fold(ocean, jperio)
    check_sills(ocean, sill_cells, edges, depth if deep_corners else None)
    return report
