"""
EoceneBathymetry: processor for the Herold et al. (2014) Eocene paleotopography.

Remaps a negative-elevation field (ocean where value < 0) to PALEORCA2 using
bilinear interpolation.  No strait corrections are applied.

EoceneBathymetryV2 (data version v2): conservative mask and depth, then the geography rules. EoceneBathymetryV22
(v2.2): the same domain, with Eocene ocean basins in ``subbasins.nc``. ``BATHYMETRIES`` gives the processor of each
data version.
"""

from ecefast.components.nemo.bathymetry import BathymetryProcessor


class EoceneBathymetry(BathymetryProcessor):
    """Processor for the Herold et al. (2014) Eocene paleotopography.

    - Source: ``{herold}/herold_etal_stddev_subgrid_etopo1_to_eocene_1x1.nc``, variable ``paleotopo``
      (negative-elevation convention: ocean < 0, land >= 0).
    - Remap: bilinear (``remapbil``) to the target T-grid.
    - Post: none (no strait corrections for a paleo geography).
    """

    name = "eocene"
    source_file = "{herold}/herold_etal_stddev_subgrid_etopo1_to_eocene_1x1.nc"
    variable = "paleotopo"
    rename_to = "bathy_metry"
    mask_type = "negative_elevation"
    remap_method = "remapbil"
    output_prefix = "HEROLD"
    # Global subbasin mask only: the present-day basin polygons do not fit Eocene geography (unassigned NE Pacific,
    # Pacific west of South America labelled Atlantic, cuts through open water in the Tethys and north of
    # Australia). Assessment and options: notebooks/analysis/eocene-subbasins.ipynb, PR #39, issue #16.
    regional_subbasins = False
    # No diadct transport sections: the section list of SECTIONS_DIADCT (list_sections.ascii_global) gives the
    # present-day straits and passages in lon/lat, which do not exist or lie elsewhere in the Eocene geography.
    transport_sections = False
    # setgrid is None — source file already carries a proper grid description


class EoceneBathymetryV2(EoceneBathymetry):
    """Processor for the Herold et al. (2014) Eocene paleotopography, data version v2.

    - Source: as :class:`EoceneBathymetry`.
    - Remap: conservative land-sea mask and ocean-mean depth, then the geography rules
      (:func:`ecefast.components.nemo.bathymetry.geography.apply_rules`). No sills.
    """

    remap_method = "remapcon"
    rule_based_geography = True


class EoceneBathymetryV21(EoceneBathymetryV2):
    """Processor for the Herold et al. (2014) Eocene paleotopography, data version v2.1.

    As :class:`EoceneBathymetryV2`, with corner cells as deep as the ocean beside them (``deep_corners``). The rules
    open no corner in this bathymetry, so the data is that of v2.
    """

    deep_corners = True


class EoceneBathymetryV22(EoceneBathymetryV21):
    """Processor for the Herold et al. (2014) Eocene paleotopography, data version v2.2.

    The domain of :class:`EoceneBathymetryV21`, with Atlantic, Pacific and Indian masks in ``subbasins.nc`` filled
    from seed points on the Eocene coastline (``basins``) instead of the global mask only.
    """

    regional_subbasins = True
    # Eocene ocean basins (fill_basins): a seed in the open ocean of each basin, and a cut line from land to land
    # across each gateway between two basins, in the lon/lat of the PALEORCA2 grid (paleo coordinates of Herold et al.,
    # 2014). The gateways are those of the v2.1 Eocene domain: a seaway shut by the domain does not need a cut, but
    # a cut through land does no harm. Each meridional cut lies halfway between two PALEORCA2 columns (2-degree
    # spacing at even longitudes), so that no T point sits on a line. The Arctic, nearly closed in the Eocene, is cut
    # from the Atlantic (Nordic Seas) and from the Tethys (Turgai Strait, through the West Siberian Sea) and is in
    # the global mask only, as most of the present-day Arctic.
    basins = {
        "seeds": {"atlantic": (-20.0, -20.0), "pacific": (-140.0, 0.0), "indian": (80.0, -30.0)},
        "cuts": {
            # Atlantic | Pacific: Drake Passage, from South America to the Antarctic Peninsula
            "drake": [(-63.0, -45.0), (-63.0, -90.0)],
            # Atlantic | Pacific: Central American Seaway, from South America to North America
            "central_american": [(-61.0, -5.0), (-89.0, 21.0)],
            # Atlantic | Indian: south of Africa to Antarctica
            "agulhas": [(21.0, -35.0), (21.0, -90.0)],
            # Atlantic | Indian: Tethys, from the north-east corner of Africa to Eurasia (as the present-day line
            # through the Red Sea: the Mediterranean is Atlantic)
            "tethys": [(35.0, 5.0), (37.0, 65.0)],
            # Indian | Pacific: Tasmanian Gateway, from Australia to Antarctica
            "tasman": [(151.0, -45.0), (151.0, -90.0)],
            # Indian | Pacific: between Asia and Australia
            "australasia": [(119.0, 8.0), (119.0, -45.0)],
            # Atlantic | Arctic: Nordic Seas, from Greenland to Scandinavia
            "nordic": [(-15.0, 62.0), (15.0, 62.0)],
            # Indian | Arctic: Turgai Strait, north of the Paratethys
            "turgai": [(40.0, 55.0), (75.0, 52.0)],
        },
    }


# the processor of each data version (data_version of the configuration)
# v2.2 changes the present-day domain only (overflow sills of the source): the Herold bathymetry is the source of the
# Eocene domain, so there is no finer source whose sills to keep, and the Eocene domain stays the one of v2.1. Only
# the Eocene subbasins.nc changes (EoceneBathymetryV22.basins)
BATHYMETRIES = {
    "v1": EoceneBathymetry,
    "v2": EoceneBathymetryV2,
    "v2.1": EoceneBathymetryV21,
    "v2.2": EoceneBathymetryV22,
}
