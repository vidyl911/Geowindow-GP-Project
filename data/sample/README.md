# Sample data

Small pieces of free satellite products, for trying out GeoWindow. We cut out the area, converted it to EPSG:32632 and resampled it. The values were not changed in any other way.

| File | Source | Licence |
|---|---|---|
| `night_lights_milan.tif` | VIIRS monthly average for October 2024 (`npp_202410_ops`, `ecmcfg`, `avg_rade9`), from the [Light Every Night archive](https://registry.opendata.aws/wb-light-every-night/) | [CC BY 4.0](https://eogdata.mines.edu/files/EOG_products_CC_License.pdf) |
| `elevation_engadin.tif` | [Copernicus DEM GLO-30](https://dataspace.copernicus.eu/explore-data/data-collections/copernicus-contributing-missions/collections-description/COP-DEM), tile N46 E009 | [Copernicus DEM licence](https://documentation.dataspace.copernicus.eu/APIs/SentinelHub/Data/DEM/resources/license/License-COPDEM-30.pdf) |
| `snow_ice_engadin.tif` | [Sentinel-2 L2A](https://registry.opendata.aws/sentinel-2-l2a-cogs/), 5 April 2025, tile 32TNS, bands B03 and B11 | [Copernicus Sentinel licence](https://ads.atmosphere.copernicus.eu/licences/ec-sentinel) |

**Units:** brightness in nW/cm2/sr, elevation in metres, Sentinel-2 as surface reflectance x 10,000.

**NoData codes:** -9999 for brightness and elevation, 0 for Sentinel-2. These samples have no missing pixels.

## Required credits

- **Night lights:** This product was made utilizing VIIRS Nighttime Lights data produced by the Earth Observation Group, Payne Institute for Public Policy, Colorado School of Mines. Reference: C. D. Elvidge, K. Baugh, M. Zhizhin, F. C. Hsu, and T. Ghosh, "VIIRS night-time lights," International Journal of Remote Sensing, vol. 38, pp. 5860-5879, 2017.
- **Elevation:** produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved. The organisations in charge of the Copernicus programme by law or by delegation do not incur any liability for any use of the Copernicus WorldDEM-30.
- **Snow and ice:** contains modified Copernicus Sentinel data 2025.
