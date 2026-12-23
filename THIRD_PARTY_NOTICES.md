# Third-party data notices

This package redistributes original and derived products built from the following
third-party sources. Each source remains subject to its own licence; the notices
below state the attribution and access conditions. Study-derived original data
are released under CC BY 4.0 only where the underlying rights permit. FAO-derived
components retain their non-commercial/share-alike conditions, and HFID v1.1.1
is redistributed under CC BY 4.0 with the required citations (see DATA_LICENSE).

## 1. FAO Global Agro-Ecological Zones (GAEZ v4)

- Used for: agro-ecological zone boundaries and the zone raster
  (`data/zones/gaez_analysis_zones.*`, `data/zones/gaez_map_zones.*`,
  `data/zones/gaez_zone_raster.tif`). The analysis zones are a derived
  cropland-weighted GAEZ partition (492 zones, 479 with paired data).
- Source: FAO GAEZ v4 portal, https://gaez.fao.org/
- Citation: Fischer, G. et al. Global Agro-Ecological Zones v4 — Model
  Documentation. FAO (2021). doi:10.4060/cb4744en
- Licence: FAO GAEZ data are distributed under CC BY-NC-SA 3.0 IGO
  (https://creativecommons.org/licenses/by-nc-sa/3.0/igo/). The derived zone
  layers here inherit the non-commercial, share-alike conditions.

## 2. FAO GAUL administrative boundaries (2015)

- Used for: country and province boundaries and code rasters
  (`data/zones/country_boundaries.*`, `province_boundaries.*`,
  `country_raster.tif`, `province_raster.tif`).
- Source: FAO Global Administrative Unit Layers (GAUL), https://www.fao.org/geonetwork/
- Licence: FAO GAUL is distributed for non-commercial use with attribution;
  commercial reuse requires permission from FAO. The rasterized code layers
  are derived products for this study.

## 3. GGCP10 gridded crop production (extended 2000–2022)

- Used for: `data/ggcp10_production/`, `data/ggcp10_harvested_area/`,
  `data/production_weighting_snapshots/`.
- The published GGCP10 dataset covers 2010–2020:
  Qin, X. et al. Global Gridded Crop Production Dataset at 10 km Resolution
  from 2010 to 2020. Scientific Data 11, 1377 (2024).
- This package includes the extended 2000–2022 production and harvested-area
  layers assembled for this study, using the same methodology as the published
  dataset. The extension is a derived product of this work, released under
  CC BY 4.0; cite the Scientific Data paper above when using it.

## 4. ERA5-Land reanalysis

- Used for: `data/climate/era5land_gaez_monthly_*.csv` (monthly temperature and
  precipitation aggregated to GAEZ zones, 1984–2025).
- Source: ECMWF ERA5-Land monthly aggregated, accessed via Google Earth Engine
  (`ECMWF/ERA5_LAND/MONTHLY_AGGR`).
- Citation: Muñoz-Sabater, J. et al. ERA5-Land: a state-of-the-art global
  reanalysis dataset for land applications. Earth Syst. Sci. Data 13,
  4349–4383 (2021).
- Licence: Copernicus licence (free use with attribution); the zone-aggregated
  tables here are derived products.

## 5. Harmonized Food Insecurity Dataset (HFID)

- Used for: `data/hfid/hfid_v1.csv` (HFID_hv1, country-year aggregation in the
  food-insecurity comparison).
- Source: Machefer, M. et al. Harmonized Food Insecurity Dataset (HFID): data
  and code. Zenodo https://doi.org/10.5281/zenodo.15017473 (2025), version
  v1.1.1. Dataset paper: Machefer, M. et al. A monthly sub-national Harmonized
  Food Insecurity Dataset for comprehensive analysis and predictive modeling.
  Sci Data 12, 741 (2025). doi:10.1038/s41597-025-05034-4
- Licence: CC BY 4.0 (Zenodo record). The table consolidates IPC/CH, FEWS NET,
  and WFP FCS/rCSI indicators; cite the dataset paper when using it.
  Administrative names follow GADM; GADM geometries themselves are NOT
  redistributed here (GADM licence prohibits redistribution).

## 6. Natural Earth land polygons

- Used for: `data/zones/natural_earth_land.*` (1:110m land, figure basemaps).
- Source: https://www.naturalearthdata.com/
- Licence: public domain (CC0).

## 7. Cropland mask

- Used for: `data/zones/cropland_mask.tif` (binary cropland mask, 2020, on the
  10 km analysis grid; defines the valid agricultural pixel domain).
- Source: the CropWatch global 30 m cropland mask (CropWatch system, in-house
  product), resampled to the 10 km analysis grid. This is the same cropland
  mask used in the GGCP10 harvested-area calculation (Qin et al., Sci Data 11,
  1377, 2024). As an in-house product of the authors' team, it is released with
  this package under CC BY 4.0; no third-party restriction applies.
