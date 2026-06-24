# Data Directory

Place your OceanSODA-ETHZ NetCDF file here.

## Expected file

- `OceanSODA_ETHZ_v2025.nc` (or update `NETCDF_PATH` in `config.py`)

## Data source

OceanSODA-ETHZ: A global gridded dataset of the surface ocean carbonate system
for seasonal to decadal studies of ocean acidification.

Download from:
https://www.ncei.noaa.gov/access/ocean-carbon-acidification-data-system/oceans/ndp_103/ndp103.html

## Required variables

The NetCDF file should contain:
- Coordinates: `time`, `lat`, `lon`
- Variables: pH, fCO2, DIC, TA, Omega_arag (variable names may vary; 
  update `VARIABLE_MAP` in `config.py` to match your file)
