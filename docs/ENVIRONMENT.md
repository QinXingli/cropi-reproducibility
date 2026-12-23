# Environment notes

Python 3.10 or newer is recommended. All analysis scripts read paths and statistical parameters from the YAML configuration. No system GDAL installation is required when rasterio wheels provide their own GDAL/PROJ runtime.

For a centrally managed rasterio installation, set PROJ_DATA to that environment's `rasterio/proj_data` directory before starting Python. Do not inherit a PROJ_DATA path from a different environment. Example only:

```bash
export PROJ_DATA=/path/to/python/site-packages/rasterio/proj_data
python run_all.py --config run_workspace/config.yaml
```

The exact package versions used for the release verification are recorded in `requirements-tested.txt`.
