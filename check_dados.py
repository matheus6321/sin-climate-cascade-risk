import xarray as xr
from pathlib import Path

DIR = Path("data/processed/cmip6")

for fname in [
    "CanESM5_tas_historical.nc", "CanESM5_tas_ssp585.nc",
    "CanESM5_pr_historical.nc",  "CanESM5_pr_ssp585.nc",
]:
    p = DIR / fname
    print("=" * 70)
    print(fname, "| existe:", p.exists())
    if not p.exists():
        continue
    ds = xr.open_dataset(p)
    var = "tas" if "tas" in ds else "pr"
    print("  dims     :", dict(ds.sizes))
    print("  data_vars:", list(ds.data_vars))
    print("  coords   :", list(ds.coords))
    print("  time[0]  :", ds.time.values[0], "| time[-1]:", ds.time.values[-1])
    print("  lat range:", float(ds.lat.min()), "->", float(ds.lat.max()))
    print("  lon range:", float(ds.lon.min()), "->", float(ds.lon.max()))
    print(f"  {var} min/max/mean:", float(ds[var].min()), float(ds[var].max()), float(ds[var].mean()))
    print(f"  {var} units:", ds[var].attrs.get("units"))
    ds.close()