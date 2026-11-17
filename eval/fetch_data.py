"""Downloads the ERA5 data Monsoon uses from WeatherBench2's public bucket
(gs://weatherbench2, anonymous) into data/, as plain numpy files:

  data/wb64/YYYY.npy        6-hourly 64x32 fields, 1990-2020 (+ 2021-01-01..11), float32
                            [time, channel, lat, lon]; channels in data/wb64/channels.json
  data/wb64/static.npy      surface geopotential, land-sea mask (64x32)
  data/wb64/clim.npy        1990-2019 climatology of Z500 and T850 [dayofyear, hour/6, 2, lat, lon]
  data/wb240/verif.npy      Z500 and T850 at 1.5 degrees, 2020-01-01..2021-01-11, 6-hourly
  data/wb240/clim.npy       the same climatology at 1.5 degrees
  data/wb240/init_YYYYMMDD.npz   the full state at 1.5 degrees for the physics-based model's starts
  data/results/*.nc         WeatherBench2's published scores for 2020

    python eval/fetch_data.py [--part wb64|wb240|results] [--years 1990-2020]
"""

import argparse
import json
import os
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
BUCKET = "weatherbench2"
ERA64 = f"{BUCKET}/datasets/era5/1959-2023_01_10-6h-64x32_equiangular_conservative.zarr"
ERA240 = f"{BUCKET}/datasets/era5/1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr"
CLIM64 = f"{BUCKET}/datasets/era5-hourly-climatology/1990-2019_6h_64x32_equiangular_conservative.zarr"
CLIM240 = f"{BUCKET}/datasets/era5-hourly-climatology/1990-2019_6h_240x121_equiangular_with_poles_conservative.zarr"
LEVELS = [250, 500, 700, 850, 1000]
VARS3D = ["geopotential", "temperature", "u_component_of_wind", "v_component_of_wind", "specific_humidity"]
VARS2D = ["2m_temperature", "mean_sea_level_pressure", "10m_u_component_of_wind", "10m_v_component_of_wind"]
RESULTS = ["persistence", "climatology", "hres", "era5_forecast", "graphcast", "pangu", "keisler", "fuxi", "neuralgcm_hres"]


def fs():
    import gcsfs
    return gcsfs.GCSFileSystem(token="anon")


def open_zarr(path):
    import xarray as xr
    return xr.open_zarr(fs().get_mapper(path), chunks=None)


def channels():
    return [f"{v}_{l}" for v in VARS3D for l in LEVELS] + VARS2D


def wb64(years):
    out = os.path.join(DATA, "wb64")
    os.makedirs(out, exist_ok=True)
    ds = open_zarr(ERA64)
    json.dump({"channels": channels(), "lat": ds.latitude.values.tolist(), "lon": ds.longitude.values.tolist()},
              open(os.path.join(out, "channels.json"), "w"))
    if not os.path.exists(os.path.join(out, "static.npy")):
        st = np.stack([ds["geopotential_at_surface"].values.T, ds["land_sea_mask"].values.T]).astype(np.float32)
        np.save(os.path.join(out, "static.npy"), st)
    for y in years:
        f = os.path.join(out, f"{y}.npy")
        if os.path.exists(f):
            continue
        t0 = time.time()
        sel = slice(f"{y}-01-01", f"{y}-12-31T18") if y <= 2020 else slice("2021-01-01", "2021-01-11T18")
        sub = ds.sel(time=sel)
        parts = []
        for v in VARS3D:
            a = sub[v].sel(level=LEVELS).values  # time, level, lon, lat
            parts.append(a.transpose(0, 1, 3, 2))
        for v in VARS2D:
            parts.append(sub[v].values.transpose(0, 2, 1)[:, None])
        arr = np.concatenate(parts, axis=1).astype(np.float32)
        np.save(f + ".tmp.npy", arr)
        os.replace(f + ".tmp.npy", f)
        print(f"{y}: {arr.shape}, {arr.nbytes / 1e9:.2f} GB, {time.time() - t0:.0f} s", flush=True)


def clim(path, out):
    if os.path.exists(out):
        return
    c = open_zarr(path)
    z = c["geopotential"].sel(level=500).values  # hour, dayofyear, lon, lat
    t = c["temperature"].sel(level=850).values
    print("climatology dims", c["geopotential"].dims, flush=True)
    arr = np.stack([z, t], axis=2)  # hour, doy, 2, lon, lat
    arr = arr.transpose(1, 0, 2, 4, 3).astype(np.float32)  # doy, hour, 2, lat, lon
    np.save(out, arr)


def wb240():
    out = os.path.join(DATA, "wb240")
    os.makedirs(out, exist_ok=True)
    ds = open_zarr(ERA240)
    f = os.path.join(out, "verif.npy")
    if not os.path.exists(f):
        sub = ds.sel(time=slice("2020-01-01", "2021-01-11T18"))
        z = sub["geopotential"].sel(level=500).values.transpose(0, 2, 1)
        t = sub["temperature"].sel(level=850).values.transpose(0, 2, 1)
        np.save(f, np.stack([z, t], axis=1).astype(np.float32))
        json.dump({"start": "2020-01-01T00", "step_hours": 6, "lat": ds.latitude.values.tolist(), "lon": ds.longitude.values.tolist()},
                  open(os.path.join(out, "verif.json"), "w"))
    clim(CLIM240, os.path.join(out, "clim.npy"))
    clim(CLIM64, os.path.join(DATA, "wb64", "clim.npy"))
    # the physics-based model starts every 7 days at 00 UTC
    zs = ds["geopotential_at_surface"].values.T
    for d in np.arange(np.datetime64("2020-01-02"), np.datetime64("2020-12-31"), np.timedelta64(7, "D")):
        tag = str(d).replace("-", "")
        f = os.path.join(out, f"init_{tag}.npz")
        if os.path.exists(f):
            continue
        s = ds.sel(time=d)
        np.savez_compressed(
            f, level=ds.level.values, zs=zs,
            ps=s["surface_pressure"].values.T,
            **{k: s[v].values.transpose(0, 2, 1).astype(np.float32) for k, v in
               [("z", "geopotential"), ("t", "temperature"), ("u", "u_component_of_wind"), ("v", "v_component_of_wind"), ("q", "specific_humidity")]})
        print("init", tag, flush=True)


def results():
    out = os.path.join(DATA, "results")
    os.makedirs(out, exist_ok=True)
    f = fs()
    for name in RESULTS:
        for res in ["240x121", "64x32"]:
            src = f"{BUCKET}/benchmark_results/{name}_vs_era5_{res}_2020.nc"
            dst = os.path.join(out, os.path.basename(src))
            if not os.path.exists(dst) and f.exists(src):
                f.get(src, dst)
                print("got", os.path.basename(src), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["wb64", "wb240", "results", "all"], default="all")
    ap.add_argument("--years", default="1990-2021")
    a = ap.parse_args()
    y0, y1 = map(int, a.years.split("-"))
    if a.part in ("results", "all"):
        results()
    if a.part in ("wb240", "all"):
        wb240()
    if a.part in ("wb64", "all"):
        wb64(range(y0, y1 + 1))


if __name__ == "__main__":
    main()
