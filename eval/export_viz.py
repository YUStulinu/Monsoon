"""The fields the Go server shows on the globe, for one start (default
2020-07-02 00 UTC): ERA5, Monsoon (dynamics + physics) and its error, the
emulator; Z500, T850 and Monsoon's 12-hour precipitation; plus the 1.5-degree
land-sea mask for coastlines. Writes run/viz/catalog.json and *.f32 files
([lead][lat][lon], latitudes ascending from -90, longitudes from 0).

    python eval/export_viz.py [--start 20200702]
"""

import argparse
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "run", "viz")
LEADS = list(range(0, 241, 12))


def land_mask():
    f = os.path.join(ROOT, "data", "wb240", "land_sea_mask.npy")
    if not os.path.exists(f):
        import gcsfs
        import xarray as xr
        ds = xr.open_zarr(gcsfs.GCSFileSystem(token="anon").get_mapper(
            "weatherbench2/datasets/era5/1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr"), chunks=None)
        np.save(f, ds["land_sea_mask"].values.T.astype(np.float32))
    return np.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="20200702")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    t0 = np.datetime64(f"{a.start[:4]}-{a.start[4:6]}-{a.start[6:]}T00")
    k0 = int((t0 - np.datetime64("2020-01-01T00")) // np.timedelta64(6, "h"))
    truth = np.load(os.path.join(ROOT, "data", "wb240", "verif.npy"), mmap_mode="r")[k0 + np.array(LEADS) // 6]
    fields = []

    def add(fid, dataset, name, units, arr, lo, hi, palette):
        arr = np.ascontiguousarray(arr, dtype="<f4")
        arr.tofile(os.path.join(OUT, f"{fid}.f32"))
        nlat, nlon = arr.shape[1:]
        fields.append({"id": fid, "dataset": dataset, "name": name, "units": units, "file": f"{fid}.f32", "nlat": nlat, "nlon": nlon,
                       "leads_h": LEADS[:arr.shape[0]], "start": str(t0.astype("datetime64[m]")), "min": lo, "max": hi, "palette": palette,
                       "lat0": -90 if nlat == 121 else -87.1875, "dlat": 180 / (nlat - 1) if nlat == 121 else 5.625})

    g = 9.80665
    add("era5_z500", "ERA5", "Z500 (m)", "m", truth[:, 0] / g, 4900, 6000, "viridis")
    add("era5_t850", "ERA5", "T850 (K)", "K", truth[:, 1], 240, 305, "diverging")
    fc = os.path.join(ROOT, "run", "fc", "phys", f"{a.start}.bin")
    if os.path.exists(fc):
        m = np.fromfile(fc, np.float32).reshape(21, 3, 121, 240)
        add("monsoon_z500", "Monsoon", "Z500 (m)", "m", m[:, 0] / g, 4900, 6000, "viridis")
        add("monsoon_t850", "Monsoon", "T850 (K)", "K", m[:, 1], 240, 305, "diverging")
        add("monsoon_precip", "Monsoon", "precipitation, 12 h (mm)", "mm", m[:, 2], 0, 30, "rain")
        add("monsoon_z500_error", "Monsoon", "Z500 error (m)", "m", (m[:, 0] - truth[:, 0]) / g, -150, 150, "diverging")
    emu = os.path.join(ROOT, "run", "emu", f"full_{a.start}.npy")
    if os.path.exists(emu):
        meta = json.load(open(os.path.join(ROOT, "data", "wb64", "channels.json")))
        e = np.load(emu)
        add("emulator_z500", "Emulator", "Z500 (m)", "m", e[:, meta["channels"].index("geopotential_500")] / g, 4900, 6000, "viridis")
        add("emulator_t850", "Emulator", "T850 (K)", "K", e[:, meta["channels"].index("temperature_850")], 240, 305, "diverging")
    lsm = land_mask().astype("<f4")
    lsm.tofile(os.path.join(OUT, "land.f32"))
    cat = {"fields": fields, "land": {"id": "land", "file": "land.f32", "nlat": 121, "nlon": 240, "leads_h": [0], "lat0": -90, "dlat": 1.5}}
    json.dump(cat, open(os.path.join(OUT, "catalog.json"), "w"), indent=1)
    print(f"{len(fields)} fields in {OUT}")


if __name__ == "__main__":
    main()
