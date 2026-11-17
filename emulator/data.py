"""ERA5 at 64x32 for the emulator: memory-mapped yearly arrays, normalization,
and the forcings (orography, land-sea mask, the cosine of the solar zenith
angle, the time of year)."""

import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "wb64")
T0 = np.datetime64("1990-01-01T00")
STEP = np.timedelta64(6, "h")


class Era5:
    def __init__(self, years=range(1990, 2022)):
        meta = json.load(open(os.path.join(DATA, "channels.json")))
        self.channels = meta["channels"]
        self.lat = np.array(meta["lat"])
        self.lon = np.array(meta["lon"])
        self.arrays, self.start = [], []
        n = 0
        for y in years:
            f = os.path.join(DATA, f"{y}.npy")
            if not os.path.exists(f):
                continue
            a = np.load(f, mmap_mode="r")
            self.arrays.append(a)
            self.start.append(n)
            n += a.shape[0]
        self.n = n  # 6-hourly steps from 1990-01-01T00, consecutive
        st = np.load(os.path.join(DATA, "static.npy"))
        self.static = np.stack([(st[0] - st[0].mean()) / st[0].std(), st[1]]).astype(np.float32)

    def time(self, k):
        return T0 + k * STEP

    def index(self, t):
        return int((np.datetime64(t) - T0) // STEP)

    def get(self, k):
        """the state at step k: [channel, lat, lon]"""
        i = np.searchsorted(self.start, k, side="right") - 1
        return np.asarray(self.arrays[i][k - self.start[i]])

    def forcings(self, k):
        """[4, lat, lon]: orography, land-sea mask, cos(solar zenith) clipped at 0, and sin of the year phase"""
        t = self.time(k)
        doy = (t - t.astype("datetime64[Y]")) / np.timedelta64(1, "D")
        hour = (t - t.astype("datetime64[D]")) / np.timedelta64(1, "h")
        decl = np.radians(-23.44) * np.cos(2 * np.pi * (doy + 10) / 365.25)
        lat = np.radians(self.lat)[:, None]
        ha = np.radians(self.lon[None, :] + 15 * hour - 180)
        cz = np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(ha)
        year = np.full_like(cz, np.sin(2 * np.pi * doy / 365.25))
        return np.concatenate([self.static, np.maximum(cz, 0)[None], year[None]]).astype(np.float32)


def statistics(ds, years=(1990, 2017), samples=4000, seed=0):
    """per-channel mean and std of the state and of its 6-hour change"""
    rng = np.random.default_rng(seed)
    lo, hi = ds.index(f"{years[0]}-01-01"), ds.index(f"{years[1]}-12-31T12")
    ks = rng.integers(lo, hi, samples)
    x = np.stack([ds.get(k) for k in ks])
    dx = np.stack([ds.get(k + 1) - ds.get(k) for k in ks])
    ax = (0, 2, 3)
    return {"mean": x.mean(ax), "std": x.std(ax), "dstd": dx.std(ax)}


def lat_weights(lat_deg, half_width):
    """area weights of latitude rows (cells of the given half width), mean 1"""
    lat = np.radians(lat_deg)
    hw = np.radians(half_width)
    w = np.sin(np.minimum(lat + hw, np.pi / 2)) - np.sin(np.maximum(lat - hw, -np.pi / 2))
    return w / w.mean()
