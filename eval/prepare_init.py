"""Initial states for the physics-based model: ERA5 at 1.5 degrees (pressure
levels) to the cubed-sphere grid (sigma levels).

    python eval/prepare_init.py [--n 48]     every data/wb240/init_*.npz -> run/init/*.bin

Horizontal: bilinear in latitude/longitude. Vertical: linear in ln p between
ERA5 levels; below 1000 hPa the temperature follows a 6.5 K/km lapse rate and
wind and humidity stay constant. The wind becomes a 3D Cartesian vector.
The surface temperature for the physics is the 1000/925 hPa temperature brought
to the surface pressure with the same lapse rate, held fixed in the forecast.
"""

import argparse
import glob
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RD, G, KAPPA = 287.04, 9.80616, 287.04 / 1004.64
GAM = 0.0065 * RD / G


def read_grid(n):
    with open(os.path.join(ROOT, "run", f"grid_C{n}.bin"), "rb") as f:
        nn, nl = np.frombuffer(f.read(8), np.int32)
        sig_half = np.frombuffer(f.read(8 * (nl + 1)), np.float64)
        rest = np.frombuffer(f.read(), np.float64).reshape(3, 6, nn, nn)  # Fortran (n, n, 6) per array, read reversed
    lat, lon, area = rest[0], rest[1], rest[2]
    return int(nn), int(nl), sig_half, lat, lon, area


def bilinear(field, lat_src, lon_src, lat, lon):
    """field [..., nlat, nlon] on a regular grid with poles and periodic longitude, at points lat, lon (degrees)."""
    dlat = lat_src[1] - lat_src[0]
    dlon = lon_src[1] - lon_src[0]
    y = np.clip((lat - lat_src[0]) / dlat, 0, len(lat_src) - 1.000001)
    x = ((lon - lon_src[0]) % 360) / dlon
    j0 = np.floor(y).astype(int)
    i0 = np.floor(x).astype(int) % len(lon_src)
    i1 = (i0 + 1) % len(lon_src)
    wy = y - j0
    wx = x - np.floor(x)
    return ((1 - wy) * ((1 - wx) * field[..., j0, i0] + wx * field[..., j0, i1])
            + wy * ((1 - wx) * field[..., j0 + 1, i0] + wx * field[..., j0 + 1, i1]))


def smooth(field, width_deg):
    """Gaussian smoothing of a [121, 240] field (1.5 degrees, poles included): along
    longitude with a kernel widened by 1/cos(lat), then along latitude"""
    if width_deg <= 0:
        return field
    lat = np.radians(np.linspace(-90, 90, field.shape[0]))
    out = np.empty_like(field)
    k = np.arange(-60, 61)
    for j in range(field.shape[0]):
        s = width_deg / 1.5 / max(np.cos(lat[j]), 0.05)
        w = np.exp(-0.5 * (k / s) ** 2)
        w = w[np.abs(k) < field.shape[1] // 2]
        kk = k[np.abs(k) < field.shape[1] // 2]
        out[j] = sum(wi * np.roll(field[j], -ki) for wi, ki in zip(w, kk)) / w.sum()
    s = width_deg / 1.5
    w = np.exp(-0.5 * (np.arange(-8, 9) / s) ** 2)
    padded = np.concatenate([out[8:0:-1], out, out[-2:-10:-1]], axis=0)
    res = np.zeros_like(out)
    for i, wi in enumerate(w):
        res += wi * padded[i:i + out.shape[0]]
    return res / w.sum()


def to_sigma(prof, plevs, p, kind):
    """prof [nlev_src, npts] on pressures plevs (ascending, Pa) -> [nsig, npts] at pressures p [nsig, npts]."""
    lnp = np.log(plevs)
    out = np.empty_like(p)
    for m in range(p.shape[1]):
        x = np.log(p[:, m])
        out[:, m] = np.interp(x, lnp, prof[:, m])
        below = p[:, m] > plevs[-1]
        if kind == "t":
            out[below, m] = prof[-1, m] * (p[below, m] / plevs[-1]) ** GAM
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--smooth", type=float, default=3.0, help="orography smoothing width, degrees")
    a = ap.parse_args()
    n, nl, sig_half, lat, lon, _ = read_grid(a.n)
    sig = 0.5 * (sig_half[:-1] + sig_half[1:])
    latd, lond = np.degrees(lat).ravel(), np.degrees(lon).ravel()
    src_lat = np.linspace(-90, 90, 121)
    src_lon = np.arange(240) * 1.5
    st = np.load(os.path.join(ROOT, "data", "wb64", "static.npy"))
    import json
    meta = json.load(open(os.path.join(ROOT, "data", "wb64", "channels.json")))
    lsm_lat, lsm_lon = np.array(meta["lat"]), np.array(meta["lon"])
    # the 64x32 grid has no poles: pad them with the nearest row
    lsm = np.concatenate([st[1][:1], st[1], st[1][-1:]], axis=0)
    land = bilinear(lsm, np.concatenate([[-90.0], lsm_lat, [90.0]]), lsm_lon, latd, lond)
    os.makedirs(os.path.join(ROOT, "run", "init"), exist_ok=True)
    clat, slat = np.cos(np.radians(latd)), np.sin(np.radians(latd))
    clon, slon = np.cos(np.radians(lond)), np.sin(np.radians(lond))
    elam = np.stack([-slon, clon, np.zeros_like(clon)])
    ephi = np.stack([-slat * clon, -slat * slon, clat])
    for path in sorted(glob.glob(os.path.join(ROOT, "data", "wb240", "init_*.npz"))):
        tag = os.path.basename(path)[5:13]
        out = os.path.join(ROOT, "run", "init", f"{tag}.bin")
        if os.path.exists(out):
            continue
        d = np.load(path)
        plevs = d["level"].astype(float) * 100
        order = np.argsort(plevs)
        plevs = plevs[order]
        # orography smoothed to what a ~2-degree model can carry (steep sigma surfaces
        # over the Himalaya otherwise make the core unstable); ps follows hydrostatically
        zs_raw = d["zs"]
        zs_smooth = smooth(zs_raw, a.smooth)
        t_low = d["t"][order][-1]
        ps_src = d["ps"] * np.exp(-(zs_smooth - zs_raw) / (RD * t_low))
        ps = bilinear(ps_src, src_lat, src_lon, latd, lond)
        zs = bilinear(zs_smooth, src_lat, src_lon, latd, lond)
        p = sig[:, None] * ps[None, :]
        prof = {k: bilinear(d[k][order], src_lat, src_lon, latd, lond) for k in ["t", "u", "v", "q"]}
        t = to_sigma(prof["t"], plevs, p, "t")
        u = to_sigma(prof["u"], plevs, p, "w")
        v = to_sigma(prof["v"], plevs, p, "w")
        q = np.maximum(to_sigma(prof["q"], plevs, p, "w"), 0)
        ts = prof["t"][-1] * (ps / plevs[-1]) ** GAM
        vxyz = u[None] * elam[:, None, :] + v[None] * ephi[:, None, :]  # [3, nsig, npts]
        # the radiative target: the zonal mean of the initial temperature, in 2-degree bands
        band = np.clip(((latd + 90) // 2).astype(int), 0, 89)
        tref = np.empty_like(t)
        for k in range(nl):
            s = np.bincount(band, t[k], 90) / np.maximum(np.bincount(band, None, 90), 1)
            tref[k] = s[band]

        def cube(x):  # [..., npts] -> Fortran-ordered bytes of (n, n, 6[, level])
            if x.ndim == 1:
                return x.reshape(6, n, n).astype(np.float64).tobytes()
            return x.reshape(x.shape[0], 6, n, n).astype(np.float64).tobytes()

        with open(out, "wb") as f:
            f.write(np.array([n, nl], np.int32).tobytes())
            for arr in [vxyz[0], vxyz[1], vxyz[2], t, q]:
                f.write(cube(arr))
            for arr in [ps, zs, ts, land]:
                f.write(cube(arr))
            f.write(cube(tref))
        print(tag, f"ps {ps.min() / 100:.0f}-{ps.max() / 100:.0f} hPa, T {t.min():.0f}-{t.max():.0f} K", flush=True)


if __name__ == "__main__":
    main()
