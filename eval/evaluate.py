"""WeatherBench2-style evaluation of Z500 and T850 for 2020: the
latitude-weighted RMSE against ERA5, averaged over start times before the
square root (WB2's headline definition), for

  1.5 degrees, the 52 weekly starts at 00 UTC: Monsoon (dynamics + physics),
      Monsoon without physics (every 4th start), persistence, climatology;
  5.625 degrees (64x32), the 732 starts at 00 and 12 UTC: the emulator,
      persistence, climatology;
  and the scores WeatherBench2 publishes for 2020 at both resolutions.

Our persistence and climatology on all 732 starts are compared with WB2's own,
which checks the metric. Writes results/scores.json, results/README.md and
results/rmse.png.

    python eval/evaluate.py
"""

import glob
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "results")
T2020 = np.datetime64("2020-01-01T00")
LEADS_H = np.arange(0, 241, 12)
SHOW_DAYS = [1, 3, 5, 7, 10]
PUBLISHED = ["graphcast", "pangu", "hres", "keisler", "neuralgcm_hres", "fuxi", "era5_forecast", "persistence", "climatology"]


def weights(lat, half):
    la, hw = np.radians(lat), np.radians(half)
    w = np.sin(np.minimum(la + hw, np.pi / 2)) - np.sin(np.maximum(la - hw, -np.pi / 2))
    return (w / w.mean())[:, None]


def rmse(fc, truth, w):
    """fc, truth [start, lead, var, lat, lon] -> [lead, var]"""
    mse = (w * (fc - truth) ** 2).mean(axis=(-2, -1))
    return np.sqrt(np.nanmean(mse, axis=0))


def clim_at(clim, times):
    """climatology [doy, hour/6, var, lat, lon] at datetime64 times"""
    t = np.asarray(times)
    doy = ((t - t.astype("datetime64[Y]")) // np.timedelta64(1, "D")).astype(int)
    hr = ((t - t.astype("datetime64[D]")) // np.timedelta64(6, "h")).astype(int)
    return clim[doy, hr]


def published(res):
    import xarray as xr
    out = {}
    for name in PUBLISHED:
        f = os.path.join(DATA, "results", f"{name}_vs_era5_{res}_2020.nc")
        if not os.path.exists(f):
            continue
        d = xr.open_dataset(f)
        lt = d.lead_time.values
        if np.issubdtype(lt.dtype, np.timedelta64):
            lt = lt / np.timedelta64(1, "h")
        row = {}
        for key, var, lev in [("z500", "rmse.geopotential", 500), ("t850", "rmse.temperature", 850)]:
            if var in d:
                s = d[var].sel(region="global", level=lev).values
                row[key] = {int(h): float(v) for h, v in zip(lt, s) if int(h) % 12 == 0}
        out[name] = row
    return out


def eval_240():
    v = np.load(os.path.join(DATA, "wb240", "verif.npy"), mmap_mode="r")  # 6-hourly from 2020-01-01
    clim = np.load(os.path.join(DATA, "wb240", "clim.npy"), mmap_mode="r")
    w = weights(np.linspace(-90, 90, 121), 0.75)
    res = {}
    sets = {k: sorted(glob.glob(os.path.join(ROOT, "run", "fc", k, "*.bin"))) for k in ["phys", "dry"]}
    dry_tags = {os.path.basename(f) for f in sets["dry"]}
    sets["phys_on_dry"] = [f for f in sets["phys"] if os.path.basename(f) in dry_tags]  # the ablation's starts, with physics
    for kind, files in sets.items():
        if not files:
            continue
        fcs, truth, pers, cl = [], [], [], []
        for f in files:
            tag = os.path.basename(f)[:8]
            t0 = np.datetime64(f"{tag[:4]}-{tag[4:6]}-{tag[6:]}T00")
            k0 = int((t0 - T2020) // np.timedelta64(6, "h"))
            a = np.fromfile(f, np.float32).reshape(21, 3, 121, 240)[:, :2]
            ks = k0 + LEADS_H // 6
            fcs.append(a)
            truth.append(np.asarray(v[ks]))
            pers.append(np.repeat(np.asarray(v[k0])[None], 21, axis=0))
            cl.append(clim_at(clim, t0 + LEADS_H.astype("timedelta64[h]")))
        fcs, truth, pers, cl = map(np.stack, (fcs, truth, pers, cl))
        res[f"monsoon_{kind}"] = rmse(fcs, truth, w)
        res[f"persistence_{kind}_starts"] = rmse(pers, truth, w)
        res[f"climatology_{kind}_starts"] = rmse(cl, truth, w)
        res[f"n_{kind}"] = len(files)
    # persistence and climatology on all 732 starts, to compare with WB2's numbers
    starts = np.arange(732) * 2
    pe, cl_ = np.zeros((21, 2)), np.zeros((21, 2))
    for j, h in enumerate(LEADS_H):
        ks = starts + h // 6
        tr = np.asarray(v[ks])
        pe[j] = np.sqrt((w * (np.asarray(v[starts]) - tr) ** 2).mean(axis=(-2, -1)).mean(axis=0))
        c = clim_at(clim, T2020 + (ks * 6).astype("timedelta64[h]"))
        cl_[j] = np.sqrt((w * (c - tr) ** 2).mean(axis=(-2, -1)).mean(axis=0))
    res["persistence_all"] = pe
    res["climatology_all"] = cl_
    return res


def eval_64():
    meta = json.load(open(os.path.join(DATA, "wb64", "channels.json")))
    ch = meta["channels"]
    iz, it = ch.index("geopotential_500"), ch.index("temperature_850")
    v = np.concatenate([np.load(os.path.join(DATA, "wb64", f"{y}.npy"), mmap_mode="r")[:, [iz, it]] for y in (2020, 2021)])
    clim = np.load(os.path.join(DATA, "wb64", "clim.npy"), mmap_mode="r")
    w = weights(np.array(meta["lat"]), 2.8125)
    starts = np.arange(732) * 2
    res = {}
    f = os.path.join(ROOT, "run", "emu", "fc.npy")
    if os.path.exists(f):
        fc = np.load(f, mmap_mode="r")  # [732, 21, 2, 32, 64]
        out = np.zeros((21, 2))
        for j, h in enumerate(LEADS_H):
            tr = v[starts + h // 6]
            out[j] = np.sqrt((w * (np.asarray(fc[:, j]) - tr) ** 2).mean(axis=(-2, -1)).mean(axis=0))
        res["emulator"] = out
    pe, cl_ = np.zeros((21, 2)), np.zeros((21, 2))
    for j, h in enumerate(LEADS_H):
        ks = starts + h // 6
        tr = v[ks]
        pe[j] = np.sqrt((w * (v[starts] - tr) ** 2).mean(axis=(-2, -1)).mean(axis=0))
        c = clim_at(clim, T2020 + (ks * 6).astype("timedelta64[h]"))
        cl_[j] = np.sqrt((w * (c - tr) ** 2).mean(axis=(-2, -1)).mean(axis=0))
    res["persistence_all"] = pe
    res["climatology_all"] = cl_
    return res


def table(rows, title, note=""):
    L = [f"### {title}", ""]
    if note:
        L += [note, ""]
    head = "| forecast | " + " | ".join(f"Z500 d{d}" for d in SHOW_DAYS) + " | " + " | ".join(f"T850 d{d}" for d in SHOW_DAYS) + " |"
    L += [head, "|---|" + "---|" * (2 * len(SHOW_DAYS))]
    for name, r in rows:
        cells = []
        for var in ("z500", "t850"):
            for d in SHOW_DAYS:
                x = r.get(var, {}).get(24 * d)
                cells.append("—" if x is None else (f"{x:.0f}" if var == "z500" else f"{x:.2f}"))
        L.append(f"| {name} | " + " | ".join(cells) + " |")
    return L + [""]


def as_rows(arr):
    return {"z500": {int(h): float(arr[j, 0]) for j, h in enumerate(LEADS_H)}, "t850": {int(h): float(arr[j, 1]) for j, h in enumerate(LEADS_H)}}


def main():
    r240, r64 = eval_240(), eval_64()
    p240, p64 = published("240x121"), published("64x32")
    scores = {"240x121": {k: as_rows(v) for k, v in r240.items() if not k.startswith("n_")}, "64x32": {k: as_rows(v) for k, v in r64.items()},
              "published_240x121": p240, "published_64x32": p64, "starts": {k: v for k, v in r240.items() if k.startswith("n_")}}
    os.makedirs(OUT, exist_ok=True)
    json.dump(scores, open(os.path.join(OUT, "scores.json"), "w"), indent=1)
    s = scores
    L = ["# Monsoon: scores", "", "RMSE of Z500 (m²/s²) and T850 (K) against ERA5 for 2020, latitude-weighted, "
         "squared errors averaged over start times before the square root. Generated by `eval/evaluate.py`.", ""]
    n = r240.get("n_phys", 0)
    rows = [("Monsoon (dynamics + physics)", s["240x121"].get("monsoon_phys", {})),
            ("persistence", s["240x121"].get("persistence_phys_starts", {})),
            ("climatology (1990-2019)", s["240x121"].get("climatology_phys_starts", {}))]
    L += table(rows, f"1.5°, the {n} weekly starts at 00 UTC")
    if "monsoon_dry" in s["240x121"]:
        nd = r240["n_dry"]
        L += table([("Monsoon, dynamics + physics", s["240x121"]["monsoon_phys_on_dry"]),
                    ("Monsoon, dynamics only", s["240x121"]["monsoon_dry"]),
                    ("persistence", s["240x121"]["persistence_dry_starts"]),
                    ("climatology", s["240x121"]["climatology_dry_starts"])],
                   f"1.5°, the physics ablation: {nd} starts (every fourth)",
                   "The same starts with and without the Julia physics.")
    L += table([("persistence, ours", s["240x121"]["persistence_all"]), ("persistence, WeatherBench2", p240.get("persistence", {})),
                ("climatology, ours", s["240x121"]["climatology_all"]), ("climatology, WeatherBench2", p240.get("climatology", {}))],
               "Checking the metric: 1.5°, all 732 starts of 2020")
    pub = [(name, p240[name]) for name in ["hres", "graphcast", "pangu", "neuralgcm_hres", "fuxi", "keisler"] if name in p240]
    L += table(pub, "Published baselines at 1.5° (WeatherBench2, all 732 starts)")
    rows64 = []
    if "emulator" in s["64x32"]:
        rows64.append(("Monsoon emulator (GraphCast-style)", s["64x32"]["emulator"]))
    rows64 += [("persistence, ours", s["64x32"]["persistence_all"]), ("persistence, WeatherBench2", p64.get("persistence", {})),
               ("climatology, ours", s["64x32"]["climatology_all"]), ("climatology, WeatherBench2", p64.get("climatology", {}))]
    rows64 += [(name + " (published)", p64[name]) for name in ["graphcast", "pangu", "keisler", "hres"] if name in p64]
    L += table(rows64, "5.625° (64x32), all 732 starts of 2020")
    L += ["![RMSE against lead time](rmse.png)", ""]
    open(os.path.join(OUT, "README.md"), "w", encoding="utf-8").write("\n".join(L))
    plot(scores)
    print("\n".join(L))


def plot(s):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    lines = [("Monsoon (1.5°, 52 starts)", s["240x121"].get("monsoon_phys"), "#c0632b", "-"),
             ("Monsoon emulator (5.625°)", s["64x32"].get("emulator"), "#2f5d8a", "-"),
             ("GraphCast (1.5°, published)", s["published_240x121"].get("graphcast"), "#555555", "--"),
             ("IFS HRES (1.5°, published)", s["published_240x121"].get("hres"), "#999999", "--"),
             ("persistence (1.5°)", s["240x121"].get("persistence_all"), "#7a9e3f", ":"),
             ("climatology (1.5°)", s["240x121"].get("climatology_all"), "#8a5fa8", ":")]
    for ax, var, unit in [(axes[0], "z500", "m²/s²"), (axes[1], "t850", "K")]:
        for name, r, color, ls in lines:
            if not r or var not in r:
                continue
            hs = sorted(int(h) for h in r[var] if int(h) > 0)
            ax.plot(np.array(hs) / 24, [r[var][h] if h in r[var] else r[var][str(h)] for h in hs], ls, color=color, lw=2, label=name)
        ax.set(xlabel="lead time (days)", ylabel=f"RMSE ({unit})", title=var.upper())
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "rmse.png"), dpi=130)


if __name__ == "__main__":
    main()
