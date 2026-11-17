"""10-day forecasts of the trained emulator from every 2020 start at 00 and
12 UTC (WeatherBench2's starts): Z500 and T850 every 12 hours into
run/emu/fc.npy [732, 21, 2, 32, 64], plus the full fields of one start for
the globe (run/emu/full_<start>.npy).

    python emulator/forecast.py [--full 2020-07-01T00]
"""

import argparse
import os

import numpy as np
import torch

from data import ROOT, Era5
from mesh import build
from model import Emulator
from train import OUT, Normalizer, step


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", default="2020-07-01T00")
    ap.add_argument("--batch", type=int, default=24)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ds = Era5()  # step indices count from 1990, so every year must be loaded (memmaps, cheap)
    ck = torch.load(os.path.join(OUT, "emulator.pt"), map_location=dev)
    stats = dict(np.load(os.path.join(OUT, "stats.npz")))
    nc = len(ds.channels)
    model = Emulator(build(ds.lat, ds.lon, levels=4), n_in=2 * nc + 4, n_out=nc).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    nz = Normalizer(stats, dev)
    iz, it = ds.channels.index("geopotential_500"), ds.channels.index("temperature_850")
    k2020 = ds.index("2020-01-01T00")
    starts = k2020 + np.arange(732) * 2
    out = np.zeros((732, 21, 2, len(ds.lat), len(ds.lon)), np.float32)
    kfull = ds.index(a.full)
    full = None
    nodes = lambda x: torch.tensor(np.stack(x), device=dev).flatten(2).transpose(1, 2)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
        for b0 in range(0, 732, a.batch):
            ks = starts[b0:b0 + a.batch]
            prev, cur = nodes([ds.get(k - 1) for k in ks]), nodes([ds.get(k) for k in ks])
            traj = [cur]
            for j in range(40):
                f = nodes([ds.forcings(k + j) for k in ks])
                prev, cur = cur, step(model, nz, prev, cur, f).float()
                traj.append(cur)
            tr = torch.stack(traj[::2], 1).transpose(2, 3).reshape(len(ks), 21, nc, len(ds.lat), len(ds.lon)).cpu().numpy()
            out[b0:b0 + len(ks)] = tr[:, :, [iz, it]]
            if kfull in ks:
                full = tr[list(ks).index(kfull)]
            print(f"starts {b0}..{b0 + len(ks) - 1}", flush=True)
    os.makedirs(os.path.join(ROOT, "run", "emu"), exist_ok=True)
    np.save(os.path.join(ROOT, "run", "emu", "fc.npy"), out)
    if full is not None:
        np.save(os.path.join(ROOT, "run", "emu", f"full_{a.full[:10].replace('-', '')}.npy"), full)


if __name__ == "__main__":
    main()
