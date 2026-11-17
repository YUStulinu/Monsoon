"""Training of the emulator on ERA5 1990-2017 (validation 2018-2019, 2020 held
out for the evaluation): first one 6-hour step, then autoregressive rollouts
of up to 4 steps (24 h) with the loss on every step, as GraphCast does.

    python emulator/train.py [--steps 30000] [--rollout-steps 4000]
"""

import argparse
import json
import os
import time

import numpy as np
import torch

from data import ROOT, Era5, lat_weights, statistics
from mesh import build
from model import Emulator

OUT = os.path.join(ROOT, "emulator", "checkpoints")


class Normalizer:
    def __init__(self, stats, device):
        self.mean = torch.tensor(stats["mean"], device=device)[None, None]
        self.std = torch.tensor(stats["std"], device=device)[None, None]
        self.dstd = torch.tensor(stats["dstd"], device=device)[None, None]


def to_nodes(a):
    """[batch, channel, lat, lon] -> [batch, lat*lon, channel]"""
    return a.flatten(2).transpose(1, 2)


def step(model, nz, prev, cur, forc):
    """one 6-hour step in physical units on nodes: returns the next state"""
    x = torch.cat([(prev - nz.mean) / nz.std, (cur - nz.mean) / nz.std, forc], dim=-1)
    return cur + model(x) * nz.dstd


def batch(ds, ks, n_roll, device):
    """states k-1 .. k+n_roll and the forcings of k .. k+n_roll-1, on nodes"""
    s = np.stack([np.stack([ds.get(k + j) for j in range(-1, n_roll + 1)]) for k in ks])  # b, time, c, lat, lon
    f = np.stack([np.stack([ds.forcings(k + j) for j in range(n_roll)]) for k in ks])
    s = torch.tensor(s, device=device).flatten(3).transpose(2, 3)  # b, time, nodes, c
    f = torch.tensor(f, device=device).flatten(3).transpose(2, 3)
    return s, f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--rollout-steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    ds = Era5()
    os.makedirs(OUT, exist_ok=True)
    stats = statistics(ds)
    np.savez(os.path.join(OUT, "stats.npz"), **stats)
    graphs = build(ds.lat, ds.lon, levels=4)
    nc = len(ds.channels)
    model = Emulator(graphs, n_in=2 * nc + 4, n_out=nc).to(dev)
    nz = Normalizer(stats, dev)
    w_lat = torch.tensor(np.repeat(lat_weights(ds.lat, 2.8125), len(ds.lon)), device=dev, dtype=torch.float32)[None, :, None]
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.1)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")  # fp16 on the tensor cores
    total = a.steps + a.rollout_steps
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=total, pct_start=0.05)
    lo, hi = ds.index("1990-01-01T06"), ds.index("2017-12-31T00") - 5
    vlo, vhi = ds.index("2018-01-01T06"), ds.index("2019-12-31T00") - 5
    rng = np.random.default_rng(0)
    log = []
    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters, {len(graphs['mesh_xyz'])} mesh nodes, "
          f"{len(graphs['mesh_edges'])} mesh edges, device {dev}", flush=True)
    t0 = time.time()
    for it in range(total):
        n_roll = 1 if it < a.steps else 2 + min(2, 2 * (it - a.steps) // a.rollout_steps)
        bs = a.batch if n_roll == 1 else max(2, a.batch // n_roll)
        s, f = batch(ds, rng.integers(lo, hi, bs), n_roll, dev)
        prev, cur = s[:, 0], s[:, 1]
        loss = 0
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
            for j in range(n_roll):
                nxt = step(model, nz, prev, cur, f[:, j]).float()
                err = (nxt - s[:, j + 2]) / nz.dstd
                loss = loss + (w_lat * err ** 2).mean() / n_roll
                prev, cur = cur, nxt
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        if it % 500 == 0 or it == total - 1:
            model.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                vs, vf = batch(ds, rng.integers(vlo, vhi, 16), 4, dev)
                p, c = vs[:, 0], vs[:, 1]
                verr = []
                for j in range(4):
                    c, p = step(model, nz, p, c, vf[:, j]).float(), c
                    verr.append(float((w_lat * ((c - vs[:, j + 2]) / nz.dstd) ** 2).mean()))
            model.train()
            rec = {"it": it, "rollout": n_roll, "loss": float(loss.detach()), "val_mse_per_step": verr, "minutes": (time.time() - t0) / 60}
            log.append(rec)
            print(json.dumps(rec), flush=True)
            torch.save({"model": model.state_dict(), "channels": ds.channels}, os.path.join(OUT, "emulator.pt"))
    json.dump(log, open(os.path.join(OUT, "training_log.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
