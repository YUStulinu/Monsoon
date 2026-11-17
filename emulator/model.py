"""A GraphCast-style emulator: encoder (grid -> mesh), a processor of
interaction-network layers on the multimesh, decoder (mesh -> grid). It
predicts the 6-hour change of the state, normalized by the change's standard
deviation (Lam et al., 2023), from the two previous states and forcings.
Plain PyTorch: message passing with index_add_.
"""

import torch
from torch import nn


def mlp(din, dout, hidden, norm=True):
    layers = [nn.Linear(din, hidden), nn.SiLU(), nn.Linear(hidden, dout)]
    if norm:
        layers.append(nn.LayerNorm(dout))
    return nn.Sequential(*layers)


class Interaction(nn.Module):
    """e' = e + MLP(e, h_s, h_r); h_r' = h_r + MLP(h_r, sum of e' into r)"""

    def __init__(self, d):
        super().__init__()
        self.edge = mlp(3 * d, d, d)
        self.node = mlp(2 * d, d, d)

    def forward(self, hs, hr, e, snd, rcv):
        e2 = e + self.edge(torch.cat([e, hs[:, snd], hr[:, rcv]], dim=-1))
        agg = torch.zeros_like(hr).index_add_(1, rcv, e2)
        return hr + self.node(torch.cat([hr, agg], dim=-1)), e2


class Emulator(nn.Module):
    def __init__(self, graphs, n_in, n_out, d=128, layers=12):
        super().__init__()
        for k in ["mesh_edges", "g2m", "m2g"]:
            self.register_buffer(k, torch.as_tensor(graphs[k], dtype=torch.long))
        for k in ["mesh_feat", "g2m_feat", "m2g_feat", "grid_xyz", "mesh_xyz"]:
            self.register_buffer(k, torch.as_tensor(graphs[k], dtype=torch.float32))
        self.grid_embed = mlp(n_in + 3, d, d)
        self.mesh_embed = mlp(3, d, d)
        self.g2m_embed = mlp(4, d, d)
        self.mesh_edge_embed = mlp(4, d, d)
        self.m2g_embed = mlp(4, d, d)
        self.encoder = Interaction(d)
        self.grid_update = mlp(d, d, d)
        self.processor = nn.ModuleList(Interaction(d) for _ in range(layers))
        self.decoder = Interaction(d)
        self.out = mlp(d, n_out, d, norm=False)

    def forward(self, x):
        """x [batch, grid nodes, n_in] -> [batch, grid nodes, n_out]"""
        b = x.shape[0]
        hg = self.grid_embed(torch.cat([x, self.grid_xyz.expand(b, -1, -1)], dim=-1))
        hm = self.mesh_embed(self.mesh_xyz).expand(b, -1, -1)
        e = self.g2m_embed(self.g2m_feat).expand(b, -1, -1)
        hm, _ = self.encoder(hg, hm, e, self.g2m[:, 0], self.g2m[:, 1])
        hg = hg + self.grid_update(hg)
        e = self.mesh_edge_embed(self.mesh_feat).expand(b, -1, -1)
        for layer in self.processor:
            hm, e = layer(hm, hm, e, self.mesh_edges[:, 0], self.mesh_edges[:, 1])
        e = self.m2g_embed(self.m2g_feat).expand(b, -1, -1)
        hg, _ = self.decoder(hm, hg, e, self.m2g[:, 0], self.m2g[:, 1])
        return self.out(hg)
