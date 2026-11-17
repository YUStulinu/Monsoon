"""Tests of the Python side: the evaluation's weights and climatology lookup,
the emulator's graphs, and the model's shapes and equivariance-free basics."""

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "eval"), os.path.join(ROOT, "emulator")]

import evaluate  # noqa: E402
import mesh  # noqa: E402


def test_latitude_weights():
    w = evaluate.weights(np.linspace(-90, 90, 121), 0.75)[:, 0]
    assert abs(w.mean() - 1) < 1e-12
    assert np.allclose(w, w[::-1])
    # the pole rows cover half a cell
    assert w[0] < 0.01 and w[60] == w.max()


def test_rmse_and_climatology_lookup():
    w = evaluate.weights(np.linspace(-90, 90, 5), 22.5)
    a = np.zeros((3, 2, 2, 5, 4))
    b = a + 2.0
    assert np.allclose(evaluate.rmse(a, b, w), 2.0)
    clim = np.arange(366 * 4).reshape(366, 4, 1, 1, 1).astype(float)
    t = np.array(["2020-03-01T18", "2020-12-31T00"], dtype="datetime64[h]")
    # 2020 is a leap year: 1 March is day index 60, 31 December 365
    assert list(evaluate.clim_at(clim, t)[:, 0, 0, 0]) == [60 * 4 + 3, 365 * 4]


def test_multimesh():
    v, f, e = mesh.multimesh(2)
    assert len(v) == 162 and len(f) == 320
    assert np.allclose(np.linalg.norm(v, axis=1), 1)
    # level-0 edges (long ones) are part of the multimesh
    lengths = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)
    assert lengths.max() > 1.0 and lengths.min() < 0.3
    # both directions, no duplicates
    s = {tuple(x) for x in e}
    assert len(s) == len(e) and all((b, a) in s for a, b in s)


def test_edge_features_do_not_depend_on_position():
    a = mesh.latlon_to_xyz(np.array([10.0]), np.array([20.0]))
    b = mesh.latlon_to_xyz(np.array([12.0]), np.array([21.0]))
    # the same pair turned by 100 degrees of longitude
    a2 = mesh.latlon_to_xyz(np.array([10.0]), np.array([120.0]))
    b2 = mesh.latlon_to_xyz(np.array([12.0]), np.array([121.0]))
    assert np.allclose(mesh.edge_features(a, b), mesh.edge_features(a2, b2), atol=1e-6)


def test_graphs_and_model():
    import torch
    from model import Emulator
    lat = np.linspace(-87.1875, 87.1875, 32)
    lon = np.arange(64) * 5.625
    g = mesh.build(lat, lon, levels=2)
    assert set(g["g2m"][:, 1]) == set(range(len(g["mesh_xyz"])))  # every mesh node hears the grid
    assert set(g["m2g"][:, 1]) == set(range(len(lat) * len(lon)))  # every grid node hears the mesh
    m = Emulator(g, n_in=10, n_out=3, d=16, layers=2)
    y = m(torch.randn(2, 2048, 10))
    assert y.shape == (2, 2048, 3) and torch.isfinite(y).all()
