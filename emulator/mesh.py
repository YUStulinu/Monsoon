"""The graphs of a GraphCast-style model: an icosahedral multimesh (the edges
of every refinement level on the finest level's nodes), and the bipartite
grid-to-mesh and mesh-to-grid graphs. Edge features are the displacement in
the receiver's local frame and the length, as in GraphCast.
"""

import numpy as np


def icosahedron():
    t = (1 + 5 ** 0.5) / 2
    v = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t],
                  [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float)
    f = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2],
                  [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5],
                  [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]])
    return v / np.linalg.norm(v, axis=1, keepdims=True), f


def refine(v, f):
    """split every triangle in four; new vertices on the sphere, old ones keep their indices"""
    cache = {}
    verts = list(v)

    def mid(a, b):
        key = (min(a, b), max(a, b))
        if key not in cache:
            m = verts[a] + verts[b]
            verts.append(m / np.linalg.norm(m))
            cache[key] = len(verts) - 1
        return cache[key]

    out = []
    for a, b, c in f:
        ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
        out += [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
    return np.array(verts), np.array(out)


def face_edges(f):
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    return np.concatenate([e, e[:, ::-1]])


def multimesh(levels):
    """the finest level's vertices; the edges of all levels (both directions, no duplicates)"""
    v, f = icosahedron()
    edges = [face_edges(f)]
    for _ in range(levels):
        v, f = refine(v, f)
        edges.append(face_edges(f))
    return v, f, np.unique(np.concatenate(edges), axis=0)


def latlon_to_xyz(lat, lon):
    lat, lon = np.radians(lat), np.radians(lon)
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)


def edge_features(xs, xr):
    """[dx, dy, dz, length]: the sender's offset in a frame that turns the receiver to
    (lat 0, lon 0), so the features do not depend on where on the sphere the edge is"""
    lat = np.arcsin(np.clip(xr[:, 2], -1, 1))
    lon = np.arctan2(xr[:, 1], xr[:, 0])

    def turn(p):
        c, s = np.cos(-lon), np.sin(-lon)
        q = np.stack([c * p[:, 0] - s * p[:, 1], s * p[:, 0] + c * p[:, 1], p[:, 2]], axis=1)
        cl, sl = np.cos(lat), np.sin(lat)
        return np.stack([cl * q[:, 0] + sl * q[:, 2], q[:, 1], -sl * q[:, 0] + cl * q[:, 2]], axis=1)

    d = turn(xs) - turn(xr)
    return np.concatenate([d, np.linalg.norm(xs - xr, axis=1, keepdims=True)], axis=1).astype(np.float32)


def build(grid_lat, grid_lon, levels=4):
    """all graphs for a lat-lon grid (nodes in lat-major order)"""
    gx = latlon_to_xyz(*np.meshgrid(grid_lat, grid_lon, indexing="ij")).reshape(-1, 3)
    mv, faces, me = multimesh(levels)
    fine = face_edges(faces)
    rmax = 0.6 * np.linalg.norm(mv[fine[:, 0]] - mv[fine[:, 1]], axis=1).max()
    d = np.linalg.norm(gx[:, None, :] - mv[None, :, :], axis=2)  # [grid, mesh]
    # grid -> mesh: grid nodes within 0.6 of the longest finest edge, and at least the nearest one
    g2m = np.argwhere(d < rmax)
    near = np.argmin(d, axis=0)
    g2m = np.unique(np.concatenate([g2m, np.stack([near, np.arange(len(mv))], 1)]), axis=0)
    # mesh -> grid: the 3 nearest mesh nodes of every grid node
    k3 = np.argsort(d, axis=1)[:, :3]
    m2g = np.stack([k3.ravel(), np.repeat(np.arange(len(gx)), 3)], 1)
    return {
        "grid_xyz": gx.astype(np.float32), "mesh_xyz": mv.astype(np.float32),
        "mesh_edges": me, "mesh_feat": edge_features(mv[me[:, 0]], mv[me[:, 1]]),
        "g2m": g2m, "g2m_feat": edge_features(gx[g2m[:, 0]], mv[g2m[:, 1]]),
        "m2g": m2g, "m2g_feat": edge_features(mv[m2g[:, 0]], gx[m2g[:, 1]]),
    }
