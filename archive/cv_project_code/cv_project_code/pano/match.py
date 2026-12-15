"""Matching with the nearest neighbour and Lowe's ratio test (Lecture 6, slides 93-95). NumPy only.

For each descriptor f in A, find its nearest f'* and second-nearest f'** in B and keep the
match when  |f - f'*| / |f - f'**|  < ratio.   ratio=None turns the test off (E2: "off").
"""
import numpy as np


def match_ratio(desc_a, desc_b, ratio=0.75, chunk=2048):
    """Returns (K, 2) index pairs (i into A, j into B) and the ratio of each kept match."""
    a = np.asarray(desc_a, np.float32); b = np.asarray(desc_b, np.float32)
    if len(a) == 0 or len(b) < 2:
        return np.zeros((0, 2), int), np.zeros(0)
    bb = (b * b).sum(1)
    pairs, ratios = [], []
    for s in range(0, len(a), chunk):
        aa = a[s:s + chunk]
        # squared Euclidean distances |a|^2 + |b|^2 - 2 a.b, computed for a block of rows at once
        d2 = (aa * aa).sum(1)[:, None] + bb[None, :] - 2.0 * aa @ b.T
        d = np.sqrt(np.maximum(d2, 0.0))
        nn = np.argpartition(d, 1, axis=1)[:, :2]                   # two smallest, unordered
        d_nn = np.take_along_axis(d, nn, axis=1)
        o = np.argsort(d_nn, axis=1)
        j1 = np.take_along_axis(nn, o[:, :1], 1)[:, 0]
        d1 = np.take_along_axis(d_nn, o[:, :1], 1)[:, 0]
        d2nd = np.take_along_axis(d_nn, o[:, 1:2], 1)[:, 0]
        r = d1 / np.maximum(d2nd, 1e-12)
        keep = np.ones(len(aa), bool) if ratio is None else r < ratio
        i = np.arange(s, s + len(aa))
        pairs.append(np.stack([i[keep], j1[keep]], 1)); ratios.append(r[keep])
    return np.concatenate(pairs), np.concatenate(ratios)
